"""Smoke tests for replay_loop usage, router, budget, error, and manifest contracts."""

from __future__ import annotations

import gc
import io
import json
import sys
import warnings
from contextlib import aclosing
from pathlib import Path

import pytest

from looplet import (
    BaseToolRegistry,
    DefaultState,
    HookDecision,
    LoopConfig,
    async_composable_loop,
    composable_loop,
    tools_from,
)
from looplet.__main__ import main as cli_main
from looplet.artifact_compat import ARTIFACT_DESCRIPTOR
from looplet.evals import EvalHook, EvalResult, eval_mark, save_eval_run
from looplet.provenance import (
    ProvenanceSink,
    _load_trace_calls,
    _ReplayLLMBackend,
    replay_loop,
)
from looplet.testing import AsyncMockLLMBackend, MockLLMBackend
from looplet.tools import ToolSpec
from tests.test_replay_smoke import _captured_dir, _make_tools


class TestReplayLoopContractsSmoke:
    @pytest.mark.parametrize("asynchronous", [False, True])
    async def test_replay_labels_captured_usage_and_attempt_lineage(self, tmp_path, asynchronous):
        from looplet import RunResult, async_replay_loop, run_result, run_result_async
        from looplet.provenance import load_model_attempts

        usage = {"input_tokens": 13, "output_tokens": 7, "total_tokens": 20, "cost_usd": 0.25}
        invocations = []

        class Backend:
            last_usage = usage
            last_request = {"model": "synthetic-provider"}
            last_response = {"id": "original-provider-response"}

            def generate(self, prompt, **kwargs):
                invocations.append(prompt)
                return '{"tool":"done","args":{"summary":"Finished."}}'

        class AsyncBackend(Backend):
            async def generate(self, prompt, **kwargs):
                return super().generate(prompt, **kwargs)

        config = LoopConfig(max_steps=1, use_native_tools=False, harness_profile="minimal")
        source_sink = ProvenanceSink(tmp_path / "source")
        arguments = {
            "llm": source_sink.wrap_llm(AsyncBackend() if asynchronous else Backend()),
            "tools": tools_from([], include_done=True),
            "hooks": [source_sink.trajectory_hook()],
            "config": config,
        }
        source_result = (
            await run_result_async(**arguments) if asynchronous else run_result(**arguments)
        )
        assert source_result.completed and source_result.diagnostics()["usage"] == usage
        trace = source_sink.flush()
        source_call = _load_trace_calls(trace)[0]
        replay_sink = ProvenanceSink(tmp_path / "replay")
        state = DefaultState(max_steps=1)
        replay_arguments = {
            "tools": tools_from([], include_done=True),
            "state": state,
            "config": config,
            "recording_sink": replay_sink,
        }

        if asynchronous:
            steps = [step async for step in async_replay_loop(trace, **replay_arguments)]
        else:
            steps = list(replay_loop(trace, **replay_arguments))

        result = RunResult.from_state(state)
        assert result.completed and len(steps) == 1 and len(invocations) == 1
        assert result.metadata["usage_total"] == usage
        assert result.metadata["replay"]["source_trace"] == str(trace)
        diagnostics = result.diagnostics()
        assert diagnostics["usage"] is None and diagnostics["usage_known"] is False
        assert diagnostics["usage_complete"] is False
        assert diagnostics["usage_calls"] is None and diagnostics["missing_usage_calls"] is None
        assert diagnostics["cost_usd"] is None
        assert diagnostics["usage_origin"] == "captured"
        assert diagnostics["captured_usage"] == usage
        replay_trace = replay_sink.flush()
        expected_source = {
            "trace": str(trace),
            "call_index": source_call["index"],
            "request_id": source_call["request_id"],
            "attempt_id": source_call["attempt_id"],
        }
        replay_call = _load_trace_calls(replay_trace)[0]
        assert replay_call["replay_source"] == expected_source
        assert replay_call["provider_response"]["id"] == "original-provider-response"
        attempt = load_model_attempts(replay_trace)[0]
        assert attempt["attempt_id"] != source_call["attempt_id"]
        assert attempt["outcome"]["capture"]["replay_source"] == expected_source

    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("subagent", [False, True])
    async def test_replay_ignores_configured_router_without_mutating_config(
        self, tmp_path, asynchronous, subagent
    ):
        from dataclasses import replace

        from looplet import RunResult, ToolContext, async_replay_loop, run_result, run_result_async
        from looplet.subagent import run_sub_loop, run_sub_loop_async

        per_call_usage = {
            "input_tokens": 10,
            "output_tokens": 2,
            "total_tokens": 12,
            "cost_usd": 0.1,
        }
        source_decisions = iter(
            [
                json.dumps({"tool": "delegate", "args": {}}),
                json.dumps({"tool": "done", "args": {"summary": "child captured"}}),
                json.dumps({"tool": "done", "args": {"summary": "captured answer"}}),
            ]
            if subagent
            else [json.dumps({"tool": "done", "args": {"summary": "captured answer"}})]
        )

        class SourceBackend:
            last_usage = per_call_usage

            def generate(self, prompt, **kwargs):
                return next(source_decisions)

        class AsyncSourceBackend(SourceBackend):
            async def generate(self, prompt, **kwargs):
                return super().generate(prompt, **kwargs)

        source_backend = AsyncSourceBackend() if asynchronous else SourceBackend()

        class SourceRouter:
            def select(self, *, purpose):
                return source_backend

        fresh_requests = []
        live_selections = []

        class LiveBackend:
            last_usage = {
                "input_tokens": 100,
                "output_tokens": 9,
                "total_tokens": 109,
                "cost_usd": 3.0,
            }

            def generate(self, prompt, **kwargs):
                fresh_requests.append(prompt)
                return json.dumps({"tool": "done", "args": {"summary": "fresh answer"}})

        class AsyncLiveBackend(LiveBackend):
            async def generate(self, prompt, **kwargs):
                return super().generate(prompt, **kwargs)

        live_backend = AsyncLiveBackend() if asynchronous else LiveBackend()

        class LiveRouter:
            def select(self, *, purpose):
                live_selections.append(purpose)
                return live_backend

        def make_tools(active_router):
            if not subagent:
                return tools_from([], include_done=True)
            child_config = LoopConfig(
                max_steps=1,
                use_native_tools=False,
                harness_profile="minimal",
                router=active_router,
            )
            if asynchronous:

                async def delegate(ctx):
                    return await run_sub_loop_async(
                        ctx.async_llm,
                        task={"goal": "child"},
                        tools=tools_from([], include_done=True),
                        config=child_config,
                    )
            else:

                def delegate(ctx):
                    return run_sub_loop(
                        ctx.llm,
                        task={"goal": "child"},
                        tools=tools_from([], include_done=True),
                        config=child_config,
                    )

            return tools_from([delegate], include_done=True)

        source_router = SourceRouter()
        source_sink = ProvenanceSink(tmp_path / "source")
        source_config = LoopConfig(
            max_steps=2 if subagent else 1,
            use_native_tools=False,
            harness_profile="minimal",
            router=source_router,
        )
        source_args = {
            "llm": source_sink.wrap_llm(source_backend),
            "tools": make_tools(source_router),
            "hooks": [source_sink.trajectory_hook()],
            "config": source_config,
        }
        source_result = (
            await run_result_async(**source_args) if asynchronous else run_result(**source_args)
        )
        assert source_result.completed
        trace = source_sink.flush()

        live_router = LiveRouter()
        replay_config = LoopConfig(
            max_steps=2 if subagent else 1,
            use_native_tools=False,
            harness_profile="minimal",
            router=live_router,
        )
        replay_sink = ProvenanceSink(tmp_path / "replay")
        state = DefaultState(max_steps=replay_config.max_steps)
        replay_args = {
            "tools": make_tools(live_router),
            "state": state,
            "config": replay_config,
            "recording_sink": replay_sink,
        }
        if asynchronous:
            steps = [step async for step in async_replay_loop(trace, **replay_args)]
        else:
            steps = list(replay_loop(trace, **replay_args))

        result = RunResult.from_state(state)
        assert result.completed
        assert result.output["summary"] == "captured answer"
        if subagent:
            assert steps[0].tool_result.data["output"]["summary"] == "child captured"
        assert fresh_requests == []
        assert live_selections == []
        assert replay_config.router is live_router
        diagnostics = result.diagnostics()
        expected_calls = 3 if subagent else 1
        expected_outer_usage = {
            key: value * (2 if subagent else 1) for key, value in per_call_usage.items()
        }
        assert diagnostics["usage_origin"] == "captured"
        assert diagnostics["usage"] is None and diagnostics["cost_usd"] is None
        assert diagnostics["usage_known"] is False and diagnostics["usage_complete"] is False
        assert diagnostics["usage_calls"] is None and diagnostics["missing_usage_calls"] is None
        assert diagnostics["captured_usage"] == expected_outer_usage
        replay_calls = _load_trace_calls(replay_sink.flush())
        assert len(replay_calls) == expected_calls
        assert all(call.get("replay_source") is not None for call in replay_calls)

    def test_cli_replay_ignores_factory_router_and_labels_captured_usage(
        self, tmp_path, monkeypatch, capsys
    ):
        from looplet import run_result

        usage = {"input_tokens": 9, "output_tokens": 3, "total_tokens": 12, "cost_usd": 0.05}

        class SourceBackend:
            last_usage = usage

            def generate(self, prompt, **kwargs):
                return '{"tool":"done","args":{"summary":"captured cli"}}'

        sink = ProvenanceSink(tmp_path / "source")
        source_result = run_result(
            llm=sink.wrap_llm(SourceBackend()),
            tools=tools_from([], include_done=True),
            hooks=[sink.trajectory_hook()],
            task={"goal": "Finish"},
            config=LoopConfig(max_steps=1, use_native_tools=False, harness_profile="minimal"),
        )
        assert source_result.completed
        trace = sink.flush()
        capsys.readouterr()

        (tmp_path / "routed_factory.py").write_text(
            "from looplet import AgentPreset, DefaultState, LoopConfig, tools_from\n"
            "class ForbiddenRouter:\n"
            "    def select(self, *, purpose):\n"
            "        raise AssertionError('live router called during CLI replay')\n"
            "def make_preset(project_root=None):\n"
            "    return AgentPreset(\n"
            "        tools=tools_from([], include_done=True),\n"
            "        config=LoopConfig(max_steps=1, use_native_tools=False, router=ForbiddenRouter()),\n"
            "        hooks=[],\n"
            "        state=DefaultState(max_steps=1),\n"
            "    )\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)
        exit_code = cli_main(
            [
                "replay",
                str(trace),
                "--factory",
                "routed_factory:make_preset",
                "--workspace",
                str(tmp_path / "workspace"),
                "--json",
            ]
        )
        assert exit_code == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["result"]["summary"] == "captured cli"
        from looplet.evals import EvalContext

        diagnostics = EvalContext.from_trajectory_dir(payload["trace_dir"]).diagnostics()
        assert diagnostics["usage_origin"] == "captured"
        assert diagnostics["usage"] is None and diagnostics["cost_usd"] is None
        assert diagnostics["usage_known"] is False and diagnostics["usage_complete"] is False
        assert diagnostics["usage_calls"] is None and diagnostics["missing_usage_calls"] is None
        assert diagnostics["captured_usage"] == usage
        replayed_calls = _load_trace_calls(Path(payload["trace_dir"]))
        assert replayed_calls[0]["replay_source"]["trace"] == str(trace.resolve())

    @pytest.mark.parametrize("asynchronous", [False, True])
    async def test_replay_loads_evidence_once_and_binds_on_caller(
        self, tmp_path, monkeypatch, asynchronous
    ):
        from threading import get_ident

        from looplet import async_replay_loop

        trace = _captured_dir(tmp_path)
        replay_sink = ProvenanceSink(tmp_path / "replay")
        owner = get_ident()
        reads = []
        parsed = []
        bindings = []
        original_read = Path.read_text
        original_loads = json.loads
        original_wrap = replay_sink.wrap_llm
        inputs = {
            path.read_text() for path in (trace / ARTIFACT_DESCRIPTOR, trace / "trajectory.json")
        }
        inputs.update((trace / "manifest.jsonl").read_text().splitlines())

        def read(path, *args, **kwargs):
            if path.is_relative_to(trace):
                reads.append((path.name, get_ident()))
            return original_read(path, *args, **kwargs)

        def loads(value, *args, **kwargs):
            if isinstance(value, str) and value in inputs:
                parsed.append(get_ident())
            return original_loads(value, *args, **kwargs)

        def wrap(backend):
            bindings.append(get_ident())
            return original_wrap(backend)

        monkeypatch.setattr(Path, "read_text", read)
        monkeypatch.setattr(json, "loads", loads)
        monkeypatch.setattr(replay_sink, "wrap_llm", wrap)
        arguments = {
            "tools": _make_tools(),
            "recording_sink": replay_sink,
            "config": LoopConfig(max_steps=3, use_native_tools=False, harness_profile="minimal"),
        }

        if asynchronous:
            steps = [step async for step in async_replay_loop(trace, **arguments)]
        else:
            steps = list(replay_loop(trace, **arguments))

        assert [step.tool_call.tool for step in steps] == ["add", "add", "done"]
        assert sum(name == "manifest.jsonl" for name, _ in reads) == 1
        assert reads and parsed
        assert all((thread != owner) is asynchronous for _, thread in reads)
        assert all((thread != owner) is asynchronous for thread in parsed)
        assert bindings == [owner]

    @pytest.mark.parametrize("native", [False, True])
    def test_structured_capture_reconstructs_without_parsing_text_projections(
        self, tmp_path, native
    ):
        from looplet.provenance import RecordingLLMBackend

        content = "\n## RESPONSE\n" + "synthetic reasoning \u2028 " * 100
        response = [{"type": "thinking", "thinking": content, "signature": "opaque"}]

        class Backend:
            last_stop_reason = "max_tokens"
            last_usage = {"output_tokens": 12}
            last_response = {"id": "saved-response", "content": response}

            def generate(self, prompt, **kwargs):
                return content

            def generate_with_tools(self, prompt, **kwargs):
                return response

        recorder = RecordingLLMBackend(Backend(), max_chars_per_call=100)
        if native:
            recorder.generate_with_tools("full prompt " * 100, tools=[])
        else:
            recorder.generate("full prompt " * 100)
        recorder.save(tmp_path)
        (tmp_path / "call_00_prompt.txt").write_text("Bounded request projection")
        (tmp_path / "call_00_response.txt").write_text("Bounded response projection")
        calls = _load_trace_calls(tmp_path)
        assert calls[0]["request"]["prompt"] == "full prompt " * 100
        assert calls[0]["response"] == (response if native else content)
        replay = _ReplayLLMBackend(calls)
        actual = (
            replay.generate_with_tools("ignored", tools=[])
            if native
            else replay.generate("ignored")
        )
        assert actual == (response if native else content)
        assert replay.last_stop_reason == "max_tokens"
        assert replay.last_usage == {"output_tokens": 12}
        assert replay.last_response["id"] == "saved-response"

    def test_native_batch_terminal_step_links_to_its_complete_model_call(self, tmp_path):
        response = [
            {"type": "thinking", "thinking": "Synthetic decision", "signature": "opaque"},
            {"type": "text", "text": "Compute and finish"},
            {"type": "tool_use", "id": "add-1", "name": "add", "input": {"a": 1, "b": 2}},
            {"type": "tool_use", "id": "done-1", "name": "done", "input": {"answer": "3"}},
        ]
        backend = MockLLMBackend(["unused"])
        backend.generate_with_tools = lambda prompt, **kwargs: response
        sink = ProvenanceSink(tmp_path)
        steps = list(
            composable_loop(
                llm=sink.wrap_llm(backend),
                tools=_make_tools(),
                config=LoopConfig(max_steps=2),
                hooks=[sink.trajectory_hook()],
            )
        )
        assert [step.tool_call.call_id for step in steps] == ["add-1", "done-1"]
        document = json.loads((sink.flush() / "trajectory.json").read_text())
        assert [step["llm_call_indices"] for step in document["steps"]] == [[0], [0]]
        assert document["llm_calls"][0]["capture"]["response"] == response
        assert document["steps"][0]["tool_result"]["data"] == {"sum": 3}

    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("slot", ["check_permission", "pre_dispatch"])
    async def test_async_replay_preserves_async_tool_denials(self, tmp_path, native, slot, recwarn):
        from looplet import async_replay_loop

        effects = []
        gate_calls = []

        async def record_probe(value: str) -> dict:
            effects.append(value)
            return {"value": value}

        class PermissionGate:
            async def check_permission(self, tool_call, state):
                gate_calls.append(tool_call.tool)
                return tool_call.tool != "record_probe"

        class DispatchGate:
            async def pre_dispatch(self, state, session_log, tool_call, step_num):
                gate_calls.append(tool_call.tool)
                if tool_call.tool == "record_probe":
                    return HookDecision(permission="deny", block="Synthetic test denial")
                return None

        gate_class = PermissionGate if slot == "check_permission" else DispatchGate
        responses = [
            '{"tool":"record_probe","args":{"value":"synthetic-only"}}',
            '{"tool":"done","args":{"summary":"Finished."}}',
        ]
        backend = AsyncMockLLMBackend(responses, cycle=False)
        if native:
            blocks = iter(
                [
                    [
                        {
                            "type": "tool_use",
                            "id": "probe-1",
                            "name": "record_probe",
                            "input": {"value": "synthetic-only"},
                        }
                    ],
                    [
                        {
                            "type": "tool_use",
                            "id": "done-1",
                            "name": "done",
                            "input": {"summary": "Finished."},
                        }
                    ],
                ]
            )

            async def generate_with_tools(prompt, **kwargs):
                return next(blocks)

            backend.generate_with_tools = generate_with_tools
        sink = ProvenanceSink(dir=tmp_path / "async-capture")
        tools = tools_from([record_probe], include_done=True, validate=True)
        task = {"goal": "Synthetic replay permission test"}
        captured = [
            step
            async for step in async_composable_loop(
                llm=sink.wrap_llm(backend),
                tools=tools,
                config=LoopConfig(max_steps=2, use_native_tools=native),
                task=task,
                hooks=[gate_class(), sink.trajectory_hook()],
            )
        ]
        trace = sink.flush()
        before = {path: path.read_bytes() for path in trace.rglob("*") if path.is_file()}
        assert effects == [] and "record_probe" in gate_calls
        assert "Permission denied" in captured[0].tool_result.error
        gate_calls.clear()
        state = DefaultState(max_steps=2)

        replayed = [
            step
            async for step in async_replay_loop(
                trace,
                tools=tools_from([record_probe], include_done=True, validate=True),
                state=state,
                hooks=[gate_class()],
            )
        ]

        assert effects == [] and "record_probe" in gate_calls
        assert "Permission denied" in replayed[0].tool_result.error
        assert [step.tool_call.tool for step in replayed] == ["record_probe", "done"]
        assert state.task == task and state._stop_reason == "done"
        assert {path: path.read_bytes() for path in trace.rglob("*") if path.is_file()} == before
        gc.collect()
        assert not any(issubclass(warning.category, RuntimeWarning) for warning in recwarn)

    @pytest.mark.parametrize("early_stop", [False, True])
    async def test_async_replay_awaits_tools_and_closes_the_loop(self, tmp_path, early_stop):
        from looplet import async_replay_loop

        trace = _captured_dir(tmp_path)
        effects = []
        cleaned = []

        async def add(a: int, b: int) -> dict:
            effects.append((a, b))
            return {"sum": a + b}

        def done(answer: str) -> dict:
            return {"answer": answer}

        class CleanupHook:
            async def on_loop_end(self, state, session_log, context, llm):
                cleaned.append(state._stop_reason)
                return 0

        state = DefaultState(max_steps=3)
        steps = []
        async with aclosing(
            async_replay_loop(
                trace,
                tools=tools_from([add, done], validate=True),
                state=state,
                hooks=[CleanupHook()],
            )
        ) as iterator:
            async for step in iterator:
                steps.append(step)
                if early_stop:
                    break

        assert effects == ([(1, 2)] if early_stop else [(1, 2), (3, 4)])
        assert len(steps) == (1 if early_stop else 3)
        assert cleaned == (["stream_closed"] if early_stop else ["done"])

    @pytest.mark.parametrize("limit", [None, 1, 7])
    @pytest.mark.parametrize("override", [None, {}, {"goal": "replacement"}])
    async def test_async_replay_preserves_task_and_budget_overrides(
        self, tmp_path, limit, override
    ):
        from looplet import async_replay_loop

        task = {"goal": "Compute both sums.", "context": {"labels": ["original"]}}
        trace = _captured_dir(tmp_path, task=task)
        state = DefaultState(max_steps=limit if limit is not None else 3)
        config = None if limit is None else LoopConfig(max_steps=limit, use_native_tools=False)

        steps = [
            step
            async for step in async_replay_loop(
                trace, tools=_make_tools(), state=state, config=config, task=override
            )
        ]

        assert state.task == (task if override is None else override)
        assert len(steps) == (1 if limit == 1 else 3)
        assert state._stop_reason == ("budget_exhausted" if limit == 1 else "done")

    def test_inspect_trace_uses_existing_show_contract(self, tmp_path, capsys):
        trace_dir = _captured_dir(tmp_path)
        assert cli_main(["inspect", str(trace_dir), "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["trajectory"]["termination_reason"] == "done"
        assert len(payload["manifest"]) == 3

    def test_omitted_replay_state_uses_configured_limit_without_warning(self, tmp_path):
        trace_dir = _captured_dir(tmp_path)
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            steps = list(
                replay_loop(
                    trace_dir,
                    tools=_make_tools(),
                    config=LoopConfig(max_steps=7, use_native_tools=False),
                )
            )
        assert len(steps) == 3
        assert not recorded

    def test_replays_captured_run(self, tmp_path: Path):
        trace_dir = _captured_dir(tmp_path)
        out_steps = []
        for step in replay_loop(trace_dir, tools=_make_tools()):
            out_steps.append(step)
        assert [s.tool_call.tool for s in out_steps] == ["add", "add", "done"]
        # Same totals as the captured run.
        assert out_steps[-1].tool_call.tool == "done"

    @pytest.mark.parametrize("capture_trajectory", [False, True])
    @pytest.mark.parametrize("single_call", [False, True])
    @pytest.mark.parametrize("asynchronous", [False, True])
    async def test_native_replay_budget_counts_tool_steps(
        self, tmp_path, capture_trajectory, single_call, asynchronous
    ):
        calls = [
            {"type": "tool_use", "id": "add-1", "name": "add", "input": {"a": 1, "b": 2}},
            {"type": "tool_use", "id": "add-2", "name": "add", "input": {"a": 3, "b": 4}},
            {"type": "tool_use", "id": "done-1", "name": "done", "input": {"answer": "7"}},
        ]

        class Backend:
            def __init__(self):
                self.responses = [calls] if single_call else [calls[:2], calls[2:]]

            def generate(self, prompt, **kwargs):
                raise AssertionError("Expected native calls")

            def generate_with_tools(self, prompt, **kwargs):
                return self.responses.pop(0)

        sink = ProvenanceSink(dir=tmp_path / "native")
        original = list(
            composable_loop(
                llm=sink.wrap_llm(Backend()),
                tools=_make_tools(),
                config=LoopConfig(max_steps=3, use_native_tools=True),
                hooks=[sink.trajectory_hook()] if capture_trajectory else [],
            )
        )
        trace_dir = sink.flush()
        if not capture_trajectory:
            (trace_dir / "trajectory.json").write_text(
                json.dumps({"step_count": 1, "task": {"goal": "undeclared sidecar"}})
            )
        before = {path: path.read_bytes() for path in trace_dir.rglob("*") if path.is_file()}
        state = DefaultState(max_steps=3)

        if asynchronous:
            from looplet import async_replay_loop

            replayed = [
                step
                async for step in async_replay_loop(trace_dir, tools=_make_tools(), state=state)
            ]
        else:
            replayed = list(replay_loop(trace_dir, tools=_make_tools(), state=state))

        assert [step.tool_call.tool for step in original] == ["add", "add", "done"]
        assert [step.tool_call.tool for step in replayed] == ["add", "add", "done"]
        assert state.task == {}
        assert state._stop_reason == "done"
        assert {
            path: path.read_bytes() for path in trace_dir.rglob("*") if path.is_file()
        } == before

    @pytest.mark.parametrize("override", [None, {}, {"goal": "replacement"}])
    def test_replay_inherits_saved_task_unless_overridden(self, tmp_path, override):
        task = {"goal": "Compute both sums.", "context": {"labels": ["original"]}}
        trace_dir = _captured_dir(tmp_path, task=task)
        before = {path: path.read_bytes() for path in trace_dir.rglob("*") if path.is_file()}
        state = DefaultState(max_steps=3)

        steps = list(replay_loop(trace_dir, tools=_make_tools(), state=state, task=override))

        assert [step.tool_call.tool for step in steps] == ["add", "add", "done"]
        assert state.task == (task if override is None else override)
        assert {
            path: path.read_bytes() for path in trace_dir.rglob("*") if path.is_file()
        } == before

    def test_explicit_replay_config_overrides_saved_budget(self, tmp_path):
        trace_dir = _captured_dir(tmp_path)

        steps = list(
            replay_loop(
                trace_dir,
                tools=_make_tools(),
                config=LoopConfig(max_steps=1, use_native_tools=False),
            )
        )

        assert [step.tool_call.tool for step in steps] == ["add"]

    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("override", [False, True])
    async def test_replay_preserves_alternate_terminal_unless_overridden(
        self, tmp_path, asynchronous, native, override
    ):
        from looplet import RunResult, async_replay_loop, run_result, run_result_async

        submissions = []

        def submit(answer: str) -> dict:
            submissions.append(answer)
            return {"answer": answer}

        class Backend:
            calls = 0

            def generate(self, prompt, **kwargs):
                self.calls += 1
                return '{"tool":"submit","args":{"answer":"42"}}'

            def generate_with_tools(self, prompt, **kwargs):
                self.calls += 1
                return [
                    {
                        "type": "tool_use",
                        "id": "submit-1",
                        "name": "submit",
                        "input": {"answer": "42"},
                    }
                ]

        backend = Backend()
        sink = ProvenanceSink(dir=tmp_path / "capture")
        config = LoopConfig(
            harness_profile="minimal",
            max_steps=2,
            use_native_tools=native,
            done_tools=["submit"],
        )
        options = {
            "tools": tools_from([submit], include_done=True),
            "config": config,
            "hooks": [sink.trajectory_hook()],
        }
        recorded = sink.wrap_llm(backend)
        original = (
            await run_result_async(recorded, **options)
            if asynchronous
            else run_result(recorded, **options)
        )
        assert original.completed and original.output == {"answer": "42"}
        assert backend.calls == 1 and submissions == ["42"]
        trace = sink.flush()
        before = {path: path.read_bytes() for path in trace.rglob("*") if path.is_file()}
        state = DefaultState(max_steps=1)
        replay_options = {
            "tools": tools_from([submit], include_done=True),
            "state": state,
        }
        if override:
            replay_options["config"] = LoopConfig(
                harness_profile="minimal", max_steps=1, use_native_tools=native
            )
        if asynchronous:
            replayed = [step async for step in async_replay_loop(trace, **replay_options)]
        else:
            replayed = list(replay_loop(trace, **replay_options))
        result = RunResult.from_state(state)
        assert result.completed is not override
        assert result.termination_reason == ("budget_exhausted" if override else "done")
        assert result.output == (None if override else {"answer": "42"})
        assert submissions == ["42", "42"]
        assert len(replayed) == 1
        assert config.done_tools == ["submit"]
        assert {path: path.read_bytes() for path in trace.rglob("*") if path.is_file()} == before

    @pytest.mark.parametrize(
        "payload, expected",
        [
            ("not-json", "Expecting value"),
            ("[]", "must contain an object"),
            ('{"step_count": true}', "step_count must be a non-negative integer"),
            ('{"step_count": -1}', "step_count must be a non-negative integer"),
            ('{"task": "wrong type"}', "task must be an object"),
            ('{"metadata": null}', "metadata must be an object"),
            ('{"metadata": {"run_stats": []}}', "run_stats must be an object"),
            (
                '{"metadata": {"run_stats": {"model_turn_config": []}}}',
                "Invalid recorded model_turn_config",
            ),
            (
                '{"metadata": {"run_stats": {"model_turn_config": {"unknown": 1}}}}',
                "Invalid recorded model_turn_config",
            ),
            (
                '{"metadata": {"run_stats": {"model_turn_config": {"allow_text_completion": 1}}}}',
                "allow_text_completion must be boolean",
            ),
            (
                '{"metadata": {"run_stats": {"model_turn_config": {"max_tokens": false}}}}',
                "max_tokens must be an integer",
            ),
            (
                '{"metadata": {"run_stats": {"model_turn_config": {"max_tokens": 0}}}}',
                "max_tokens must be an integer",
            ),
            (
                '{"metadata": {"run_stats": {"model_turn_config": {"max_turn_continuations": -1}}}}',
                "max_turn_continuations must be an integer",
            ),
            (
                '{"metadata": {"run_stats": {"model_turn_config": {"done_tool": ""}}}}',
                "done_tool must be a nonempty string",
            ),
            (
                '{"metadata": {"run_stats": {"model_turn_config": {"done_tools": "submit"}}}}',
                "done_tools must be a list of nonempty strings",
            ),
            (
                '{"metadata": {"run_stats": {"model_turn_config": {"done_tools": [""]}}}}',
                "done_tools must be a list of nonempty strings",
            ),
            (
                '{"metadata": {"run_stats": {"model_turn_config": {"done_tools": [1]}}}}',
                "done_tools must be a list of nonempty strings",
            ),
            (
                '{"metadata": {"run_stats": {"model_turn_config": {"done_tools": null}}}}',
                "done_tools must be a list of nonempty strings",
            ),
        ],
    )
    @pytest.mark.parametrize("asynchronous", [False, True])
    async def test_replay_rejects_invalid_defaults_before_running(
        self, tmp_path, monkeypatch, payload, expected, asynchronous
    ):
        trace_dir = _captured_dir(tmp_path)
        (trace_dir / "trajectory.json").write_text(payload)

        def unexpected_loop(**kwargs):
            raise AssertionError("Invalid defaults must fail before execution")

        monkeypatch.setattr("looplet.loop.composable_loop", unexpected_loop)
        monkeypatch.setattr("looplet.async_loop.async_composable_loop", unexpected_loop)
        with pytest.raises(ValueError, match=expected):
            if asynchronous:
                from looplet import async_replay_loop

                [step async for step in async_replay_loop(trace_dir, tools=_make_tools())]
            else:
                list(replay_loop(trace_dir, tools=_make_tools()))

    def test_missing_dir_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            list(replay_loop(tmp_path / "does-not-exist", tools=_make_tools()))

    def test_empty_dir_raises(self, tmp_path: Path):
        (tmp_path / "empty").mkdir()
        with pytest.raises(FileNotFoundError):
            list(replay_loop(tmp_path / "empty", tools=_make_tools()))

    def test_hooks_fire_during_replay(self, tmp_path: Path):
        trace_dir = _captured_dir(tmp_path)

        class Counter:
            def __init__(self):
                self.post = 0

            def post_dispatch(
                self,
                state,
                session_log,
                tool_call,
                tool_result,
                step_num,
            ):
                self.post += 1
                return None

        counter = Counter()
        steps = list(replay_loop(trace_dir, tools=_make_tools(), hooks=[counter]))
        assert counter.post == len(steps)  # post_dispatch fires for done() too

    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("asynchronous", [False, True])
    async def test_replay_exhaustion_stops_without_retry(
        self, tmp_path, monkeypatch, native, asynchronous
    ):
        from looplet import RunResult, async_replay_loop
        from looplet.run_records import run_diagnostics

        response = '{"tool":"add","args":{"a":1,"b":2}}'
        backend = MockLLMBackend([response], cycle=False)
        if native:
            backend.generate_with_tools = lambda prompt, **kwargs: [
                {"type": "tool_use", "id": "add-1", "name": "add", "input": {"a": 1, "b": 2}}
            ]
        capture = ProvenanceSink(dir=tmp_path / "capture")
        recorded = capture.wrap_llm(backend)
        if native:
            recorded.generate_with_tools("prompt", tools=[])
        else:
            recorded.generate("prompt")
        trace = capture.flush()
        before = {path: path.read_bytes() for path in trace.rglob("*") if path.is_file()}

        def unexpected_backoff(delay):
            pytest.fail(f"Exhausted replay must not retry after {delay}s")

        async def unexpected_async_backoff(delay):
            pytest.fail(f"Exhausted async replay must not retry after {delay}s")

        monkeypatch.setattr("looplet.scaffolding.time.sleep", unexpected_backoff)
        monkeypatch.setattr("looplet.async_loop.asyncio.sleep", unexpected_async_backoff)
        state = DefaultState(max_steps=2)
        replayed = ProvenanceSink(dir=tmp_path / "replay")
        options = {
            "tools": _make_tools(),
            "state": state,
            "recording_sink": replayed,
            "max_steps": 2,
        }
        if asynchronous:
            steps = [step async for step in async_replay_loop(trace, **options)]
        else:
            steps = list(replay_loop(trace, **options))
        result = RunResult.from_state(state)
        assert result.termination_reason == "replay_exhausted"
        assert not result.completed
        assert result.status.value == "failed"
        assert run_diagnostics(result)["termination_reason"] == "replay_exhausted"
        assert "replay exhausted" in steps[-1].tool_result.error
        saved = replayed.flush()
        assert json.loads((saved / "trajectory.json").read_text())["termination_reason"] == (
            "replay_exhausted"
        )
        assert {path: path.read_bytes() for path in trace.rglob("*") if path.is_file()} == before

    @pytest.mark.parametrize("asynchronous", [False, True])
    async def test_replay_method_mismatch_returns_failed_state(self, tmp_path, asynchronous):
        from looplet import RunResult, async_replay_loop

        backend = MockLLMBackend([])
        backend.generate_with_tools = lambda prompt, **kwargs: [
            {"type": "tool_use", "id": "add-1", "name": "add", "input": {"a": 1, "b": 2}}
        ]
        capture = ProvenanceSink(dir=tmp_path / "capture")
        capture.wrap_llm(backend).generate_with_tools("prompt", tools=[])
        trace = capture.flush()
        before = {path: path.read_bytes() for path in trace.rglob("*") if path.is_file()}
        state = DefaultState(max_steps=2)
        options = dict(
            tools=_make_tools(),
            state=state,
            config=LoopConfig(max_steps=2, use_native_tools=False),
        )
        if asynchronous:
            steps = [step async for step in async_replay_loop(trace, **options)]
        else:
            steps = list(replay_loop(trace, **options))
        result = RunResult.from_state(state)
        assert result.status.value == "failed" and not result.completed
        assert result.termination_reason == "llm_error"
        assert len(steps) == 1 and "replay mismatch" in steps[0].tool_result.error
        assert {path: path.read_bytes() for path in trace.rglob("*") if path.is_file()} == before

    def test_fallback_without_manifest(self, tmp_path: Path):
        """Replay should work from call_NN_response.txt even without manifest."""
        trace_dir = _captured_dir(tmp_path)
        (trace_dir / "manifest.jsonl").unlink()
        (trace_dir / ARTIFACT_DESCRIPTOR).unlink()
        steps = list(replay_loop(trace_dir, tools=_make_tools()))
        assert len(steps) == 3

    def test_fallback_rejects_missing_middle_response(self, tmp_path: Path):
        trace_dir = tmp_path / "trace"
        trace_dir.mkdir()
        (trace_dir / "call_00_response.txt").write_text("response")
        (trace_dir / "call_02_response.txt").write_text("response")

        with pytest.raises(ValueError, match="expected index 1, got 2"):
            list(replay_loop(trace_dir, tools=_make_tools()))

    def test_replay_preserves_recorded_llm_error(self, tmp_path: Path):
        trace_dir = tmp_path / "trace"
        trace_dir.mkdir()
        (trace_dir / "manifest.jsonl").write_text(
            json.dumps(
                {
                    "index": 0,
                    "method": "generate_with_tools",
                    "error": "RuntimeError: provider unavailable",
                }
            )
            + "\n"
        )
        (trace_dir / "call_00_response.txt").write_text(
            "# call 00 - error=yes\n\n"
            "## ERROR\nRuntimeError: provider unavailable\n\n"
            "## RESPONSE (content blocks)\n[]\n"
        )

        calls = _load_trace_calls(trace_dir)
        assert calls[0]["error"] == "RuntimeError: provider unavailable"
        backend = _ReplayLLMBackend(calls)
        with pytest.raises(RuntimeError, match="replayed LLM call failed"):
            backend.generate_with_tools("prompt", tools=[])

    @pytest.mark.parametrize(
        "manifest, expected",
        [
            ("not-json\n", "invalid"),
            ("42\n", "expected an object"),
            ('{"method":"generate"}\n', "expected index 0"),
            (
                '{"index":0,"method":"generate"}\n{"index":0,"method":"generate"}\n',
                "expected index 1",
            ),
            ('{"index":0,"method":"unknown"}\n', "unsupported method"),
        ],
    )
    def test_replay_rejects_invalid_manifest(
        self,
        tmp_path: Path,
        manifest: str,
        expected: str,
    ):
        trace_dir = tmp_path / "trace"
        trace_dir.mkdir()
        (trace_dir / "manifest.jsonl").write_text(manifest)
        (trace_dir / "call_00_response.txt").write_text("response")

        with pytest.raises(ValueError, match=expected):
            list(replay_loop(trace_dir, tools=_make_tools()))

    def test_replay_rejects_missing_manifest_response(self, tmp_path: Path):
        trace_dir = tmp_path / "trace"
        trace_dir.mkdir()
        (trace_dir / "manifest.jsonl").write_text('{"index":0,"method":"generate"}\n')

        with pytest.raises(FileNotFoundError, match="call_00_response.txt"):
            list(replay_loop(trace_dir, tools=_make_tools()))

    @pytest.mark.parametrize("payload", ["not-json", "[42]"])
    def test_replay_rejects_malformed_native_response(self, tmp_path: Path, payload: str):
        trace_dir = tmp_path / "trace"
        trace_dir.mkdir()
        (trace_dir / "manifest.jsonl").write_text('{"index":0,"method":"generate_with_tools"}\n')
        (trace_dir / "call_00_response.txt").write_text(
            f"# call 00 - method=generate_with_tools\n\n## RESPONSE (content blocks)\n{payload}\n"
        )

        with pytest.raises(ValueError, match="invalid recorded response"):
            list(replay_loop(trace_dir, tools=_make_tools()))

    def test_replays_valid_native_responses(self, tmp_path: Path):
        trace_dir = tmp_path / "trace"
        trace_dir.mkdir()
        (trace_dir / "manifest.jsonl").write_text(
            '{"index":0,"method":"generate_with_tools"}\n'
            '{"index":1,"method":"generate_with_tools"}\n'
        )
        responses = [
            [{"type": "tool_use", "id": "t1", "name": "add", "input": {"a": 1, "b": 2}}],
            [
                {
                    "type": "tool_use",
                    "id": "t2",
                    "name": "done",
                    "input": {"answer": "3"},
                }
            ],
        ]
        for index, response in enumerate(responses):
            (trace_dir / f"call_{index:02d}_response.txt").write_text(
                f"# call {index:02d} - method=generate_with_tools\n\n"
                "## RESPONSE (content blocks)\n"
                f"{json.dumps(response)}\n"
            )

        steps = list(
            replay_loop(
                trace_dir,
                tools=_make_tools(),
                state=DefaultState(max_steps=2),
            )
        )

        assert [step.tool_call.tool for step in steps] == ["add", "done"]
