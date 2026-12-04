"""Smoke tests for replay_loop and trace replay."""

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


def _make_tools() -> BaseToolRegistry:
    tools = BaseToolRegistry()
    tools.register(
        ToolSpec(
            name="add",
            description="Add two integers",
            parameters={"a": "int", "b": "int"},
            execute=lambda *, a, b: {"sum": a + b},
        )
    )
    tools.register(
        ToolSpec(
            name="done",
            description="Finish",
            parameters={"answer": "str"},
            execute=lambda *, answer: {"answer": answer},
        )
    )
    return tools


def _captured_dir(tmp_path: Path, *, task: dict | None = None) -> Path:
    """Capture a small scripted run and return the trace directory."""
    responses = [
        '{"tool":"add","args":{"a":1,"b":2},"reasoning":"s1"}',
        '{"tool":"add","args":{"a":3,"b":4},"reasoning":"s2"}',
        '{"tool":"done","args":{"answer":"ok"},"reasoning":"end"}',
    ]
    sink = ProvenanceSink(dir=tmp_path / "run_1")
    llm = sink.wrap_llm(MockLLMBackend(responses=responses))
    for _ in composable_loop(
        llm=llm,
        tools=_make_tools(),
        state=DefaultState(max_steps=5),
        hooks=[sink.trajectory_hook()],
        config=LoopConfig(max_steps=5, use_native_tools=False),
        task=task,
    ):
        pass
    return sink.flush()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("scenario", ["missing", "matching", "mismatch", "override"])
async def test_assistant_replay_requires_binding_and_checks_decisions(
    tmp_path, asynchronous, native, scenario
):
    from looplet import AssistantTurnDecision, RunResult
    from looplet.provenance import async_replay_loop

    effects = []
    responses = [
        "A retained intermediate message",
        '{"tool":"add","args":{"a":1,"b":2}}',
        '{"tool":"done","args":{"answer":"checked"}}',
    ]
    backend = MockLLMBackend(responses)
    original_generate = backend.generate

    def generate_with_tools(prompt, **kwargs):
        text = original_generate(prompt)
        if text.startswith("{"):
            call = json.loads(text)
            return [
                {
                    "type": "tool_use",
                    "id": call["tool"],
                    "name": call["tool"],
                    "input": call["args"],
                }
            ]
        return [{"type": "text", "text": text}]

    backend.generate_with_tools = generate_with_tools
    sink = ProvenanceSink(tmp_path / "source")
    source_policy = lambda context: AssistantTurnDecision("continue", "Check the observation")
    list(
        composable_loop(
            llm=sink.wrap_llm(backend),
            tools=_make_tools(),
            hooks=[sink.trajectory_hook()],
            config=LoopConfig(
                max_steps=2,
                max_model_calls=3,
                use_native_tools=native,
                assistant_turn_policy=source_policy,
            ),
        )
    )
    source = sink.flush()
    assert sink.trajectory_hook().trajectory.termination_reason == "done"
    calls = _load_trace_calls(source)
    assert all(call["schema"] == "looplet.model-call.v2" for call in calls)
    assert calls[0]["execution"]["model_turn_id"] == "run:turn-1"
    assert calls[0]["execution"]["model_call_id"] == "run:turn-1:call-1"

    def add(a: int, b: int):
        effects.append((a, b))
        return {"sum": a + b + 100}

    def done(answer: str):
        return {"answer": answer}

    state = DefaultState(max_steps=2)
    kwargs = dict(trace_dir=source, state=state, tools=tools_from([add, done]))
    if scenario != "missing":
        kwargs["assistant_turn_policy"] = (
            (lambda context: AssistantTurnDecision("stop"))
            if scenario == "override"
            else (lambda context: AssistantTurnDecision("continue", "Changed feedback"))
            if scenario == "mismatch"
            else source_policy
        )
    if scenario == "override":
        kwargs["policy_override_name"] = "counterfactual-stop"

    async def replay():
        return (
            [step async for step in async_replay_loop(**kwargs)]
            if asynchronous
            else list(replay_loop(**kwargs))
        )

    if scenario == "missing":
        with pytest.raises(ValueError, match="explicit host policy binding"):
            await replay()
        assert effects == []
        return
    steps = await replay()
    result = RunResult.from_state(state)
    if scenario == "matching":
        assert result.completed
        assert effects == [(1, 2)]
        assert steps[0].tool_result.data == {"sum": 103}
        assert state.metadata["looplet_assistant_turns"]["model_calls"] == 3
    else:
        assert effects == []
        assert steps == []
        assert not result.completed
        assert result.termination_reason == (
            "assistant_stop" if scenario == "override" else "assistant_policy_error"
        )
        if scenario == "override":
            assert state.metadata["replay_policy_override"] == "counterfactual-stop"


@pytest.mark.parametrize("error", [None, RuntimeError("Synthetic model failure")])
def test_shared_model_failure_step_contract(error):
    from looplet.loop import _failed_model_step
    from looplet.scaffolding import LLMResult

    step = _failed_model_step(7, LLMResult(text=None, error=error))
    assert step.number == 7
    assert step.tool_call.tool == step.tool_result.tool == "__llm_error__"
    assert step.tool_call.reasoning == "LLM call failed"
    assert step.tool_call.args == {}
    assert step.tool_result.data is None
    assert step.tool_result.args_summary == ""
    assert step.tool_result.error == (
        str(error) if error is not None else "LLM call failed after all retry attempts"
    )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("model_limit", [None, 3])
@pytest.mark.parametrize("message", ["", "Synthetic terminal refusal"])
async def test_terminal_failure_capture_preserves_stop_reason_and_one_attempt(
    tmp_path, monkeypatch, asynchronous, native, model_limit, message
):
    from looplet import RunResult, run_result, run_result_async
    from looplet._backend_contract import TerminalLLMError
    from looplet.provenance import async_replay_loop

    requests = []

    class Backend:
        def generate(self, prompt, **kwargs):
            requests.append("generate")
            raise TerminalLLMError(message, termination_reason="synthetic_terminal_refusal")

        def generate_with_tools(self, prompt, **kwargs):
            requests.append("generate_with_tools")
            raise TerminalLLMError(message, termination_reason="synthetic_terminal_refusal")

    class AsyncBackend(Backend):
        async def generate(self, prompt, **kwargs):
            return super().generate(prompt, **kwargs)

        async def generate_with_tools(self, prompt, **kwargs):
            return super().generate_with_tools(prompt, **kwargs)

    sink = ProvenanceSink(tmp_path / "capture")
    registry = tools_from([], include_done=True)
    config = LoopConfig(
        max_steps=2,
        max_model_calls=model_limit,
        use_native_tools=native,
        harness_profile="minimal",
        run_dir=str(tmp_path / "source-run"),
    )
    source_kwargs = {
        "llm": sink.wrap_llm(AsyncBackend() if asynchronous else Backend()),
        "tools": registry,
        "config": config,
        "hooks": [sink.trajectory_hook()],
    }
    original = (
        await run_result_async(**source_kwargs) if asynchronous else run_result(**source_kwargs)
    )
    assert len(requests) == 1
    assert original.termination_reason == "synthetic_terminal_refusal"
    trace = sink.flush()
    calls = _load_trace_calls(trace)
    assert len(calls) == 1
    assert calls[0]["error"] == f"TerminalLLMError: {message}"
    assert calls[0]["terminal_error"] == {
        "schema": "looplet.terminal-error.v1",
        "termination_reason": "synthetic_terminal_refusal",
    }
    assert calls[0]["schema"] == (
        "looplet.model-call.v1" if model_limit is None else "looplet.model-call.v2"
    )
    attempts = []
    next_call = _ReplayLLMBackend._next

    def observe_attempt(backend, method):
        attempts.append(method)
        return next_call(backend, method)

    monkeypatch.setattr(_ReplayLLMBackend, "_next", observe_attempt)
    state = DefaultState(max_steps=2)
    kwargs = {
        "trace_dir": trace,
        "tools": registry,
        "state": state,
        "config": LoopConfig(
            max_steps=2,
            max_model_calls=model_limit,
            use_native_tools=native,
            harness_profile="minimal",
            run_dir=str(tmp_path / "replay-run"),
        ),
    }
    if asynchronous:
        steps = [step async for step in async_replay_loop(**kwargs)]
    else:
        steps = list(replay_loop(**kwargs))
    replayed = RunResult.from_state(state)
    assert attempts == ["generate_with_tools" if native else "generate"]
    assert replayed.termination_reason == original.termination_reason
    assert replayed.status == original.status
    assert len(steps) == len(original.steps) == 1
    assert steps[0].tool_call.tool == "__llm_error__"
    assert calls[0]["error"] in steps[0].tool_result.error
    assert len(requests) == 1


@pytest.mark.parametrize(
    "terminal,error",
    [
        ({}, "Synthetic failure"),
        ("terminal", "Synthetic failure"),
        ({"schema": "future", "termination_reason": "stop"}, "Synthetic failure"),
        ({"schema": "looplet.terminal-error.v1", "termination_reason": ""}, "Synthetic failure"),
        ({"schema": "looplet.terminal-error.v1", "termination_reason": False}, "Synthetic failure"),
        ({"schema": "looplet.terminal-error.v1", "termination_reason": []}, "Synthetic failure"),
        (
            {"schema": "looplet.terminal-error.v1", "termination_reason": "stop", "extra": True},
            "Synthetic failure",
        ),
        ({"schema": "looplet.terminal-error.v1", "termination_reason": "stop"}, None),
    ],
)
def test_replay_rejects_malformed_terminal_error_metadata(tmp_path, terminal, error):
    trace = _captured_dir(tmp_path)
    manifest = trace / "manifest.jsonl"
    entries = [json.loads(line) for line in manifest.read_text().splitlines()]
    entries[0]["capture"]["terminal_error"] = terminal
    entries[0]["capture"]["error"] = error
    manifest.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n")
    with pytest.raises(ValueError, match="invalid terminal error capture"):
        _load_trace_calls(trace)


def test_legacy_terminal_error_text_does_not_infer_structured_semantics():
    from looplet._backend_contract import TerminalLLMError

    backend = _ReplayLLMBackend(
        [{"method": "generate", "response": "", "error": "TerminalLLMError: Legacy failure"}]
    )
    with pytest.raises(RuntimeError, match="Legacy failure") as caught:
        backend.generate("Synthetic replay")
    assert not isinstance(caught.value, TerminalLLMError)


class TestReplayLoopSmoke:
    @pytest.mark.parametrize("concurrent_replay", [False, True])
    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("profile", ["minimal", "execution-v1"])
    async def test_replay_preserves_overlapping_helper_call_identity(
        self, tmp_path, concurrent_replay, asynchronous, native, profile
    ):
        import asyncio
        from dataclasses import replace
        from threading import Event

        from looplet import ToolContext, async_replay_loop, run_result, run_result_async

        entered = Event()
        finished = Event()
        requests = []
        responses = iter(
            [
                [
                    {
                        "type": "tool_use",
                        "id": label,
                        "name": "helper",
                        "input": {"label": label},
                    }
                    for label in ("alpha", "beta")
                ],
                [
                    {
                        "type": "tool_use",
                        "id": "finish",
                        "name": "done",
                        "input": {"summary": "Finished."},
                    }
                ],
            ]
        )

        class Backend:
            def generate(self, prompt, **kwargs):
                requests.append(prompt)
                if prompt == "alpha":
                    entered.set()
                    assert finished.wait(10)
                elif prompt == "beta":
                    assert entered.wait(10)
                else:
                    return json.dumps(
                        {
                            "tools": [
                                {"tool": block["name"], "args": block["input"]}
                                for block in next(responses)
                            ]
                        }
                    )
                return f"{prompt}_answer"

            def generate_with_tools(self, prompt, **kwargs):
                requests.append(prompt)
                return next(responses)

        class AsyncBackend(Backend):
            async def generate(self, prompt, **kwargs):
                return await asyncio.to_thread(super().generate, prompt, **kwargs)

            async def generate_with_tools(self, prompt, **kwargs):
                return super().generate_with_tools(prompt, **kwargs)

        def registry():
            if asynchronous:

                async def helper(label: str, ctx: ToolContext):
                    try:
                        return {"answer": await ctx.async_llm.generate(label)}
                    finally:
                        if label == "beta":
                            finished.set()
            else:

                def helper(label: str, ctx: ToolContext):
                    try:
                        return {"answer": ctx.llm.generate(label)}
                    finally:
                        if label == "beta":
                            finished.set()

            tools = tools_from([helper], include_done=True)
            tools._tools["helper"] = replace(tools._tools["helper"], concurrent_safe=True)
            return tools

        def configuration(concurrent):
            return LoopConfig(
                max_steps=3,
                use_native_tools=native,
                concurrent_dispatch=concurrent,
                max_parallel_calls=2,
                harness_profile=profile,
            )

        def answers(steps):
            return {
                step.tool_call.args["label"]: step.tool_result.data
                for step in steps
                if step.tool_call.tool == "helper"
            }

        sink = ProvenanceSink(tmp_path / "capture")
        arguments = {
            "llm": sink.wrap_llm(AsyncBackend() if asynchronous else Backend()),
            "tools": registry(),
            "hooks": [sink.trajectory_hook()],
            "config": configuration(True),
        }
        original = await run_result_async(**arguments) if asynchronous else run_result(**arguments)
        expected = {
            "alpha": {"answer": "alpha_answer"},
            "beta": {"answer": "beta_answer"},
        }
        assert original.completed and answers(original.steps) == expected
        trace = sink.flush()
        assert [
            call["request"]["prompt"]
            for call in _load_trace_calls(trace)
            if call["request"]["prompt"] in {"alpha", "beta"}
        ] == ["beta", "alpha"]
        state = DefaultState(max_steps=3)

        replay_arguments = {
            "tools": registry(),
            "state": state,
            "config": configuration(concurrent_replay),
        }
        if asynchronous:
            replayed = [step async for step in async_replay_loop(trace, **replay_arguments)]
        else:
            replayed = list(replay_loop(trace, **replay_arguments))

        assert answers(replayed) == expected
        assert state._stop_reason == "done"
        assert len(requests) == 4

    def test_request_identity_survives_shared_budget_wrapper(self):
        from looplet.loop import _ScopedLLMProxy
        from looplet.provenance import RecordingLLMBackend
        from looplet.subagent import SharedModelBudget

        recorded = RecordingLLMBackend(MockLLMBackend(["captured answer"]))
        scoped = _ScopedLLMProxy(recorded, recorded, "tool:helper", step_num=7)
        budget = SharedModelBudget(2)

        assert budget.wrap(scoped).generate("request") == "captured answer"

        assert recorded.calls[0].capture["request_id"] == "loop/tool:helper:7/0"
        assert budget.remaining == 1

    @pytest.mark.parametrize("asynchronous", [False, True])
    async def test_redaction_preserves_request_identity_across_evidence(
        self, tmp_path, asynchronous
    ):
        import re

        from looplet.provenance import (
            AsyncRecordingLLMBackend,
            RecordingLLMBackend,
            TrajectoryRecorder,
            load_model_attempts,
        )

        def redact(value):
            return re.sub(r"\b\d{2,}\b", "[redacted]", value)

        class Backend:
            last_request = {
                "request_id": "provider request 1234",
                "capture": {"attempt_id": "provider attempt 5678"},
            }
            last_response = {"replay_source": {"request_id": "provider response 1234"}}

            def generate(self, prompt, **kwargs):
                return "response 1234"

        class AsyncBackend(Backend):
            async def generate(self, prompt, **kwargs):
                return super().generate(prompt, **kwargs)

        recorder_type = AsyncRecordingLLMBackend if asynchronous else RecordingLLMBackend
        recorder = recorder_type(
            AsyncBackend() if asynchronous else Backend(),
            redact=redact,
            attempt_directory=tmp_path / "model-attempts",
        )
        hook = TrajectoryRecorder(recording_llm=recorder, redact=redact)
        for _ in range(12):
            if asynchronous:
                await recorder.generate("prompt 1234")
            else:
                recorder.generate("prompt 1234")
        expected = [f"loop/{ordinal}" for ordinal in range(12)]

        assert [call.capture["request_id"] for call in recorder.calls] == expected

        hook.on_loop_end(None, None, None, recorder)
        hook.save(tmp_path)
        calls = _load_trace_calls(tmp_path)
        trajectory = json.loads((tmp_path / "trajectory.json").read_text())
        assert [call["request_id"] for call in calls] == expected
        assert [call["capture"]["request_id"] for call in trajectory["llm_calls"]] == expected
        assert [call["capture"]["attempt_id"] for call in trajectory["llm_calls"]] == [
            call["attempt_id"] for call in calls
        ]
        assert all(call["request"]["prompt"] == "prompt [redacted]" for call in calls)
        assert all(call["response"] == "response [redacted]" for call in calls)
        assert all(
            call["provider_request"]["request_id"] == "provider request [redacted]"
            and call["provider_request"]["capture"]["attempt_id"] == "provider attempt [redacted]"
            and call["provider_response"]["replay_source"]["request_id"]
            == "provider response [redacted]"
            for call in calls
        )
        assert all(
            call["capture"]["provider_request"]["request_id"] == "provider request [redacted]"
            and call["capture"]["provider_request"]["capture"]["attempt_id"]
            == "provider attempt [redacted]"
            and call["capture"]["provider_response"]["replay_source"]["request_id"]
            == "provider response [redacted]"
            for call in trajectory["llm_calls"]
        )
        attempts = load_model_attempts(tmp_path)
        assert {attempt["intent"]["request_id"] for attempt in attempts} == set(expected)
        assert {attempt["outcome"]["capture"]["request_id"] for attempt in attempts} == set(
            expected
        )
        replay_trace = tmp_path / "replay"
        replay = recorder_type(
            _ReplayLLMBackend(calls, source_trace=str(tmp_path)),
            redact=redact,
            attempt_directory=replay_trace / "model-attempts",
        )
        replay_hook = TrajectoryRecorder(recording_llm=replay, redact=redact)
        for _ in calls:
            response = (
                await replay.generate("fresh prompt")
                if asynchronous
                else replay.generate("fresh prompt")
            )
            assert response == "response [redacted]"
        replay_hook.on_loop_end(None, None, None, replay)
        replay_hook.save(replay_trace)
        replay_calls = _load_trace_calls(replay_trace)
        replay_trajectory = json.loads((replay_trace / "trajectory.json").read_text())
        assert [call["request_id"] for call in replay_calls] == expected
        assert [
            call["capture"]["request_id"] for call in replay_trajectory["llm_calls"]
        ] == expected
        for original, replayed, embedded in zip(
            calls, replay_calls, replay_trajectory["llm_calls"], strict=True
        ):
            expected_source = {
                "trace": redact(str(tmp_path)),
                "call_index": original["index"],
                "request_id": original["request_id"],
                "attempt_id": original["attempt_id"],
            }
            assert replayed["replay_source"] == expected_source
            assert embedded["capture"]["replay_source"] == expected_source
        replay_attempts = load_model_attempts(replay_trace)
        assert {
            attempt["outcome"]["capture"]["replay_source"]["request_id"]
            for attempt in replay_attempts
        } == set(expected)

    @pytest.mark.parametrize("asynchronous", [False, True])
    async def test_single_pass_redaction_preserves_request_identity_in_live_loop(
        self, tmp_path, asynchronous
    ):
        import re

        from looplet import LoopConfig, run_result, run_result_async, tools_from
        from looplet.provenance import (
            ProvenanceSink,
            _load_trace_calls,
            load_model_attempts,
        )

        # Non-idempotent + numeric-scrubbing redactor: verifies single-pass
        # redaction AND preservation of SDK-issued request_id/attempt_id across
        # manifest.jsonl, trajectory.json, and model-attempts/*.json.
        def redact(value: str) -> str:
            return re.sub(r"\b\d{2,}\b", "[redacted]", value).replace("SECRET", "[SECRET_MASK]")

        decisions = iter(
            [
                json.dumps({"tool": "tick", "args": {"value": "Account 1234 SECRET"}})
                for _ in range(11)
            ]
            + [json.dumps({"tool": "done", "args": {"summary": "Account 1234 SECRET"}})]
        )

        class Backend:
            last_request = {
                "request_id": "provider request 1234",
                "capture": {"attempt_id": "provider attempt 5678"},
            }
            last_response = {"replay_source": {"request_id": "provider response 1234"}}

            def generate(self, prompt, **kwargs):
                return next(decisions)

        class AsyncBackend(Backend):
            async def generate(self, prompt, **kwargs):
                return super().generate(prompt, **kwargs)

        def tick(value: str):
            return {"value": value}

        sink = ProvenanceSink(tmp_path / "trace", redact=redact)
        recorder = sink.wrap_llm(AsyncBackend() if asynchronous else Backend())
        kwargs = dict(
            llm=recorder,
            tools=tools_from([tick], include_done=True),
            hooks=[sink.trajectory_hook()],
            task="Account 1234 SECRET",
            config=LoopConfig(max_steps=12, use_native_tools=False, harness_profile="minimal"),
        )
        res = await run_result_async(**kwargs) if asynchronous else run_result(**kwargs)
        assert res.completed
        trace = sink.flush()
        expected = [f"loop/{ordinal}" for ordinal in range(12)]

        manifest_calls = _load_trace_calls(trace)
        trajectory = json.loads((trace / "trajectory.json").read_text())
        traj_ids = [call["capture"]["request_id"] for call in trajectory["llm_calls"]]
        manifest_ids = [call["request_id"] for call in manifest_calls]
        assert manifest_ids == expected
        assert traj_ids == expected
        assert [c["capture"]["attempt_id"] for c in trajectory["llm_calls"]] == [
            c["attempt_id"] for c in manifest_calls
        ]
        # Single-pass redaction: "[SECRET_MASK]" was not nested into "[[SECRET_MASK]_MASK]"
        for call in manifest_calls:
            assert "[SECRET_MASK]" in call["request"]["prompt"]
            assert "[[SECRET_MASK]" not in call["request"]["prompt"]
            assert "1234" not in call["request"]["prompt"]
            assert call["provider_request"]["request_id"] == "provider request [redacted]"
            assert (
                call["provider_request"]["capture"]["attempt_id"] == "provider attempt [redacted]"
            )
            assert (
                call["provider_response"]["replay_source"]["request_id"]
                == "provider response [redacted]"
            )
        attempts = load_model_attempts(trace)
        assert {a["intent"]["request_id"] for a in attempts} == set(expected)
        assert {a["outcome"]["capture"]["request_id"] for a in attempts} == set(expected)

    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("concurrent_dispatch", [False, True])
    @pytest.mark.parametrize("same_turn_done", [False, True])
    async def test_trajectory_attributes_helper_calls_to_owning_steps(
        self, tmp_path, asynchronous, native, concurrent_dispatch, same_turn_done
    ):
        import asyncio
        from dataclasses import replace
        from threading import Event

        from looplet import ToolContext, run_result, run_result_async

        entered = Event()
        finished = Event()
        helper_blocks = [
            {"type": "tool_use", "id": label, "name": "helper", "input": {"label": label}}
            for label in ("alpha", "beta")
        ]
        done_block = {
            "type": "tool_use",
            "id": "finish",
            "name": "done",
            "input": {"summary": "Finished."},
        }
        decisions = iter(
            [[*helper_blocks, done_block]] if same_turn_done else [helper_blocks, [done_block]]
        )

        class Backend:
            def generate(self, prompt, **kwargs):
                if prompt in {"alpha", "beta"}:
                    if concurrent_dispatch and prompt == "alpha":
                        entered.set()
                        assert finished.wait(10)
                    elif concurrent_dispatch:
                        assert entered.wait(10)
                    return f"{prompt}_answer"
                return json.dumps(
                    {
                        "tools": [
                            {"tool": block["name"], "args": block["input"]}
                            for block in next(decisions)
                        ]
                    }
                )

            def generate_with_tools(self, prompt, **kwargs):
                return next(decisions)

        class AsyncBackend(Backend):
            async def generate(self, prompt, **kwargs):
                return await asyncio.to_thread(super().generate, prompt, **kwargs)

            async def generate_with_tools(self, prompt, **kwargs):
                return super().generate_with_tools(prompt, **kwargs)

        if asynchronous:

            async def helper(label: str, ctx: ToolContext):
                try:
                    return {"answer": await ctx.async_llm.generate(label)}
                finally:
                    if label == "beta":
                        finished.set()
        else:

            def helper(label: str, ctx: ToolContext):
                try:
                    return {"answer": ctx.llm.generate(label)}
                finally:
                    if label == "beta":
                        finished.set()

        tools = tools_from([helper], include_done=True)
        tools._tools["helper"] = replace(tools._tools["helper"], concurrent_safe=True)
        sink = ProvenanceSink(tmp_path / "trace")
        recorder = sink.wrap_llm(AsyncBackend() if asynchronous else Backend())
        arguments = {
            "llm": recorder,
            "tools": tools,
            "hooks": [sink.trajectory_hook()],
            "config": LoopConfig(
                max_steps=3,
                use_native_tools=native,
                concurrent_dispatch=concurrent_dispatch,
                max_parallel_calls=2,
                harness_profile="minimal",
            ),
        }
        result = await run_result_async(**arguments) if asynchronous else run_result(**arguments)
        assert result.completed
        trajectory = json.loads((sink.flush() / "trajectory.json").read_text())
        helper_calls = {
            call["capture"]["request"]["prompt"]: call
            for call in trajectory["llm_calls"]
            if call["scope"] == "tool:helper"
        }
        assert set(helper_calls) == {"alpha", "beta"}
        assert helper_calls["alpha"]["step_num"] == 1
        assert helper_calls["beta"]["step_num"] == 2
        steps_by_num = {step["step_num"]: step for step in trajectory["steps"]}
        assert steps_by_num[1]["llm_call_indices"] == [0, helper_calls["alpha"]["index"]]
        assert steps_by_num[2]["llm_call_indices"] == [0, helper_calls["beta"]["index"]]
        assert steps_by_num[3]["llm_call_indices"] == ([0] if same_turn_done else [3])

    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("with_sink", [False, True])
    async def test_replay_ignores_config_router_and_never_calls_live_provider(
        self, tmp_path, asynchronous, with_sink
    ):
        from looplet import DefaultState, LoopConfig, RunResult, run_result, tools_from
        from looplet.provenance import ProvenanceSink, async_replay_loop, replay_loop
        from looplet.router import ModelProfile, SimpleRouter

        capture_sink = ProvenanceSink(tmp_path / "captured")
        recorded = capture_sink.wrap_llm(
            MockLLMBackend([json.dumps({"tool": "done", "args": {"summary": "captured_answer"}})])
        )
        orig = run_result(
            llm=recorded,
            tools=tools_from([], include_done=True),
            hooks=[capture_sink.trajectory_hook()],
            config=LoopConfig(max_steps=2, use_native_tools=False, harness_profile="minimal"),
        )
        assert orig.completed
        trace = capture_sink.flush()

        live_calls = 0

        class CountingLiveBackend:
            last_usage = {"input_tokens": 100, "output_tokens": 9, "cost_usd": 3.0}

            def generate(self, prompt, **kwargs):
                nonlocal live_calls
                live_calls += 1
                return json.dumps({"tool": "done", "args": {"summary": "fresh_live_answer"}})

            async def generate_async(self, prompt, **kwargs):
                return self.generate(prompt, **kwargs)

        class AsyncCountingLiveBackend:
            last_usage = {"input_tokens": 100, "output_tokens": 9, "cost_usd": 3.0}

            async def generate(self, prompt, **kwargs):
                nonlocal live_calls
                live_calls += 1
                return json.dumps({"tool": "done", "args": {"summary": "fresh_live_answer"}})

        live_backend = AsyncCountingLiveBackend() if asynchronous else CountingLiveBackend()
        router = SimpleRouter({}, default_profile=ModelProfile("live", live_backend))
        routed_cfg = LoopConfig(
            max_steps=2,
            use_native_tools=False,
            harness_profile="minimal",
            router=router,
        )
        replay_sink = ProvenanceSink(tmp_path / "replayed") if with_sink else None
        state = DefaultState(max_steps=2)
        if asynchronous:
            steps = [
                step
                async for step in async_replay_loop(
                    trace,
                    tools=tools_from([], include_done=True),
                    state=state,
                    config=routed_cfg,
                    recording_sink=replay_sink,
                )
            ]
        else:
            steps = list(
                replay_loop(
                    trace,
                    tools=tools_from([], include_done=True),
                    state=state,
                    config=routed_cfg,
                    recording_sink=replay_sink,
                )
            )
        replayed = RunResult.from_state(state)
        assert live_calls == 0
        assert routed_cfg.router is router  # caller config not mutated
        assert len(steps) == 1
        assert replayed.completed and replayed.output == {
            "status": "completed",
            "summary": "captured_answer",
        }
        assert replayed.diagnostics()["usage_origin"] == "captured"
        assert (
            replayed.diagnostics()["usage"] is None and replayed.diagnostics()["cost_usd"] is None
        )

    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("child_profile", ["minimal", "execution-v1"])
    async def test_nested_subagent_tool_calls_preserve_outer_to_inner_scope_and_step(
        self, tmp_path, asynchronous, child_profile
    ):
        from looplet import RunResult, ToolContext, async_replay_loop, run_result, run_result_async
        from looplet.subagent import (
            ChildRunPolicy,
            SharedModelBudget,
            run_sub_loop,
            run_sub_loop_async,
        )

        responses = iter(
            [
                json.dumps(
                    {
                        "tools": [
                            {"tool": "noop", "args": {}},
                            {"tool": "delegate", "args": {}},
                        ]
                    }
                ),
                json.dumps({"tool": "child_helper", "args": {}}),
                "leaf_answer",
                json.dumps({"tool": "done", "args": {"summary": "child_done"}}),
                json.dumps({"tool": "done", "args": {"summary": "parent_done"}}),
            ]
        )

        class Backend:
            def generate(self, prompt, **kwargs):
                return next(responses)

        class AsyncBackend(Backend):
            async def generate(self, prompt, **kwargs):
                return super().generate(prompt, **kwargs)

        def make_tools():
            def noop():
                return {"ok": True}

            if asynchronous:

                async def child_helper(ctx: ToolContext):
                    return {"leaf": await ctx.async_llm.generate("leaf_prompt")}

                async def delegate(ctx: ToolContext):
                    budget = SharedModelBudget(5)
                    return await run_sub_loop_async(
                        ctx.async_llm,
                        task={"goal": "child"},
                        tools=tools_from([child_helper], include_done=True),
                        config=LoopConfig(
                            max_steps=2,
                            use_native_tools=False,
                            harness_profile=child_profile,
                            run_dir=str(tmp_path / f"child-{budget.remaining}"),
                        ),
                        policy=ChildRunPolicy(parent_id="parent", model_budget=budget),
                    )
            else:

                def child_helper(ctx: ToolContext):
                    return {"leaf": ctx.llm.generate("leaf_prompt")}

                def delegate(ctx: ToolContext):
                    budget = SharedModelBudget(5)
                    return run_sub_loop(
                        ctx.llm,
                        task={"goal": "child"},
                        tools=tools_from([child_helper], include_done=True),
                        config=LoopConfig(
                            max_steps=2,
                            use_native_tools=False,
                            harness_profile=child_profile,
                            run_dir=str(tmp_path / f"child-{budget.remaining}"),
                        ),
                        policy=ChildRunPolicy(parent_id="parent", model_budget=budget),
                    )

            return tools_from([noop, delegate], include_done=True)

        sink = ProvenanceSink(tmp_path / "parent")
        cfg = LoopConfig(max_steps=3, use_native_tools=False, harness_profile="minimal")
        args = {
            "llm": sink.wrap_llm(AsyncBackend() if asynchronous else Backend()),
            "tools": make_tools(),
            "hooks": [sink.trajectory_hook()],
            "config": cfg,
        }
        original = await run_result_async(**args) if asynchronous else run_result(**args)
        assert original.completed and original.output["summary"] == "parent_done"
        trace = sink.flush()
        trajectory = json.loads((trace / "trajectory.json").read_text())
        request_ids = [call["capture"]["request_id"] for call in trajectory["llm_calls"]]
        assert request_ids == [
            "loop/0",
            "loop/tool:delegate:2/0",
            "loop/tool:delegate:2/tool:child_helper:1/0",
            "loop/tool:delegate:2/1",
            "loop/1",
        ]
        leaf_call = trajectory["llm_calls"][2]
        assert leaf_call["scope"] == "tool:delegate"
        assert leaf_call["step_num"] == 2
        steps_by_num = {step["step_num"]: step for step in trajectory["steps"]}
        assert steps_by_num[1]["llm_call_indices"] == [0]
        assert steps_by_num[2]["llm_call_indices"] == [0, 1, 2, 3]
        assert steps_by_num[3]["llm_call_indices"] == [4]

        replay_state = DefaultState(max_steps=3)
        replay_args = {"tools": make_tools(), "state": replay_state, "config": cfg}
        if asynchronous:
            _ = [step async for step in async_replay_loop(trace, **replay_args)]
        else:
            _ = list(replay_loop(trace, **replay_args))
        replayed = RunResult.from_state(replay_state)
        assert replayed.completed and replayed.output == original.output

    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("method", ["generate", "generate_with_tools", "stream"])
    async def test_recorder_assigns_request_identity_before_completion(
        self, tmp_path, asynchronous, method
    ):
        import asyncio
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        from looplet.provenance import AsyncRecordingLLMBackend, RecordingLLMBackend

        entered = Event()
        release = Event()

        class Backend:
            def generate(self, prompt, **kwargs):
                if prompt == "alpha":
                    entered.set()
                    assert release.wait(10)
                return f"{prompt}_answer"

            def generate_with_tools(self, prompt, **kwargs):
                return [{"type": "text", "text": self.generate(prompt)}]

            def stream(self, prompt, **kwargs):
                yield self.generate(prompt)

        class AsyncBackend(Backend):
            async def generate(self, prompt, **kwargs):
                return await asyncio.to_thread(super().generate, prompt, **kwargs)

            async def generate_with_tools(self, prompt, **kwargs):
                return [{"type": "text", "text": await self.generate(prompt)}]

            async def stream(self, prompt, **kwargs):
                yield await self.generate(prompt)

        recorder = (
            AsyncRecordingLLMBackend(AsyncBackend())
            if asynchronous
            else RecordingLLMBackend(Backend())
        )

        def invoke(label):
            if method == "stream":
                return "".join(recorder.stream(label))
            return getattr(recorder, method)(
                label, **({"tools": []} if method.endswith("tools") else {})
            )

        async def invoke_async(label):
            if method == "stream":
                return "".join([chunk async for chunk in recorder.stream(label)])
            return await getattr(recorder, method)(
                label, **({"tools": []} if method.endswith("tools") else {})
            )

        try:
            if asynchronous:
                first = asyncio.create_task(invoke_async("alpha"))
                assert await asyncio.to_thread(entered.wait, 10)
                second_answer = await invoke_async("beta")
                release.set()
                first_answer = await first
            else:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    first = executor.submit(invoke, "alpha")
                    assert entered.wait(10)
                    second_answer = executor.submit(invoke, "beta").result(timeout=10)
                    release.set()
                    first_answer = first.result(timeout=10)
        finally:
            release.set()
        recorder.save(tmp_path)
        calls = _load_trace_calls(tmp_path)
        assert [call["request_id"] for call in calls] == ["loop/1", "loop/0"]
        replay = _ReplayLLMBackend(calls)
        replay_method = "generate" if method == "stream" else method
        arguments = {"tools": []} if method.endswith("tools") else {}

        assert getattr(replay, replay_method)("changed alpha", **arguments) == first_answer
        assert getattr(replay, replay_method)("changed beta", **arguments) == second_answer

    @pytest.mark.parametrize("loading_failure", [False, True])
    async def test_async_replay_drains_cancelled_loading_without_binding(
        self, tmp_path, monkeypatch, loading_failure
    ):
        import asyncio
        from threading import Event

        from looplet import async_replay_loop

        trace = _captured_dir(tmp_path)
        entered = Event()
        release = Event()
        finished = Event()
        bindings = []
        original_read = Path.read_text
        replay_sink = ProvenanceSink(tmp_path / "replay")

        def read(path, *args, **kwargs):
            if path == trace / "manifest.jsonl":
                entered.set()
                try:
                    assert release.wait(10)
                    if loading_failure:
                        raise OSError("Synthetic evidence read failure")
                finally:
                    finished.set()
            return original_read(path, *args, **kwargs)

        def unexpected_binding(backend):
            bindings.append(backend)
            pytest.fail("Cancelled replay must not bind or execute a backend")

        monkeypatch.setattr(Path, "read_text", read)
        monkeypatch.setattr(replay_sink, "wrap_llm", unexpected_binding)

        async def consume():
            return [
                step
                async for step in async_replay_loop(
                    trace, tools=_make_tools(), recording_sink=replay_sink
                )
            ]

        pending = asyncio.create_task(consume())
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            pending.cancel("first cancellation")
            delivered = asyncio.Event()
            asyncio.get_running_loop().call_soon(delivered.set)
            await delivered.wait()
            assert not pending.done() and not finished.is_set()
            pending.cancel("second cancellation")
            release.set()
            with pytest.raises(asyncio.CancelledError, match="first cancellation"):
                await pending
            assert finished.is_set() and bindings == []
        finally:
            release.set()
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)

    @pytest.mark.parametrize("invalid", ["duplicate", "mixed", "empty", "legacy-helper"])
    def test_replay_rejects_ambiguous_request_identities(self, tmp_path, invalid):
        trace = _captured_dir(tmp_path)
        manifest = trace / "manifest.jsonl"
        entries = [json.loads(line) for line in manifest.read_text().splitlines()]
        if invalid == "duplicate":
            entries[1]["capture"]["request_id"] = entries[0]["capture"]["request_id"]
        elif invalid == "empty":
            entries[0]["capture"]["request_id"] = ""
        else:
            entries[0]["capture"].pop("request_id")
            if invalid == "legacy-helper":
                entries[0]["scope"] = "tool:add"
        manifest.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n")

        with pytest.raises(ValueError, match="identit|identified"):
            _load_trace_calls(trace)

    def test_replay_preserves_legacy_positional_capture(self, tmp_path):
        trace = _captured_dir(tmp_path)
        manifest = trace / "manifest.jsonl"
        entries = [json.loads(line) for line in manifest.read_text().splitlines()]
        for entry in entries:
            entry["capture"].pop("request_id")
        manifest.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n")

        steps = list(replay_loop(trace, tools=_make_tools()))

        assert [step.tool_call.tool for step in steps] == ["add", "add", "done"]
