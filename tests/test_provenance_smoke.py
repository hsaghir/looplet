"""Smoke tests for looplet.provenance."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import looplet
from looplet import RunEnvelope
from looplet.provenance import (
    AsyncRecordingLLMBackend,
    LLMCall,
    ProvenanceSink,
    RecordingLLMBackend,
    StepRecord,
    Trajectory,
    TrajectoryRecorder,
)
from looplet.testing import MockLLMBackend
from looplet.types import LLMBackend, Step, ToolCall, ToolResult


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_attempt_writer_rejects_symlinked_directory(tmp_path, asynchronous):
    from looplet.testing import AsyncMockLLMBackend

    outside = tmp_path / "outside"
    outside.mkdir()
    preserved = outside / "preserved.json"
    preserved.write_text('{"preserved": true}')
    trace = tmp_path / "trace"
    trace.mkdir()
    attempts = trace / "model-attempts"
    attempts.symlink_to(outside, target_is_directory=True)
    backend = AsyncMockLLMBackend(["unused"]) if asynchronous else MockLLMBackend(["unused"])
    factory = AsyncRecordingLLMBackend if asynchronous else RecordingLLMBackend
    recorder = factory(backend, attempt_directory=attempts)
    with pytest.raises(ValueError, match="attempt"):
        if asynchronous:
            await recorder.generate("must not escape")
        else:
            recorder.generate("must not escape")
    assert backend.calls == 0
    assert {path.name: path.read_bytes() for path in outside.iterdir()} == {
        "preserved.json": b'{"preserved": true}'
    }


@pytest.mark.parametrize("directory_link", [False, True])
def test_attempt_reader_rejects_escaping_links(tmp_path, directory_link):
    from looplet.provenance import load_model_attempts

    outside = tmp_path / "outside"
    RecordingLLMBackend(MockLLMBackend(["ok"]), attempt_directory=outside).generate("private")
    before = {path.name: path.read_bytes() for path in outside.iterdir()}
    trace = tmp_path / "trace"
    trace.mkdir()
    attempts = trace / "model-attempts"
    if directory_link:
        attempts.symlink_to(outside, target_is_directory=True)
    else:
        attempts.mkdir()
        for path in outside.glob("*.json"):
            (attempts / path.name).symlink_to(path)
    with pytest.raises(ValueError, match="attempt|outside"):
        load_model_attempts(trace)
    assert {path.name: path.read_bytes() for path in outside.iterdir()} == before


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["generate", "generate_with_tools", "stream"])
@pytest.mark.parametrize("cancelled", [False, True])
async def test_async_recording_retains_prepared_requests_off_loop(tmp_path, method, cancelled):
    from threading import get_ident

    from looplet.provenance import load_model_attempts

    notifications = []
    owner = get_ident()
    writes = []
    cancellation = asyncio.CancelledError("provider interrupted")

    class Backend:
        request_attempt_callback = None

        def set_request_attempt_callback(self, callback):
            self.request_attempt_callback = callback

        def prepare(self, prompt):
            self.last_request = {"model": "fake", "prompt": prompt}
            self.request_attempt_callback()
            if cancelled:
                raise cancellation

        async def generate(self, prompt, **kwargs):
            self.prepare(prompt)
            return "ok"

        async def generate_with_tools(self, prompt, **kwargs):
            self.prepare(prompt)
            return [{"type": "text", "text": "ok"}]

        async def stream(self, prompt, **kwargs):
            self.prepare(prompt)
            yield "ok"

    backend = Backend()

    def previous():
        notifications.append(get_ident())

    backend.set_request_attempt_callback(previous)
    recorder = AsyncRecordingLLMBackend(backend, attempt_directory=tmp_path / "model-attempts")
    original_write = recorder._write_attempt

    def write(*args, **kwargs):
        writes.append(get_ident())
        return original_write(*args, **kwargs)

    recorder._write_attempt = write

    async def invoke():
        if method == "stream":
            return "".join([chunk async for chunk in recorder.stream("request")])
        options = {"tools": []} if method == "generate_with_tools" else {}
        return await getattr(recorder, method)("request", **options)

    if cancelled:
        with pytest.raises(asyncio.CancelledError) as caught:
            await invoke()
        assert caught.value is cancellation
    else:
        result = await invoke()
        assert result == (
            [{"type": "text", "text": "ok"}] if method == "generate_with_tools" else "ok"
        )
    assert backend.request_attempt_callback is previous
    assert notifications == [owner]
    assert writes and owner not in writes
    attempts = load_model_attempts(tmp_path)
    assert len(attempts) == 1
    assert len(attempts[0]["prepared_requests"]) == 1
    assert attempts[0]["prepared_requests"][0]["provider_request"] == {
        "model": "fake",
        "prompt": "request",
    }
    assert attempts[0]["outcome"]["capture"]["provider_request"] == {
        "model": "fake",
        "prompt": "request",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["generate", "generate_with_tools", "stream"])
@pytest.mark.parametrize("shared_recorder", [False, True])
@pytest.mark.parametrize("finish_first", ["first", "second"])
@pytest.mark.parametrize("cancelled", [False, True])
async def test_overlapping_async_preparation_callbacks_keep_request_ownership(
    tmp_path, method, shared_recorder, finish_first, cancelled
):
    from contextvars import ContextVar

    from looplet.provenance import load_model_attempts

    started = {prompt: asyncio.Event() for prompt in ("first", "second")}
    release = {prompt: asyncio.Event() for prompt in started}
    notifications = []

    class Backend:
        request_attempt_callback = None

        def __init__(self):
            self.request = ContextVar("request", default=None)
            self.response = ContextVar("response", default=None)

        @property
        def last_request(self):
            return self.request.get()

        @property
        def last_response(self):
            return self.response.get()

        def set_request_attempt_callback(self, callback):
            self.request_attempt_callback = callback

        async def generate(self, prompt, **kwargs):
            self.request.set({"prompt": prompt})
            self.request_attempt_callback()
            started[prompt].set()
            await release[prompt].wait()
            self.response.set({"text": prompt})
            return prompt

        async def generate_with_tools(self, prompt, **kwargs):
            return [{"type": "text", "text": await self.generate(prompt)}]

        async def stream(self, prompt, **kwargs):
            yield await self.generate(prompt)

    backend = Backend()

    def previous():
        notifications.append(backend.last_request["prompt"])

    backend.set_request_attempt_callback(previous)
    first_trace = tmp_path / "first"
    second_trace = first_trace if shared_recorder else tmp_path / "second"
    first = AsyncRecordingLLMBackend(backend, attempt_directory=first_trace / "model-attempts")
    second = (
        first
        if shared_recorder
        else AsyncRecordingLLMBackend(backend, attempt_directory=second_trace / "model-attempts")
    )

    async def invoke(recorder, prompt):
        if method == "stream":
            return "".join([chunk async for chunk in recorder.stream(prompt)])
        options = {"tools": []} if method == "generate_with_tools" else {}
        return await getattr(recorder, method)(prompt, **options)

    pending = {"first": asyncio.create_task(invoke(first, "first"))}
    try:
        await asyncio.wait_for(started["first"].wait(), timeout=5)
        pending["second"] = asyncio.create_task(invoke(second, "second"))
        await asyncio.wait_for(started["second"].wait(), timeout=5)
        if cancelled:
            pending[finish_first].cancel("host cancellation")
            with pytest.raises(asyncio.CancelledError) as caught:
                await pending[finish_first]
            assert caught.value.args == ("host cancellation",)
        else:
            release[finish_first].set()
            await pending[finish_first]
        finish_last = "second" if finish_first == "first" else "first"
        release[finish_last].set()
        await pending[finish_last]
    finally:
        for event in release.values():
            event.set()
        await asyncio.gather(*pending.values(), return_exceptions=True)

    attempts = [
        attempt for trace in {first_trace, second_trace} for attempt in load_model_attempts(trace)
    ]
    assert len(attempts) == 2
    for attempt in attempts:
        prompt = attempt["intent"]["request"]["prompt"]
        assert [item["provider_request"] for item in attempt["prepared_requests"]] == [
            {"prompt": prompt}
        ]
        assert attempt["outcome"]["capture"]["provider_request"] == {"prompt": prompt}
        interrupted = cancelled and prompt == finish_first
        assert attempt["outcome"]["capture"]["provider_response"] == (
            None if interrupted else {"text": prompt}
        )
        assert attempt["outcome"]["capture"]["error"] == (
            "CancelledError: host cancellation" if interrupted else None
        )
    assert notifications == ["first", "second"]
    assert backend.request_attempt_callback is previous


@pytest.mark.asyncio
@pytest.mark.parametrize("retain_inner", [False, True])
@pytest.mark.parametrize("child_task", [False, True])
async def test_nested_preparation_callbacks_keep_optional_attempts_separate(
    tmp_path, retain_inner, child_task
):
    from contextvars import ContextVar

    from looplet.provenance import load_model_attempts

    class Backend:
        request_attempt_callback = None

        def __init__(self):
            self.request = ContextVar("request", default=None)
            self.response = ContextVar("response", default=None)

        @property
        def last_request(self):
            return self.request.get()

        @property
        def last_response(self):
            return self.response.get()

        def set_request_attempt_callback(self, callback):
            self.request_attempt_callback = callback

        async def generate(self, prompt, **kwargs):
            self.request.set({"prompt": prompt})
            self.request_attempt_callback()
            if prompt == "outer":
                pending = inner.generate("inner")
                assert await (asyncio.create_task(pending) if child_task else pending) == "inner"
            self.response.set({"text": prompt})
            return prompt

    backend = Backend()
    inner = AsyncRecordingLLMBackend(
        backend,
        attempt_directory=tmp_path / "inner" / "model-attempts" if retain_inner else None,
    )
    outer = AsyncRecordingLLMBackend(backend, attempt_directory=tmp_path / "model-attempts")
    assert await outer.generate("outer") == "outer"
    attempt = load_model_attempts(tmp_path)[0]
    assert [item["provider_request"] for item in attempt["prepared_requests"]] == [
        {"prompt": "outer"}
    ]
    assert attempt["outcome"]["capture"]["provider_request"] == {"prompt": "outer"}
    assert inner.calls[0].capture["provider_request"] == {"prompt": "inner"}
    if retain_inner:
        attempts = load_model_attempts(tmp_path / "inner")
        assert len(attempts) == 1
        assert [item["provider_request"] for item in attempts[0]["prepared_requests"]] == [
            {"prompt": "inner"}
        ]
    else:
        assert not (tmp_path / "inner").exists()
    assert backend.request_attempt_callback is None


@pytest.mark.parametrize("host_callback", [False, True])
def test_overlapping_sync_preparation_callbacks_keep_request_ownership(tmp_path, host_callback):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, local

    from looplet.provenance import load_model_attempts

    started = {prompt: Event() for prompt in ("first", "second")}
    release = {prompt: Event() for prompt in started}
    notifications = []

    class Backend:
        request_attempt_callback = None

        def __init__(self):
            self.capture = local()

        @property
        def last_request(self):
            return self.capture.request

        @property
        def last_response(self):
            return self.capture.response

        def set_request_attempt_callback(self, callback):
            self.request_attempt_callback = callback

        def generate(self, prompt, **kwargs):
            self.capture.request = {"prompt": prompt}
            self.capture.response = None
            self.request_attempt_callback()
            started[prompt].set()
            assert release[prompt].wait(5)
            self.capture.response = {"text": prompt}
            return prompt

    backend = Backend()

    def previous():
        notifications.append(backend.last_request["prompt"])

    backend.set_request_attempt_callback(previous if host_callback else None)
    recorders = {
        prompt: RecordingLLMBackend(backend, attempt_directory=tmp_path / prompt / "model-attempts")
        for prompt in started
    }
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(recorders["first"].generate, "first")
        try:
            assert started["first"].wait(5)
            second = executor.submit(recorders["second"].generate, "second")
            assert started["second"].wait(5)
            release["first"].set()
            assert first.result(timeout=5) == "first"
            release["second"].set()
            assert second.result(timeout=5) == "second"
        finally:
            for event in release.values():
                event.set()

    for prompt in started:
        attempts = load_model_attempts(tmp_path / prompt)
        assert len(attempts) == 1
        assert [item["provider_request"] for item in attempts[0]["prepared_requests"]] == [
            {"prompt": prompt}
        ]
        assert attempts[0]["outcome"]["capture"]["provider_request"] == {"prompt": prompt}
        assert attempts[0]["outcome"]["capture"]["provider_response"] == {"text": prompt}
    assert notifications == (["first", "second"] if host_callback else [])
    assert backend.request_attempt_callback is (previous if host_callback else None)


@pytest.mark.parametrize("first_async", [False, True])
@pytest.mark.parametrize("second_async", [False, True])
@pytest.mark.parametrize("profile", ["execution-v1", "minimal"])
async def test_active_registry_rejects_another_run(tmp_path, first_async, second_async, profile):
    from looplet import (
        AsyncMockLLMBackend,
        DefaultState,
        FileCheckpointStore,
        LoopConfig,
        async_composable_loop,
        composable_loop,
        tools_from,
    )

    def source(number: int):
        return {"number": number}

    tools = tools_from([source], include_done=True, done_parameters={"summary": "Outcome"})
    state = DefaultState(max_steps=2)

    def iterator(asynchronous, number, directory, run_state=None):
        backend = AsyncMockLLMBackend if asynchronous else MockLLMBackend
        driver = async_composable_loop if asynchronous else composable_loop
        return driver(
            backend(
                [
                    json.dumps({"tool": "source", "args": {"number": number}}),
                    json.dumps({"tool": "done", "args": {"summary": "ok"}}),
                ],
                cycle=False,
            ),
            tools=tools,
            state=run_state,
            config=LoopConfig(
                max_steps=2,
                use_native_tools=False,
                harness_profile=profile,
                run_dir=str(directory),
            ),
        )

    first = iterator(first_async, 111, tmp_path / "first", state)
    second = iterator(second_async, 222, tmp_path / "second")
    try:
        step = await anext(first) if first_async else next(first)
        key = step.tool_result.result_key
        assert key is not None
        original_resources = tools.resources
        with pytest.raises(RuntimeError, match="registry already has an active loop"):
            if second_async:
                await anext(second)
            else:
                next(second)
        assert tools.resources == original_resources
        assert tools.get_result(key) == {"number": 111}
        if first_async:
            async for _step in first:
                pass
        else:
            for _step in first:
                pass
        assert state.run_status == "completed"
        assert state.step_count == 2
        if profile != "minimal":
            checkpoint = FileCheckpointStore(tmp_path / "first" / "checkpoints").load("step_1")
            assert checkpoint is not None
            restored = tools_from([])
            restored.restore_results(checkpoint.tool_results_store)
            assert restored.get_result(key) == {"number": 111}
        third = iterator(second_async, 333, tmp_path / "third")
        try:
            if second_async:
                await anext(third)
            else:
                next(third)
        finally:
            if second_async:
                await third.aclose()
            else:
                third.close()
        fourth = iterator(first_async, 444, tmp_path / "fourth")
        if first_async:
            async for _step in fourth:
                pass
        else:
            for _step in fourth:
                pass
    finally:
        if second_async:
            await second.aclose()
        else:
            second.close()
        if first_async:
            await first.aclose()
        else:
            first.close()


def test_registry_lease_released_after_setup_and_finalization_errors(tmp_path, monkeypatch):
    from looplet import LoopConfig, tools_from
    from looplet.harness import prepare_harness_run

    tools = tools_from([])
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory")
    with pytest.raises(FileExistsError):
        prepare_harness_run(LoopConfig(run_dir=str(blocked)), [], None, tools, None, None, None)

    prepared = prepare_harness_run(
        LoopConfig(run_dir=str(tmp_path / "first")), [], None, tools, None, None, None
    )

    def fail():
        raise OSError("storage unavailable")

    monkeypatch.setattr(prepared.sink, "flush", fail)
    with pytest.raises(OSError, match="storage unavailable"):
        prepared.finish()
    replacement = prepare_harness_run(
        LoopConfig(harness_profile="minimal"), [], None, tools, None, None, None
    )
    try:
        with pytest.raises(OSError, match="storage unavailable"):
            prepared.finish()
        with pytest.raises(RuntimeError, match="registry already has an active loop"):
            prepare_harness_run(LoopConfig(), [], None, tools, None, None, None)
    finally:
        replacement.finish()


def test_registry_lease_claim_is_atomic_across_threads():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from looplet import LoopConfig, tools_from
    from looplet.harness import prepare_harness_run

    tools = tools_from([])
    barrier = Barrier(2)

    def claim():
        barrier.wait(timeout=5)
        try:
            return prepare_harness_run(
                LoopConfig(harness_profile="minimal"), [], None, tools, None, None, None
            )
        except RuntimeError as error:
            assert "registry already has an active loop" in str(error)
            return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        claims = list(executor.map(lambda _: claim(), range(2)))
    accepted = [prepared for prepared in claims if prepared is not None]
    assert len(accepted) == 1
    accepted[0].finish()


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_rejected_run_does_not_install_default_policies(tmp_path, asynchronous):
    from looplet import LoopConfig, async_composable_loop, composable_loop, tools_from
    from looplet.harness import prepare_harness_run
    from looplet.testing import AsyncMockLLMBackend

    assignments = []

    class ObservedConfig(LoopConfig):
        def __setattr__(self, name, value):
            if name == "compact_service" and getattr(self, "_observe", False):
                assignments.append(value)
            super().__setattr__(name, value)

    tools = tools_from([], include_done=True)
    owner = prepare_harness_run(
        LoopConfig(harness_profile="minimal"), [], None, tools, None, None, None
    )
    directory = tmp_path / "rejected"
    config = ObservedConfig(run_dir=str(directory))
    config._observe = True
    assignments.clear()
    backend_type = AsyncMockLLMBackend if asynchronous else MockLLMBackend
    driver = async_composable_loop if asynchronous else composable_loop
    backend = backend_type(["unused"], cycle=False)
    iterator = driver(backend, tools=tools, config=config)
    try:
        with pytest.raises(RuntimeError, match="registry already has an active loop"):
            if asynchronous:
                await anext(iterator)
            else:
                next(iterator)
    finally:
        if asynchronous:
            await iterator.aclose()
        else:
            iterator.close()
        owner.finish()
    assert assignments == []
    assert config.compact_service is None
    assert backend.calls == 0
    assert not directory.exists()


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_live_config_changes_do_not_redirect_owned_run_evidence(tmp_path, asynchronous):
    from looplet import LoopConfig, async_composable_loop, composable_loop
    from looplet.testing import AsyncMockLLMBackend

    def source():
        return {"answer": 42}

    directory = tmp_path / "current"
    next_directory = tmp_path / "next"
    config = LoopConfig(run_dir=str(directory), use_native_tools=False)
    backend_type = AsyncMockLLMBackend if asynchronous else MockLLMBackend
    driver = async_composable_loop if asynchronous else composable_loop
    backend = backend_type(
        [
            '{"tool":"source","args":{}}',
            '{"tool":"done","args":{"summary":"42"}}',
        ],
        cycle=False,
    )
    iterator = driver(backend, task="Read the answer", tools=[source], config=config)
    try:
        step = await anext(iterator) if asynchronous else next(iterator)
        assert step.tool_result.data == {"answer": 42}
        assert config.checkpoint_dir is None
        assert config.initial_checkpoint is None
        assert config.compact_service is None
        config.run_dir = str(next_directory)
        if asynchronous:
            async for _step in iterator:
                pass
        else:
            list(iterator)
    finally:
        if asynchronous:
            await iterator.aclose()
        else:
            iterator.close()
    assert (directory / "session.jsonl").is_file()
    assert list((directory / "traces").glob("*/trajectory.json"))
    assert not next_directory.exists()
    assert config.run_dir == str(next_directory)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_invalid_context_setup_releases_run_owner(tmp_path, monkeypatch, asynchronous):
    import looplet.harness as harness_module
    from looplet import LoopConfig, async_composable_loop, composable_loop, tools_from
    from looplet.context_budget import _CONTEXT_WINDOW_STEPS_OVERRIDE
    from looplet.testing import AsyncMockLLMBackend

    monkeypatch.setattr(harness_module, "_active_registries", {})
    previous = _CONTEXT_WINDOW_STEPS_OVERRIDE.get()
    token = _CONTEXT_WINDOW_STEPS_OVERRIDE.set(previous)
    config = LoopConfig(
        run_dir=str(tmp_path / "run"),
        use_native_tools=False,
        context_window_steps=7,
    )
    config.context_inline_per_step_chars = "not-a-number"
    tools = tools_from([], include_done=True)
    backend_type = AsyncMockLLMBackend if asynchronous else MockLLMBackend
    driver = async_composable_loop if asynchronous else composable_loop
    backend = backend_type(['{"tool":"done","args":{"summary":"recovered"}}'], cycle=False)
    iterator = driver(backend, tools=tools, config=config)
    try:
        with pytest.raises(ValueError, match="invalid literal"):
            if asynchronous:
                await anext(iterator)
            else:
                next(iterator)
        assert _CONTEXT_WINDOW_STEPS_OVERRIDE.get() == previous
        assert config.compact_service is None
        assert backend.calls == 0
        config.context_inline_per_step_chars = None
        iterator = driver(backend, tools=tools, config=config)
        steps = [step async for step in iterator] if asynchronous else list(iterator)
        assert steps[-1].tool_call.tool == "done"
        assert _CONTEXT_WINDOW_STEPS_OVERRIDE.get() == previous
        assert config.compact_service is None
    finally:
        if asynchronous:
            await iterator.aclose()
        else:
            iterator.close()
        _CONTEXT_WINDOW_STEPS_OVERRIDE.reset(token)


@pytest.mark.parametrize("writer", ["calls", "trajectory", "eval"])
def test_saved_evidence_is_git_ignored_in_consumer_project(tmp_path, writer):
    from looplet import EvalContext, save_eval_run

    environment = dict(os.environ)
    local_names = subprocess.run(
        ["git", "rev-parse", "--local-env-vars"],
        cwd=Path(__file__).resolve().parent,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    for name in local_names:
        environment.pop(name, None)
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], env=environment, check=True)
    directory = tmp_path / ".looplet" / "runs" / writer
    if writer == "calls":
        recorder = RecordingLLMBackend(MockLLMBackend(["private response"]))
        recorder.generate("private prompt")
        recorder.save(directory)
    elif writer == "trajectory":
        TrajectoryRecorder().save(directory)
    else:
        save_eval_run(directory, context=EvalContext(steps=[], final_output="private output"))
    assert (directory / ".gitignore").read_text() == "*\n"
    status = subprocess.run(
        [
            "git",
            "-c",
            "core.excludesFile=/dev/null",
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert not status.stdout
    ignored = subprocess.run(
        ["git", "check-ignore", str(directory / "private.txt")],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "private.txt" in ignored.stdout


def test_evidence_save_preserves_existing_ignore_policy(tmp_path):
    policy = tmp_path / ".gitignore"
    policy.write_text("*.txt\n")
    recorder = RecordingLLMBackend(MockLLMBackend(["response"]))
    recorder.generate("prompt")
    recorder.save(tmp_path)
    recorder.save(tmp_path)
    assert policy.read_text() == "*.txt\n"


def test_sink_spools_full_steps_without_retaining_run_in_memory(tmp_path):
    import tracemalloc

    sink = ProvenanceSink(dir=tmp_path)
    recorder = sink.trajectory_hook()
    tracemalloc.start()
    try:
        for number in range(32):
            call = ToolCall(tool="source", args={"number": number})
            result = ToolResult(
                tool="source", args_summary="source", data=f"{number}:" + "x" * 262144
            )
            recorder.post_dispatch(None, None, call, result, number + 1)
        retained, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert retained < 2_000_000
    assert len(recorder.trajectory.steps) == 32
    assert recorder.trajectory.steps[0].tool_result["data"] == "0:" + "x" * 262144
    assert recorder.trajectory.steps[-1].tool_result["data"] == "31:" + "x" * 262144
    sink.flush()
    saved = json.loads((tmp_path / "steps" / "step_01.json").read_text())
    assert saved["tool_result"]["data"] == "0:" + "x" * 262144


def test_finished_trajectory_survives_recording_backend_reset():
    backend = RecordingLLMBackend(MockLLMBackend(["complete response"]))
    backend.generate("complete prompt")
    recorder = TrajectoryRecorder(recording_llm=backend)
    recorder.on_loop_end(None, None, None, backend)
    backend.calls.clear()
    assert len(recorder.trajectory.llm_calls) == 1
    assert recorder.trajectory.llm_calls[0].prompt == "complete prompt"
    assert recorder.trajectory.llm_calls[0].response == "complete response"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("native", [False, True])
async def test_default_harness_isolates_shared_recording_backend(
    tmp_path, asynchronous, routed, native
):
    from types import SimpleNamespace

    from looplet import (
        AsyncMockLLMBackend,
        DefaultState,
        LoopConfig,
        RunResult,
        async_replay_loop,
        replay_loop,
        run_result,
        run_result_async,
        tools_from,
    )

    backend_type = AsyncMockLLMBackend if asynchronous else MockLLMBackend
    recorder_type = AsyncRecordingLLMBackend if asynchronous else RecordingLLMBackend
    responses = [
        json.dumps({"tool": "done", "args": {"summary": label}}) for label in ("first", "second")
    ]
    backend = recorder_type(backend_type(responses))
    for label in ("first", "second"):
        tools = tools_from([], include_done=True, done_parameters={"summary": "Outcome"})
        config = LoopConfig(
            run_dir=str(tmp_path / label),
            max_steps=1,
            use_native_tools=native,
            router=SimpleNamespace(select=lambda **kwargs: backend) if routed else None,
        )
        if asynchronous:
            result = await run_result_async(backend, task=label, tools=tools, config=config)
        else:
            result = run_result(backend, task=label, tools=tools, config=config)
        assert result.completed
        assert result.output["summary"] == label
        trace = Path(result.metadata["trace_dir"])
        trajectory = json.loads((trace / "trajectory.json").read_text())
        assert len(trajectory["llm_calls"]) == 1
        assert trajectory["llm_calls"][0]["index"] == 0
        response = trajectory["llm_calls"][0]["capture"]["response"]
        summary = (
            response[0]["input"]["summary"] if native else json.loads(response)["args"]["summary"]
        )
        assert summary == label
        assert trajectory["steps"][0]["llm_call_indices"] == [0]
        state = DefaultState(max_steps=1)
        arguments = dict(
            tools=tools_from([], include_done=True, done_parameters={"summary": "Outcome"}),
            state=state,
            config=LoopConfig(harness_profile="minimal", max_steps=1, use_native_tools=native),
        )
        if asynchronous:
            async for _step in async_replay_loop(trace, **arguments):
                pass
        else:
            for _step in replay_loop(trace, **arguments):
                pass
        assert RunResult.from_state(state).output == result.output
    assert len(backend.calls) == 2
    assert [
        call.response[0]["input"]["summary"]
        if native
        else json.loads(call.response)["args"]["summary"]
        for call in backend.calls
    ] == [
        "first",
        "second",
    ]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("redact_upstream", [False, True])
async def test_default_harness_preserves_host_recorder_redaction(
    tmp_path, asynchronous, redact_upstream
):
    from looplet import AsyncMockLLMBackend, LoopConfig, run_result, run_result_async

    backend_type = AsyncMockLLMBackend if asynchronous else MockLLMBackend
    recorder_type = AsyncRecordingLLMBackend if asynchronous else RecordingLLMBackend
    raw = backend_type(['{"tool":"done","args":{"summary":"ok"}}'])
    backend = recorder_type(
        raw,
        redact=lambda text: text.replace("sensitive-marker", "[redacted]"),
        redact_upstream=redact_upstream,
    )
    config = LoopConfig(run_dir=str(tmp_path), use_native_tools=False, max_steps=1)
    if asynchronous:
        result = await run_result_async(backend, task="sensitive-marker", tools=[], config=config)
    else:
        result = run_result(backend, task="sensitive-marker", tools=[], config=config)
    assert result.completed
    assert ("sensitive-marker" in raw.last_prompt) is not redact_upstream
    trace = Path(result.metadata["trace_dir"])
    saved = [
        path.read_text() for path in trace.rglob("*") if path.suffix in {".json", ".jsonl", ".txt"}
    ]
    assert saved
    assert any("[redacted]" in text for text in saved)
    assert all("sensitive-marker" not in text for text in saved)
    assert len(backend.calls) == 1


@pytest.mark.parametrize("finish_first", ["first", "second"])
async def test_default_harness_isolates_overlapping_recorders(tmp_path, finish_first):
    from looplet import LoopConfig, run_result_async

    entered = {label: asyncio.Event() for label in ("first", "second")}
    released = {label: asyncio.Event() for label in entered}

    class Backend:
        async def generate(self, prompt, **kwargs):
            label = "first" if "description: first" in prompt else "second"
            entered[label].set()
            await released[label].wait()
            return json.dumps({"tool": "done", "args": {"summary": label}})

    backend = AsyncRecordingLLMBackend(Backend())
    tasks = {
        label: asyncio.create_task(
            run_result_async(
                backend,
                task=label,
                tools=[],
                config=LoopConfig(
                    run_dir=str(tmp_path / label), use_native_tools=False, max_steps=1
                ),
            )
        )
        for label in entered
    }
    try:
        await asyncio.gather(*(event.wait() for event in entered.values()))
        order = [finish_first, "second" if finish_first == "first" else "first"]
        for label in order:
            released[label].set()
            result = await tasks[label]
            assert result.completed
            assert result.output["summary"] == label
            trace = Path(result.metadata["trace_dir"])
            trajectory = json.loads((trace / "trajectory.json").read_text())
            assert len(trajectory["llm_calls"]) == 1
            call = trajectory["llm_calls"][0]
            assert call["index"] == 0
            assert json.loads(call["capture"]["response"])["args"]["summary"] == label
            assert trajectory["steps"][0]["llm_call_indices"] == [0]
        assert len(backend.calls) == 2
    finally:
        for task in tasks.values():
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("routed", [False, True])
async def test_default_harness_composes_persistent_recovery(tmp_path, asynchronous, routed):
    from types import SimpleNamespace

    from looplet import (
        AsyncMockLLMBackend,
        DefaultState,
        FileCheckpointStore,
        LoopConfig,
        async_composable_loop,
        composable_loop,
        tools_from,
    )

    def source():
        return {"payload": "complete evidence " * 20000}

    tools = tools_from([source], include_done=True, done_parameters={"summary": "Outcome"})
    state = DefaultState(max_steps=2)
    backend_type = AsyncMockLLMBackend if asynchronous else MockLLMBackend
    backend = backend_type(
        [
            json.dumps({"tool": "source", "args": {}}),
            json.dumps({"tool": "done", "args": {"summary": "ok"}}),
        ]
    )
    arguments = dict(
        llm=backend_type([]) if routed else backend,
        tools=tools,
        state=state,
        config=LoopConfig(
            run_dir=str(tmp_path),
            max_steps=2,
            use_native_tools=False,
            router=SimpleNamespace(select=lambda **kwargs: backend) if routed else None,
        ),
    )
    if asynchronous:
        async for _step in async_composable_loop(**arguments):
            pass
    else:
        for _step in composable_loop(**arguments):
            pass

    assert state.run_status == "completed"
    assert state.metadata["run_dir"] == str(tmp_path)
    assert len(state.steps) == 2
    assert state.steps[0].tool_result.data == source()
    trace_dir = Path(state.metadata["trace_dir"])
    trace = json.loads((trace_dir / "trajectory.json").read_text())
    snapshot = trace["metadata"]["harness_snapshot"]
    assert snapshot["harness_profile"] == "execution-v1"
    assert snapshot["max_steps"] == 2
    assert snapshot["extra"]["resolved_harness"]["persistence"]["run_dir"] == str(tmp_path)
    assert "TrajectoryRecorder" in snapshot["hooks"]
    assert "SessionTreeRecorder" in snapshot["hooks"]
    assert len(trace["llm_calls"]) == 2
    assert [call["index"] for call in trace["llm_calls"]] == [0, 1]
    assert trace["steps"][0]["tool_result"]["data"] == source()
    assert (tmp_path / "session.jsonl").is_file()
    checkpoint = FileCheckpointStore(tmp_path / "checkpoints").load_latest()
    assert checkpoint is not None
    assert checkpoint.step_number == 2
    assert checkpoint.conversation_data is not None
    assert tools.get_result(state.steps[0].tool_result.result_key) == source()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("runtime_wrapper", [False, True])
def test_default_harness_bounds_memory_through_checkpoint_and_export(
    tmp_path, asynchronous, runtime_wrapper
):
    """Measure fresh-interpreter runs independently of process-global intern-table growth."""
    command = (
        "import asyncio, runpy, sys; from pathlib import Path; "
        "sys.path.insert(0, str(Path(sys.argv[5]).parent.parent)); "
        "import looplet; "
        "assert Path(looplet.__file__).resolve() == Path(sys.argv[5]); "
        "suite = runpy.run_path(sys.argv[1]); "
        "asyncio.run(suite['_assert_default_harness_memory']("
        "Path(sys.argv[2]), sys.argv[3] == 'True', sys.argv[4] == 'True'))"
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            command,
            str(Path(__file__).resolve()),
            str(tmp_path),
            str(asynchronous),
            str(runtime_wrapper),
            str(Path(looplet.__file__).resolve()),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


async def _assert_default_harness_memory(tmp_path, asynchronous, runtime_wrapper):
    import tracemalloc

    from looplet import (
        AgentPreset,
        AgentRuntime,
        DefaultState,
        LoopConfig,
        RunResult,
        async_composable_loop,
        composable_loop,
        tools_from,
    )
    from looplet.testing import AsyncMockLLMBackend

    def source(number: int):
        return {"payload": f"{number}:" + "x" * 262144}

    responses = [json.dumps({"tool": "source", "args": {"number": number}}) for number in range(32)]
    responses.append(json.dumps({"tool": "done", "args": {"summary": "ok"}}))
    backend = (AsyncMockLLMBackend if asynchronous else MockLLMBackend)(responses)
    tools = tools_from([source], include_done=True, done_parameters={"summary": "Outcome"})
    state = DefaultState(max_steps=33)
    arguments = dict(
        llm=backend,
        tools=tools,
        state=state,
        config=LoopConfig(run_dir=str(tmp_path), max_steps=33, use_native_tools=False),
    )
    tracemalloc.start()
    try:
        if runtime_wrapper:
            runtime = AgentRuntime(
                AgentPreset(tools=tools, state=state, config=arguments["config"], hooks=[])
            )
            result = await runtime.run_async(backend) if asynchronous else runtime.run(backend)
        elif asynchronous:
            async for _step in async_composable_loop(**arguments):
                pass
        else:
            for _step in composable_loop(**arguments):
                pass
        if not runtime_wrapper:
            result = RunResult.from_state(state)
        retained, peak = tracemalloc.get_traced_memory()
        allocation_details = (
            [
                (str(item.traceback), item.size, item.count)
                for item in tracemalloc.take_snapshot().statistics("lineno")[:20]
            ]
            if retained >= 4_000_000 or peak >= 8_000_000
            else []
        )
    finally:
        tracemalloc.stop()

    assert state.run_status == "completed"
    assert state.step_count == 33
    assert retained < 4_000_000, allocation_details
    assert peak < 8_000_000, allocation_details
    assert state.steps[0].tool_result.data == source(0)
    assert state.steps[-2].tool_result.data == source(31)
    state.steps.clear()
    assert len(result.steps) == 33
    assert result.steps[0].tool_result.data == source(0)
    assert result.steps[-2].tool_result.data == source(31)


@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("data", ["large output " * 1000, list(range(100)), None])
def test_saved_trajectory_preserves_complete_tool_evidence(tmp_path, terminal, data):
    from types import SimpleNamespace

    sink = ProvenanceSink(dir=tmp_path)
    recorder = sink.trajectory_hook()
    call = ToolCall(
        tool="done" if terminal else "read_source",
        args={"payload": "complete argument " * 1000},
        call_id="provider-call-id",
        metadata={"nested": {"origin": "original"}},
    )
    result = ToolResult(
        tool=call.tool,
        args_summary="bounded argument summary",
        data=data,
        result_key="sha256:original-result",
        call_id=call.call_id,
        metadata={"nested": {"origin": "original"}},
    )
    state = SimpleNamespace(
        steps=[Step(1, call, result, metadata={"nested": {"origin": "original"}})],
        task={},
        _stop_reason="done",
    )
    expected_args = dict(call.args)
    full_step = state.steps[0].to_full_dict()
    assert full_step["tool_result"]["data"] == data
    assert full_step["tool_result"]["call_id"] == "provider-call-id"
    recorder.pre_loop(state, None, None)
    recorder.pre_prompt(state, None, None, 1)
    if not terminal:
        recorder.post_dispatch(state, None, call, result, 1)
    recorder.on_loop_end(state, None, None, None)
    call.args["payload"] = "changed after capture"
    result.data = "changed after capture"
    call.metadata["nested"]["origin"] = "changed after capture"
    result.metadata["nested"]["origin"] = "changed after capture"
    state.steps[0].metadata["nested"]["origin"] = "changed after capture"
    sink.flush()

    trajectory = json.loads((tmp_path / "trajectory.json").read_text())
    step_file = json.loads((tmp_path / "steps/step_01.json").read_text())
    for saved in (trajectory["steps"][0], step_file):
        assert saved["tool_call"]["args"] == expected_args
        assert saved["tool_call"]["call_id"] == "provider-call-id"
        assert saved["tool_result"]["data"] == data
        assert saved["tool_result"]["call_id"] == "provider-call-id"
        assert saved["tool_result"]["result_key"] == "sha256:original-result"
        assert saved["tool_call"]["metadata"]["nested"]["origin"] == "original"
        assert saved["tool_result"]["metadata"]["nested"]["origin"] == "original"
        assert saved["metadata"]["nested"]["origin"] == "original"


def test_complete_tool_evidence_honors_saved_redaction(tmp_path):
    from types import SimpleNamespace

    sink = ProvenanceSink(dir=tmp_path, redact=lambda text: text.replace("PRIVATE", "hidden"))
    recorder = sink.trajectory_hook()
    call = ToolCall(tool="source", args={"input": "PRIVATE"})
    result = ToolResult(tool="source", args_summary="source", data="visible " * 1000 + "PRIVATE")
    state = SimpleNamespace(steps=[Step(1, call, result)], task={}, _stop_reason="done")
    recorder.post_dispatch(state, None, call, result, 1)
    recorder.on_loop_end(state, None, None, None)
    sink.flush()
    assert recorder.trajectory.steps[0].tool_result["data"] == result.data
    for path in (tmp_path / "trajectory.json", tmp_path / "steps/step_01.json"):
        assert "PRIVATE" not in path.read_text()
        assert "hidden" in path.read_text()


@pytest.mark.parametrize("operation", ["set_conversation_input", "apply_context_compaction"])
@pytest.mark.parametrize(
    "kind", ["thinking", "redacted_thinking", "reasoning", "provider_extension"]
)
def test_upstream_redaction_rejects_altered_opaque_blocks(operation, kind):
    from types import SimpleNamespace

    from looplet._backend_contract import TerminalLLMError
    from looplet.conversation import ContentBlock, Conversation, Message, MessageRole

    inputs = []
    backend = SimpleNamespace(
        set_conversation_input=inputs.append,
        apply_context_compaction=inputs.append,
    )
    recorder = RecordingLLMBackend(backend, redact=lambda text: text.replace("SENSITIVE", "hidden"))
    conversation = Conversation(
        [
            Message(
                role=MessageRole.ASSISTANT,
                content=[
                    ContentBlock(
                        kind=kind,
                        data={"thinking": "SENSITIVE evidence", "signature": "opaque-signature"},
                    )
                ],
            )
        ]
    )
    payload = {"conversation": conversation.serialize(), "prompt": "Task"}
    original = json.loads(json.dumps(payload))
    with pytest.raises(TerminalLLMError, match="opaque provider state"):
        getattr(recorder, operation)(payload)
    assert payload == original
    assert inputs == []
    assert recorder.calls == []


@pytest.mark.parametrize("method", ["generate", "generate_with_tools", "stream"])
@pytest.mark.parametrize("nested", [False, True])
async def test_async_recording_restores_call_owned_conversation_after_intent(
    tmp_path, monkeypatch, method, nested
):
    from threading import Barrier

    from looplet.provenance import load_model_attempts

    class Backend:
        def set_conversation_input(self, snapshot):
            self.snapshot = snapshot

        async def generate(self, prompt, **kwargs):
            return self.snapshot["prompt"]

        async def generate_with_tools(self, prompt, **kwargs):
            return [{"type": "text", "text": self.snapshot["prompt"]}]

        async def stream(self, prompt, **kwargs):
            yield self.snapshot["prompt"]

    backend = Backend()
    inner = AsyncRecordingLLMBackend(backend) if nested else backend
    recorder = AsyncRecordingLLMBackend(inner, attempt_directory=tmp_path / "model-attempts")
    barrier = Barrier(2)
    original_begin = recorder._begin_attempt

    def begin(**kwargs):
        attempt = original_begin(**kwargs)
        barrier.wait(timeout=5)
        return attempt

    monkeypatch.setattr(recorder, "_begin_attempt", begin)

    async def invoke(label):
        recorder.set_conversation_input({"prompt": label, "conversation": {"messages": []}})
        if method == "stream":
            return "".join([chunk async for chunk in recorder.stream(label)])
        options = {"tools": []} if method == "generate_with_tools" else {}
        response = await getattr(recorder, method)(label, **options)
        return response[0]["text"] if method == "generate_with_tools" else response

    assert await asyncio.gather(invoke("first"), invoke("second")) == ["first", "second"]
    attempts = load_model_attempts(tmp_path)
    assert len(attempts) == 2
    for attempt in attempts:
        request = attempt["intent"]["request"]
        response = attempt["outcome"]["capture"]["response"]
        assert (response[0]["text"] if method == "generate_with_tools" else response) == request[
            "conversation_input"
        ]["prompt"]


@pytest.mark.parametrize("clear", [False, True])
async def test_recording_distinguishes_unbound_conversation_from_explicit_clear(clear):
    class Backend:
        snapshot = {"prompt": "host-selected"}

        def set_conversation_input(self, snapshot):
            self.snapshot = snapshot

        async def generate(self, prompt, **kwargs):
            return self.snapshot["prompt"] if self.snapshot is not None else prompt

    backend = Backend()
    recorder = AsyncRecordingLLMBackend(backend)
    if clear:
        recorder.set_conversation_input(None)
        backend.set_conversation_input({"prompt": "other-call"})
    assert await recorder.generate("current-call") == ("current-call" if clear else "host-selected")


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_nested_recorders_redact_typed_context_and_compaction_handshake(asynchronous):
    from looplet import DefaultState, LoopConfig
    from looplet.assistant_turns import _AssistantTurns
    from looplet.conversation import ContentBlock, Conversation, Message, MessageRole

    inputs = []
    resets = []

    class Backend:
        conversation_mode = "stateful"

        def set_conversation_input(self, snapshot):
            inputs.append(snapshot)

        def apply_context_compaction(self, snapshot):
            resets.append(snapshot)
            return True

        def generate(self, prompt, **kwargs):
            assert "SENSITIVE" not in prompt
            return "SENSITIVE response"

    class AsyncBackend(Backend):
        async def generate(self, prompt, **kwargs):
            return super().generate(prompt, **kwargs)

    record = AsyncRecordingLLMBackend if asynchronous else RecordingLLMBackend
    inner = record(
        AsyncBackend() if asynchronous else Backend(),
        redact=lambda text: text.replace("SENSITIVE", "hidden"),
    )
    outer = record(inner, redact=lambda text: text.replace("SENSITIVE", "hidden"))
    turns = _AssistantTurns(DefaultState(), LoopConfig(max_model_calls=1))
    turns.begin_turn()
    turns.data["context_reset_required"] = True
    conversation = Conversation()
    conversation.append(
        Message(
            role=MessageRole.ASSISTANT,
            content=[
                ContentBlock(
                    kind="tool_use",
                    data={
                        "id": "real-call",
                        "name": "lookup",
                        "input": {"nested": ["SENSITIVE value"]},
                    },
                )
            ],
            metadata={"origin": "model"},
        )
    )
    conversation.append(
        Message(
            role=MessageRole.USER, content="SENSITIVE host feedback", metadata={"origin": "host"}
        )
    )
    backend = turns.wrap(outer)
    backend.prepare_conversation(conversation, "SENSITIVE task")
    response = backend.generate("SENSITIVE task")
    assert (await response if asynchronous else response) == "SENSITIVE response"
    assert "SENSITIVE" not in json.dumps(inputs + resets)
    assert "hidden value" in json.dumps(inputs + resets)
    assert "SENSITIVE" not in json.dumps(
        [call.to_dict() for recorder in (inner, outer) for call in recorder.calls]
    )
    assert "SENSITIVE" in json.dumps(conversation.serialize())
    inputs[0]["conversation"]["messages"].clear()
    assert resets[0]["conversation"]["messages"]
    assert len(conversation.messages) == 2
