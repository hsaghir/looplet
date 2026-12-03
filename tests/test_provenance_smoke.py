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


class TestRecordingLLMBackendSmoke:
    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("native", [False, True])
    async def test_structured_capture_is_complete_redacted_and_snapshotted(
        self, tmp_path, asynchronous, native
    ):
        response = [
            {"type": "thinking", "thinking": "private " * 100, "signature": "opaque"},
            {"type": "text", "text": "private " * 100},
        ]

        class Backend:
            last_stop_reason = "stop"
            last_usage = {"input_tokens": 0, "output_tokens": 5}
            last_response = {"id": "response-id", "content": response}

            def generate(self, prompt, **kwargs):
                return "private " * 100

            def generate_with_tools(self, prompt, **kwargs):
                return response

        class AsyncBackend(Backend):
            async def generate(self, prompt, **kwargs):
                return super().generate(prompt, **kwargs)

            async def generate_with_tools(self, prompt, **kwargs):
                return super().generate_with_tools(prompt, **kwargs)

        backend = AsyncBackend() if asynchronous else Backend()
        recorder_type = AsyncRecordingLLMBackend if asynchronous else RecordingLLMBackend
        recorder = recorder_type(
            backend, max_chars_per_call=100, redact=lambda text: text.replace("private", "scrubbed")
        )
        prompt = "private " * 100
        options = {"thinking": {"budget": 0, "enabled": False}}
        result = (
            recorder.generate_with_tools(prompt, tools=[], **options)
            if native
            else recorder.generate(prompt, **options)
        )
        if asynchronous:
            await result
        capture = recorder.calls[0].capture
        assert capture["schema"] == "looplet.model-call.v1"
        assert capture["request"]["prompt"] == prompt.replace("private", "scrubbed")
        assert capture["request"]["options"] == options
        assert len(recorder.calls[0].prompt) <= 100
        assert recorder.last_stop_reason == "stop"
        assert capture["usage"] == {"input_tokens": 0, "output_tokens": 5}
        assert capture["provider_response"]["content"][0]["signature"] == "opaque"
        response[0]["signature"] = "changed after capture"
        options["thinking"]["budget"] = 999
        assert capture["provider_response"]["content"][0]["signature"] == "opaque"
        assert capture["request"]["options"]["thinking"]["budget"] == 0
        recorder.save(tmp_path)
        saved = json.loads((tmp_path / "manifest.jsonl").read_text())
        assert saved["capture"] == capture
        assert "private" not in json.dumps(saved)

    def test_satisfies_llm_backend_protocol(self):
        rec = RecordingLLMBackend(MockLLMBackend(responses=["ok"]))
        assert isinstance(rec, LLMBackend)

    def test_records_prompt_and_response(self):
        rec = RecordingLLMBackend(MockLLMBackend(responses=["hi there"]))
        out = rec.generate("hello", system_prompt="sys", temperature=0.1, max_tokens=50)
        assert out == "hi there"
        assert len(rec.calls) == 1
        c = rec.calls[0]
        assert c.index == 0
        assert c.method == "generate"
        assert c.prompt == "hello"
        assert c.system_prompt == "sys"
        assert c.response == "hi there"
        assert c.temperature == 0.1
        assert c.max_tokens == 50
        assert c.duration_ms >= 0.0
        assert c.error is None

    def test_records_error_and_reraises(self):
        class BoomBackend:
            def generate(self, prompt, *, max_tokens=2000, system_prompt="", temperature=0.2):
                raise RuntimeError("boom")

        rec = RecordingLLMBackend(BoomBackend())
        with pytest.raises(RuntimeError):
            rec.generate("x")
        assert len(rec.calls) == 1
        assert rec.calls[0].error is not None
        assert "boom" in rec.calls[0].error

    def test_generate_with_tools_only_when_wrapped_supports_it(self):
        class TextBackend:
            def generate(self, prompt, **kwargs):
                return "ok"

        plain = TextBackend()
        rec = RecordingLLMBackend(plain)
        assert not hasattr(rec, "generate_with_tools")

        class NativeBackend:
            def generate(self, prompt, *, max_tokens=2000, system_prompt="", temperature=0.2):
                return ""

            def generate_with_tools(
                self, prompt, *, tools, max_tokens=2000, system_prompt="", temperature=0.2
            ):
                return [{"type": "tool_use", "id": "t1", "name": "search", "input": {}}]

        rec2 = RecordingLLMBackend(NativeBackend())
        assert hasattr(rec2, "generate_with_tools")
        blocks = rec2.generate_with_tools("q", tools=[{"name": "search"}])
        assert isinstance(blocks, list)
        assert rec2.calls[0].method == "generate_with_tools"
        assert rec2.calls[0].tools == [{"name": "search"}]

    def test_truncates_large_prompt(self):
        huge = "x" * 1000
        rec = RecordingLLMBackend(MockLLMBackend(responses=["ok"]), max_chars_per_call=100)
        rec.generate(huge)
        assert len(rec.calls[0].prompt) <= 100
        assert "truncated" in rec.calls[0].prompt

    def test_redact_callable_is_applied(self):
        rec = RecordingLLMBackend(
            MockLLMBackend(responses=["token=SECRET"]),
            redact=lambda s: s.replace("SECRET", "***"),
        )
        rec.generate("password=SECRET")
        assert "SECRET" not in rec.calls[0].prompt
        assert "SECRET" not in rec.calls[0].response
        assert "***" in rec.calls[0].prompt

    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("native", [False, True])
    async def test_errors_are_redacted_without_changing_the_raised_exception(
        self, tmp_path, asynchronous, native
    ):
        secret = 'private_"value"\\path'
        replacement = '[redacted "error"]\n'
        failure = RuntimeError(secret)

        class Backend:
            def generate(self, prompt, **kwargs):
                raise failure

            def generate_with_tools(self, prompt, **kwargs):
                raise failure

        class AsyncBackend(Backend):
            async def generate(self, prompt, **kwargs):
                return super().generate(prompt, **kwargs)

            async def generate_with_tools(self, prompt, **kwargs):
                return super().generate_with_tools(prompt, **kwargs)

        backend = AsyncBackend() if asynchronous else Backend()
        recorder_type = AsyncRecordingLLMBackend if asynchronous else RecordingLLMBackend
        recorder = recorder_type(backend, redact=lambda text: text.replace(secret, replacement))
        with pytest.raises(RuntimeError) as raised:
            if native:
                result = recorder.generate_with_tools("request", tools=[])
            else:
                result = recorder.generate("request")
            if asynchronous:
                await result

        assert raised.value is failure
        assert str(failure) == secret
        assert recorder.calls[0].error == "RuntimeError: " + replacement
        recorder.calls[0].metadata["private"] = secret
        recorder.save(tmp_path)
        manifest = json.loads((tmp_path / "manifest.jsonl").read_text())
        assert manifest["error"] == "RuntimeError: " + replacement
        assert manifest["metadata"] == {"private": replacement}
        assert secret not in (tmp_path / "call_00_response.txt").read_text()

    @pytest.mark.parametrize("asynchronous", [False, True])
    async def test_tool_schemas_are_redacted_only_in_the_recorded_copy(
        self, tmp_path, asynchronous
    ):
        secret = 'private_"schema"\\path'
        replacement = '[redacted "schema"]\n'
        schemas = [{"name": "lookup", "description": secret, "parameters": {secret: [secret]}}]
        original = json.dumps(schemas)

        class Backend:
            tools = None

            def generate(self, prompt, **kwargs):
                return ""

            def generate_with_tools(self, prompt, *, tools, **kwargs):
                self.tools = tools
                return []

        class AsyncBackend(Backend):
            async def generate(self, prompt, **kwargs):
                return super().generate(prompt, **kwargs)

            async def generate_with_tools(self, prompt, *, tools, **kwargs):
                return super().generate_with_tools(prompt, tools=tools, **kwargs)

        backend = AsyncBackend() if asynchronous else Backend()
        recorder_type = AsyncRecordingLLMBackend if asynchronous else RecordingLLMBackend
        recorder = recorder_type(backend, redact=lambda text: text.replace(secret, replacement))
        result = recorder.generate_with_tools("request", tools=schemas)
        if asynchronous:
            await result

        expected = [
            {
                "name": "lookup",
                "description": replacement,
                "parameters": {replacement: [replacement]},
            }
        ]
        assert backend.tools is schemas
        assert json.dumps(schemas) == original
        assert recorder.calls[0].tools == expected
        schemas[0]["description"] = "changed after capture"
        assert recorder.calls[0].tools == expected
        recorder.save(tmp_path)
        prompt = (tmp_path / "call_00_prompt.txt").read_text()
        assert json.loads(prompt.split("## TOOLS\n", 1)[1]) == expected

    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("redact_upstream", [False, True])
    def test_native_responses_are_redacted_without_mutating_live_blocks(
        self, tmp_path, asynchronous, redact_upstream
    ):
        secret = "customer.private@example.invalid"
        replacement = '[redacted "address"]\n'
        blocks = [
            {"type": "text", "text": f"Customer: {secret}"},
            {
                "type": "tool_use",
                "id": "tool-1",
                "name": "done",
                "input": {
                    "recipients": [secret, {secret: secret}],
                    "count": 2,
                    "enabled": True,
                    "absent": None,
                },
            },
        ]
        original = json.dumps(blocks)

        class Backend:
            prompt = ""

            def generate(self, prompt, **kwargs):
                return ""

            def generate_with_tools(self, prompt, **kwargs):
                self.prompt = prompt
                return blocks

        class AsyncBackend(Backend):
            async def generate(self, prompt, **kwargs):
                return super().generate(prompt, **kwargs)

            async def generate_with_tools(self, prompt, **kwargs):
                return super().generate_with_tools(prompt, **kwargs)

        backend = AsyncBackend() if asynchronous else Backend()
        recorder_type = AsyncRecordingLLMBackend if asynchronous else RecordingLLMBackend
        recorder = recorder_type(
            backend,
            redact=lambda text: text.replace(secret, replacement),
            redact_upstream=redact_upstream,
        )
        result = recorder.generate_with_tools(secret, tools=[])
        if asynchronous:
            result = asyncio.run(result)

        assert result is blocks
        assert json.dumps(result) == original
        assert backend.prompt == (replacement if redact_upstream else secret)
        captured = recorder.calls[0].response
        assert secret not in json.dumps(captured)
        assert captured[0] == {"type": "text", "text": f"Customer: {replacement}"}
        assert captured[1] == {
            "type": "tool_use",
            "id": "tool-1",
            "name": "done",
            "input": {
                "recipients": [replacement, {replacement: replacement}],
                "count": 2,
                "enabled": True,
                "absent": None,
            },
        }
        saved = recorder.save(tmp_path)
        response_text = (saved / "call_00_response.txt").read_text()
        assert secret not in response_text
        payload = response_text.split("## RESPONSE (content blocks)\n", 1)[1]
        assert json.loads(payload) == captured
        blocks[1]["input"]["recipients"][0] = "changed after capture"
        assert captured[1]["input"]["recipients"][0] == replacement

    def test_save_writes_files(self, tmp_path: Path):
        rec = RecordingLLMBackend(MockLLMBackend(responses=["r1", "r2"]))
        rec.generate("p1", system_prompt="sys")
        rec.generate("p2")
        trace_dir = tmp_path / "traces"
        trace_dir.mkdir()
        stale = trace_dir / "call_99_prompt.txt"
        unrelated = trace_dir / "call_notes_prompt.txt"
        stale.write_text("old")
        unrelated.write_text("keep")

        out = rec.save(trace_dir)

        assert (out / "call_00_prompt.txt").exists()
        assert (out / "call_00_response.txt").exists()
        assert (out / "call_01_prompt.txt").exists()
        assert (out / "manifest.jsonl").exists()
        assert not stale.exists()
        assert unrelated.read_text() == "keep"
        text = (out / "call_00_prompt.txt").read_text()
        assert "p1" in text and "sys" in text
        # manifest has one line per call
        lines = (out / "manifest.jsonl").read_text().strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[0])["index"] == 0


class TestTrajectoryRecorderSmoke:
    def test_recorded_tool_payloads_do_not_alias_live_values(self):
        from looplet import DefaultState, Step, ToolCall, ToolResult

        payload = {"rows": [1]}
        call = ToolCall(tool="append", args={"payload": {"value": 1}})
        result = ToolResult(tool="append", args_summary="one row", data=payload)
        state = DefaultState()
        state.steps.append(Step(number=1, tool_call=call, tool_result=result))
        recorder = TrajectoryRecorder()
        recorder.post_dispatch(state, None, call, result, 1)
        payload["rows"].append(2)
        call.args["payload"]["value"] = 2
        recorder.on_loop_end(state, None, None, None)
        recorded = recorder.trajectory.steps[0]
        assert recorded.tool_call["args"] == {"payload": {"value": 1}}
        assert recorded.tool_result["data"] == {"rows": [1]}

    def _make_step(self, n: int, tool: str = "search", data=None) -> Step:
        tc = ToolCall(tool=tool)
        tr = ToolResult(tool=tool, args_summary=f"n={n}", data=data or [], duration_ms=10.0)
        return Step(number=n, tool_call=tc, tool_result=tr)

    def test_captures_steps_and_termination(self):
        rec_llm = RecordingLLMBackend(MockLLMBackend(responses=["a"]))
        hook = TrajectoryRecorder(recording_llm=rec_llm, capture_context=True)

        class DummyState:
            def __init__(self):
                self.steps: list[Step] = []

        state = DummyState()
        hook.pre_loop(state, None, "ctx")
        hook.pre_prompt(state, None, "briefing #1", step_num=1)
        rec_llm.generate("p1")  # linked to step 1
        step1 = self._make_step(1, tool="search", data=[1, 2, 3])
        state.steps.append(step1)
        hook.post_dispatch(state, None, step1.tool_call, step1.tool_result, step_num=1)

        hook.pre_prompt(state, None, "briefing #2", step_num=2)
        step2 = self._make_step(2, tool="done")
        state.steps.append(step2)
        hook.post_dispatch(state, None, step2.tool_call, step2.tool_result, step_num=2)

        hook.on_loop_end(state, None, "ctx", rec_llm)

        traj = hook.trajectory
        assert len(traj.steps) == 2
        assert traj.steps[0].context_before == "briefing #1"
        assert traj.steps[0].llm_call_indices == [0]
        assert traj.termination_reason == "done"
        assert len(traj.llm_calls) == 1
        assert traj.ended_at is not None and traj.ended_at >= traj.started_at

    def test_preserves_multi_tool_turn_metadata(self):
        hook = TrajectoryRecorder()

        class DummyState:
            def __init__(self):
                self.steps: list[Step] = []

        state = DummyState()
        hook.pre_loop(state, None, None)
        turn = {
            "turn_id": "turn-1",
            "call_index": 1,
            "batch_size": 2,
            "dispatch_mode": "serial",
        }
        step = self._make_step(1, tool="search")
        step.metadata = {"turn": turn}
        state.steps.append(step)
        hook.post_dispatch(state, None, step.tool_call, step.tool_result, step_num=1)
        hook.on_loop_end(state, None, None, None)

        assert hook.trajectory.steps[0].metadata == {"turn": turn}
        assert hook.trajectory.to_dict()["steps"][0]["metadata"] == {"turn": turn}

    def test_persists_run_envelope_and_policy_decisions(self):
        hook = TrajectoryRecorder()

        class DummyState:
            def __init__(self):
                self.steps = []
                self.run_envelope = RunEnvelope(run_id="run-1", tenant_id="tenant-a")
                self.metadata = {"policy_decisions": [{"decision": "deny", "tool": "shell"}]}
                self._stop_reason = "done"

        state = DummyState()
        hook.pre_loop(state, None, None)
        hook.on_loop_end(state, None, None, None)

        metadata = hook.trajectory.to_dict()["metadata"]
        assert metadata["run_envelope"] == {"run_id": "run-1", "tenant_id": "tenant-a"}
        assert metadata["policy_decisions"] == [{"decision": "deny", "tool": "shell"}]

    def test_sweeps_missed_done_step(self):
        """Loop's done-handling path bypasses post_dispatch - on_loop_end
        must sweep state.steps to catch it."""
        hook = TrajectoryRecorder()

        class DummyState:
            def __init__(self):
                self.steps: list[Step] = []

        state = DummyState()
        hook.pre_loop(state, None, None)
        hook.pre_prompt(state, None, None, step_num=1)
        step1 = self._make_step(1, tool="search")
        state.steps.append(step1)
        hook.post_dispatch(state, None, step1.tool_call, step1.tool_result, step_num=1)
        # The `done` step is appended to state.steps but post_dispatch is
        # never called - simulate exactly that.
        step2 = self._make_step(2, tool="done")
        state.steps.append(step2)
        hook.on_loop_end(state, None, None, None)

        traj = hook.trajectory
        assert [s.step_num for s in traj.steps] == [1, 2]
        assert traj.steps[-1].tool_call["tool"] == "done"
        assert traj.termination_reason == "done"

    def test_custom_terminal_uses_authoritative_stop_reason(self):
        hook = TrajectoryRecorder()

        class DummyState:
            def __init__(self):
                self.steps = [self_step]
                self._stop_reason = "done"

        class DummyLog:
            def render(self):
                return "rendered judge evidence"

        self_step = self._make_step(1, tool="escalate")
        state = DummyState()
        hook.pre_loop(state, DummyLog(), None)
        hook.on_loop_end(state, DummyLog(), None, None)

        assert hook.trajectory.termination_reason == "done"
        assert hook.trajectory.session_log_text == "rendered judge evidence"
        assert hook.trajectory.to_dict()["session_log_text"] == "rendered judge evidence"

    def test_save_writes_trajectory_and_steps(self, tmp_path: Path):
        hook = TrajectoryRecorder()

        class DummyState:
            def __init__(self):
                self.steps: list[Step] = []

        state = DummyState()
        hook.pre_loop(state, None, None)
        hook.pre_prompt(state, None, "ctx", step_num=1)
        step = self._make_step(1, tool="done")
        state.steps.append(step)
        hook.post_dispatch(state, None, step.tool_call, step.tool_result, step_num=1)
        hook.on_loop_end(state, None, None, None)

        trace_dir = tmp_path / "traj"
        steps_dir = trace_dir / "steps"
        steps_dir.mkdir(parents=True)
        stale = steps_dir / "step_99.json"
        unrelated = steps_dir / "step_notes.json"
        stale_call = trace_dir / "call_99_prompt.txt"
        stale_manifest = trace_dir / "manifest.jsonl"
        stale.write_text("old")
        unrelated.write_text("keep")
        stale_call.write_text("old")
        stale_manifest.write_text('{"index":99}\n')

        out = hook.save(trace_dir)

        assert (out / "trajectory.json").exists()
        assert (out / "steps" / "step_01.json").exists()
        assert not stale.exists()
        assert not stale_call.exists()
        assert not stale_manifest.exists()
        assert unrelated.read_text() == "keep"
        doc = json.loads((out / "trajectory.json").read_text())
        assert doc["step_count"] == 1
        assert doc["termination_reason"] == "done"

    @pytest.mark.parametrize(
        "secret", ["plain-secret", 'secret_"quoted"\\path', "secret_\u00e9\u2028"]
    )
    def test_save_redacts_structured_strings_without_changing_live_data(self, tmp_path, secret):
        replacement = 'redacted "value"\\path\n'
        hook = TrajectoryRecorder(redact=lambda text: text.replace(secret, replacement))
        payload = {secret: [secret, Path(secret), (secret,), 2, True, None]}
        hook.trajectory.metadata["payload"] = payload
        record = StepRecord(
            step_num=1,
            timestamp=0.0,
            duration_ms=0.0,
            pretty=secret,
            tool_call={"args": payload},
            tool_result={"data": payload},
            context_before=secret,
            metadata={"value": secret},
        )
        hook.trajectory.steps.append(record)

        hook.save(tmp_path)

        expected = {replacement: [replacement, replacement, [replacement], 2, True, None]}
        document = json.loads((tmp_path / "trajectory.json").read_text())
        saved_step = json.loads((tmp_path / "steps" / "step_01.json").read_text())
        assert document["metadata"]["payload"] == expected
        assert document["steps"][0] == saved_step
        assert saved_step["tool_call"]["args"] == expected
        assert saved_step["tool_result"]["data"] == expected
        assert saved_step["pretty"] == saved_step["context_before"] == replacement
        assert saved_step["metadata"] == {"value": replacement}
        assert hook.trajectory.metadata["payload"] is payload
        assert payload == {secret: [secret, Path(secret), (secret,), 2, True, None]}
        assert record.pretty == record.context_before == secret

    def test_metadata_set_after_post_dispatch_lands_in_trajectory(self):
        """Regression: hooks downstream of TrajectoryRecorder may mutate
        ``tool_call.metadata`` / ``tool_result.metadata`` in their own
        ``post_dispatch``. The recorder must reflect those final values
        even when it ran first in the chain."""
        hook = TrajectoryRecorder()

        class DummyState:
            def __init__(self):
                self.steps: list[Step] = []

        state = DummyState()
        hook.pre_loop(state, None, None)
        hook.pre_prompt(state, None, None, step_num=1)
        step = self._make_step(1, tool="search", data=[1])
        state.steps.append(step)
        # Recorder snapshots first (metadata empty at this point)
        hook.post_dispatch(state, None, step.tool_call, step.tool_result, step_num=1)
        # Downstream hook tags the same Step's metadata after recorder
        step.tool_call.metadata["audit_tag"] = "ok"
        step.tool_result.metadata["scrubbed"] = True
        # Loop ends - recorder should refresh metadata from live state.steps
        hook.on_loop_end(state, None, None, None)

        sr = hook.trajectory.steps[0]
        assert sr.tool_call.get("metadata") == {"audit_tag": "ok"}
        assert sr.tool_result.get("metadata") == {"scrubbed": True}


class TestProvenanceSinkSmoke:
    @pytest.mark.parametrize("native", [False, True])
    @pytest.mark.parametrize("hook_first", [False, True])
    @pytest.mark.parametrize("async_run", [False, True])
    @pytest.mark.parametrize("replay_max_steps", [None, 1, 3])
    async def test_setup_order_preserves_replayable_model_evidence(
        self, tmp_path, hook_first, async_run, native, replay_max_steps
    ):
        from looplet import LoopConfig, async_composable_loop, composable_loop, tool, tools_from
        from looplet.provenance import async_replay_loop, replay_loop
        from looplet.testing import AsyncMockLLMBackend

        effects = []

        @tool
        def echo(*, value: int) -> dict:
            effects.append(value)
            return {"value": value, "execution": len(effects)}

        tools = tools_from([echo], include_done=True, done_parameters={"summary": "Summary"})
        responses = [
            '{"tool": "echo", "args": {"value": 7}}',
            '{"tool": "done", "args": {"summary": "ok"}}',
        ]
        backend = (AsyncMockLLMBackend if async_run else MockLLMBackend)(responses=responses)
        if native:
            blocks = iter(
                [
                    [{"type": "tool_use", "id": "echo-1", "name": "echo", "input": {"value": 7}}],
                    [
                        {
                            "type": "tool_use",
                            "id": "done-1",
                            "name": "done",
                            "input": {"summary": "ok"},
                        }
                    ],
                ]
            )

            def generate_with_tools(prompt, **kwargs):
                return next(blocks)

            async def async_generate_with_tools(prompt, **kwargs):
                return generate_with_tools(prompt, **kwargs)

            backend.generate_with_tools = (
                async_generate_with_tools if async_run else generate_with_tools
            )
        sink = ProvenanceSink(
            tmp_path / "run", redact=lambda text: text.replace("SENSITIVE", "[redacted]")
        )
        hook = sink.trajectory_hook() if hook_first else None
        llm = sink.wrap_llm(backend)
        hook = hook if hook is not None else sink.trajectory_hook()
        kwargs = {
            "llm": llm,
            "tools": tools,
            "hooks": [hook],
            "task": {"goal": "echo SENSITIVE"},
            "config": LoopConfig(max_steps=3, use_native_tools=native),
        }
        if async_run:
            steps = [step async for step in async_composable_loop(**kwargs)]
        else:
            steps = list(composable_loop(**kwargs))
        output = sink.flush()

        assert sink.trajectory_hook() is hook
        assert len(hook.trajectory.llm_calls) == 2
        assert hook.trajectory.steps[0].llm_call_indices == [0]
        assert len((output / "manifest.jsonl").read_text().split("\n")) == 3
        assert all("SENSITIVE" not in path.read_text() for path in output.glob("*.txt"))
        original = {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}
        replay_sink = ProvenanceSink(tmp_path / "replayed")
        replay_arguments = {
            "tools": tools,
            "recording_sink": replay_sink,
            "hooks": [replay_sink.trajectory_hook()],
            "max_steps": replay_max_steps,
        }
        configuration = LoopConfig(max_steps=9, use_native_tools=native)
        if replay_max_steps is not None:
            replay_arguments["config"] = configuration
        if async_run:
            replayed = [step async for step in async_replay_loop(output, **replay_arguments)]
        else:
            replayed = list(replay_loop(output, **replay_arguments))
        replay_output = replay_sink.flush()
        expected_steps = 1 if replay_max_steps == 1 else 2
        assert [step.tool_call.tool for step in replayed] == [
            step.tool_call.tool for step in steps[:expected_steps]
        ]
        assert replayed[0].tool_result.data == {"value": 7, "execution": 2}
        assert configuration.max_steps == 9
        assert len(replay_sink.trajectory_hook().trajectory.steps) == expected_steps
        assert len(replay_sink.trajectory_hook().trajectory.llm_calls) == expected_steps
        assert (replay_output / "manifest.jsonl").is_file()
        assert {path: path.read_bytes() for path in output.rglob("*") if path.is_file()} == original
        assert effects == [7, 7]

    @pytest.mark.parametrize("max_steps", [0, -1, True, 1.5])
    def test_replay_rejects_invalid_explicit_budget(self, tmp_path, max_steps):
        from looplet.provenance import replay_loop

        with pytest.raises(ValueError, match="max_steps must be a positive integer"):
            list(replay_loop(tmp_path / "missing", tools=None, max_steps=max_steps))

    @pytest.mark.parametrize("async_run", [False, True])
    async def test_hook_first_failed_call_is_saved(self, tmp_path, async_run):
        from looplet.provenance import _load_trace_calls

        class Backend:
            def generate(self, prompt, **kwargs):
                raise RuntimeError("provider unavailable")

        class AsyncBackend(Backend):
            async def generate(self, prompt, **kwargs):
                return super().generate(prompt, **kwargs)

        sink = ProvenanceSink(tmp_path)
        hook = sink.trajectory_hook()
        llm = sink.wrap_llm(AsyncBackend() if async_run else Backend())
        hook.pre_prompt(None, None, None, step_num=1)
        with pytest.raises(RuntimeError, match="provider unavailable"):
            if async_run:
                await llm.generate("request")
            else:
                llm.generate("request")
        hook.on_loop_end(None, None, None, llm)
        sink.flush()

        assert len(hook.trajectory.llm_calls) == 1
        assert _load_trace_calls(tmp_path)[0]["error"] == "RuntimeError: provider unavailable"

    def test_rebinding_before_run_and_reset_keep_the_current_capture(self, tmp_path):
        from looplet.provenance import _load_trace_calls

        sink = ProvenanceSink(tmp_path, overwrite=True, metadata={"parent_run_id": "parent"})
        first_hook = sink.trajectory_hook()
        sink.wrap_llm(MockLLMBackend(responses=["unused"]))
        llm = sink.wrap_llm(MockLLMBackend(responses=["first", "second", "fresh"]))
        llm.generate("first")
        llm.generate("second")
        first_hook.on_loop_end(None, None, None, llm)
        sink.flush()
        assert len(_load_trace_calls(tmp_path)) == 2

        sink.reset()
        second_hook = sink.trajectory_hook()
        assert second_hook is not first_hook
        assert second_hook.trajectory.metadata == {"parent_run_id": "parent"}
        second_hook.pre_prompt(None, None, None, step_num=1)
        llm.generate("fresh")
        second_hook.on_loop_end(None, None, None, llm)
        sink.flush()
        sink.flush()

        assert len(second_hook.trajectory.llm_calls) == 1
        assert _load_trace_calls(tmp_path)[0]["response"] == "fresh"
        assert not (tmp_path / "call_01_response.txt").exists()

    @pytest.mark.parametrize(
        "filename", ["trajectory.json", "manifest.jsonl", "call_00_response.txt"]
    )
    def test_existing_evidence_requires_explicit_overwrite(self, tmp_path, filename):
        evidence = tmp_path / filename
        evidence.write_text("original evidence")

        with pytest.raises(FileExistsError, match="overwrite=True"):
            ProvenanceSink(tmp_path)

        assert evidence.read_text() == "original evidence"

    def test_flush_rechecks_destination_and_preserves_the_first_run(self, tmp_path):
        first = ProvenanceSink(tmp_path)
        second = ProvenanceSink(tmp_path)
        first.trajectory_hook()
        first.flush()
        original = (tmp_path / "trajectory.json").read_bytes()
        second.trajectory_hook()

        with pytest.raises(FileExistsError, match="Trace already exists"):
            second.flush()

        assert (tmp_path / "trajectory.json").read_bytes() == original

    def test_default_directory_is_unique_across_sinks_and_resets(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        sink = ProvenanceSink()
        first_id = sink.trajectory_hook().trajectory.run_id
        first = sink.flush()
        assert sink.flush() == first
        sink.reset()
        second_id = sink.trajectory_hook().trajectory.run_id
        second = sink.flush()
        other = ProvenanceSink()
        other.trajectory_hook()
        third = other.flush()

        assert len({first, second, third}) == 3
        assert json.loads((first / "trajectory.json").read_text())["run_id"] == first_id
        assert json.loads((second / "trajectory.json").read_text())["run_id"] == second_id

    def test_wrap_llm_and_flush(self, tmp_path: Path):
        sink = ProvenanceSink(dir=tmp_path / "run")
        llm = sink.wrap_llm(MockLLMBackend(responses=["r1"]))
        assert isinstance(llm, RecordingLLMBackend)
        hook = sink.trajectory_hook()
        assert isinstance(hook, TrajectoryRecorder)

        class DummyState:
            def __init__(self):
                self.steps: list[Step] = []

        state = DummyState()
        hook.pre_loop(state, None, None)
        hook.pre_prompt(state, None, "ctx", step_num=1)
        llm.generate("hi")
        tc = ToolCall(tool="done")
        tr = ToolResult(tool="done", args_summary="", data=None)
        step = Step(number=1, tool_call=tc, tool_result=tr)
        state.steps.append(step)
        hook.post_dispatch(state, None, tc, tr, step_num=1)
        hook.on_loop_end(state, None, None, llm)

        out = sink.flush()
        assert (out / "trajectory.json").exists()
        assert (out / "call_00_prompt.txt").exists()

    def test_seeds_trajectory_metadata(self, tmp_path: Path):
        metadata = {"parent_run_id": "parent-123"}
        sink = ProvenanceSink(dir=tmp_path / "run", metadata=metadata)
        metadata["parent_run_id"] = "changed"

        hook = sink.trajectory_hook()

        assert hook.trajectory.metadata == {"parent_run_id": "parent-123"}

    def test_wrap_llm_detects_async(self):
        sink = ProvenanceSink(dir=Path("/tmp/does-not-matter"))


class TestDataclassSmoke:
    def test_trajectory_new_field_preserves_legacy_positional_metadata(self):
        metadata = {"legacy": True}
        trajectory = Trajectory("run", 1.0, None, {}, [], [], [], "done", metadata)
        assert trajectory.metadata is metadata
        assert trajectory.session_log_text == ""

    def test_llm_call_metadata_defaults_empty(self):
        c = LLMCall(
            index=0,
            timestamp=1.0,
            duration_ms=5.0,
            method="generate",
            prompt="p",
            system_prompt="",
            response="r",
        )
        assert c.metadata == {}

    def test_step_record_metadata_defaults_empty(self):
        s = StepRecord(
            step_num=1,
            timestamp=1.0,
            duration_ms=2.0,
            pretty="#1 ✓",
            tool_call={"tool": "x"},
            tool_result={"tool": "x"},
        )
        assert s.metadata == {}

    def test_metadata_round_trips_through_json(self):
        c = LLMCall(
            index=0,
            timestamp=1.0,
            duration_ms=5.0,
            method="generate",
            prompt="p",
            system_prompt="",
            response="r",
        )
        s = StepRecord(
            step_num=1,
            timestamp=1.0,
            duration_ms=2.0,
            pretty="#1 ✓",
            tool_call={"tool": "x"},
            tool_result={"tool": "x"},
        )

        c.metadata["claim_id"] = "claim-1"
        s.metadata["ledger_node_id"] = "node-1"

        assert json.loads(json.dumps(c.to_dict()))["metadata"] == {"claim_id": "claim-1"}
        assert json.loads(json.dumps(s.to_dict()))["metadata"] == {"ledger_node_id": "node-1"}

    def test_metadata_fields_appear_in_to_dict_output(self):
        c = LLMCall(
            index=0,
            timestamp=1.0,
            duration_ms=5.0,
            method="generate",
            prompt="p",
            system_prompt="",
            response="r",
        )
        s = StepRecord(
            step_num=1,
            timestamp=1.0,
            duration_ms=2.0,
            pretty="#1 ✓",
            tool_call={"tool": "x"},
            tool_result={"tool": "x"},
        )

        assert "metadata" in c.to_dict()
        assert "metadata" in s.to_dict()

    def test_llm_call_to_dict(self):
        c = LLMCall(
            index=0,
            timestamp=1.0,
            duration_ms=5.0,
            method="generate",
            prompt="p",
            system_prompt="",
            response="r",
        )
        d = c.to_dict()
        assert d["index"] == 0
        assert d["method"] == "generate"
        assert d["prompt_chars"] == 1
        assert d["response_chars"] == 1

    def test_step_record_to_dict(self):
        s = StepRecord(
            step_num=1,
            timestamp=1.0,
            duration_ms=2.0,
            pretty="#1 ✓",
            tool_call={"tool": "x"},
            tool_result={"tool": "x"},
        )
        assert s.to_dict()["step_num"] == 1

    def test_trajectory_to_dict_empty(self):
        t = Trajectory(run_id="abc", started_at=0.0)
        d = t.to_dict()
        assert d["run_id"] == "abc"
        assert d["step_count"] == 0

    def test_trajectory_task_and_auto_save_on_loop_end(self, tmp_path):
        class FakeState:
            task = {"description": "hello"}
            steps = []

        rec = TrajectoryRecorder(output_dir=tmp_path)
        rec.pre_loop(FakeState(), None, None)
        assert rec.trajectory.task == {"description": "hello"}
        assert rec.trajectory.to_dict()["task"] == {"description": "hello"}
        rec.on_loop_end(None, None, None, None)
        data = json.loads((tmp_path / "trajectory.json").read_text())
        assert "run_id" in data

    def test_step_record_to_dict_matches_step_keys(self):
        sr = StepRecord(
            step_num=1,
            timestamp=0,
            duration_ms=0,
            pretty="",
            tool_call={"tool": "x"},
            tool_result={"tool": "x"},
        )
        assert {"tool_call", "tool_result"} <= set(sr.to_dict().keys())
