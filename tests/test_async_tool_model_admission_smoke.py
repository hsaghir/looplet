"""Nested tool-model admission, bridge, and off-loop persistence tests."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from functools import wraps
from threading import Event

import pytest

from looplet import (
    AssistantTurnDecision,
    BaseToolRegistry,
    DefaultState,
    LoopConfig,
    RunStatus,
    ToolSpec,
    register_done_tool,
    run_result_async,
)
from looplet.async_loop import async_composable_loop
from looplet.testing import AsyncMockLLMBackend
from looplet.types import ToolContext

pytestmark = [pytest.mark.smoke, pytest.mark.asyncio]


@pytest.mark.parametrize("backend_kind", ["future", "coroutine"])
async def test_sync_model_bridge_refuses_owner_loop_wait(monkeypatch, backend_kind):
    from looplet.async_loop import _SyncBridgeLLM

    owner_loop = asyncio.get_running_loop()

    async def nested_response():
        return "nested summary"

    if backend_kind == "coroutine":
        response = nested_response()
    else:
        response = owner_loop.create_future()
        response.set_result("nested summary")

    class Backend:
        def generate(self, prompt, **kwargs):
            return response

    def refuse_owner_loop_schedule(coroutine, loop):
        coroutine.close()
        raise AssertionError("Synchronous bridge scheduled work onto its owner loop")

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", refuse_owner_loop_schedule)
    with pytest.raises(RuntimeError, match=r"ctx\.async_llm"):
        _SyncBridgeLLM(Backend(), loop=owner_loop).generate("Summarize")
    if asyncio.iscoroutine(response):
        assert response.cr_frame is None


async def test_sync_model_bridge_preserves_sync_backend_on_owner_loop():
    from looplet.async_loop import _SyncBridgeLLM
    from looplet.testing import MockLLMBackend

    backend = MockLLMBackend(["nested summary"])
    bridge = _SyncBridgeLLM(backend, loop=asyncio.get_running_loop())
    assert bridge.generate("Summarize") == "nested summary"
    assert backend.calls == 1


@pytest.mark.parametrize("native", [False, True])
async def test_async_tool_sync_model_access_fails_without_deadlock(tmp_path, native):
    from looplet import tools_from

    async def summarize(ctx: ToolContext):
        return {"summary": ctx.llm.generate("Summarize")}

    backend = AsyncMockLLMBackend(
        ['{"tool":"summarize","args":{}}', '{"tool":"done","args":{"summary":"ok"}}']
    )
    result = await run_result_async(
        backend,
        tools=tools_from([summarize], include_done=True, done_parameters={"summary": "Outcome"}),
        config=LoopConfig(
            max_steps=2,
            max_model_calls=3,
            use_native_tools=native,
            run_dir=str(tmp_path),
        ),
    )
    assert result.completed
    assert backend.calls == 2
    assert len(result.steps) == 2
    assert "ctx.async_llm" in result.steps[0].tool_result.error
    assert result.steps[1].tool_call.tool == "done"


class _NestedResponseBackend(AsyncMockLLMBackend):
    def __init__(self, responses, nested_response):
        super().__init__(responses, cycle=False)
        self.nested_response = nested_response

    @wraps(AsyncMockLLMBackend.generate)
    async def generate(self, prompt, **kwargs):
        if prompt.startswith("nested "):
            self.calls += 1
            return await self.nested_response(prompt)
        return await super().generate(prompt, **kwargs)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("model_limit", [None, 4])
@pytest.mark.parametrize("access", ["async", "bridge"])
@pytest.mark.parametrize("cancel_host", [False, True])
async def test_detached_helper_requests_settle_before_runtime_returns(
    tmp_path, native, model_limit, access, cancel_host
):
    from looplet import AgentPreset, AgentRuntime, MemoryRunStore, tools_from

    entered = asyncio.Event()
    released = asyncio.Event()
    tool_released = asyncio.Event()
    cancelled = asyncio.Event()
    active = []
    effects = []
    children = []

    async def nested_response(prompt):
        active.append(prompt)
        entered.set()
        try:
            await released.wait()
            return "nested answer"
        except asyncio.CancelledError:
            cancelled.set()
            raise
        finally:
            active.remove(prompt)

    async def helper(ctx: ToolContext):
        async def request():
            answer = (
                await ctx.async_llm.generate("nested blocked")
                if access == "async"
                else await asyncio.to_thread(ctx.llm.generate, "nested blocked")
            )
            effects.append(answer)

        children.append(asyncio.create_task(request()))
        await entered.wait()
        if cancel_host:
            await tool_released.wait()
        return {"scheduled": True}

    backend = _NestedResponseBackend(
        ['{"tool":"helper","args":{}}', '{"tool":"done","args":{"summary":"ok"}}'],
        nested_response,
    )
    preset = AgentPreset(
        tools=tools_from([helper], include_done=True),
        state=DefaultState(max_steps=2),
        hooks=[],
        config=LoopConfig(
            max_steps=2,
            max_model_calls=model_limit,
            use_native_tools=native,
            harness_profile="minimal",
            run_dir=str(tmp_path),
        ),
    )
    runtime = AgentRuntime(preset, store=MemoryRunStore())
    pending = asyncio.create_task(runtime.run_async(backend))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        if cancel_host:
            pending.cancel("host interruption")
            with pytest.raises(asyncio.CancelledError) as caught:
                await pending
            assert caught.value.args == ("host interruption",)
        else:
            result = await asyncio.wait_for(asyncio.shield(pending), timeout=5)
            assert result.completed or (
                native and model_limit == 4 and result.termination_reason == "unsupported_context"
            )
        assert not runtime._active_tokens
        assert active == []
        assert cancelled.is_set()
        released.set()
        await asyncio.wait_for(asyncio.gather(*children, return_exceptions=True), timeout=5)
        assert effects == []
    finally:
        released.set()
        tool_released.set()
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        for child in children:
            if not child.done():
                child.cancel()
        await asyncio.gather(*children, return_exceptions=True)
        runtime.close()


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("model_limit", [None, 4])
@pytest.mark.parametrize("access", ["async", "bridge"])
async def test_retained_tool_model_access_refuses_requests_after_run_returns(
    tmp_path, native, model_limit, access
):
    from looplet import AgentPreset, AgentRuntime, MemoryRunStore, tools_from

    retained = []
    requests = []

    async def nested_response(prompt):
        requests.append(prompt)
        return "late answer"

    async def helper(ctx: ToolContext):
        retained.append(ctx)
        return {"saved": True}

    backend = _NestedResponseBackend(
        ['{"tool":"helper","args":{}}', '{"tool":"done","args":{"summary":"ok"}}'],
        nested_response,
    )
    preset = AgentPreset(
        tools=tools_from([helper], include_done=True),
        state=DefaultState(max_steps=2),
        hooks=[],
        config=LoopConfig(
            max_steps=2,
            max_model_calls=model_limit,
            use_native_tools=native,
            harness_profile="minimal",
            run_dir=str(tmp_path),
        ),
    )
    runtime = AgentRuntime(preset, store=MemoryRunStore())
    try:
        result = await runtime.run_async(backend)
        assert result.completed and not runtime._active_tokens
        before = backend.calls
        with pytest.raises(asyncio.CancelledError):
            if access == "async":
                await retained[0].async_llm.generate("nested late")
            else:
                await asyncio.to_thread(retained[0].llm.generate, "nested late")
        assert requests == []
        assert backend.calls == before
    finally:
        runtime.close()


@pytest.mark.parametrize("method", ["generate", "generate_with_tools"])
async def test_async_helper_proxy_preserves_method_signature_and_result(method):
    import inspect

    from looplet.async_loop import _AsyncBridgeLLM, _NestedModelRequests

    requests = _NestedModelRequests(asyncio.get_running_loop())
    calls = []

    class Backend:
        supports_stateless_text_generation = True

        async def generate(self, prompt, *, max_tokens=2000):
            calls.append((prompt, max_tokens))
            return "owned result"

        async def generate_with_tools(self, prompt, *, tools, max_tokens=2000):
            calls.append((prompt, max_tokens, tools))
            return [{"type": "text", "text": "owned result"}]

    backend = Backend()
    proxy = _AsyncBridgeLLM(backend, requests)
    original = getattr(backend, method)
    wrapped = getattr(proxy, method)
    assert inspect.signature(wrapped) == inspect.signature(original)
    assert inspect.iscoroutinefunction(wrapped)
    assert proxy.supports_stateless_text_generation is True
    arguments = {"max_tokens": 17, **({"tools": []} if method == "generate_with_tools" else {})}
    try:
        result = await wrapped("nested signature", **arguments)
        assert result == (
            "owned result" if method == "generate" else [{"type": "text", "text": "owned result"}]
        )
        assert calls == [
            ("nested signature", 17) if method == "generate" else ("nested signature", 17, [])
        ]
    finally:
        await requests.cancel_pending()
    assert not requests.pending
    with pytest.raises(asyncio.CancelledError):
        await wrapped("nested late", **arguments)
    assert len(calls) == 1


@pytest.mark.parametrize("response_kind", ["coroutine", "future"])
async def test_async_helper_scheduling_failure_disposes_response(monkeypatch, response_kind):
    from looplet.async_loop import _AsyncBridgeLLM, _NestedModelRequests

    owner = asyncio.get_running_loop()
    requests = _NestedModelRequests(owner)

    async def response():
        return "unused"

    returned = response() if response_kind == "coroutine" else owner.create_future()

    class Backend:
        def generate(self, prompt):
            return returned

    def refuse_schedule(coroutine, **kwargs):
        raise RuntimeError("Synthetic scheduling refusal")

    try:
        with monkeypatch.context() as patched:
            patched.setattr(owner, "create_task", refuse_schedule)
            with pytest.raises(RuntimeError, match="Synthetic scheduling refusal"):
                await _AsyncBridgeLLM(Backend(), requests).generate("nested refused")
    finally:
        await requests.cancel_pending()
    assert not requests.pending
    if response_kind == "coroutine":
        assert returned.cr_frame is None
    else:
        assert returned.cancelled()


@pytest.mark.parametrize("method", ["generate", "generate_with_tools"])
@pytest.mark.parametrize("fails", [False, True])
async def test_async_helper_immediate_response_settles_request(method, fails):
    from looplet.async_loop import _AsyncBridgeLLM, _NestedModelRequests

    requests = _NestedModelRequests(asyncio.get_running_loop())
    calls = []
    failure = RuntimeError("Synthetic immediate failure")
    response = "owned result" if method == "generate" else [{"type": "text", "text": "owned"}]

    class Backend:
        def generate(self, prompt, **kwargs):
            assert len(requests.pending) == 1
            calls.append((prompt, kwargs))
            if fails:
                raise failure
            return response

        generate_with_tools = generate

    arguments = {"tools": []} if method == "generate_with_tools" else {}
    try:
        call = getattr(_AsyncBridgeLLM(Backend(), requests), method)
        if fails:
            with pytest.raises(RuntimeError, match="Synthetic immediate failure") as caught:
                await call("nested immediate", **arguments)
            assert caught.value is failure
        else:
            assert await call("nested immediate", **arguments) is response
        assert calls == [("nested immediate", arguments)]
        assert not requests.pending
    finally:
        await requests.cancel_pending()


@pytest.mark.parametrize("method", ["generate", "generate_with_tools"])
async def test_async_helper_foreign_loop_refusal_precedes_backend_invocation(method):
    from looplet.async_loop import _AsyncBridgeLLM, _NestedModelRequests

    foreign_loop = asyncio.new_event_loop()
    requests = _NestedModelRequests(foreign_loop)
    calls = []

    class Backend:
        def generate(self, prompt, **kwargs):
            calls.append(prompt)
            return "unexpected"

        generate_with_tools = generate

    arguments = {"tools": []} if method == "generate_with_tools" else {}
    try:
        with pytest.raises(RuntimeError, match="owner event loop"):
            await getattr(_AsyncBridgeLLM(Backend(), requests), method)(
                "nested foreign", **arguments
            )
        assert calls == []
        assert not requests.pending
    finally:
        await requests.cancel_pending()
        foreign_loop.close()


@pytest.mark.parametrize("method", ["generate", "generate_with_tools"])
@pytest.mark.parametrize("response_kind", ["coroutine", "future"])
async def test_async_helper_prestart_cancellation_disposes_response(method, response_kind):
    from looplet.async_loop import _AsyncBridgeLLM, _NestedModelRequests

    owner = asyncio.get_running_loop()
    requests = _NestedModelRequests(owner)
    effects = []

    async def response():
        effects.append("started")
        return "unexpected"

    returned = response() if response_kind == "coroutine" else owner.create_future()

    class Backend:
        def generate(self, prompt, **kwargs):
            task = asyncio.current_task()
            assert task is not None
            task.cancel("cancel before resolver starts")
            return returned

        generate_with_tools = generate

    arguments = {"tools": []} if method == "generate_with_tools" else {}
    pending = owner.create_task(
        getattr(_AsyncBridgeLLM(Backend(), requests), method)("nested cancelled", **arguments)
    )
    try:
        with pytest.raises(asyncio.CancelledError) as caught:
            await pending
        assert caught.value.args == ("cancel before resolver starts",)
    finally:
        await requests.cancel_pending()
    assert effects == []
    assert not requests.pending
    if response_kind == "coroutine":
        assert returned.cr_frame is None
    else:
        assert returned.cancelled()


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("model_limit", [None, 3])
@pytest.mark.parametrize("tool_mode", ["sync", "async"])
async def test_nested_tool_inference_stops_before_runtime_cancellation_returns(
    tmp_path, native, model_limit, tool_mode
):
    from looplet import AgentPreset, AgentRuntime, MemoryRunStore, tools_from

    owner = asyncio.get_running_loop()
    entered = asyncio.Event()
    released = asyncio.Event()
    cancelled = asyncio.Event()
    tool_finished = asyncio.Event()
    active = []
    effects = []

    async def nested_response(prompt):
        active.append(prompt)
        entered.set()
        try:
            await released.wait()
            return "nested result"
        except asyncio.CancelledError:
            cancelled.set()
            raise
        finally:
            active.remove(prompt)

    def sync_tool(ctx: ToolContext):
        try:
            answer = ctx.llm.generate("nested blocked")
            effects.append(answer)
            return {"answer": answer}
        finally:
            owner.call_soon_threadsafe(tool_finished.set)

    async def async_tool(ctx: ToolContext):
        try:
            answer = await ctx.async_llm.generate("nested blocked")
            effects.append(answer)
            return {"answer": answer}
        finally:
            tool_finished.set()

    selected = sync_tool if tool_mode == "sync" else async_tool
    backend = _NestedResponseBackend(
        [f'{{"tool":"{selected.__name__}","args":{{}}}}'], nested_response
    )
    store = MemoryRunStore()
    preset = AgentPreset(
        tools=tools_from([selected], include_done=True),
        state=DefaultState(max_steps=2),
        hooks=[],
        config=LoopConfig(
            max_steps=2,
            max_model_calls=model_limit,
            use_native_tools=native,
            harness_profile="minimal",
            run_dir=str(tmp_path),
        ),
    )
    runtime = AgentRuntime(preset, store=store)
    pending = asyncio.create_task(runtime.run_async(backend))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        pending.cancel("host interruption")
        with pytest.raises(asyncio.CancelledError) as caught:
            await pending
        assert caught.value.args == ("host interruption",)
        assert not runtime._active_tokens
        assert active == []
        assert cancelled.is_set()
        assert effects == []
    finally:
        released.set()
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        try:
            if entered.is_set():
                await asyncio.wait_for(tool_finished.wait(), timeout=5)
        finally:
            runtime.close()


@pytest.mark.parametrize("after_cancel", [False, True])
@pytest.mark.parametrize("response_kind", ["sync", "future"])
async def test_surviving_sync_tool_cannot_start_model_request_after_cancellation(
    tmp_path, after_cancel, response_kind
):
    import concurrent.futures

    from looplet import AgentPreset, AgentRuntime, MemoryRunStore, tools_from
    from looplet.testing import MockLLMBackend

    owner = asyncio.get_running_loop()
    entered = asyncio.Event()
    finished = asyncio.Event()
    released = Event()
    response_released = asyncio.Event()
    children = []
    helper_requests = []
    helper_errors = []

    class Backend(MockLLMBackend):
        @wraps(MockLLMBackend.generate)
        def generate(self, prompt, **kwargs):
            if prompt != "nested late":
                return super().generate(prompt, **kwargs)
            helper_requests.append(prompt)
            if response_kind == "sync":
                return "nested result"
            returned = concurrent.futures.Future()

            async def response():
                returned.set_result(asyncio.current_task())
                await response_released.wait()
                return "nested result"

            def start_response():
                children.append(owner.create_task(response()))

            owner.call_soon_threadsafe(start_response)
            return returned.result(timeout=5)

    def helper(ctx: ToolContext):
        owner.call_soon_threadsafe(entered.set)
        assert released.wait(timeout=5)
        try:
            return {"answer": ctx.llm.generate("nested late")}
        except concurrent.futures.CancelledError:
            helper_errors.append("cancelled")
            raise
        finally:
            owner.call_soon_threadsafe(finished.set)

    backend = Backend(
        ['{"tool":"helper","args":{}}', '{"tool":"done","args":{"summary":"ok"}}'],
        cycle=False,
    )
    preset = AgentPreset(
        tools=tools_from([helper], include_done=True),
        state=DefaultState(max_steps=2),
        hooks=[],
        config=LoopConfig(
            max_steps=2,
            use_native_tools=False,
            harness_profile="minimal",
            run_dir=str(tmp_path),
        ),
    )
    runtime = AgentRuntime(preset, store=MemoryRunStore())
    pending = asyncio.create_task(runtime.run_async(backend))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        if after_cancel:
            pending.cancel("host interruption")
            with pytest.raises(asyncio.CancelledError) as caught:
                await pending
            assert caught.value.args == ("host interruption",)
            assert not runtime._active_tokens
        else:
            response_released.set()
        released.set()
        await asyncio.wait_for(finished.wait(), timeout=5)
        if not after_cancel:
            result = await asyncio.wait_for(pending, timeout=5)
            assert result.completed
            assert result.steps[0].tool_result.data == {"answer": "nested result"}
        assert helper_requests == ([] if after_cancel else ["nested late"])
        assert helper_errors == (["cancelled"] if after_cancel else [])
        assert all(child.done() for child in children)
    finally:
        released.set()
        response_released.set()
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        try:
            if entered.is_set():
                await asyncio.wait_for(finished.wait(), timeout=5)
            for child in children:
                if not child.done():
                    child.cancel()
            await asyncio.gather(*children, return_exceptions=True)
        finally:
            runtime.close()


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("model_limit", [None, 4])
@pytest.mark.parametrize("tool_mode", ["sync", "async"])
async def test_concurrent_nested_tools_preserve_sufficient_model_budget(
    tmp_path, native, model_limit, tool_mode
):
    from looplet import tools_from

    owner = asyncio.get_running_loop()
    entered = asyncio.Event()
    worker_entered = Event()
    released = asyncio.Event()
    requests = []

    async def nested_response(prompt):
        requests.append(prompt)
        if prompt == "nested first":
            entered.set()
            worker_entered.set()
            await released.wait()
        return prompt + " result"

    async def async_helper(label: str, ctx: ToolContext):
        if label == "second":
            await entered.wait()
        try:
            return {"answer": await ctx.async_llm.generate("nested " + label)}
        finally:
            if label == "second":
                released.set()

    def sync_helper(label: str, ctx: ToolContext):
        if label == "second":
            assert worker_entered.wait(timeout=5)
        try:
            return {"answer": ctx.llm.generate("nested " + label)}
        finally:
            if label == "second":
                owner.call_soon_threadsafe(released.set)

    selected = sync_helper if tool_mode == "sync" else async_helper
    name = selected.__name__
    tools = tools_from([selected], include_done=True)
    tools._tools[name] = replace(tools._tools[name], concurrent_safe=True)
    backend = _NestedResponseBackend(
        [
            f'{{"tools":[{{"tool":"{name}","args":{{"label":"first"}}}},'
            f'{{"tool":"{name}","args":{{"label":"second"}}}}]}}',
            '{"tool":"done","args":{"summary":"ok"}}',
        ],
        nested_response,
    )
    pending = asyncio.create_task(
        run_result_async(
            backend,
            tools=tools,
            config=LoopConfig(
                max_steps=3,
                max_model_calls=model_limit,
                concurrent_dispatch=True,
                max_parallel_calls=2,
                use_native_tools=native,
                harness_profile="minimal",
                run_dir=str(tmp_path),
            ),
        )
    )
    try:
        result = await asyncio.wait_for(asyncio.shield(pending), timeout=5)
        assert result.completed
        helper_steps = [step for step in result.steps if step.tool_call.tool == name]
        assert [step.tool_result.error for step in helper_steps] == [None, None]
        assert [step.tool_result.data for step in helper_steps] == [
            {"answer": "nested first result"},
            {"answer": "nested second result"},
        ]
        assert requests == ["nested first", "nested second"]
        assert backend.calls == 4
    finally:
        released.set()
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("model_limit", [None, 4])
async def test_sync_loop_concurrent_tools_preserve_model_admission(tmp_path, native, model_limit):
    from looplet import run_result, tools_from
    from looplet.testing import MockLLMBackend

    entered = Event()
    released = Event()

    class Backend(MockLLMBackend):
        @wraps(MockLLMBackend.generate)
        def generate(self, prompt, **kwargs):
            if prompt.startswith("nested "):
                self.calls += 1
                if prompt == "nested first":
                    entered.set()
                    assert released.wait(timeout=5)
                return prompt + " result"
            return super().generate(prompt, **kwargs)

    def helper(label: str, ctx: ToolContext):
        if label == "second":
            assert entered.wait(timeout=5)
        try:
            return {"answer": ctx.llm.generate("nested " + label)}
        finally:
            if label == "second":
                released.set()

    tools = tools_from([helper], include_done=True)
    tools._tools["helper"] = replace(tools._tools["helper"], concurrent_safe=True)
    backend = Backend(
        [
            '{"tools":[{"tool":"helper","args":{"label":"first"}},'
            '{"tool":"helper","args":{"label":"second"}}]}',
            '{"tool":"done","args":{"summary":"ok"}}',
        ],
        cycle=False,
    )
    try:
        result = await asyncio.to_thread(
            run_result,
            backend,
            tools=tools,
            config=LoopConfig(
                max_steps=3,
                max_model_calls=model_limit,
                concurrent_dispatch=True,
                max_parallel_calls=2,
                use_native_tools=native,
                harness_profile="minimal",
                run_dir=str(tmp_path),
            ),
        )
        assert result.completed
        helper_steps = [step for step in result.steps if step.tool_call.tool == "helper"]
        assert [step.tool_result.error for step in helper_steps] == [None, None]
        assert [step.tool_result.data for step in helper_steps] == [
            {"answer": "nested first result"},
            {"answer": "nested second result"},
        ]
        assert backend.calls == 4
    finally:
        released.set()


@pytest.mark.parametrize("response_kind", ["coroutine", "future"])
async def test_nested_model_cancellation_before_start_disposes_response(monkeypatch, response_kind):
    from looplet.async_loop import _NestedModelRequests

    owner = asyncio.get_running_loop()
    requests = _NestedModelRequests(owner)
    entered = []
    cancellations = []
    original_schedule = asyncio.run_coroutine_threadsafe

    async def response_body():
        entered.append("started")
        return "nested result"

    response = response_body() if response_kind == "coroutine" else owner.create_future()

    def schedule(coroutine, loop):
        def cancel_before_start():
            cancellations.append(loop.create_task(requests.cancel_pending()))

        loop.call_soon_threadsafe(cancel_before_start)
        return original_schedule(coroutine, loop)

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", schedule)
    worker = asyncio.create_task(asyncio.to_thread(requests.run, response))
    try:
        with pytest.raises(asyncio.CancelledError):
            await worker
        await asyncio.gather(*cancellations)
        assert entered == []
        assert requests.closed
        assert not requests.pending
        if response_kind == "coroutine":
            assert response.cr_frame is None
        else:
            assert response.cancelled()
    finally:
        await requests.cancel_pending()
        await asyncio.gather(worker, *cancellations, return_exceptions=True)
        if asyncio.iscoroutine(response):
            response.close()


async def test_nested_model_cancellation_tracks_backend_invocation():
    from looplet.async_loop import _NestedModelRequests, _SyncBridgeLLM

    owner = asyncio.get_running_loop()
    requests = _NestedModelRequests(owner)
    entered = asyncio.Event()
    released = Event()
    response = owner.create_future()

    class Backend:
        def generate(self, prompt, **kwargs):
            owner.call_soon_threadsafe(entered.set)
            assert released.wait(timeout=5)
            return response

    bridge = _SyncBridgeLLM(Backend(), loop=owner, requests=requests)
    worker = asyncio.create_task(asyncio.to_thread(bridge.generate, "nested creation"))
    cancellation = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        cancellation = asyncio.create_task(requests.cancel_pending())
        scheduled = owner.create_future()
        owner.call_soon(scheduled.set_result, None)
        await scheduled
        assert requests.closed
        assert not cancellation.done()
        released.set()
        with pytest.raises(asyncio.CancelledError):
            await worker
        await asyncio.wait_for(cancellation, timeout=5)
        assert response.cancelled()
        assert not requests.pending
    finally:
        released.set()
        response.cancel()
        await asyncio.gather(
            worker,
            *([cancellation] if cancellation is not None else []),
            return_exceptions=True,
        )
        await requests.cancel_pending()


@pytest.mark.parametrize("response_kind", ["coroutine", "future"])
async def test_nested_model_scheduling_failure_disposes_response(monkeypatch, response_kind):
    from looplet.async_loop import _NestedModelRequests, _SyncBridgeLLM

    owner = asyncio.get_running_loop()
    requests = _NestedModelRequests(owner)
    started = []

    async def nested_response():
        started.append("nested")
        return "unexpected"

    response = nested_response() if response_kind == "coroutine" else owner.create_future()
    failure = RuntimeError("owner refused scheduling")

    class Backend:
        def generate(self, prompt, **kwargs):
            return response

    def refuse_scheduling(coroutine, loop):
        assert loop is owner
        raise failure

    bridge = _SyncBridgeLLM(Backend(), loop=owner, requests=requests)
    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(asyncio, "run_coroutine_threadsafe", refuse_scheduling)
            with pytest.raises(RuntimeError) as caught:
                await asyncio.to_thread(bridge.generate, "nested")
            assert caught.value is failure
        await requests.cancel_pending()
        assert started == []
        assert not requests.pending
        if response_kind == "future":
            assert response.cancelled()
        else:
            assert response.cr_frame is None
    finally:
        if response_kind == "future":
            response.cancel()
        else:
            response.close()
        await requests.cancel_pending()


async def test_runtime_nested_model_cleanup_drains_before_terminal_checkpoint(tmp_path):
    from looplet import AgentPreset, AgentRuntime, MemoryRunStore, tools_from

    owner = asyncio.get_running_loop()
    entered = asyncio.Event()
    cleanup_entered = asyncio.Event()
    cleanup_released = asyncio.Event()
    tool_finished = asyncio.Event()
    active = []
    terminal_snapshots = []
    saved_snapshots = []
    completion_metadata = []

    async def nested_response(prompt):
        active.append(prompt)
        entered.set()
        try:
            await asyncio.Future()
        finally:
            cleanup_entered.set()
            await cleanup_released.wait()
            active.remove(prompt)

    def helper(ctx: ToolContext):
        try:
            return ctx.llm.generate("nested blocked")
        finally:
            owner.call_soon_threadsafe(tool_finished.set)

    class Store(MemoryRunStore):
        def save_checkpoint(self, run_id, checkpoint):
            saved_snapshots.append({"status": checkpoint.run_status, "phase": checkpoint.run_phase})
            if checkpoint.is_terminal:
                terminal_snapshots.append(checkpoint.domain_state)
            return super().save_checkpoint(run_id, checkpoint)

        def complete(self, run_id, result, *, artifacts=()):
            completion_metadata.append(result.metadata)
            return super().complete(run_id, result, artifacts=artifacts)

    preset = AgentPreset(
        tools=tools_from([helper], include_done=True),
        state=DefaultState(max_steps=2),
        hooks=[],
        config=LoopConfig(
            max_steps=2,
            max_model_calls=3,
            use_native_tools=False,
            harness_profile="minimal",
            checkpoint_state=lambda context: {"nested_active": bool(active)},
            run_dir=str(tmp_path),
        ),
    )
    runtime = AgentRuntime(preset, store=Store(), checkpoint_every_n_steps=1)
    backend = _NestedResponseBackend(['{"tool":"helper","args":{}}'], nested_response)
    pending = asyncio.create_task(runtime.run_async(backend))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        pending.cancel("original interruption")
        await asyncio.wait_for(cleanup_entered.wait(), timeout=5)
        assert not pending.done()
        assert terminal_snapshots == []
        pending.cancel("second interruption")
        cleanup_released.set()
        with pytest.raises(asyncio.CancelledError) as caught:
            await pending
        assert caught.value.args == ("original interruption",)
        assert active == []
        assert terminal_snapshots, (saved_snapshots, completion_metadata)
        assert all(snapshot["nested_active"] is False for snapshot in terminal_snapshots)
        assert not runtime._active_tokens
    finally:
        cleanup_released.set()
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        try:
            if entered.is_set():
                await asyncio.wait_for(tool_finished.wait(), timeout=5)
        finally:
            runtime.close()


async def test_concurrent_admission_acknowledges_only_its_call_and_blocks_resume():
    import copy

    from looplet.assistant_turns import TURN_STATE_KEY, _AssistantTurns
    from looplet.backend_contract import TerminalLLMError

    entered = asyncio.Event()
    released = asyncio.Event()

    async def nested_response(prompt):
        if prompt == "nested first":
            entered.set()
            await released.wait()
        return prompt

    state = DefaultState(max_steps=1)
    config = LoopConfig(max_steps=1, max_model_calls=2)
    turns = _AssistantTurns(state, config)
    turns.begin_turn()
    backend = _NestedResponseBackend([], nested_response)
    bounded = turns.wrap(backend)
    first = asyncio.create_task(bounded.generate("nested first"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert await bounded.generate("nested second") == "nested second"
        pending = turns.data["pending_model_call"]
        assert pending == {"model_turn_id": turns.turn_id, "model_call_number": 1}
        assert turns.data["model_calls"] == 2
        assert len({record["model_call_id"] for record in turns.data["requests"]}) == 2
        with pytest.raises(TerminalLLMError, match=r"model_call_budget"):
            await bounded.generate("nested third")
        assert backend.calls == 2

        restored_state = DefaultState(max_steps=1)
        restored_state.metadata[TURN_STATE_KEY] = copy.deepcopy(turns.data)
        restored = _AssistantTurns(restored_state, config).wrap(backend)
        with pytest.raises(TerminalLLMError, match=r"unsupported_context"):
            await restored.generate("nested restored")
        assert backend.calls == 2
        released.set()
        assert await first == "nested first"
        assert "pending_model_call" not in turns.data
    finally:
        released.set()
        await asyncio.gather(first, return_exceptions=True)


@pytest.mark.parametrize("interruption", ["error", "cancelled"])
@pytest.mark.parametrize("checkpoint_mode", ["sync", "async"])
async def test_failed_admission_checkpoint_separates_live_refusal_from_recovery(
    interruption, checkpoint_mode
):
    import copy

    from looplet.assistant_turns import TURN_STATE_KEY, _AssistantTurns
    from looplet.backend_contract import TerminalLLMError

    turns = _AssistantTurns(DefaultState(max_steps=1), LoopConfig(max_model_calls=3))
    backend = AsyncMockLLMBackend(["unused"])
    bounded = turns.wrap(backend)
    persisted = []

    def fail_checkpoint():
        persisted.append(copy.deepcopy(turns.data))
        if interruption == "cancelled":
            raise asyncio.CancelledError("checkpoint interrupted")
        raise OSError("checkpoint unavailable")

    async def fail_checkpoint_async():
        fail_checkpoint()

    if checkpoint_mode == "async":
        turns.async_checkpoint = fail_checkpoint_async
    else:
        turns.checkpoint = fail_checkpoint
    expected = asyncio.CancelledError if interruption == "cancelled" else TerminalLLMError
    message = "checkpoint interrupted" if interruption == "cancelled" else "checkpoint unavailable"
    with pytest.raises(expected, match=message) as caught:
        await bounded.generate("first request")
    if interruption == "error":
        assert caught.value.request_started is False
        assert isinstance(caught.value.__cause__, OSError)
    assert backend.calls == 0
    assert turns.data["model_calls"] == 1
    assert "pending_model_call" not in turns.data
    assert not turns._pending_calls and not turns._active_calls

    restored_state = DefaultState(max_steps=1)
    restored_state.metadata[TURN_STATE_KEY] = persisted[0]
    restored = _AssistantTurns(restored_state, LoopConfig(max_model_calls=3))
    with pytest.raises(TerminalLLMError, match=r"unsupported_context"):
        await restored.wrap(backend).generate("restored request")
    assert backend.calls == 0
    assert restored.data["model_calls"] == 1
    assert restored.data["pending_model_call"]["model_call_number"] == 1

    turns.async_checkpoint = None
    turns.checkpoint = None
    assert await bounded.generate("second request") == "unused"
    assert backend.calls == 1
    assert turns.data["model_calls"] == 2
    assert "pending_model_call" not in turns.data
    assert turns.data["requests"][-1]["model_call_id"].endswith(":call-2")


@pytest.mark.parametrize("automatic", [False, True])
async def test_async_startup_keeps_storage_off_loop_and_binding_on_it(
    tmp_path, monkeypatch, automatic
):
    from threading import get_ident

    from looplet import tools_from
    from looplet.checkpoint import FileCheckpointStore
    from looplet.provenance import ProvenanceSink
    from looplet.result_store import FileToolResultStore

    owner = get_ident()
    operations = []
    bindings = []
    original_checkpoint = FileCheckpointStore.__init__
    original_load = FileCheckpointStore.load_latest_for_resume
    original_results = FileToolResultStore.__post_init__
    original_trace = ProvenanceSink.__init__

    def observe(name):
        operations.append(name)
        assert get_ident() != owner

    def checkpoint(store, directory):
        observe("checkpoint")
        original_checkpoint(store, directory)

    def load(store, **kwargs):
        observe("checkpoint_load")
        return original_load(store, **kwargs)

    def results(store):
        observe("results")
        original_results(store)

    def trace(sink, *args, **kwargs):
        observe("trace")
        original_trace(sink, *args, **kwargs)

    class ThreadBoundConfig(LoopConfig):
        def __setattr__(self, name, value):
            assert get_ident() == owner
            super().__setattr__(name, value)

    tools = tools_from([], include_done=True, done_parameters={"summary": "Outcome"})
    original_bind = tools.set_resources

    def bind(resources):
        assert get_ident() == owner
        bindings.append(resources)
        original_bind(resources)

    monkeypatch.setattr(FileCheckpointStore, "__init__", checkpoint)
    monkeypatch.setattr(FileCheckpointStore, "load_latest_for_resume", load)
    monkeypatch.setattr(FileToolResultStore, "__post_init__", results)
    monkeypatch.setattr(ProvenanceSink, "__init__", trace)
    monkeypatch.setattr(tools, "set_resources", bind)
    result = await run_result_async(
        AsyncMockLLMBackend(['{"tool":"done","args":{"summary":"ok"}}']),
        tools=tools,
        config=ThreadBoundConfig(
            max_steps=1,
            use_native_tools=False,
            harness_profile="execution-v1" if automatic else "minimal",
            run_dir=str(tmp_path / "evidence"),
            checkpoint_dir=None if automatic else str(tmp_path / "checkpoints"),
        ),
    )
    assert result.completed
    assert set(operations) == (
        {"checkpoint", "checkpoint_load", "results", "trace"}
        if automatic
        else {"checkpoint", "checkpoint_load"}
    )
    assert bool(bindings) is automatic


@pytest.mark.parametrize("storage_fails", [False, True])
async def test_async_startup_drains_storage_before_releasing_registry(
    tmp_path, monkeypatch, storage_fails
):
    from threading import get_ident

    from looplet import tools_from
    from looplet.result_store import FileToolResultStore

    owner = get_ident()
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = Event()
    initialized = []
    original = FileToolResultStore.__post_init__

    def initialize(store):
        assert get_ident() != owner
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        initialized.append(True)
        if storage_fails:
            raise OSError("startup storage unavailable")
        original(store)

    monkeypatch.setattr(FileToolResultStore, "__post_init__", initialize)
    tools = tools_from([], include_done=True, done_parameters={"summary": "Outcome"})
    resources = tools.resources
    backend = AsyncMockLLMBackend(['{"tool":"done","args":{"summary":"ok"}}'])
    pending = asyncio.create_task(
        run_result_async(
            backend,
            tools=tools,
            config=LoopConfig(
                max_steps=1, use_native_tools=False, run_dir=str(tmp_path / "evidence")
            ),
        )
    )
    try:
        await entered.wait()
        pending.cancel("first startup cancellation")
        advanced = loop.create_future()
        loop.call_soon(advanced.set_result, None)
        await advanced
        pending.cancel("repeated startup cancellation")
        assert not pending.done()
        with pytest.raises(RuntimeError, match="registry already has an active loop"):
            await run_result_async(
                backend,
                tools=tools,
                config=LoopConfig(harness_profile="minimal", use_native_tools=False),
            )
        assert backend.calls == 0
        assert tools.resources == resources
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError) as caught:
        await pending
    assert caught.value.args == ("first startup cancellation",)
    assert initialized == [True]
    assert tools.resources == resources
    assert backend.calls == 0
    result = await run_result_async(
        backend,
        tools=tools,
        config=LoopConfig(harness_profile="minimal", max_steps=1, use_native_tools=False),
    )
    assert result.completed
    assert backend.calls == 1


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("model_limit", [None, 6])
async def test_default_persistence_keeps_io_off_the_loop_and_callbacks_on_it(
    tmp_path, monkeypatch, native, model_limit
):
    from functools import wraps
    from threading import get_ident

    from looplet import tools_from
    from looplet.checkpoint import FileCheckpointStore
    from looplet.provenance import ProvenanceSink, TrajectoryRecorder
    from looplet.session import SessionLog
    from looplet.session_tree import SessionTreeRecorder

    owner = get_ident()
    writes = []
    flushes = []
    captures = []
    recorder_callbacks = []
    original_save = FileCheckpointStore.save
    original_flush = ProvenanceSink.flush

    def save(store, checkpoint, key):
        writes.append((key, get_ident()))
        return original_save(store, checkpoint, key)

    def flush(sink):
        flushes.append(get_ident())
        return original_flush(sink)

    def capture(context):
        captures.append(get_ident())
        return {"cursor": context.step_num}

    def recorded(callback):
        @wraps(callback)
        def record(*args, **kwargs):
            assert get_ident() != owner
            recorder_callbacks.append(callback.__name__)
            return callback(*args, **kwargs)

        return record

    class ThreadBoundLog(SessionLog):
        def to_list(self):
            assert get_ident() == owner
            return super().to_list()

        def render(self, *args, **kwargs):
            assert get_ident() == owner
            return super().render(*args, **kwargs)

    class ThreadBoundConfig(LoopConfig):
        def __setattr__(self, name, value):
            assert get_ident() == owner
            super().__setattr__(name, value)

    def source():
        return {"answer": 42}

    monkeypatch.setattr(FileCheckpointStore, "save", save)
    monkeypatch.setattr(ProvenanceSink, "flush", flush)
    for recorder_type, method in (
        (TrajectoryRecorder, "post_dispatch"),
        (TrajectoryRecorder, "on_loop_end"),
        (SessionTreeRecorder, "on_event"),
    ):
        monkeypatch.setattr(recorder_type, method, recorded(getattr(recorder_type, method)))
    backend = AsyncMockLLMBackend(
        ['{"tool":"source","args":{}}', '{"tool":"done","args":{"summary":"ok"}}'],
        cycle=False,
    )
    state = DefaultState(max_steps=2)
    async for _step in async_composable_loop(
        backend,
        tools=tools_from([source], include_done=True, done_parameters={"summary": "Outcome"}),
        state=state,
        session_log=ThreadBoundLog(),
        config=ThreadBoundConfig(
            max_steps=2,
            max_model_calls=model_limit,
            use_native_tools=native,
            run_dir=str(tmp_path),
            checkpoint_state=capture,
        ),
    ):
        pass
    assert state.run_status == "completed"
    assert state.step_count == 2
    assert backend.calls == 2
    assert writes and all(thread != owner for _, thread in writes)
    assert flushes and all(thread != owner for thread in flushes)
    assert captures and all(thread == owner for thread in captures)
    assert set(recorder_callbacks) == {"post_dispatch", "on_event", "on_loop_end"}
    assert any("pending" in key for key, _ in writes)
    assert any(key == "model_turn" for key, _ in writes) == (model_limit is not None)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("action", ["continue", "complete", "stop"])
async def test_assistant_decision_persistence_keeps_io_off_owner_loop(
    tmp_path, monkeypatch, native, action
):
    from threading import get_ident

    from looplet import tools_from
    from looplet.checkpoint import FileCheckpointStore

    owner = get_ident()
    writes = []
    captures = []
    original = FileCheckpointStore.save

    def save(store, checkpoint, key):
        writes.append((key, get_ident()))
        return original(store, checkpoint, key)

    def capture(context):
        captures.append(get_ident())
        return {"cursor": context.step_num}

    def source():
        return {"value": 17}

    monkeypatch.setattr(FileCheckpointStore, "save", save)
    backend = AsyncMockLLMBackend(
        ["A short progress note.", '{"tool":"done","args":{"summary":"ok"}}'],
        cycle=False,
    )
    result = await run_result_async(
        backend,
        tools=tools_from([source], include_done=True, done_parameters={"summary": "Outcome"}),
        config=LoopConfig(
            max_steps=2,
            max_model_calls=4,
            use_native_tools=native,
            allow_text_completion=True,
            assistant_turn_policy=lambda context: AssistantTurnDecision(action),
            checkpoint_state=capture,
            run_dir=str(tmp_path),
        ),
    )
    assert result.status is (RunStatus.STOPPED if action == "stop" else RunStatus.COMPLETED)
    assert backend.calls == (2 if action == "continue" else 1)
    assert writes and all(thread != owner for _, thread in writes)
    assert captures and all(thread == owner for thread in captures)


@pytest.mark.parametrize("fault", ["none", "oserror", "cancelled"])
@pytest.mark.parametrize("cancel_helpers", [False, True])
async def test_persistence_drains_inflight_write_before_propagating_cancellation(
    fault, cancel_helpers
):
    from contextvars import ContextVar
    from threading import Event

    from looplet.checkpoint import _run_persistence

    marker = ContextVar("persistence_context", default="missing")
    marker.set("caller")
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = Event()
    events = []

    def write():
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        assert marker.get() == "caller"
        events.append("written")
        if fault == "oserror":
            raise OSError("storage failed")
        if fault == "cancelled":
            raise asyncio.CancelledError("worker cancellation")

    async def drive():
        try:
            await _run_persistence(write)
        finally:
            events.append("finalized")

    existing_tasks = asyncio.all_tasks()
    pending = asyncio.create_task(drive())
    try:
        await started.wait()
        pending.cancel("first cancellation")
        if cancel_helpers:
            helpers = asyncio.all_tasks() - existing_tasks - {pending}
            for helper in helpers:
                helper.cancel()
            await asyncio.gather(*helpers, return_exceptions=True)
        advanced = loop.create_future()
        loop.call_soon(advanced.set_result, None)
        await advanced
        pending.cancel("repeated cancellation")
        assert not pending.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError) as caught:
        await pending
    assert caught.value.args == ("first cancellation",)
    assert pending.cancelled()
    if fault == "oserror":
        assert isinstance(caught.value.__context__, OSError)
        assert str(caught.value.__context__) == "storage failed"
    assert events == ["written", "finalized"]


@pytest.mark.timeout(5)
async def test_persistence_callback_cancellation_propagates_without_retry():
    from looplet.checkpoint import _run_persistence

    calls = []

    def write():
        calls.append("written")
        raise asyncio.CancelledError("worker cancellation")

    with pytest.raises(asyncio.CancelledError) as caught:
        await _run_persistence(write)
    assert caught.value.args == ("worker cancellation",)
    assert calls == ["written"]


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("profile", ["minimal", "execution-v1"])
@pytest.mark.parametrize("model_limit", [None, 3])
@pytest.mark.parametrize("tool_mode", ["async", "sync"])
async def test_nested_tool_model_calls_stay_on_owner_loop(
    tmp_path, native, profile, model_limit, tool_mode
):
    owner = asyncio.get_running_loop()
    nested_calls = []

    class LoopBoundBackend(AsyncMockLLMBackend):
        async def generate(self, prompt, **kwargs):
            assert asyncio.get_running_loop() is owner
            if prompt == "nested summary":
                nested_calls.append(prompt)
            return await super().generate(prompt, **kwargs)

    async def async_nested(ctx: ToolContext):
        return {"summary": await ctx.async_llm.generate("nested summary")}

    def sync_nested(ctx: ToolContext):
        return {"summary": ctx.llm.generate("nested summary")}

    tools = BaseToolRegistry()
    tools.register(
        ToolSpec(
            name="nested",
            description="Summarize using the supplied model",
            parameters={},
            execute=async_nested if tool_mode == "async" else sync_nested,
        )
    )
    register_done_tool(tools)
    backend = LoopBoundBackend(
        [
            '{"tool":"nested","args":{}}',
            "nested value",
            '{"tool":"done","args":{"summary":"ok"}}',
        ],
        cycle=False,
    )
    result = await run_result_async(
        backend,
        tools=tools,
        config=LoopConfig(
            max_steps=2,
            max_model_calls=model_limit,
            use_native_tools=native,
            harness_profile=profile,
            run_dir=str(tmp_path),
        ),
    )
    assert result.steps[0].tool_result.error is None
    assert result.steps[0].tool_result.data == {"summary": "nested value"}
    assert nested_calls == ["nested summary"]
    assert backend.calls == 3
    assert result.status is RunStatus.COMPLETED
