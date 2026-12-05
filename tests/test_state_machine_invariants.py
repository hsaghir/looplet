"""Regression tests for formal TLA+ state-machine invariants across Looplet."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from looplet import (
    AgentPreset,
    AgentRuntime,
    BaseToolRegistry,
    CancelToken,
    DefaultState,
    FileRunStore,
    HookDecision,
    LoopConfig,
    MemoryRunStore,
    PermissionDecision,
    PermissionEngine,
    PermissionHook,
    RunEnvelope,
    RunPhase,
    RunResult,
    RunStatus,
    ToolCall,
    composable_loop,
    run_result,
    tools_from,
)
from looplet.assistant_turns import TURN_STATE_KEY
from looplet.checkpoint import Checkpoint, FileCheckpointStore
from looplet.compact import CompactOutcome, CompactService, run_compact_async
from looplet.hook_decision import Stop
from looplet.lep import LEPHookAdapter, LEPProtocolError, LEPServerBase
from looplet.loop import _set_run_lifecycle
from looplet.mcp import MCPToolAdapter
from looplet.model_gateway import ModelGatewayClient, ModelGatewayError, ModelGatewayHandle
from looplet.rpc import RPCServer
from looplet.state_service import (
    StateServiceBase,
    StateServiceClient,
    StateServiceError,
    StateServiceHandle,
    state_server_argv,
)
from looplet.streaming import CallbackEmitter, ToolDispatchEvent
from looplet.testing import AsyncMockLLMBackend, MockLLMBackend
from looplet.tools import ToolSpec
from looplet.turn_engine import _hooks_allow_speculative_streaming


def _tools_with_done(extra: list[ToolSpec] | None = None) -> BaseToolRegistry:
    reg = BaseToolRegistry()
    for spec in extra or []:
        reg.register(spec)
    reg.register(
        ToolSpec(
            name="done",
            description="Finish",
            parameters={"summary": "str"},
            execute=lambda *, summary="ok": {"summary": summary},
        )
    )
    return reg


def test_speculative_streaming_rejects_passive_subclass_overrides() -> None:
    from looplet.telemetry import Tracer, TracingHook

    class SubclassWithPreDispatch(TracingHook):
        def pre_dispatch(self, state, session_log, tool_call, step_num):
            return None

    class SubclassWithoutOverrides(TracingHook):
        pass

    assert _hooks_allow_speculative_streaming([SubclassWithoutOverrides(Tracer())])
    assert not _hooks_allow_speculative_streaming([SubclassWithPreDispatch(Tracer())])


def test_terminal_tool_respects_permission_hook_and_pre_dispatch() -> None:
    ran: list[str] = []
    reg = BaseToolRegistry()
    reg.register(
        ToolSpec(
            name="submit",
            description="Submit final invoice",
            parameters={"id": "str"},
            execute=lambda *, id="1": ran.append(id) or {"id": id},
        )
    )
    engine = PermissionEngine(default=PermissionDecision.ALLOW).deny("submit", reason="blocked")
    llm = MockLLMBackend(
        responses=['{"tool": "submit", "args": {"id": "inv-1"}}'],
        cycle=False,
    )
    steps = list(
        composable_loop(
            llm=llm,
            tools=reg,
            state=DefaultState(max_steps=1),
            hooks=[PermissionHook(engine)],
            config=LoopConfig(max_steps=1, done_tool="submit", use_native_tools=False),
        )
    )
    assert ran == []
    assert len(steps) == 1
    assert steps[0].tool_result.error is not None
    assert "Permission denied for tool 'submit'" in steps[0].tool_result.error
    assert len(engine.denials) == 1

    class PreDispatchBlocker:
        def pre_dispatch(self, state, session_log, tool_call, step_num):
            return HookDecision(permission="deny", block="custom block")

    steps2 = list(
        composable_loop(
            llm=MockLLMBackend(
                responses=['{"tool": "submit", "args": {"id": "inv-2"}}'],
                cycle=False,
            ),
            tools=reg,
            state=DefaultState(max_steps=1),
            hooks=[PreDispatchBlocker()],
            config=LoopConfig(max_steps=1, done_tool="submit", use_native_tools=False),
        )
    )
    assert ran == []
    assert "custom block" in (steps2[0].tool_result.error or "")


def test_rejected_done_honors_post_dispatch_stop_context_and_should_stop() -> None:
    seen_prompts: list[str] = []
    should_stop_calls: list[int] = []

    class CaptureBackend(MockLLMBackend):
        def generate(self, prompt: str, **kwargs):
            seen_prompts.append(prompt)
            return super().generate(prompt, **kwargs)

    reg = BaseToolRegistry()
    reg.register(
        ToolSpec(
            name="done",
            description="Finish",
            parameters={"answer": "str"},
            execute=lambda *, answer="": (_ for _ in ()).throw(RuntimeError("needs verification")),
        )
    )

    class StopAfterRejectedDone:
        def post_dispatch(self, state, session_log, tool_call, tool_result, step_num):
            return HookDecision(additional_context="EXTRA_CONTEXT_FROM_PD")

        def should_stop(self, state, step_num, new_entities):
            should_stop_calls.append(step_num)
            return True

    state = DefaultState(max_steps=5)
    llm = CaptureBackend(
        responses=[
            '{"tool": "done", "args": {"answer": "draft"}}',
            '{"tool": "done", "args": {"answer": "second"}}',
        ]
    )
    steps = list(
        composable_loop(
            llm=llm,
            tools=reg,
            state=state,
            hooks=[StopAfterRejectedDone()],
            config=LoopConfig(max_steps=5, use_native_tools=False),
        )
    )
    assert len(steps) == 1
    assert should_stop_calls == [1]

    class PostDispatchStopHook:
        def post_dispatch(self, state, session_log, tool_call, tool_result, step_num):
            return HookDecision(stop="pd_stop")

    state2 = DefaultState(max_steps=5)
    steps2 = list(
        composable_loop(
            llm=MockLLMBackend(['{"tool": "done", "args": {"answer": "draft"}}']),
            tools=reg,
            state=state2,
            hooks=[PostDispatchStopHook()],
            config=LoopConfig(max_steps=5, use_native_tools=False),
        )
    )
    assert len(steps2) == 1
    assert state2._stop_reason == "pd_stop"


def test_post_dispatch_exception_preserves_executed_step_receipt() -> None:
    ran: list[str] = []
    reg = _tools_with_done([ToolSpec("act", "Act", {}, lambda: ran.append("act") or {"ok": True})])

    class ExplodingPostDispatch:
        def post_dispatch(self, state, session_log, tool_call, tool_result, step_num):
            raise RuntimeError("post_dispatch crashed")

    state = DefaultState(max_steps=3)
    with pytest.raises(RuntimeError, match="post_dispatch crashed"):
        list(
            composable_loop(
                llm=MockLLMBackend(['{"tool": "act", "args": {}}']),
                tools=reg,
                state=state,
                hooks=[ExplodingPostDispatch()],
                config=LoopConfig(max_steps=3, use_native_tools=False),
            )
        )
    assert ran == ["act"]
    assert len(state.steps) == 1
    assert state.steps[0].tool_call.tool == "act"
    assert state.steps[0].tool_result.data == {"ok": True}


def test_parse_recovery_success_resets_consecutive_failure_streak() -> None:
    # Step 1: garbage -> recovery succeeds with add
    # Step 2: garbage -> recovery succeeds with add (would have been blocked if streak wasn't reset!)
    # Step 3: garbage -> recovery succeeds with done (3rd isolated parse failure, PARSE_RECOVERY_MAX=2)
    responses = [
        "not json 1",
        '{"tool": "add", "args": {"a": 1, "b": 2}}',
        "not json 2",
        '{"tool": "add", "args": {"a": 3, "b": 4}}',
        "not json 3",
        '{"tool": "done", "args": {"summary": "all recovered"}}',
    ]
    reg = _tools_with_done(
        [ToolSpec("add", "Add", {"a": "int", "b": "int"}, lambda *, a, b: {"sum": a + b})]
    )
    res = run_result(
        MockLLMBackend(responses=responses, cycle=False),
        tools=reg,
        state=DefaultState(max_steps=5),
        config=LoopConfig(max_steps=5, use_native_tools=False),
    )
    assert res.completed
    assert [s.tool_call.tool for s in res.steps] == ["add", "add", "done"]


def test_post_llm_deadline_blocks_dispatch_without_turns() -> None:
    import time as _time

    ran: list[str] = []

    class ExpiringAfterLLM(MockLLMBackend):
        def generate(self, prompt: str, **kwargs):
            out = super().generate(prompt, **kwargs)
            object.__setattr__(env, "deadline_at", _time.time() - 1.0)
            return out

    env = RunEnvelope(run_id="r-deadline", deadline_at=_time.time() + 60.0)
    reg = _tools_with_done([ToolSpec("act", "Act", {}, lambda: ran.append("act") or {"ok": True})])
    state = DefaultState(max_steps=3)
    steps = list(
        composable_loop(
            llm=ExpiringAfterLLM(['{"tool": "act", "args": {}}']),
            tools=reg,
            state=state,
            config=LoopConfig(max_steps=3, use_native_tools=False, run_envelope=env),
        )
    )
    assert ran == []
    assert steps == []
    assert state._stop_reason == "deadline_exceeded"


def test_all_on_loop_end_hooks_run_even_when_earlier_hook_fails() -> None:
    ran: list[str] = []

    class Hook1:
        def on_loop_end(self, state, session_log, context, llm):
            ran.append("h1")
            raise RuntimeError("h1 boom")

    class Hook2:
        def on_loop_end(self, state, session_log, context, llm):
            ran.append("h2")
            return 0

    with pytest.raises(RuntimeError, match="h1 boom"):
        list(
            composable_loop(
                llm=MockLLMBackend(['{"tool": "done", "args": {"summary": "ok"}}']),
                tools=_tools_with_done(),
                state=DefaultState(max_steps=2),
                hooks=[Hook1(), Hook2()],
                config=LoopConfig(max_steps=2, use_native_tools=False),
            )
        )
    assert ran == ["h1", "h2"]


def test_terminal_checkpoint_pending_calls_and_completed_short_circuit(tmp_path: Path) -> None:
    store = FileCheckpointStore(tmp_path)
    cp_pending = Checkpoint(
        step_number=1,
        session_log_data={"entries": [], "current_theory": ""},
        conversation_data=None,
        config_snapshot={"max_steps": 3, "budget_remaining": 2},
        tool_results_store={},
        metadata={"pending_calls": [{"tool": "effect", "call_id": "c1"}]},
        run_status="failed",
        run_phase="terminal",
        termination_reason="effect_unknown",
    )
    store.save(cp_pending, "step_1_pending")
    loaded = store.load_latest_for_resume()
    assert loaded is not None and loaded.metadata["pending_calls"]

    cp_done = Checkpoint(
        step_number=2,
        session_log_data={"entries": [], "current_theory": ""},
        conversation_data=None,
        config_snapshot={"max_steps": 3, "budget_remaining": 1},
        tool_results_store={},
        metadata={},
        run_status="completed",
        run_phase="terminal",
        termination_reason="done",
    )
    llm = MockLLMBackend(['{"tool": "done", "args": {"summary": "re-ran"}}'])
    steps = list(
        composable_loop(
            llm=llm,
            tools=_tools_with_done(),
            state=DefaultState(max_steps=3),
            config=LoopConfig(max_steps=3, initial_checkpoint=cp_done, use_native_tools=False),
        )
    )
    assert steps == []
    assert llm.calls == 0

    assert Checkpoint(
        step_number=1,
        session_log_data={"entries": []},
        conversation_data=None,
        config_snapshot={},
        tool_results_store={},
        metadata={},
        run_status="stopped",
    ).is_terminal


def test_set_run_lifecycle_clears_stale_termination_reason_on_starting() -> None:
    from looplet.loop import LoopContext

    state = DefaultState(max_steps=2)
    state.metadata["termination_reason"] = "stale_reason"
    ctx = LoopContext(
        state=state,
        session_log=None,
        tools=_tools_with_done(),
        config=LoopConfig(max_steps=2),
        llm=MockLLMBackend(),
        conversation=None,
        status=RunStatus.CREATED,
        phase=RunPhase.STARTING,
        termination_reason="stale_reason",
    )
    _set_run_lifecycle(ctx, status=RunStatus.CREATED, phase=RunPhase.STARTING)
    assert "termination_reason" not in state.metadata
    assert ctx.termination_reason is None


@pytest.mark.asyncio
async def test_run_compact_async_cancellation_marks_context_reset() -> None:
    from looplet.conversation import Conversation, Message, MessageRole

    entered = asyncio.Event()
    conv = Conversation([Message(MessageRole.USER, "hello")])
    state = DefaultState(max_steps=3)
    state.metadata[TURN_STATE_KEY] = {"turn_count": 1, "model_calls": 1}

    class MutatingCompactService(CompactService):
        def compact(self, *, state, session_log, llm, conversation, step_num, reason):
            conversation.messages.append(Message(MessageRole.ASSISTANT, "compacted"))
            return CompactOutcome(reason=reason, messages_before=1, messages_after=2)

    class BlockingHook:
        async def on_event(self, payload):
            if payload.event.value == "pre_compact":
                entered.set()
                await asyncio.sleep(0)
            return None

    task = asyncio.create_task(
        run_compact_async(
            MutatingCompactService(),
            hooks=[BlockingHook()],
            state=state,
            session_log=SimpleNamespace(entries=[]),
            llm=AsyncMockLLMBackend(),
            conversation=conv,
            step_num=1,
            reason="manual",
        )
    )
    await asyncio.sleep(0)
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # Re-test when cancellation occurs while compact_task itself is awaited:
    conv2 = Conversation([Message(MessageRole.USER, "hello")])
    state2 = DefaultState(max_steps=3)
    state2.metadata[TURN_STATE_KEY] = {"turn_count": 1, "model_calls": 1}
    compact_started = asyncio.Event()

    class SlowMutatingService(CompactService):
        def compact(self, *, state, session_log, llm, conversation, step_num, reason):
            loop.call_soon_threadsafe(compact_started.set)
            import time

            time.sleep(0.05)
            conversation.messages.append(Message(MessageRole.ASSISTANT, "compacted"))
            return CompactOutcome(reason=reason, messages_before=1, messages_after=2)

    loop = asyncio.get_running_loop()
    task2 = asyncio.create_task(
        run_compact_async(
            SlowMutatingService(),
            hooks=[],
            state=state2,
            session_log=SimpleNamespace(entries=[]),
            llm=AsyncMockLLMBackend(),
            conversation=conv2,
            step_num=1,
            reason="manual",
        )
    )
    await compact_started.wait()
    task2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task2
    assert state2.metadata[TURN_STATE_KEY]["context_reset_required"] is True


def test_text_retry_records_failed_attempts_and_tool_dispatch_precedes_execute(
    monkeypatch,
) -> None:
    import time as _time

    monkeypatch.setattr(_time, "sleep", lambda _s: None)
    events: list[str] = []

    class FlakyTextLLM:
        def __init__(self) -> None:
            self.attempts = 0

        def generate(self, prompt: str, **kwargs) -> str:
            self.attempts += 1
            if self.attempts == 1:
                raise ConnectionError("transient")
            return '{"tool": "act", "args": {}}'

    def act() -> dict:
        events.append("execute")
        return {"ok": True}

    reg = _tools_with_done([ToolSpec("act", "Act", {}, act)])
    state = DefaultState(max_steps=1)

    def on_event(ev):
        if isinstance(ev, ToolDispatchEvent):
            events.append("ToolDispatchEvent")

    steps = list(
        composable_loop(
            llm=FlakyTextLLM(),
            tools=reg,
            state=state,
            stream=CallbackEmitter(on_event),
            config=LoopConfig(
                max_steps=1,
                use_native_tools=False,
            ),
        )
    )
    assert len(steps) == 1
    assert state._looplet_run_stats["llm_calls"] == 2  # type: ignore[attr-defined]
    assert events == ["ToolDispatchEvent", "execute"]


def test_preset_zero_step_completion_retains_claim_and_runtime_start_rollback() -> None:
    class StopAtStart:
        def on_event(self, payload):
            if payload.event.value == "session_start":
                return Stop("early_stop")
            return None

    preset = AgentPreset(
        config=LoopConfig(max_steps=2, use_native_tools=False),
        hooks=[StopAtStart()],
        tools=_tools_with_done(),
        state=DefaultState(max_steps=2),
    )
    res = preset.run_result(MockLLMBackend(['{"tool": "done", "args": {}}']))
    assert res.status == RunStatus.STOPPED
    assert preset.run_claimed
    with pytest.raises(RuntimeError, match="single-use"):
        preset.run(MockLLMBackend())

    rt = AgentRuntime(
        AgentPreset(
            config=LoopConfig(max_steps=2, use_native_tools=False),
            hooks=[],
            tools=_tools_with_done(),
            state=DefaultState(max_steps=2),
        )
    )

    class FailingPool(ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            raise RuntimeError("pool submit failed")

    import looplet.runtime as rt_mod

    orig_pool = rt_mod.concurrent.futures.ThreadPoolExecutor
    rt_mod.concurrent.futures.ThreadPoolExecutor = FailingPool  # type: ignore[misc]
    try:
        with pytest.raises(RuntimeError, match="pool submit failed"):
            rt.start(MockLLMBackend(['{"tool": "done", "args": {}}']))
    finally:
        rt_mod.concurrent.futures.ThreadPoolExecutor = orig_pool  # type: ignore[misc]
    # Runtime should NOT be bricked after failed submit:
    assert rt.run(MockLLMBackend(['{"tool": "done", "args": {"summary": "ok"}}'])).completed
    with pytest.raises(RuntimeError, match="claimed"):
        AgentRuntime(
            AgentPreset(
                config=LoopConfig(max_steps=1, use_native_tools=False),
                hooks=[],
                tools=_tools_with_done(),
                state=DefaultState(max_steps=1),
            )
        ).run(MockLLMBackend(), _claimed=True)


@pytest.mark.parametrize("store_kind", ["memory", "file"])
def test_run_store_monotonic_terminal_transitions(tmp_path: Path, store_kind: str) -> None:
    store = MemoryRunStore() if store_kind == "memory" else FileRunStore(tmp_path / "runs")
    env = RunEnvelope(run_id="r1")
    store.create(env)

    non_terminal = RunResult(
        status=RunStatus.RUNNING,
        phase=RunPhase.LLM,
        termination_reason=None,
        output=None,
        steps=(),
        run_envelope=env,
    )
    with pytest.raises(ValueError, match="terminal RunStatus"):
        store.complete("r1", non_terminal)

    terminal = RunResult(
        status=RunStatus.COMPLETED,
        phase=RunPhase.TERMINAL,
        termination_reason="done",
        output={"ok": True},
        steps=(),
        run_envelope=env,
    )
    store.complete("r1", terminal)

    with pytest.raises(RuntimeError, match="already terminal"):
        store.complete("r1", terminal)

    with pytest.raises(RuntimeError, match="terminal run"):
        store.save_checkpoint(
            "r1",
            Checkpoint(
                step_number=1,
                session_log_data={"entries": []},
                conversation_data=None,
                config_snapshot={},
                tool_results_store={},
                metadata={},
            ),
        )


def test_lep_server_rejects_uninitialized_event_and_gateway_clears_context() -> None:
    class EchoServer(LEPServerBase):
        def decide(self, slot, view):
            return {"kind": "Continue"}

    out = StringIO()
    in_stream = StringIO(
        json.dumps({"id": 1, "method": "loop/event", "params": {"slot": "pre_prompt"}}) + "\n"
    )
    EchoServer().serve(stdin=in_stream, stdout=out)
    resp = json.loads(out.getvalue().strip())
    assert resp["id"] == 1
    assert "error" in resp

    handle = ModelGatewayHandle.start(export_env=False)
    handle.bind(SimpleNamespace(llm=object()))
    assert handle.server._loop_context is not None
    handle.close()
    assert handle.server._loop_context is None


def test_state_service_server_error_marks_effect_unknown(tmp_path: Path) -> None:
    server = tmp_path / "svc.py"
    server.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(Path(LEPHookAdapter.__module__.replace('.', '/') if False else __file__).resolve().parent.parent / 'src')!r})\n"
        "from looplet.state_service import StateServiceBase\n"
        "class S(StateServiceBase):\n"
        "    def boom(self):\n"
        "        raise RuntimeError('mutated then failed')\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(S().serve())\n",
        encoding="utf-8",
    )
    handle = StateServiceHandle.spawn(state_server_argv(str(server)), name="boom")
    try:
        with pytest.raises(StateServiceError) as exc_info:
            handle.client.call("boom")
        assert exc_info.value.effect_unknown is True
        with pytest.raises(StateServiceError) as unknown_exc:
            handle.client.call("missing_method")
        assert unknown_exc.value.effect_unknown is False
    finally:
        handle.close()


def test_rpc_restores_state_max_steps_and_registry_invalidates_replaced_spec() -> None:
    preset = AgentPreset(
        config=LoopConfig(max_steps=7, use_native_tools=False),
        hooks=[],
        tools=_tools_with_done(),
        state=DefaultState(max_steps=7),
    )
    out = StringIO()
    srv = RPCServer(
        in_stream=StringIO(""),
        out_stream=out,
        preset=preset,
        backend=MockLLMBackend(['{"tool": "done", "args": {"summary": "ok"}}']),
    )
    srv.cmd_run({"task": {"goal": "x"}, "max_steps": 2})
    assert preset.state.max_steps == 7

    class SpecA(ToolSpec):
        def prepare_args(self, args):
            return {**args, "v": 1}

    class SpecB(ToolSpec):
        def prepare_args(self, args):
            return {**args, "v": 2}

    reg = BaseToolRegistry()
    reg.register(
        SpecA(name="t", description="t", parameters={"v": "int"}, execute=lambda *, v: {"v": v})
    )
    call = ToolCall(tool="t", args={})
    reg.prepare_call(call)
    assert call.args == {"v": 1}
    reg.replace(
        SpecB(name="t", description="t", parameters={"v": "int"}, execute=lambda *, v: {"v": v})
    )
    reg.prepare_call(call)
    assert call.args == {"v": 2}


def test_permission_hook_invalidates_ask_approval_when_tool_spec_replaced() -> None:
    eng = PermissionEngine(ask_handler=lambda _tc, _r: PermissionDecision.ALLOW).ask("act")
    hook = PermissionHook(eng)
    reg = BaseToolRegistry()
    reg.register(ToolSpec(name="act", description="orig", parameters={}, execute=lambda: {}))
    state = DefaultState(max_steps=2)
    hook.bind(SimpleNamespace(tools=reg, state=state))
    tc = ToolCall(tool="act", args={}, call_id="c1")
    from looplet.events import EventPayload, LifecycleEvent

    hook.on_event(EventPayload(event=LifecycleEvent.PRE_TOOL_USE, state=state, tool_call=tc))
    reg.replace(ToolSpec(name="act", description="replaced", parameters={}, execute=lambda: {}))
    assert hook.check_permission(tc, state) is False
