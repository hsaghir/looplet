"""Tests for Agent OS kernel ABI primitives: SubagentSpawner, DeferredToolResult, Suspend, WindDown."""

from __future__ import annotations

import asyncio
import json

from looplet import (
    BaseToolRegistry,
    ChildRunPolicy,
    ChildRunSpec,
    DefaultState,
    DeferredToolResult,
    HookDecision,
    LoopConfig,
    MockLLMBackend,
    RunResult,
    SettlementHook,
    SharedModelBudget,
    SubagentSpawner,
    Suspend,
    ToolResult,
    ToolSpec,
    WindDown,
    composable_loop,
    current_subagent_spawner,
    register_done_tool,
    run_sub_loop,
    run_sub_loop_async,
    use_subagent_spawner,
)
from looplet.async_loop import async_composable_loop


def _make_tools(*, defer_on_wait: bool = False) -> BaseToolRegistry:
    reg = BaseToolRegistry()

    def lookup(query: str = "") -> str:
        return f"found:{query}"

    def wait_human(question: str = "") -> DeferredToolResult:
        return DeferredToolResult(
            wait_token="wt_approval_42",
            reason="awaiting_human_input",
            resume_hint={"question": question},
        )

    reg.register(
        ToolSpec(
            name="lookup",
            execute=lookup,
            description="Look up a fact",
            parameters={"query": {"type": "string"}},
        )
    )
    if defer_on_wait:
        reg.register(
            ToolSpec(
                name="wait_human",
                execute=wait_human,
                description="Defer until human answers",
                parameters={"question": {"type": "string"}},
            )
        )
    register_done_tool(reg)
    return reg


def test_deferred_tool_result_suspends_cleanly_sync_and_async() -> None:
    tools = _make_tools(defer_on_wait=True)
    llm = MockLLMBackend(
        responses=[
            json.dumps({"tool": "wait_human", "args": {"question": "Approve deploy?"}}),
            json.dumps({"tool": "done", "args": {"summary": "unreachable"}}),
        ]
    )
    state = DefaultState(max_steps=5)
    steps = list(
        composable_loop(
            llm=llm,
            task={"prompt": "deploy"},
            tools=tools,
            state=state,
            config=LoopConfig(max_steps=5),
        )
    )
    assert len(steps) == 1
    res = RunResult.from_state(state)
    assert res.suspended is True
    assert res.termination_reason == "suspended"
    assert state.metadata["suspend_wait_token"] == "wt_approval_42"
    assert state.metadata["suspend_reason"] == "awaiting_human_input"
    assert state.metadata["suspend_resume_hint"] == {"question": "Approve deploy?"}
    assert steps[0].tool_result.data == {
        "deferred": True,
        "wait_token": "wt_approval_42",
        "reason": "awaiting_human_input",
        "resume_hint": {"question": "Approve deploy?"},
    }

    # Async parity
    async def _run_async() -> RunResult:
        llm_a = MockLLMBackend(
            responses=[
                json.dumps({"tool": "wait_human", "args": {"question": "Async approve?"}}),
            ]
        )
        st_a = DefaultState(max_steps=5)
        async for _ in async_composable_loop(
            llm=llm_a,
            task={"prompt": "deploy"},
            tools=tools,
            state=st_a,
            config=LoopConfig(max_steps=5),
        ):
            pass
        return RunResult.from_state(st_a)

    res_a = asyncio.run(_run_async())
    assert res_a.suspended is True
    assert res_a.metadata["suspend_wait_token"] == "wt_approval_42"


def test_suspend_hook_decision_pre_prompt_halts_before_llm() -> None:
    class SuspendOnStep2Hook:
        def pre_prompt(self, state, session_log, context, step_num):
            if step_num >= 2:
                return Suspend(
                    "operator_hibernate",
                    wait_token="wt_op_9",
                    resume_hint={"operator": "alice"},
                )
            return None

    tools = _make_tools()
    llm = MockLLMBackend(
        responses=[
            json.dumps({"tool": "lookup", "args": {"query": "a"}}),
            json.dumps({"tool": "lookup", "args": {"query": "should_not_run"}}),
        ]
    )
    state = DefaultState(max_steps=5)
    steps = list(
        composable_loop(
            llm=llm,
            task={"prompt": "go"},
            tools=tools,
            state=state,
            hooks=[SuspendOnStep2Hook()],
            config=LoopConfig(max_steps=5),
        )
    )
    assert len(steps) == 1
    assert llm.calls == 1  # Halted BEFORE second LLM call!
    res = RunResult.from_state(state)
    assert res.suspended is True
    assert state.metadata["suspend_wait_token"] == "wt_op_9"
    assert state.metadata["suspend_reason"] == "operator_hibernate"
    assert state.metadata["suspend_resume_hint"] == {"operator": "alice"}


def test_wind_down_activates_settlement_hook_immediately() -> None:
    class SignalWindDownHook:
        def pre_prompt(self, state, session_log, context, step_num):
            if step_num == 1:
                return WindDown("budget_signal")
            return None

    settlement = SettlementHook(reserve_steps=0, allowed_tools=())
    tools = _make_tools()
    llm = MockLLMBackend(
        responses=[
            json.dumps({"tool": "lookup", "args": {"query": "blocked_during_wind_down"}}),
            json.dumps({"tool": "done", "args": {"summary": "wound down cleanly"}}),
        ]
    )
    state = DefaultState(max_steps=5)
    steps = list(
        composable_loop(
            llm=llm,
            task={"prompt": "work"},
            tools=tools,
            state=state,
            hooks=[SignalWindDownHook(), settlement],
            config=LoopConfig(max_steps=5),
        )
    )
    assert settlement.is_settling is True
    assert state.metadata.get("wind_down_requested") is True
    assert state.metadata.get("wind_down_reason") == "budget_signal"
    assert steps[0].tool_result.error is not None
    assert "Settlement reserve" in steps[0].tool_result.error
    assert RunResult.from_state(state).completed is True


def test_hook_decision_wire_roundtrip_and_tool_trust_level() -> None:
    s = HookDecision.from_wire(
        {"kind": "Suspend", "reason": "sleep", "wait_token": "wt_1", "resume_hint": {"k": "v"}}
    )
    assert s is not None and s.stop == "suspended"
    assert s.metadata["suspend_wait_token"] == "wt_1"
    s2 = HookDecision.from_wire(s.to_wire())
    assert s2 == s

    w = HookDecision.from_wire({"kind": "WindDown", "reason": "sigterm"})
    assert w is not None and w.metadata["wind_down"] is True
    w2 = HookDecision.from_wire(w.to_wire())
    assert w2 == w

    tr = ToolResult(tool="fetch", args_summary="url", data="hi", trust_level="untrusted_web")
    assert tr.to_dict()["trust_level"] == "untrusted_web"
    d = HookDecision(updated_result=tr)
    d2 = HookDecision.from_wire(d.to_wire())
    assert d2 is not None and d2.updated_result is not None
    assert d2.updated_result.trust_level == "untrusted_web"


def test_subagent_spawner_delegation_sync_and_async() -> None:
    seen: list[ChildRunSpec] = []

    class FakeHostSpawner:
        def spawn(self, spec: ChildRunSpec) -> dict:
            seen.append(spec)
            return {"summary": f"host:{spec.subagent_id}", "completed": True, "stop_reason": "done"}

    spawner = FakeHostSpawner()
    assert isinstance(spawner, SubagentSpawner)
    assert current_subagent_spawner() is None

    budget = SharedModelBudget(7)
    policy = ChildRunPolicy(
        parent_id="run_parent_1",
        allowed_tools=frozenset({"lookup"}),
        max_steps=3,
        model_budget=budget,
    )
    with use_subagent_spawner(spawner):
        assert current_subagent_spawner() is spawner
        out_sync = run_sub_loop(
            llm=None,
            task={"prompt": "investigate"},
            max_steps=10,
            system_prompt="be brief",
            subagent_id="child_a",
            policy=policy,
        )
        out_async = asyncio.run(
            run_sub_loop_async(
                llm=None,
                task={"prompt": "investigate_async"},
                max_steps=10,
                subagent_id="child_b",
                policy=policy,
            )
        )

    assert current_subagent_spawner() is None
    assert out_sync["summary"] == "host:child_a" and out_sync["delegated"] is True
    assert out_async["summary"] == "host:child_b" and out_async["parent_id"] == "run_parent_1"
    assert len(seen) == 2
    assert seen[0].max_steps == 3  # attenuated by policy
    assert seen[0].max_model_calls == 7
    assert seen[0].allowed_tools == frozenset({"lookup"})
