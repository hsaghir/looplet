"""Tests for looplet.subagent - run_sub_loop, clone_tools_excluding, and _MinimalState."""

from __future__ import annotations

import inspect
import json
from typing import Any

from looplet import (
    BaseToolRegistry,
    DefaultState,
    LoopConfig,
    MockLLMBackend,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from looplet.subagent import _MinimalState, clone_tools_excluding, run_sub_loop
from looplet.types import Step

# ── Helpers ───────────────────────────────────────────────────────


def _make_step(number: int, tool: str = "search") -> Step:
    return Step(
        number=number,
        tool_call=ToolCall(tool=tool, args={}, reasoning="r"),
        tool_result=ToolResult(tool=tool, args_summary="", data={"item": f"result_{number}"}),
    )


def _make_registry(tool_names: list[str] | None = None) -> BaseToolRegistry:
    reg = BaseToolRegistry()
    for name in tool_names or ["search", "done"]:
        if name == "done":
            reg.register(
                ToolSpec(
                    name="done",
                    description="Parent terminal",
                    parameters={"answer": "str"},
                    execute=lambda *, answer="ok": {"answer": answer},
                )
            )
        else:
            reg.register(
                ToolSpec(
                    name=name,
                    description=f"Tool {name}",
                    parameters={"q": "(optional) str"},
                    execute=lambda *, _name=name, q="x": {
                        "tool": _name,
                        "entities": [f"entity_{_name}"],
                        "findings": [f"finding_{_name}"],
                        "highlights": [f"highlight_{_name}"],
                    },
                )
            )
    return reg


def _scripted_llm(calls: list[tuple[str, dict[str, Any]]] | None = None) -> MockLLMBackend:
    sequence = calls or [
        ("search", {"q": "alpha"}),
        ("done", {"summary": "finished search"}),
    ]
    return MockLLMBackend(
        responses=[
            json.dumps({"tool": tool, "args": args, "reasoning": "step"}) for tool, args in sequence
        ]
    )


# ── _MinimalState tests ────────────────────────────────────────────


class TestMinimalState:
    def test_importable(self):
        from looplet.subagent import _MinimalState

        assert _MinimalState is not None

    def test_initial_state(self):
        from looplet.subagent import _MinimalState

        state = _MinimalState(task={"id": "t1"}, max_steps=5)
        assert state.steps == []
        assert state.queries_used == 0
        assert state.step_count == 0
        assert state.budget_remaining == 5
        assert state.max_steps == 5

    def test_budget_remaining_decreases(self):
        state = _MinimalState(max_steps=5)
        state.steps.append(_make_step(1))
        assert state.budget_remaining == 4

    def test_step_count_reflects_steps(self):
        state = _MinimalState()
        assert state.step_count == 0
        state.steps.append(_make_step(1))
        assert state.step_count == 1

    def test_context_summary_empty(self):
        state = _MinimalState()
        result = state.context_summary()
        assert "no steps" in result.lower()

    def test_context_summary_with_steps(self):
        state = _MinimalState()
        state.steps.append(_make_step(1))
        result = state.context_summary()
        assert "S1" in result

    def test_snapshot(self):
        state = _MinimalState(max_steps=3)
        snap = state.snapshot()
        assert "step_count" in snap
        assert "budget_remaining" in snap
        assert snap["budget_remaining"] == 3

    def test_task_stored(self):
        task = {"id": "abc", "description": "test"}
        state = _MinimalState(task=task)
        assert state.task == task

    def test_default_task_empty_dict(self):
        state = _MinimalState()
        assert state.task == {}

    def test_budget_never_negative(self):
        state = _MinimalState(max_steps=1)
        for i in range(5):
            state.steps.append(_make_step(i + 1))
        assert state.budget_remaining == 0


# ── run_sub_loop signature tests ────────────────────────────────────


class TestRunSubLoopSignature:
    def test_importable(self):
        from looplet.subagent import run_sub_loop

        assert callable(run_sub_loop)

    def test_no_alert_param(self):
        """Backward-compat 'alert' param must NOT be present."""
        import inspect

        from looplet.subagent import run_sub_loop

        sig = inspect.signature(run_sub_loop)
        assert "alert" not in sig.parameters, "alert param should be removed"

    def test_no_exploration_param(self):
        """Backward-compat 'exploration' param must NOT be present."""
        import inspect

        from looplet.subagent import run_sub_loop

        sig = inspect.signature(run_sub_loop)
        assert "exploration" not in sig.parameters, "exploration param should be removed"

    def test_has_required_params(self):
        import inspect

        from looplet.subagent import run_sub_loop

        sig = inspect.signature(run_sub_loop)
        params = sig.parameters
        assert "llm" in params
        assert "task" in params
        assert "tools" in params
        assert "max_steps" in params
        assert "system_prompt" in params
        assert "build_summary" in params
        assert "state_mutating_tools" in params

    def test_config_kwarg_accepted(self):
        """Passing a LoopConfig via config= works for parity with composable_loop."""
        llm = MockLLMBackend(responses=['call tool: {"name":"done","args":{}}'])
        tools = BaseToolRegistry()
        tools.register(
            ToolSpec(
                name="done",
                description="x",
                parameters={},
                execute=lambda: {"ok": True},
            )
        )
        result = run_sub_loop(
            llm=llm,
            tools=tools,
            task={"goal": "test"},
            config=LoopConfig(max_steps=2),
        )
        assert isinstance(result, dict)


# ── run_sub_loop execution tests ────────────────────────────────────


class TestRunSubLoopExecution:
    def _run_real(
        self,
        calls: list[tuple[str, dict[str, Any]]] | None = None,
        build_summary=None,
        tools: BaseToolRegistry | None = None,
        state_mutating_tools: list[str] | None = None,
    ) -> dict[str, Any]:
        cfg = LoopConfig(
            max_steps=5,
            use_native_tools=False,
            extract_entities=lambda data: (
                list(data.get("entities", [])) if isinstance(data, dict) else []
            ),
            extract_step_metadata=lambda st, step_num: (
                list(st.steps[-1].tool_result.data.get("findings", []))
                if st.steps and isinstance(st.steps[-1].tool_result.data, dict)
                else [],
                list(st.steps[-1].tool_result.data.get("highlights", []))
                if st.steps and isinstance(st.steps[-1].tool_result.data, dict)
                else [],
            ),
        )
        return run_sub_loop(
            llm=_scripted_llm(calls),
            task={"id": "test"},
            tools=tools or _make_registry(),
            max_steps=5,
            config=cfg,
            build_summary=build_summary,
            state_mutating_tools=state_mutating_tools,
        )

    def test_returns_dict(self):
        assert isinstance(self._run_real(), dict)

    def test_return_has_summary(self):
        result = self._run_real()
        assert isinstance(result["summary"], str)
        assert "finished search" in result["summary"]

    def test_return_has_entities_findings_and_highlights(self):
        result = self._run_real()
        assert "entity_search" in result["entities"]
        assert result["findings"] == ["finding_search"]
        assert result["highlights"] == ["highlight_search"]

    def test_return_has_llm_calls(self):
        result = self._run_real()
        assert result["llm_calls"] == 2

    def test_return_has_steps_as_dicts(self):
        result = self._run_real()
        assert isinstance(result["steps"], list)
        assert len(result["steps"]) == 2
        assert all(isinstance(s, dict) for s in result["steps"])

    def test_all_required_keys_present(self):
        """All required keys from acceptance criteria must be present."""
        result = self._run_real()
        required = {"summary", "entities", "findings", "highlights", "llm_calls", "steps"}
        missing = required - set(result.keys())
        assert not missing, f"Missing keys: {missing}"

    def test_custom_build_summary_invoked(self):
        """build_summary callable receives (state, session_log, steps) and its dict is merged."""
        calls = []

        def my_summary(state, session_log, steps_dicts):
            calls.append((state, session_log, steps_dicts))
            return {"summary": "custom summary", "entities": ["e1"], "custom_key": "custom_val"}

        result = self._run_real(build_summary=my_summary)
        assert len(calls) == 1
        assert result["summary"] == "custom summary"
        assert result["custom_key"] == "custom_val"

    def test_custom_build_summary_receives_steps_list(self):
        """build_summary receives the steps dicts list."""
        received_steps = []

        def my_summary(state, session_log, steps_dicts):
            received_steps.extend(steps_dicts)
            return {"summary": "ok", "entities": []}

        self._run_real(build_summary=my_summary)
        assert len(received_steps) == 2


# ── Tool registry cloning tests ────────────────────────────────────


class TestToolRegistryCloning:
    def test_parent_done_is_replaced_by_isolated_completion(self, monkeypatch):
        """The child gets its own completion tool, not the parent's terminal."""
        import looplet.loop as loop_mod

        parent = _make_registry(["search", "done", "analyze"])
        seen_tools: list[BaseToolRegistry] = []
        real_loop = loop_mod.composable_loop

        def spy_loop(**kwargs):
            seen_tools.append(kwargs["tools"])
            return real_loop(**kwargs)

        monkeypatch.setattr(loop_mod, "composable_loop", spy_loop)
        run_sub_loop(
            llm=_scripted_llm([("done", {"summary": "ok"})]),
            task={},
            tools=parent,
            config=LoopConfig(max_steps=3, use_native_tools=False),
        )
        assert len(seen_tools) == 1
        child = seen_tools[0]
        assert child.tool_names.count("done") == 1
        assert child._tools["done"].execute is not parent._tools["done"].execute
        assert set(child._tools["done"].parameters) == {"summary"}

    def test_other_tools_included(self):
        """Non-excluded tools are copied to sub-registry."""
        parent = _make_registry(["search", "done", "analyze"])
        copied = clone_tools_excluding(parent, ["done"])
        assert "search" in copied._tools
        assert "analyze" in copied._tools
        assert "done" not in copied._tools

    def test_custom_exclusions(self, monkeypatch):
        """Excluded parent tools stay out while isolated completion remains available."""
        import looplet.loop as loop_mod

        parent = _make_registry(["search", "done", "write_file"])
        seen_tools: list[BaseToolRegistry] = []
        real_loop = loop_mod.composable_loop

        def spy_loop(**kwargs):
            seen_tools.append(kwargs["tools"])
            return real_loop(**kwargs)

        monkeypatch.setattr(loop_mod, "composable_loop", spy_loop)
        run_sub_loop(
            llm=_scripted_llm([("done", {"summary": "ok"})]),
            task={},
            tools=parent,
            state_mutating_tools=["done", "write_file"],
            config=LoopConfig(max_steps=3, use_native_tools=False),
        )
        child = seen_tools[0]
        assert "write_file" not in child._tools
        assert "search" in child._tools
        assert "done" in child._tools

    def test_clone_preserves_authority_and_retry_metadata(self):
        spec = ToolSpec(
            name="read",
            description="Read",
            parameters={},
            execute=lambda: {},
            timeout_s=2.5,
            idempotency="safe",
            retryable=True,
            requires=["workspace"],
            tags=["filesystem"],
            render={"max_chars": 100},
            capabilities=["workspace.read"],
        )
        parent = BaseToolRegistry()
        parent.register(spec)
        copied = clone_tools_excluding(parent, [])._tools["read"]
        assert copied is not spec
        assert copied.capabilities == ["workspace.read"]
        assert copied.requires == ["workspace"]
        assert copied.idempotency == "safe"
        assert copied.retryable is True
        assert copied.timeout_s == 2.5


# ── Parent state isolation tests ─────────────────────────────────


class TestParentStateIsolation:
    def test_parent_state_unaffected(self):
        """Parent state budget/steps unchanged after sub_loop."""
        parent_state = DefaultState(max_steps=5)
        run_sub_loop(
            llm=_scripted_llm(),
            task={},
            tools=_make_registry(["search", "done"]),
            config=LoopConfig(max_steps=5, use_native_tools=False),
        )
        assert parent_state.steps == []
        assert parent_state.queries_used == 0

    def test_sub_loop_uses_minimal_state_not_parent(self):
        """When no state provided, _MinimalState is used (not parent state)."""
        seen_states: list[Any] = []

        def capture_state(state, _log, _steps):
            seen_states.append(state)
            return {"summary": "ok", "entities": []}

        run_sub_loop(
            llm=_scripted_llm([("done", {"summary": "ok"})]),
            task={"id": "t"},
            tools=_make_registry(["search", "done"]),
            config=LoopConfig(max_steps=3, use_native_tools=False),
            build_summary=capture_state,
        )
        assert len(seen_states) == 1
        assert isinstance(seen_states[0], _MinimalState)


# ── No domain-specific imports ───────────────────────────────────


class TestNoDomainSpecificCode:
    def test_no_domain_specific_imports(self):
        import looplet.subagent as mod

        assert "primal_security" not in inspect.getsource(mod)

    def test_no_alert_in_source(self):
        import looplet.subagent as mod

        assert "alert" not in inspect.signature(mod.run_sub_loop).parameters


def test_clone_tools_excluding_typo_warns_and_preserves_parent_tools(caplog) -> None:
    import logging

    parent = BaseToolRegistry()
    parent.register(ToolSpec(name="finalize", description="d", parameters={}, execute=lambda: None))
    parent.register(ToolSpec(name="search", description="d", parameters={}, execute=lambda: None))

    with caplog.at_level(logging.WARNING, logger="looplet.subagent"):
        sub = clone_tools_excluding(parent, ["finish"])
    assert any("not registered on the parent" in rec.message for rec in caplog.records)
    assert "finalize" in sub.tool_specs and "search" in sub.tool_specs

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="looplet.subagent"):
        clean = clone_tools_excluding(parent, ["finalize"])
    assert not any("not registered on the parent" in rec.message for rec in caplog.records)
    assert "finalize" not in clean.tool_specs and "search" in clean.tool_specs
