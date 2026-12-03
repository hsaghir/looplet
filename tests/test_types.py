"""Tests for looplet.types - core data types and protocols."""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.smoke


# ── ToolCall tests ────────────────────────────────────────────────


class TestToolCallDefaults:
    def test_creation_with_required_fields(self):
        from looplet.types import ToolCall

        tc = ToolCall(tool="search")
        assert tc.tool == "search"

    def test_args_default_is_empty_dict(self):
        from looplet.types import ToolCall

        tc = ToolCall(tool="search")
        assert tc.args == {}

    def test_args_are_independent_per_instance(self):
        from looplet.types import ToolCall

        tc1 = ToolCall(tool="a")
        tc2 = ToolCall(tool="b")
        tc1.args["key"] = "val"
        assert "key" not in tc2.args

    def test_reasoning_defaults_to_empty_string(self):
        from looplet.types import ToolCall

        tc = ToolCall(tool="search")
        assert tc.reasoning == ""

    def test_call_id_auto_generated(self):
        from looplet.types import ToolCall

        tc = ToolCall(tool="search")
        assert tc.call_id
        assert isinstance(tc.call_id, str)

    def test_call_id_unique_per_instance(self):
        from looplet.types import ToolCall

        tc1 = ToolCall(tool="search")
        tc2 = ToolCall(tool="search")
        assert tc1.call_id != tc2.call_id


class TestToolCallCustomArgs:
    def test_custom_args(self):
        from looplet.types import ToolCall

        tc = ToolCall(tool="query", args={"limit": 10, "filter": "active"})
        assert tc.args["limit"] == 10
        assert tc.args["filter"] == "active"

    def test_custom_reasoning(self):
        from looplet.types import ToolCall

        tc = ToolCall(tool="query", reasoning="Need recent events")
        assert tc.reasoning == "Need recent events"

    def test_custom_call_id(self):
        from looplet.types import ToolCall

        tc = ToolCall(tool="query", call_id="my-id-123")
        assert tc.call_id == "my-id-123"

    def test_to_dict(self):
        from looplet.types import ToolCall

        tc = ToolCall(tool="search", args={"q": "test"}, reasoning="why", call_id="abc")
        d = tc.to_dict()
        assert d["tool"] == "search"
        assert d["args"] == {"q": "test"}
        assert d["reasoning"] == "why"
        assert d["call_id"] == "abc"


# ── ToolResult tests ──────────────────────────────────────────────


class TestToolResultWithoutError:
    def test_basic_construction(self):
        from looplet.types import ToolResult

        tr = ToolResult(tool="search", args_summary="q=test", data=["result1"])
        assert tr.tool == "search"
        assert tr.args_summary == "q=test"
        assert tr.data == ["result1"]

    def test_error_defaults_to_none(self):
        from looplet.types import ToolResult

        tr = ToolResult(tool="search", args_summary="q=test", data=[])
        assert tr.error is None

    def test_duration_ms_defaults_to_zero(self):
        from looplet.types import ToolResult

        tr = ToolResult(tool="search", args_summary="q=test", data=[])
        assert tr.duration_ms == 0.0

    def test_result_key_defaults_to_none(self):
        from looplet.types import ToolResult

        tr = ToolResult(tool="search", args_summary="q=test", data=[])
        assert tr.result_key is None

    def test_call_id_defaults_to_none(self):
        from looplet.types import ToolResult

        tr = ToolResult(tool="search", args_summary="q=test", data=[])
        assert tr.call_id is None


class TestToolResultWithError:
    def test_error_field(self):
        from looplet.types import ToolResult

        tr = ToolResult(tool="search", args_summary="q=test", data=None, error="timeout")
        assert tr.error == "timeout"

    def test_all_optional_fields(self):
        from looplet.types import ToolResult

        tr = ToolResult(
            tool="search",
            args_summary="q=test",
            data={"items": []},
            error=None,
            duration_ms=42.5,
            result_key="search_result",
            call_id="abc123",
        )
        assert tr.duration_ms == 42.5
        assert tr.result_key == "search_result"
        assert tr.call_id == "abc123"


# ── Step tests ────────────────────────────────────────────────────


class TestStepConstruction:
    def test_basic_construction(self):
        from looplet.types import Step, ToolCall, ToolResult

        tc = ToolCall(tool="search", call_id="id1")
        tr = ToolResult(tool="search", args_summary="q=test", data=[], call_id="id1")
        step = Step(number=1, tool_call=tc, tool_result=tr)
        assert step.number == 1
        assert step.tool_call is tc
        assert step.tool_result is tr

    def test_to_dict(self):
        from looplet.types import Step, ToolCall, ToolResult

        tc = ToolCall(tool="search", call_id="id1")
        tr = ToolResult(tool="search", args_summary="q=test", data=[], call_id="id1")
        step = Step(number=2, tool_call=tc, tool_result=tr)
        d = step.to_dict()
        assert d["step"] == 2
        assert "tool_call" in d
        assert "tool_result" in d

    def test_summary_success(self):
        from looplet.types import Step, ToolCall, ToolResult

        tc = ToolCall(tool="search")
        tr = ToolResult(tool="search", args_summary="q=test", data=["a", "b"])
        step = Step(number=1, tool_call=tc, tool_result=tr)
        summary = step.summary()
        assert "S1" in summary
        assert "search" in summary

    def test_summary_error(self):
        from looplet.types import Step, ToolCall, ToolResult

        tc = ToolCall(tool="search")
        tr = ToolResult(tool="search", args_summary="q=test", data=None, error="timeout")
        step = Step(number=3, tool_call=tc, tool_result=tr)
        summary = step.summary()
        assert "✗" in summary
        assert "ERROR" in summary

    def test_pretty_success_with_duration(self):
        from looplet.types import Step, ToolCall, ToolResult

        tc = ToolCall(tool="search")
        tr = ToolResult(
            tool="search",
            args_summary="q=test",
            data=["a", "b", "c"],
            duration_ms=182.4,
        )
        step = Step(number=1, tool_call=tc, tool_result=tr)
        pretty = step.pretty()
        assert pretty.startswith("#1 ✓ search(q=test)")
        assert "3 items" in pretty
        assert "[182ms]" in pretty

    def test_pretty_error(self):
        from looplet.types import Step, ToolCall, ToolResult

        tc = ToolCall(tool="shell")
        tr = ToolResult(
            tool="shell",
            args_summary="cmd=ls",
            data=None,
            error="permission denied",
        )
        step = Step(number=2, tool_call=tc, tool_result=tr)
        pretty = step.pretty()
        assert pretty.startswith("#2 ✗ shell(cmd=ls)")
        assert "permission denied" in pretty

    def test_pretty_no_duration_when_zero(self):
        from looplet.types import Step, ToolCall, ToolResult

        tc = ToolCall(tool="noop")
        tr = ToolResult(tool="noop", args_summary="", data=None)
        step = Step(number=1, tool_call=tc, tool_result=tr)
        assert "ms" not in step.pretty()


# ── AgentState Protocol compliance ───────────────────────────────


def test_disk_history_charge_total_tracks_mutations_and_snapshots():
    from looplet._storage import DiskBackedList
    from looplet.harness import _restore_step
    from looplet.types import DefaultState, Step, ToolCall, ToolResult

    def step(number, free=False):
        return Step(
            number,
            ToolCall("work"),
            ToolResult("work", "", {"number": number}),
            metadata={"budget_free": free},
        )

    history = DiskBackedList(
        lambda value: value.to_full_dict(),
        _restore_step,
        [step(1), step(2, True), step(3)],
        preserve_python=True,
        weight=DefaultState._step_charge,
    )
    state = DefaultState(steps=history, max_steps=100)
    snapshot = history.snapshot()
    operations = [
        lambda: history.append(step(4, True)),
        lambda: history.insert(1, step(5)),
        lambda: history.__setitem__(0, step(6, True)),
        lambda: history.__setitem__(slice(1, 3), [step(7), step(8), step(9, True)]),
        lambda: history.__setitem__(slice(None, None, 2), [step(10, True)] * 3),
        lambda: history.__delitem__(slice(None, None, 2)),
        lambda: history.reverse(),
        lambda: history.sort(key=lambda value: value.number),
        lambda: history.pop(),
        lambda: history.clear(),
    ]
    for operation in operations:
        operation()
        expected = 100 - sum(DefaultState._step_charge(value) for value in history)
        assert state.budget_remaining == expected
    assert len(snapshot) == 3
    assert snapshot._records.total_weight == 2
    assert snapshot[0].number == 1


def test_cached_step_budget_changes_do_not_serialize_results(monkeypatch):
    from looplet._storage import DiskBackedList
    from looplet.harness import _restore_step
    from looplet.types import DefaultState, Step, ToolCall, ToolResult

    step = Step(1, ToolCall("work"), ToolResult("work", "", {"payload": "complete"}))
    history = DiskBackedList(
        lambda value: value.to_full_dict(),
        _restore_step,
        [step],
        weight=DefaultState._step_charge,
    )
    state = DefaultState(steps=history, max_steps=4)

    def refuse_serialization(value):
        raise AssertionError("budget access must not serialize result payloads")

    monkeypatch.setattr(history, "_dumps", refuse_serialization)
    assert state.budget_remaining == 3
    step.metadata["budget_free"] = True
    assert state.budget_remaining == 4
    state.budget_remaining = 2
    assert state.budget_remaining == 2
    step.metadata["budget_free"] = False
    assert state.budget_remaining == 1


class ConcreteAgentState:
    """Minimal concrete implementation of AgentState Protocol."""

    def __init__(self):
        self.steps = []
        self.queries_used = 0

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def budget_remaining(self) -> int:
        return 10 - self.queries_used

    def context_summary(self) -> str:
        return f"steps={self.step_count}"

    def snapshot(self) -> dict:
        return {"step_count": self.step_count, "queries_used": self.queries_used}


class TestAgentStateProtocol:
    def test_isinstance_check(self):
        from looplet.types import AgentState

        state = ConcreteAgentState()
        assert isinstance(state, AgentState)

    def test_missing_steps_fails(self):
        from looplet.types import AgentState

        class BadState:
            queries_used = 0

            @property
            def step_count(self):
                return 0

            @property
            def budget_remaining(self):
                return 0

            def context_summary(self):
                return ""

            def snapshot(self):
                return {}

        # Protocol runtime check relies on attributes - missing 'steps'
        bad = BadState()
        assert not isinstance(bad, AgentState)

    def test_properties_work(self):
        state = ConcreteAgentState()
        assert state.step_count == 0
        assert state.budget_remaining == 10
        assert state.context_summary() == "steps=0"
        assert state.snapshot() == {"step_count": 0, "queries_used": 0}


# ── LLMBackend Protocol compliance ───────────────────────────────


class ConcreteLLMBackend:
    """Minimal concrete implementation of LLMBackend Protocol."""

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float = 0.2,
    ) -> str:
        return f"response to: {prompt[:20]}"


class TestLLMBackendProtocol:
    def test_isinstance_check(self):
        from looplet.types import LLMBackend

        backend = ConcreteLLMBackend()
        assert isinstance(backend, LLMBackend)

    def test_missing_generate_fails(self):
        from looplet.types import LLMBackend

        class BadBackend:
            pass

        assert not isinstance(BadBackend(), LLMBackend)

    def test_generate_called(self):
        backend = ConcreteLLMBackend()
        result = backend.generate("hello world", max_tokens=100, temperature=0.5)
        assert "response to" in result


# ── Export check ──────────────────────────────────────────────────


class TestExports:
    def test_all_types_exported_from_looplet(self):
        import looplet as oh

        for name in ["ToolCall", "ToolResult", "Step", "DefaultState", "LLMBackend"]:
            assert hasattr(oh, name), f"{name} not exported from looplet"

    def test_agent_state_importable(self):
        from looplet.types import AgentState

        assert AgentState is not None


class TestStepFormattingAndDictKeys:
    @staticmethod
    def _step(data: object, *, tool: str = "t") -> Any:
        from looplet.types import Step, ToolCall, ToolResult

        return Step(
            number=3,
            tool_call=ToolCall(tool=tool, args={}, reasoning=""),
            tool_result=ToolResult(
                tool=tool,
                args_summary="path=/x",
                data=data,
                duration_ms=0.0,
            ),
        )

    def test_single_list_value_shows_list_length(self) -> None:
        out = self._step({"files": ["a.txt", "b.txt", "c.txt"]}, tool="list_files").pretty()
        assert "3 files" in out
        assert "1 keys" not in out

    def test_multiple_lists_falls_back_to_key_count(self) -> None:
        out = self._step({"files": ["a"], "errors": ["x"]}, tool="list_files").pretty()
        assert "2 keys" in out

    def test_non_list_dict_still_shows_key_count(self) -> None:
        out = self._step({"name": "Alice", "age": 30}, tool="list_files").pretty()
        assert "2 keys" in out

    def test_needs_approval_surfaces_in_pretty(self) -> None:
        out = self._step(
            {"needs_approval": True, "approval_description": "Delete /tmp/x?"}
        ).pretty()
        assert "⏸ awaiting approval" in out
        assert "Delete /tmp/x?" in out

    def test_approval_without_description(self) -> None:
        assert "⏸ awaiting approval" in self._step({"needs_approval": True}).pretty()

    def test_approval_description_is_truncated(self) -> None:
        out = self._step({"needs_approval": True, "approval_description": "x" * 200}).pretty()
        assert "⏸ awaiting approval" in out
        assert len(out) < 250

    def test_single_string_value_dict(self) -> None:
        out = self._step({"answer": "hello world"}).pretty()
        assert "answer: hello world" in out
        assert "1 keys" not in out

    def test_single_int_value_dict(self) -> None:
        assert "count: 42" in self._step({"count": 42}).pretty()

    def test_single_long_string_is_truncated(self) -> None:
        out = self._step({"answer": "x" * 200}).pretty()
        assert "answer: " in out
        assert "..." in out

    def test_two_scalar_keys_still_shows_key_count(self) -> None:
        assert "2 keys" in self._step({"answer": "hi", "meta": "there"}).pretty()

    def test_summary_dict_with_total_key(self) -> None:
        s = self._step({"total": 42, "rows": [1, 2]}, tool="q").summary()
        assert "42" in s and "?" not in s

    def test_summary_dict_without_total_shows_preview(self) -> None:
        s = self._step({"hits": 5, "results": ["a", "b"]}, tool="search").summary()
        assert "hits: 5" in s and "results: (2)" in s and "?" not in s

    def test_summary_dict_single_scalar(self) -> None:
        assert "result: 99" in self._step({"result": 99}, tool="calc").summary()

    def test_summary_large_dict_truncated(self) -> None:
        assert "10 keys" in self._step({f"key_{i}": i for i in range(10)}).summary()

    def test_summary_empty_dict(self) -> None:
        assert "?" not in self._step({}).summary()

    def test_to_dict_uses_tool_call_and_tool_result_keys(self) -> None:
        d = self._step([], tool="search").to_dict()
        assert "tool_call" in d and "tool_result" in d
        assert "call" not in d and "result" not in d
