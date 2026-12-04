"""Integration tests: CompactService + ThresholdCompactHook emit compaction boundaries."""

from __future__ import annotations

from looplet import (
    ContextBudget,
    DefaultCompactService,
    LifecycleEvent,
    ThresholdCompactHook,
    run_compact,
)
from looplet.conversation import Conversation, Message, MessageRole
from looplet.session import SessionLog
from looplet.types import DefaultState, ToolCall, ToolResult


def _populate_history(n_steps: int = 5) -> tuple[DefaultState, SessionLog, Conversation]:
    state = DefaultState()
    log = SessionLog()
    conv = Conversation()
    conv.append(Message(role=MessageRole.USER, content="Investigate the logs."))
    for i in range(1, n_steps + 1):
        tc = ToolCall(tool="read", args={"step": i}, reasoning="r" * 40, call_id=f"c{i}")
        tr = ToolResult(
            tool="read",
            args_summary=f"step={i}",
            data={"rows": [{"x": i}] * 50, "blob": "A" * 2_000},
            result_key=f"k{i}",
            call_id=f"c{i}",
        )
        conv.append(
            Message(
                role=MessageRole.ASSISTANT, content="", tool_call=tc, metadata={"step_number": i}
            )
        )
        conv.append(
            Message(
                role=MessageRole.TOOL,
                content="A" * 2_000,
                tool_result=tr,
                metadata={"step_number": i, "tool_call_id": f"c{i}"},
            )
        )
        log.record(
            step=i,
            theory="t",
            tool="read",
            reasoning="r" * 40,
            entities=[f"e{i}"],
            findings=[f"f{i}"],
            highlights=[],
            recall_key=f"k{i}",
        )
    return state, log, conv


class TestCompactServiceBoundary:
    def test_proactive_compact_records_boundary_and_preserves_across_recompact(self):
        state, log, conv = _populate_history(5)
        hook = ThresholdCompactHook(
            ContextBudget(context_window=1_000, warning_at=200, error_at=400, compact_buffer=50)
        )
        assert hook.should_compact(state, log, conv, step_num=6) is True

        seen_events: list[LifecycleEvent] = []

        class Observer:
            def on_event(self, payload):
                seen_events.append(payload.event)

        service = DefaultCompactService(
            keep_recent=2, keep_recent_tool_results=1, use_llm_summary=False
        )
        outcome = run_compact(
            service,
            hooks=[Observer()],
            state=state,
            session_log=log,
            llm=None,  # type: ignore[arg-type]
            conversation=conv,
            step_num=6,
            reason="proactive",
        )
        assert outcome.compacted is True
        assert seen_events == [LifecycleEvent.PRE_COMPACT, LifecycleEvent.POST_COMPACT]
        boundaries = conv.find_compaction_boundaries()
        assert len(boundaries) == 1
        assert boundaries[0].metadata["kind"] == "compaction_boundary"
        assert boundaries[0].metadata["dropped_message_count"] > 0

        # A second compaction preserves earlier compaction boundaries.
        for i in range(6, 10):
            conv.append(Message(role=MessageRole.ASSISTANT, content=f"step {i}"))
            conv.append(Message(role=MessageRole.TOOL, content="more output " * 20))
            log.record(step=i, theory="t", tool="read", reasoning="r", entities=[], findings=[])
        run_compact(
            service,
            hooks=[],
            state=state,
            session_log=log,
            llm=None,  # type: ignore[arg-type]
            conversation=conv,
            step_num=10,
            reason="proactive",
        )
        assert len(conv.find_compaction_boundaries()) == 2

    def test_compact_service_without_conversation_does_not_raise(self):
        state, log, _ = _populate_history(6)
        outcome = run_compact(
            DefaultCompactService(use_llm_summary=False),
            hooks=[],
            state=state,
            session_log=log,
            llm=None,  # type: ignore[arg-type]
            conversation=None,
            step_num=7,
            reason="proactive",
        )
        assert outcome.compacted is True
