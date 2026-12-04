"""Tests for ContextPressureEvent emitted by ThresholdCompactHook.

This test locks in:

1. ``ContextPressureEvent`` dataclass in ``looplet.streaming`` with
   ``level``, ``estimated_tokens``, ``threshold``, ``context_window``,
   ``percent_used``.
2. ``ThresholdCompactHook(..., emitter=...)`` emits one event per tier
   transition (``ok`` -> ``warning`` -> ``compact`` -> ``blocking``),
   and does not re-emit when staying in the same tier.
3. Downgrades (pressure dropping after compaction) emit a fresh ``ok``
   event so consumers can clear a warning UI.
4. No emitter attached -> silent no-op.
"""

from __future__ import annotations

from looplet.budget import ContextBudget, ThresholdCompactHook
from looplet.conversation import Conversation, Message, MessageRole
from looplet.session import SessionLog
from looplet.streaming import ContextPressureEvent
from looplet.types import DefaultState


class _CaptureEmitter:
    def __init__(self) -> None:
        self.events: list = []

    def emit(self, event) -> None:
        self.events.append(event)


def _mk_conversation(payload_chars: int) -> Conversation:
    conv = Conversation()
    conv.append(Message(role=MessageRole.USER, content="A" * payload_chars))
    return conv


class TestContextPressureEvent:
    def test_event_shape(self):
        ev = ContextPressureEvent(
            level="warning",
            estimated_tokens=100_000,
            threshold=110_000,
            context_window=128_000,
            percent_used=78.1,
        )
        assert ev.event_type == "ContextPressureEvent"
        assert ev.level == "warning"
        assert ev.estimated_tokens == 100_000
        assert ev.percent_used == 78.1


class TestHookEmitsPressure:
    def test_ok_level_emitted_when_under_all_thresholds(self):
        emitter = _CaptureEmitter()
        hook = ThresholdCompactHook(ContextBudget.for_window(128_000), emitter=emitter)
        hook.should_compact(DefaultState(), SessionLog(), _mk_conversation(40), step_num=1)
        assert len(emitter.events) == 1
        ev = emitter.events[-1]
        assert isinstance(ev, ContextPressureEvent)
        assert ev.level == "ok"

    def test_tier_transitions_emit_once_per_change_and_downgrade(self):
        emitter = _CaptureEmitter()
        budget = ContextBudget(
            context_window=20_000,
            warning_at=12_000,
            error_at=16_000,
            compact_buffer=2_000,
        )
        hook = ThresholdCompactHook(budget, emitter=emitter)
        state = DefaultState()
        log = SessionLog()

        # Warning band (~13_000 tokens = 52_000 chars)
        assert hook.should_compact(state, log, _mk_conversation(52_000), step_num=1) is False
        # Staying in warning band should not emit a duplicate event
        assert hook.should_compact(state, log, _mk_conversation(52_400), step_num=2) is False
        # Compact ("error") band (~16_500 tokens = 66_000 chars)
        assert hook.should_compact(state, log, _mk_conversation(66_000), step_num=3) is True
        # Blocking band (~18_500 tokens = 74_000 chars)
        assert hook.should_compact(state, log, _mk_conversation(74_000), step_num=4) is True
        # Downgrade after compaction back to ok
        assert hook.should_compact(state, log, _mk_conversation(400), step_num=5) is False

        levels = [e.level for e in emitter.events if isinstance(e, ContextPressureEvent)]
        assert levels == ["warning", "compact", "blocking", "ok"]

    def test_no_emitter_no_error(self):
        hook = ThresholdCompactHook(ContextBudget())
        assert (
            hook.should_compact(DefaultState(), SessionLog(), _mk_conversation(40), step_num=1)
            is False
        )

    def test_live_loop_emits_pressure_events_and_compacts(self):
        import json

        from looplet import (
            DefaultCompactService,
            LoopConfig,
            MockLLMBackend,
            composable_loop,
            tool,
            tools_from,
        )

        emitter = _CaptureEmitter()

        @tool
        def read_chunk(n: int) -> dict:
            return {"chunk": "X" * 3_000, "n": n}

        budget = ContextBudget(
            context_window=2_000,
            warning_at=500,
            error_at=1_000,
            compact_buffer=200,
        )
        hook = ThresholdCompactHook(budget, emitter=emitter)
        conv = Conversation()
        responses = [json.dumps({"tool": "read_chunk", "args": {"n": i}}) for i in range(1, 5)] + [
            '{"tool":"done","args":{"summary":"ok"}}'
        ]
        list(
            composable_loop(
                llm=MockLLMBackend(responses=responses),
                tools=tools_from([read_chunk], include_done=True),
                state=DefaultState(max_steps=6),
                hooks=[hook],
                config=LoopConfig(
                    max_steps=6,
                    use_native_tools=False,
                    compact_service=DefaultCompactService(
                        keep_recent=1, keep_recent_tool_results=1, use_llm_summary=False
                    ),
                ),
                conversation=conv,
            )
        )
        levels = [e.level for e in emitter.events if isinstance(e, ContextPressureEvent)]
        assert levels[0] == "ok"
        assert any(level in ("compact", "blocking") for level in levels)
        assert hook.fired_at
        assert conv.find_compaction_boundaries()
