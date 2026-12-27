"""Unit tests for ``LoopConfig.turn_checkpoint`` durable boundary capture."""

from __future__ import annotations

import pytest

from looplet import (
    BaseToolRegistry,
    DefaultState,
    LoopConfig,
    MockLLMBackend,
    RunEnvelope,
    ToolSpec,
    composable_loop,
    register_done_tool,
)
from looplet.checkpoint import Checkpoint


def _registry() -> BaseToolRegistry:
    reg = BaseToolRegistry()
    reg.register(
        ToolSpec(
            name="record_note",
            description="Record a note.",
            parameters={"text": {"type": "string"}},
            execute=lambda ctx, *, text: {"saved": text},
        )
    )
    register_done_tool(reg)
    return reg


def test_turn_checkpoint_captures_consistent_boundary_and_resumes_cleanly() -> None:
    captured: list[tuple[int, Checkpoint]] = []

    def publish(step: int, build) -> None:
        captured.append((step, build()))

    llm = MockLLMBackend(
        responses=[
            '{"tool": "record_note", "args": {"text": "turn-1"}}',
            '{"tool": "done", "args": {"summary": "finished"}}',
        ]
    )
    state = DefaultState()
    cfg = LoopConfig(
        max_steps=6,
        max_model_calls=6,
        done_tool="done",
        use_native_tools=False,
        turn_checkpoint=publish,
        run_envelope=RunEnvelope(run_id="src-run", tenant_id="t1"),
    )
    list(
        composable_loop(
            llm,
            "Record one note and finish.",
            tools=_registry(),
            state=state,
            config=cfg,
            system_prompt="You are concise.",
        )
    )
    assert len(state.steps) >= 2
    assert len(captured) == 1
    boundary_step, ckpt = captured[0]
    assert boundary_step == 1
    assert not ckpt.is_terminal
    assert ckpt.run_phase == "prompting"
    assert ckpt.conversation_data is not None
    assert ckpt.run_envelope == {"run_id": "src-run", "tenant_id": "t1"}


def test_turn_checkpoint_failure_aborts_loop_fail_closed() -> None:
    def reject(step: int, build) -> None:
        raise RuntimeError("kernel did not commit boundary")

    llm = MockLLMBackend(
        responses=[
            '{"tool": "record_note", "args": {"text": "turn-1"}}',
            '{"tool": "done", "args": {"summary": "should not run"}}',
        ]
    )
    cfg = LoopConfig(
        max_steps=6,
        max_model_calls=6,
        done_tool="done",
        use_native_tools=False,
        turn_checkpoint=reject,
    )
    with pytest.raises(RuntimeError, match="kernel did not commit boundary"):
        list(
            composable_loop(
                llm,
                "Record one note and finish.",
                tools=_registry(),
                state=DefaultState(),
                config=cfg,
                system_prompt="You are concise.",
            )
        )
    # Must fail before issuing the second model call.
    assert llm.calls == 1
