"""Immutable prompt-context projections shared by sync and async loops."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, replace
from typing import Any

from looplet.backend_contract import fast_clone
from looplet.context_plan import ContextPlan

__all__ = ["ContextProjection"]


def _detach_message(msg: Any) -> Any:
    """Detach a Message or dict without full deepcopy memo overhead."""
    if type(msg) is dict:
        return fast_clone(msg)
    msg_type = type(msg)
    if msg_type.__module__ == "looplet.conversation" and msg_type.__name__ == "Message":
        content = msg.content
        if type(content) is not str:
            content = [
                replace(b, data=fast_clone(b.data))
                if type(b).__module__ == "looplet.conversation"
                and type(b).__name__ == "ContentBlock"
                else fast_clone(b)
                for b in content
            ]
        tool_call = (
            replace(
                msg.tool_call,
                args=fast_clone(msg.tool_call.args),
                metadata=fast_clone(msg.tool_call.metadata),
            )
            if msg.tool_call is not None
            else None
        )
        tool_result = None
        if msg.tool_result is not None:
            error_detail = msg.tool_result.error_detail
            if error_detail is not None:
                if (
                    type(error_detail).__module__ == "looplet.types"
                    and type(error_detail).__name__ == "ToolError"
                ):
                    error_detail = replace(
                        error_detail,
                        context=fast_clone(error_detail.context),
                        recovery_hint=fast_clone(error_detail.recovery_hint),
                    )
                else:
                    error_detail = fast_clone(error_detail)
            tool_result = replace(
                msg.tool_result,
                data=fast_clone(msg.tool_result.data),
                error_detail=error_detail,
                warnings=fast_clone(msg.tool_result.warnings),
                metadata=fast_clone(msg.tool_result.metadata),
            )
        return replace(
            msg,
            content=content,
            tool_call=tool_call,
            tool_result=tool_result,
            metadata=fast_clone(msg.metadata),
        )
    return fast_clone(msg)


def model_turn_context(state: Any) -> dict[str, Any]:
    from looplet.assistant_turns import TURN_STATE_KEY

    metadata = getattr(state, "metadata", {})
    turns = metadata.get(TURN_STATE_KEY, {}) if isinstance(metadata, dict) else {}
    if not turns:
        return {}
    envelope = getattr(state, "run_envelope", None)
    run_id = envelope.run_id if envelope is not None else "run"
    return {
        "model_turn_id": f"{run_id}:turn-{turns['turn_count']}",
        "model_turn_number": turns["turn_count"],
    }


def invoke_context_callback(callback: Any, kwargs: dict[str, Any], state: Any) -> Any:
    extra = model_turn_context(state)
    if extra:
        parameters = inspect.signature(callback).parameters
        accepts_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
        )
        kwargs = {
            **kwargs,
            **{
                name: value for name, value in extra.items() if accepts_kwargs or name in parameters
            },
        }
    return callback(**kwargs)


@dataclass(frozen=True)
class ContextProjection:
    """The complete read-only context presented to a prompt renderer.

    The loop owns the live objects; renderers receive this snapshot so a
    projection cannot mutate execution state or depend on private loop
    fields. ``messages`` is a tuple to make the boundary immutable.
    """

    messages: tuple[Any, ...]
    default_prompt: str
    step_num: int
    task: Any = None
    tool_catalog: str = ""
    state_summary: dict[str, Any] | None = None
    context_history: str = ""
    session_log: str = ""
    briefing: str = ""
    memory: str = ""
    context_plan: ContextPlan | None = None
    scoped_context: str = ""
    scoped_context_plan: ContextPlan | None = None
    model_turn_id: str | None = None
    model_turn_number: int | None = None

    def __post_init__(self) -> None:
        """Detach nested prompt inputs from live loop state."""
        object.__setattr__(self, "messages", tuple(_detach_message(msg) for msg in self.messages))
        object.__setattr__(self, "task", fast_clone(self.task))
        object.__setattr__(self, "state_summary", fast_clone(self.state_summary))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly diagnostic view without live messages."""
        return {
            "message_count": len(self.messages),
            "default_prompt": self.default_prompt,
            "step_num": self.step_num,
            **(
                {"model_turn_id": self.model_turn_id, "model_turn_number": self.model_turn_number}
                if self.model_turn_id is not None
                else {}
            ),
            "task": fast_clone(self.task),
            "tool_catalog": self.tool_catalog,
            "state_summary": fast_clone(self.state_summary),
            "context_history": self.context_history,
            "session_log": self.session_log,
            "briefing": self.briefing,
            "memory": self.memory,
            "context_plan": self.context_plan.to_dict() if self.context_plan else None,
            "scoped_context": self.scoped_context,
            "scoped_context_plan": (
                self.scoped_context_plan.to_dict() if self.scoped_context_plan else None
            ),
        }
