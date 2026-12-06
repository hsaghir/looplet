"""Hooks that police how often and how deep the agent uses its tools.

Two universal footguns any agent harness has to guard against:

1. **Runaway tool repetition** - an agent calls the same tool 50 times,
   exhausting budget without making progress.  :class:`PerToolLimitHook`
   caps cumulative calls per tool name and blocks further invocations
   with an informative ``ToolResult.error`` once the cap is reached.

2. **Silent budget exhaustion** - the loop's ``max_steps`` runs out
   mid-task and the agent has no warning that it should start
   wrapping up.  :class:`BudgetWarningHook` injects a briefing nudge
   when the remaining fraction of the budget drops below a threshold.

Neither hook knows anything about tool semantics or task domain; both
operate purely on :class:`AgentState`, :class:`ToolCall`, and counters
the loop already maintains.

Typical use::

    from looplet.limits import BudgetWarningHook, PerToolLimitHook

    limit_hook = PerToolLimitHook(limits={"search": 20, "fetch": 50})
    warn_hook = BudgetWarningHook(thresholds=(0.5, 0.2))

    config = LoopConfig(hooks=[limit_hook, warn_hook], ...)

The module has zero third-party dependencies.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Iterable
from typing import Any, Callable

from looplet.hook_decision import HookDecision, Stop
from looplet.types import ErrorKind, ToolCall, ToolError, ToolResult

__all__ = ["PerToolLimitHook", "BudgetWarningHook", "ToolCallBudgetHook", "SettlementHook"]


class ToolCallBudgetHook:
    """Stop a run after a bounded number of dispatches, including free calls.

    Reserve calls before dispatch so concurrent batches cannot overshoot.
    This is a dispatch guard, not a provider-request or billing limit. Hosts
    requiring physical model-call admission should set ``max_model_calls``.
    """

    def __init__(self, max_calls: int = 60) -> None:
        if type(max_calls) is not int or max_calls <= 0:
            raise ValueError("max_calls must be a positive integer")
        self.max_calls = max_calls
        self.calls = 0

    def to_config(self) -> dict[str, Any]:
        return {"max_calls": self.max_calls}

    def provenance_config(self) -> dict[str, Any]:
        """Describe the dispatch ceiling without its consumed count."""
        return self.to_config()

    def pre_dispatch(
        self, state: Any, session_log: Any, tool_call: ToolCall, step_num: int
    ) -> ToolResult | None:
        if self.calls >= self.max_calls:
            message = f"Tool call budget exhausted ({self.calls}/{self.max_calls})"
            return ToolResult(
                tool=tool_call.tool,
                args_summary="",
                data=None,
                error=message,
                error_detail=ToolError(
                    kind=ErrorKind.VALIDATION,
                    message=message,
                    retriable=False,
                    context={"tool_call_budget": self.max_calls, "used": self.calls},
                ),
            )
        self.calls += 1
        return None

    def post_dispatch(
        self, state: Any, session_log: Any, tool_call: Any, tool_result: Any, step_num: int
    ) -> HookDecision | None:
        if self.calls >= self.max_calls:
            return Stop("tool_call_budget")
        return None


# ── Per-tool usage cap ──────────────────────────────────────────


class PerToolLimitHook:
    """Cap how many times each tool may be invoked over a single loop.

    Wired through the loop's ``pre_dispatch`` slot: once a tool's
    cumulative invocation count reaches its limit, subsequent calls
    short-circuit with a ``ToolResult.error`` explaining the cap.
    The agent sees the error in the next prompt and can adjust its
    strategy.

    Args:
        limits: Mapping of tool name to max invocations.  Tools not
            listed fall back to ``default_limit``.
        default_limit: Max invocations for any tool not in ``limits``.
            ``None`` means unlimited.  At least one of ``limits`` or
            ``default_limit`` must be provided.
        message: Message template for the short-circuit error.
            Substitutions available: ``{tool}``, ``{limit}``,
            ``{used}``.

    Attributes:
        counts: Read-only counter of calls seen so far.
    """

    def __init__(
        self,
        *,
        limits: dict[str, int] | None = None,
        default_limit: int | None = None,
        message: str = (
            "Tool '{tool}' reached its per-loop limit ({used}/{limit}). Try a different approach."
        ),
    ) -> None:
        if limits is not None and any(v < 0 for v in limits.values()):
            raise ValueError("limits values must be >= 0")
        if default_limit is not None and default_limit < 0:
            raise ValueError("default_limit must be >= 0")
        if limits is None and default_limit is None:
            raise TypeError(
                "PerToolLimitHook requires at least one of limits={...} "
                "or default_limit=N. Example:\n"
                "  PerToolLimitHook(default_limit=10)\n"
                '  PerToolLimitHook(limits={"search": 3, "bash": 5})\n'
                '  PerToolLimitHook(default_limit=10, limits={"search": 3})'
            )
        self._limits = dict(limits or {})
        self._default_limit = default_limit
        self._message = message
        self._counts: Counter[str] = Counter()

    @property
    def counts(self) -> dict[str, int]:
        """Snapshot of cumulative call counts per tool."""
        return dict(self._counts)

    def reset(self) -> None:
        """Clear all counters - useful between runs."""
        self._counts.clear()

    def to_config(self) -> dict[str, Any]:
        """Round-trip kwargs for ``preset_to_cartridge``."""
        return {
            "limits": dict(self._limits),
            "default_limit": self._default_limit,
            "message": self._message,
        }

    def provenance_config(self) -> dict[str, Any]:
        """Describe per-tool limits without runtime call counts."""
        return self.to_config()

    # ── LoopHook slot ─────────────────────────────────────────

    def pre_dispatch(
        self,
        state: Any,
        session_log: Any,
        tool_call: ToolCall,
        step_num: int,
    ) -> ToolResult | None:
        tool = getattr(tool_call, "tool", "")
        limit = self._limits.get(tool, self._default_limit)
        if limit is None:
            return None  # unlimited

        used = self._counts[tool]
        if used >= limit:
            msg = self._message.format(tool=tool, limit=limit, used=used)
            return ToolResult(
                tool=tool,
                args_summary=getattr(tool_call, "args_summary", "") or "",
                data=None,
                error=msg,
                error_detail=ToolError(
                    kind=ErrorKind.VALIDATION,
                    message=msg,
                    retriable=False,
                    context={"per_tool_limit": limit, "used": used},
                ),
            )

        # Count this call.  We increment here (pre-dispatch) so that
        # even tool errors consume budget - the cap is on attempts,
        # not successes.
        self._counts[tool] = used + 1
        return None


# ── Low-budget warning ──────────────────────────────────────────


class BudgetWarningHook:
    """Inject a briefing warning when remaining budget crosses a threshold.

    Fires once per threshold - e.g. with ``thresholds=(0.5, 0.25, 0.1)``
    the agent sees three escalating nudges as ``max_steps`` runs out.
    Thresholds are fractions of the total budget (``state.step_count``
    relative to an inferred ``total``), monotonically decreasing.

    The ``total`` is read from ``state.step_count + state.budget_remaining``
    on first fire so the hook works with any ``AgentState`` that
    satisfies the protocol - no configuration required.

    Args:
        thresholds: Fractions in ``(0, 1)``, one warning per fraction.
            Ordered high-to-low internally.
        message: Callable ``(remaining_fraction, remaining_steps) -> str``
            producing the nudge text, or a plain string.  A plain
            string gets ``{remaining_pct}`` and ``{remaining_steps}``
            substitutions.

    Example::

        warn = BudgetWarningHook(
            thresholds=(0.5, 0.25, 0.1),
            message=(
                "[budget] {remaining_pct:.0%} of your step budget left "
                "({remaining_steps} steps). Start consolidating."
            ),
        )
    """

    def __init__(
        self,
        *,
        thresholds: tuple[float, ...] = (0.5, 0.2),
        message: str | Callable[[float, int], str] = (
            "[low budget] {remaining_pct:.0%} of step budget remaining "
            "({remaining_steps} steps). Start consolidating."
        ),
    ) -> None:
        for t in thresholds:
            if not 0.0 < t < 1.0:
                raise ValueError("thresholds must be in (0, 1)")
        # Descending so we check the largest (earliest) first.
        self._thresholds = tuple(sorted(set(thresholds), reverse=True))
        self._message = message
        self._fired: set[float] = set()
        self._total: int | None = None

    @property
    def fired_thresholds(self) -> set[float]:
        """Snapshot of thresholds that have already fired."""
        return set(self._fired)

    def reset(self) -> None:
        """Clear fired-threshold memory - useful between runs."""
        self._fired.clear()
        self._total = None

    def provenance_config(self) -> dict[str, Any]:
        """Describe actual thresholds and message policy without firing state."""
        return {"thresholds": list(self._thresholds), "message": self._message}

    def to_config(self) -> dict[str, Any]:
        """Round-trip kwargs for ``preset_to_cartridge``.

        Round-trips when ``message`` is a string (the common case);
        when it's a callable, returns the default-message form so the
        reloaded hook is at least functional. Callable messages are
        not portable across processes by design.
        """
        return {
            "thresholds": list(self._thresholds),
            "message": self._message
            if isinstance(self._message, str)
            else (
                "[low budget] {remaining_pct:.0%} of step budget remaining "
                "({remaining_steps} steps). Start consolidating."
            ),
        }

    # ── LoopHook slot ─────────────────────────────────────────

    def post_dispatch(
        self,
        state: Any,
        session_log: Any,
        tool_call: Any,
        tool_result: Any,
        step_num: int,
    ) -> str | None:
        used = int(getattr(state, "step_count", 0) or 0)
        remaining = int(getattr(state, "budget_remaining", 0) or 0)

        if self._total is None:
            total = used + remaining
            if total <= 0:
                return None  # no budget to warn against
            self._total = total

        if self._total <= 0:
            return None

        frac = remaining / self._total
        for t in self._thresholds:
            if frac <= t and t not in self._fired:
                self._fired.add(t)
                if callable(self._message):
                    return self._message(frac, remaining)
                return self._message.format(
                    remaining_pct=frac,
                    remaining_steps=remaining,
                )
        return None


class SettlementHook:
    """Reserve final step/call/time headroom for persistence and terminal wrap-up.

    When remaining steps, model calls, tokens, or wall-clock seconds enter the
    configured reserve, :class:`SettlementHook` injects a wrap-up directive in
    ``pre_prompt`` and blocks non-settlement tools in ``pre_dispatch`` so the
    agent can commit final state and invoke a terminal tool cleanly before hard
    termination.
    """

    def __init__(
        self,
        *,
        reserve_steps: int = 1,
        reserve_calls: int = 0,
        reserve_tokens: int = 0,
        reserve_seconds: float = 0.0,
        allowed_tools: Iterable[str] = (),
        blocked_tools: Iterable[str] | None = None,
        message: str = (
            "Budget or deadline reserve reached. Do not start new exploration or "
            "side-effecting work; persist your findings and call the terminal tool now."
        ),
    ) -> None:
        if type(reserve_steps) is not int or reserve_steps < 0:
            raise ValueError("reserve_steps must be a nonnegative integer")
        if type(reserve_calls) is not int or reserve_calls < 0:
            raise ValueError("reserve_calls must be a nonnegative integer")
        if type(reserve_tokens) is not int or reserve_tokens < 0:
            raise ValueError("reserve_tokens must be a nonnegative integer")
        if (
            isinstance(reserve_seconds, bool)
            or not isinstance(reserve_seconds, (int, float))
            or not math.isfinite(reserve_seconds)
            or reserve_seconds < 0
        ):
            raise ValueError("reserve_seconds must be a finite nonnegative number")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be a non-empty string")
        self.reserve_steps = reserve_steps
        self.reserve_calls = reserve_calls
        self.reserve_tokens = reserve_tokens
        self.reserve_seconds = float(reserve_seconds)
        self.allowed_tools: frozenset[str] = frozenset(str(t) for t in allowed_tools)
        self.blocked_tools: frozenset[str] | None = (
            frozenset(str(t) for t in blocked_tools) if blocked_tools is not None else None
        )
        self.message = message.strip()
        self._loop_ctx: Any = None
        self._terminal_tools: frozenset[str] = frozenset({"done"})
        self._settling = False

    @property
    def is_settling(self) -> bool:
        return self._settling

    def to_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "reserve_steps": self.reserve_steps,
            "reserve_calls": self.reserve_calls,
            "reserve_tokens": self.reserve_tokens,
            "reserve_seconds": self.reserve_seconds,
            "allowed_tools": sorted(self.allowed_tools),
            "message": self.message,
        }
        if self.blocked_tools is not None:
            cfg["blocked_tools"] = sorted(self.blocked_tools)
        return cfg

    def provenance_config(self) -> dict[str, Any]:
        return self.to_config()

    def bind(self, loop_ctx: Any) -> None:
        self._loop_ctx = loop_ctx
        if loop_ctx is not None:
            setattr(loop_ctx, "_settling", self._settling)
        config = getattr(loop_ctx, "config", None)
        if config is not None:
            names = {
                getattr(config, "done_tool", "done"),
                *(getattr(config, "done_tools", ()) or ()),
            }
            self._terminal_tools = frozenset(str(n) for n in names if n)

    def pre_loop(self, state: Any, session_log: Any, context: Any) -> None:
        del state, session_log, context
        self._settling = False
        if self._loop_ctx is not None:
            setattr(self._loop_ctx, "_settling", False)

    def _mark_settling(self) -> bool:
        self._settling = True
        if self._loop_ctx is not None:
            setattr(self._loop_ctx, "_settling", True)
        return True

    def _should_settle(self, state: Any) -> bool:
        if self._settling:
            return self._mark_settling()

        remaining_steps = getattr(state, "budget_remaining", None)
        if (
            self.reserve_steps > 0
            and type(remaining_steps) is int
            and remaining_steps <= self.reserve_steps
        ):
            return self._mark_settling()

        config = getattr(self._loop_ctx, "config", None) if self._loop_ctx is not None else None
        budget = getattr(config, "resource_budget", None) if config is not None else None
        if budget is not None:
            rem_calls = getattr(budget, "remaining", None)
            if (
                self.reserve_calls > 0
                and type(rem_calls) is int
                and rem_calls <= self.reserve_calls
            ):
                return self._mark_settling()
            max_toks = getattr(budget, "max_tokens", None)
            tot_toks = getattr(budget, "total_tokens", None)
            if (
                self.reserve_tokens > 0
                and type(max_toks) is int
                and type(tot_toks) is int
                and (max_toks - tot_toks) <= self.reserve_tokens
            ):
                return self._mark_settling()
            deadline = getattr(budget, "deadline", None)
            if (
                self.reserve_seconds > 0
                and isinstance(deadline, (int, float))
                and (float(deadline) - time.monotonic()) <= self.reserve_seconds
            ):
                return self._mark_settling()

        if self.reserve_calls > 0:
            meta = getattr(state, "metadata", None)
            if isinstance(meta, dict):
                turns = meta.get("looplet_assistant_turns")
                if isinstance(turns, dict):
                    max_calls = turns.get("max_model_calls")
                    used_calls = turns.get("model_calls")
                    if (
                        type(max_calls) is int
                        and type(used_calls) is int
                        and (max_calls - used_calls) <= self.reserve_calls
                    ):
                        return self._mark_settling()

        if self.reserve_seconds > 0:
            envelope = (
                getattr(self._loop_ctx, "run_envelope", None)
                if self._loop_ctx is not None
                else getattr(state, "run_envelope", None)
            )
            deadline_at = getattr(envelope, "deadline_at", None)
            if (
                isinstance(deadline_at, (int, float))
                and (float(deadline_at) - time.time()) <= self.reserve_seconds
            ):
                return self._mark_settling()

        return False

    def _is_tool_permitted(self, tool_name: str) -> bool:
        if not tool_name or tool_name.startswith("__") or tool_name in self._terminal_tools:
            return True
        if self.blocked_tools is not None:
            return tool_name not in self.blocked_tools
        return tool_name in self.allowed_tools

    def pre_prompt(
        self,
        state: Any,
        session_log: Any,
        context: Any,
        step_num: int,
    ) -> str | None:
        del session_log, context, step_num
        if not self._should_settle(state):
            return None
        permitted = sorted(self._terminal_tools | self.allowed_tools)
        if self.blocked_tools is not None:
            return (
                f"[SETTLEMENT RESERVE] {self.message} (blocked tools: {sorted(self.blocked_tools)})"
            )
        return f"[SETTLEMENT RESERVE] {self.message} (permitted tools: {permitted})"

    def pre_dispatch(
        self,
        state: Any,
        session_log: Any,
        tool_call: ToolCall,
        step_num: int,
    ) -> HookDecision | None:
        del session_log, step_num
        if not self._should_settle(state):
            return None
        tool_name = getattr(tool_call, "tool", "")
        if self._is_tool_permitted(tool_name):
            return None
        return HookDecision(
            permission="deny",
            block=f"[Settlement reserve] Tool '{tool_name}' is disabled during wrap-up. {self.message}",
        )
