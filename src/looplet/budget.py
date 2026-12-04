"""Threshold-tier context budgeting + default compaction trigger.

Production agent loops manage context pressure with explicit budget
tiers (warning, error, blocking thresholds + a compaction buffer).
Looplet historically had only a single ``max_briefing_tokens``
knob and a ``4 chars/token`` estimator; proactive compaction was
delegated entirely to user hooks.

This module ships threshold-tier budgeting as first-class config:

* :class:`ContextBudget` - declarative tier thresholds.
* :class:`ThresholdCompactHook` - ready-to-register
  :class:`looplet.loop.LoopHook` whose ``should_compact()`` returns
  ``True`` when estimated prompt tokens cross the configured tier.
* :class:`BudgetTelemetry` - observer for production dashboards.

The standard harness installs a threshold hook and deterministic compact
service. Explicit hooks replace the trigger; the minimal profile keeps
budgeting opt-in. Estimates describe history pressure, not exact provider
tokenization or the complete outbound request.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Literal

from looplet.scaffolding import estimate_prompt_tokens
from looplet.session import SessionLog

if TYPE_CHECKING:
    from looplet.types import AgentState

__all__ = [
    "BudgetTier",
    "ContextBudget",
    "RequestTokenBudget",
    "ThresholdCompactHook",
    "BudgetTelemetry",
    "classify_tier",
]

logger = logging.getLogger(__name__)

BudgetTier = Literal["ok", "warning", "error", "blocking"]
"""Classification of current context pressure.

* ``ok`` - plenty of headroom.
* ``warning`` - approaching limit; compaction would be cheap but
  isn't required yet.
* ``error`` - close to limit; compaction strongly recommended.
* ``blocking`` - past the compaction-buffer boundary; reactive
  recovery (prompt-too-long) is imminent if no action is taken.
"""


@dataclass(frozen=True)
class RequestTokenBudget:
    """Apply a host-owned token counter to a complete prepared request."""

    max_input_tokens: int
    count_input_tokens: Callable[[dict[str, Any]], int]

    def __post_init__(self) -> None:
        if type(self.max_input_tokens) is not int or self.max_input_tokens < 1:
            raise ValueError("max_input_tokens must be a positive integer")
        if not callable(self.count_input_tokens):
            raise ValueError("count_input_tokens must be callable")

    def __call__(self, request: dict[str, Any]) -> None:
        from looplet.backend_contract import TerminalLLMError

        measured = self.count_input_tokens(request)
        if type(measured) is not int or measured < 0:
            raise ValueError("count_input_tokens must return a nonnegative integer")
        if measured > self.max_input_tokens:
            raise TerminalLLMError(
                f"Host request budget exceeded: {measured} > {self.max_input_tokens} input tokens",
                termination_reason="context_overflow",
            )


@dataclass
class ContextBudget:
    """Threshold-tier budgeting for a loop's context window.

    All values are in tokens. Defaults use sensible production
    constants for a 200K-token window with 13K buffer.
    Adjust to match your backend - the tiers are proportional, not
    absolute. A sensible rule of thumb:

    * ``warning_at`` ≈ 60% of ``context_window``
    * ``error_at`` ≈ 80%
    * ``blocking_at`` = ``context_window`` − ``compact_buffer``

    Ordering invariant: ``warning_at < error_at < blocking_at``.
    """

    context_window: int = 200_000
    """Total model context window. Match your backend's capacity."""

    warning_at: int = 120_000
    """Log a warning when estimated tokens exceed this."""

    error_at: int = 160_000
    """Log an error AND trigger compaction (via
    :class:`ThresholdCompactHook`) when estimated tokens exceed this."""

    compact_buffer: int = 13_000
    """Reserved headroom for the turn's output. Compaction must leave
    at least this much slack - otherwise the next LLM call will fail
    with prompt-too-long on a slightly larger response."""

    def __post_init__(self) -> None:
        if self.context_window <= 0:
            raise ValueError("context_window must be positive")
        if self.compact_buffer < 0 or self.compact_buffer >= self.context_window:
            raise ValueError("compact_buffer must be >= 0 and smaller than context_window")
        if not 0 <= self.warning_at < self.error_at < self.blocking_at:
            raise ValueError("thresholds must satisfy 0 <= warning_at < error_at < blocking_at")

    @property
    def blocking_at(self) -> int:
        """Hard ceiling: past this, prompt-too-long is imminent."""
        return self.context_window - self.compact_buffer

    @classmethod
    def for_window(
        cls,
        context_window: int,
        *,
        reserved_output_tokens: int = 0,
        compact_buffer: int | None = None,
    ) -> "ContextBudget":
        """Build proportional budget tiers for ``context_window``.

        Subtracts non-negative ``reserved_output_tokens`` (clamped to at least 4
        tokens) and scales ``warning_at`` (60%), ``error_at`` (80%), and
        ``compact_buffer`` (up to 13K, capped at 10% of the effective window).
        """
        if (
            type(context_window) is bool
            or not isinstance(context_window, int)
            or context_window < 1
        ):
            raise ValueError("context_window must be a positive integer")
        reserved = (
            reserved_output_tokens
            if isinstance(reserved_output_tokens, int)
            and not isinstance(reserved_output_tokens, bool)
            and reserved_output_tokens > 0
            else 0
        )
        effective = max(4, context_window - reserved)
        buffer = (
            compact_buffer
            if compact_buffer is not None
            else min(13_000, max(0, (effective - 1) // 10))
        )
        return cls(
            context_window=effective,
            warning_at=int(effective * 0.6),
            error_at=int(effective * 0.8),
            compact_buffer=buffer,
        )

    @classmethod
    def from_backend(
        cls,
        llm: Any = None,
        *,
        context_window: int | None = None,
        default_window: int = 128_000,
        compact_buffer: int | None = None,
    ) -> "ContextBudget":
        """Derive a :class:`ContextBudget` from a backend's declared window.

        Precedence:
        1. Explicit ``context_window`` kwarg wins.
        2. Otherwise ``llm.context_window`` minus ``llm.reserved_output_tokens``
           (when ``llm.context_window`` is a positive int).
        3. Otherwise ``default_window``.
        """
        if context_window is not None:
            return cls.for_window(context_window, compact_buffer=compact_buffer)
        backend_window = getattr(llm, "context_window", None)
        if (
            isinstance(backend_window, int)
            and not isinstance(backend_window, bool)
            and backend_window > 0
        ):
            reserved = getattr(llm, "reserved_output_tokens", 0)
            return cls.for_window(
                backend_window,
                reserved_output_tokens=reserved,
                compact_buffer=compact_buffer,
            )
        return cls.for_window(default_window, compact_buffer=compact_buffer)

    def classify(self, estimated_tokens: int) -> BudgetTier:
        """Return the tier for a given token estimate."""
        if estimated_tokens >= self.blocking_at:
            return "blocking"
        if estimated_tokens >= self.error_at:
            return "error"
        if estimated_tokens >= self.warning_at:
            return "warning"
        return "ok"


def classify_tier(
    budget: ContextBudget,
    *,
    session_log: SessionLog,
    conversation: Any = None,
    extra_estimate: int = 0,
) -> tuple[BudgetTier, int]:
    """Estimate current tokens from available context and classify.

    When ``conversation`` is provided its serialized size is used
    (much closer to actual prompt tokens than the session log alone).
    Falls back to ``session_log.render()`` when no conversation is
    threaded. ``extra_estimate`` lets callers fold in expected
    add-ons (e.g. rendered memory, briefing tail). Returns
    ``(tier, estimated_tokens)``.
    """

    # Prefer conversation - it's the closest approximation of what
    # the LLM actually sees (tool catalog, briefing, etc. are still
    # excluded, but message history dominates in long sessions).
    if conversation is not None and hasattr(conversation, "messages"):
        fast_est = getattr(conversation, "serialized_char_estimate", None)
        fast_chars = fast_est() if callable(fast_est) else None
        if isinstance(fast_chars, int):
            total_chars = fast_chars
        else:
            total_chars = 0
            for m in conversation.messages:
                c = getattr(m, "content", "")
                if isinstance(c, str):
                    total_chars += len(c)
                elif isinstance(c, list):
                    # ContentBlock list - sum text of each block.
                    for blk in c:
                        total_chars += len(getattr(blk, "text", "") or "")
                        total_chars += len(
                            json.dumps(getattr(blk, "data", {}), default=str, ensure_ascii=False)
                        )
                tool_call = getattr(m, "tool_call", None)
                if tool_call is not None:
                    total_chars += len(
                        json.dumps(getattr(tool_call, "args", {}), default=str, ensure_ascii=False)
                    )
                tool_result = getattr(m, "tool_result", None)
                if tool_result is not None:
                    total_chars += len(
                        json.dumps(
                            getattr(tool_result, "data", None), default=str, ensure_ascii=False
                        )
                    )
                    total_chars += len(str(getattr(tool_result, "error", "") or ""))
            serialize = getattr(conversation, "serialize", None)
            if callable(serialize):
                total_chars = max(
                    total_chars, len(json.dumps(serialize(), default=str, ensure_ascii=False))
                )
        est = max(1, total_chars // 4)
    else:
        rendered = session_log.render() if session_log is not None else ""
        est = estimate_prompt_tokens(rendered)
    est += int(extra_estimate)
    return budget.classify(est), est


# ── Hooks ─────────────────────────────────────────────────────────


class ThresholdCompactHook:
    """Proactive-compaction hook driven by a :class:`ContextBudget`.

    Register this in ``hooks=[...]`` alongside a
    :class:`looplet.compact.CompactService` on
    :class:`looplet.loop.LoopConfig` to get threshold-based
    auto-compaction:

    >>> from looplet import (
    ...     LoopConfig, DefaultCompactService,
    ...     ContextBudget, ThresholdCompactHook,
    ... )
    >>> budget = ContextBudget(context_window=200_000)
    >>> config = LoopConfig(compact_service=DefaultCompactService())
    >>> hooks = [ThresholdCompactHook(budget)]

    ``fire_tier`` controls how aggressive the trigger is:

    * ``"error"`` (default) - compact at the error tier and above.
      Rare, only when the session is genuinely large.
    * ``"warning"`` - compact earlier; trades a bit of summary cost
      for guaranteed zero prompt-too-long incidents.
    """

    def __init__(
        self,
        budget: ContextBudget,
        *,
        fire_tier: Literal["warning", "error"] = "error",
        emitter: Any | None = None,
    ) -> None:
        # Accept a dict form for workspace workspace round-trip - workspace
        # config.yaml stores constructor kwargs as primitives, so the
        # ``budget`` field arrives as a plain dict from to_config().
        if isinstance(budget, dict):
            budget = ContextBudget(**budget)
        self.budget = budget
        self.fire_tier = fire_tier
        self._emitter = emitter
        self._last_pressure_level: str | None = None
        self._fired_at: list[int] = []

    @property
    def fired_at(self) -> list[int]:
        """Step numbers where this hook requested compaction. Useful
        for tests and production telemetry."""
        return list(self._fired_at)

    def to_config(self) -> dict[str, Any]:
        """Round-trip kwargs for ``preset_to_cartridge``.

        Returns the constructor kwargs needed to rebuild this hook -
        the budget is unpacked into its scalar fields so the workspace
        can serialise it as plain JSON.
        """
        from dataclasses import asdict  # noqa: PLC0415

        return {
            "budget": asdict(self.budget),
            "fire_tier": self.fire_tier,
        }

    def provenance_config(self) -> dict[str, Any]:
        """Describe compaction settings without runtime firing history."""
        return self.to_config()

    def _emit_pressure(self, tier: BudgetTier, estimated: int) -> None:
        if self._emitter is None:
            return
        level = "compact" if tier == "error" else tier
        if level == self._last_pressure_level:
            return
        self._last_pressure_level = level
        from looplet.streaming import ContextPressureEvent  # noqa: PLC0415

        threshold = {
            "blocking": self.budget.blocking_at,
            "compact": self.budget.error_at,
            "warning": self.budget.warning_at,
            "ok": 0,
        }[level]
        pct = (
            (estimated / self.budget.context_window * 100.0) if self.budget.context_window else 0.0
        )
        self._emitter.emit(
            ContextPressureEvent(
                level=level,
                estimated_tokens=estimated,
                threshold=threshold,
                context_window=self.budget.context_window,
                percent_used=round(pct, 1),
            )
        )

    def should_compact(
        self,
        state: AgentState,
        session_log: SessionLog,
        conversation: Any,
        step_num: int,
    ) -> bool:
        tier, est = classify_tier(
            self.budget,
            session_log=session_log,
            conversation=conversation,
        )
        self._emit_pressure(tier, est)
        if (
            tier == "blocking"
            or (self.fire_tier == "warning" and tier in ("warning", "error"))
            or (self.fire_tier == "error" and tier == "error")
        ):
            logger.info(
                "threshold_compact step=%d tier=%s est=%d blocking_at=%d",
                step_num,
                tier,
                est,
                self.budget.blocking_at,
            )
            self._fired_at.append(step_num)
            return True
        return False

    # LoopHook Protocol no-ops so this can be registered directly.


class BudgetTelemetry:
    """Observer hook that records tier transitions per step.

    Use in production for dashboards - "what fraction of steps ran
    at ``warning`` or above?". Does not trigger compaction; pair with
    :class:`ThresholdCompactHook` if you want both telemetry and
    action.
    """

    def __init__(self, budget: ContextBudget) -> None:
        self.budget = budget
        self.samples: list[tuple[int, BudgetTier, int]] = []

    def pre_prompt(
        self,
        state: AgentState,
        session_log: SessionLog,
        context: Any,
        step_num: int,
    ) -> None:
        # Prefer conversation from state (stashed by composable_loop)
        # for a more accurate token estimate - in long sessions
        # session_log-only estimates can be off by 2-3×.
        conversation = getattr(state, "conversation", None)
        tier, est = classify_tier(self.budget, session_log=session_log, conversation=conversation)
        self.samples.append((step_num, tier, est))
        return None

    @property
    def peak_tier(self) -> BudgetTier:
        """The highest tier seen in this session."""
        order = {"ok": 0, "warning": 1, "error": 2, "blocking": 3}
        if not self.samples:
            return "ok"
        return max((s[1] for s in self.samples), key=lambda t: order[t])
