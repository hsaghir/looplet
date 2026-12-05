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
import math
import threading
import time
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterator, Literal

from looplet.scaffolding import estimate_prompt_tokens
from looplet.session import SessionLog

if TYPE_CHECKING:
    from looplet.types import AgentState

__all__ = [
    "BudgetTier",
    "ContextBudget",
    "RequestTokenBudget",
    "ResourceBudget",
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


def _default_prices() -> Mapping[str, Any]:
    from looplet.cost import MODEL_PRICES

    return MODEL_PRICES


def _compute_usage_cost(
    usage: Mapping[str, int],
    *,
    model: str,
    prices: Mapping[str, Any],
) -> float:
    price = prices.get(model)
    if price is None:
        return 0.0
    cost = (usage.get("input", 0) / 1e6) * price.input
    cost += (usage.get("output", 0) / 1e6) * price.output
    cache_read_rate = price.cache_read if price.cache_read is not None else price.input
    cost += (usage.get("cache_read", 0) / 1e6) * cache_read_rate
    if price.cache_write is not None:
        cost += (usage.get("cache_write", 0) / 1e6) * price.cache_write
    return cost


@dataclass
class ResourceBudget:
    """Thread-safe multi-dimensional quota shared across loop, subagents, and MGP.

    Enforces call count, token count, USD cost, monotonic wall-clock deadline,
    and cancellation atomically across nested loops and out-of-process model
    gateway calls.
    """

    max_calls: int | None = None
    max_tokens: int | None = None
    max_cost_usd: float | None = None
    timeout_s: float | None = None
    deadline: float | None = None
    cancel_token: Any | None = None
    model: str = ""
    prices: Mapping[str, Any] = field(default_factory=_default_prices)
    _lock: Any = field(default_factory=threading.Lock, repr=False)

    calls_used: int = field(default=0, init=False)
    input_tokens: int = field(default=0, init=False)
    output_tokens: int = field(default=0, init=False)
    cache_read_tokens: int = field(default=0, init=False)
    cache_write_tokens: int = field(default=0, init=False)
    cost_usd: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if self.max_calls is not None and (type(self.max_calls) is not int or self.max_calls < 0):
            raise ValueError("max_calls must be a nonnegative integer or None")
        if self.max_tokens is not None and (
            type(self.max_tokens) is not int or self.max_tokens < 0
        ):
            raise ValueError("max_tokens must be a nonnegative integer or None")
        if self.max_cost_usd is not None and (
            isinstance(self.max_cost_usd, bool)
            or not isinstance(self.max_cost_usd, (int, float))
            or not math.isfinite(self.max_cost_usd)
            or self.max_cost_usd < 0
        ):
            raise ValueError("max_cost_usd must be a finite nonnegative number or None")
        if self.timeout_s is not None:
            if (
                isinstance(self.timeout_s, bool)
                or not isinstance(self.timeout_s, (int, float))
                or not math.isfinite(self.timeout_s)
                or self.timeout_s <= 0
            ):
                raise ValueError("timeout_s must be finite and greater than zero")
            if self.deadline is None:
                self.deadline = time.monotonic() + float(self.timeout_s)
        if self.deadline is not None and (
            isinstance(self.deadline, bool)
            or not isinstance(self.deadline, (int, float))
            or not math.isfinite(self.deadline)
        ):
            raise ValueError("deadline must be a finite monotonic timestamp or None")

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )

    @property
    def remaining(self) -> int | None:
        if self.max_calls is None:
            return None
        return max(0, self.max_calls - self.calls_used)

    def _effective_deadline(self, deadline: float | None) -> float | None:
        if deadline is not None and self.deadline is not None:
            return min(deadline, self.deadline)
        return deadline if deadline is not None else self.deadline

    def _check_unlocked(
        self, *, deadline: float | None = None, cancel_token: Any | None = None
    ) -> tuple[str | None, str | None]:
        for tok in (cancel_token, self.cancel_token):
            if tok is not None and getattr(tok, "is_cancelled", False):
                return "cancelled", "model budget cancelled"
        eff_deadline = self._effective_deadline(deadline)
        if eff_deadline is not None and time.monotonic() >= eff_deadline:
            return "deadline_exceeded", "model budget deadline exceeded"
        if self.max_calls is not None and self.calls_used >= self.max_calls:
            return "model_budget_exhausted", "model call budget exhausted"
        if self.max_tokens is not None and self.total_tokens >= self.max_tokens:
            return "model_budget_exhausted", "token budget exhausted"
        if self.max_cost_usd is not None and self.cost_usd >= self.max_cost_usd:
            return "model_budget_exhausted", "cost budget exhausted"
        return None, None

    def exhausted_reason(
        self, *, deadline: float | None = None, cancel_token: Any | None = None
    ) -> str | None:
        with self._lock:
            reason, _ = self._check_unlocked(deadline=deadline, cancel_token=cancel_token)
            return reason

    def _check_constraints(
        self, *, deadline: float | None = None, cancel_token: Any | None = None
    ) -> None:
        from looplet.subagent import ChildRunLimitExceeded

        with self._lock:
            reason, message = self._check_unlocked(deadline=deadline, cancel_token=cancel_token)
            if reason is not None:
                assert message is not None
                raise ChildRunLimitExceeded(message, termination_reason=reason)

    def charge(self, *, deadline: float | None = None, cancel_token: Any | None = None) -> None:
        from looplet.subagent import ChildRunLimitExceeded

        with self._lock:
            reason, message = self._check_unlocked(deadline=deadline, cancel_token=cancel_token)
            if reason is not None:
                assert message is not None
                raise ChildRunLimitExceeded(message, termination_reason=reason)
            self.calls_used += 1

    def record_response(
        self,
        response: Any = None,
        *,
        usage: Any = None,
        model: str | None = None,
    ) -> None:
        from looplet.cost import extract_usage

        parsed = (
            extract_usage(response)
            if response is not None
            else {
                "input": 0,
                "output": 0,
                "cache_read": 0,
                "cache_write": 0,
            }
        )
        if not any(parsed.values()) and usage is not None:
            parsed = extract_usage({"usage": usage} if isinstance(usage, Mapping) else usage)
        if not any(parsed.values()):
            return
        resp_model = (
            response.get("model")
            if isinstance(response, Mapping)
            else getattr(response, "model", None)
        )
        effective_model = (
            str(resp_model) if isinstance(resp_model, str) and resp_model else (model or self.model)
        )
        delta_cost = _compute_usage_cost(parsed, model=effective_model, prices=self.prices)
        with self._lock:
            self.input_tokens += parsed["input"]
            self.output_tokens += parsed["output"]
            self.cache_read_tokens += parsed["cache_read"]
            self.cache_write_tokens += parsed["cache_write"]
            self.cost_usd = round(self.cost_usd + delta_cost, 8)

    @contextmanager
    def admit(
        self, *, deadline: float | None = None, cancel_token: Any | None = None
    ) -> Iterator[None]:
        from looplet.backend_contract import single_model_request

        self.charge(deadline=deadline, cancel_token=cancel_token)
        with single_model_request():
            yield

    def wrap(
        self,
        backend: Any,
        *,
        deadline: float | None = None,
        cancel_token: Any | None = None,
    ) -> Any:
        from looplet.loop import _ScopedLLMProxy, _SyncToAsyncLLM
        from looplet.subagent import _BudgetedBackend

        if isinstance(backend, _SyncToAsyncLLM):
            return _SyncToAsyncLLM(
                self.wrap(backend._backend, deadline=deadline, cancel_token=cancel_token)
            )
        if isinstance(backend, _ScopedLLMProxy):
            wrapped = self.wrap(backend._backend, deadline=deadline, cancel_token=cancel_token)
            return _ScopedLLMProxy(
                wrapped,
                wrapped if callable(getattr(wrapped, "_scope_calls", None)) else backend._recording,
                backend._scope,
                step_num=backend._step_num,
                _scope_id=backend._scope_id,
            )
        if isinstance(backend, _BudgetedBackend) and backend.budget is self:
            if backend.deadline is not None:
                deadline = (
                    min(backend.deadline, deadline) if deadline is not None else backend.deadline
                )
            if backend.cancel_token is not None and cancel_token is not None:
                if backend.cancel_token is not cancel_token:
                    raise ValueError("resource budget cannot replace a cancellation token")
            cancel_token = cancel_token or backend.cancel_token
            backend = backend.backend
        return _BudgetedBackend(backend, self, deadline, cancel_token)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            remaining_s: float | None = None
            if self.deadline is not None:
                remaining_s = max(0.0, round(self.deadline - time.monotonic(), 4))
            return {
                "calls_used": self.calls_used,
                "max_calls": self.max_calls,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "cache_read_tokens": self.cache_read_tokens,
                "cache_write_tokens": self.cache_write_tokens,
                "total_tokens": self.total_tokens,
                "max_tokens": self.max_tokens,
                "cost_usd": round(self.cost_usd, 6),
                "max_cost_usd": self.max_cost_usd,
                "remaining_seconds": remaining_s,
            }

    def provenance_config(self) -> dict[str, Any]:
        """Describe quota ceilings for harness snapshots without runtime spend."""
        return {
            "max_calls": self.max_calls,
            "max_tokens": self.max_tokens,
            "max_cost_usd": self.max_cost_usd,
            "model": self.model or None,
        }

    def checkpoint_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema": "looplet.resource-budget.v1",
                "max_calls": self.max_calls,
                "max_tokens": self.max_tokens,
                "max_cost_usd": self.max_cost_usd,
                "calls_used": self.calls_used,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "cache_read_tokens": self.cache_read_tokens,
                "cache_write_tokens": self.cache_write_tokens,
                "cost_usd": self.cost_usd,
            }

    def validate_checkpoint_state(self, state: dict[str, Any]) -> None:
        expected_keys = {
            "schema",
            "max_calls",
            "max_tokens",
            "max_cost_usd",
            "calls_used",
            "input_tokens",
            "output_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "cost_usd",
        }
        if not isinstance(state, dict) or set(state) != expected_keys:
            raise ValueError("invalid resource budget checkpoint")
        if state["schema"] != "looplet.resource-budget.v1":
            raise ValueError("invalid resource budget checkpoint")
        for key in (
            "calls_used",
            "input_tokens",
            "output_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
        ):
            if type(state[key]) is not int or state[key] < 0:
                raise ValueError("invalid resource budget checkpoint")
        if (
            isinstance(state["cost_usd"], bool)
            or not isinstance(state["cost_usd"], (int, float))
            or not math.isfinite(state["cost_usd"])
            or state["cost_usd"] < 0
        ):
            raise ValueError("invalid resource budget checkpoint")
        if self.max_calls is not None and (
            state["max_calls"] is None or self.max_calls > state["max_calls"]
        ):
            raise ValueError("restoration cannot increase the model call allowance")
        if self.max_tokens is not None and (
            state["max_tokens"] is None or self.max_tokens > state["max_tokens"]
        ):
            raise ValueError("restoration cannot increase the token allowance")
        if self.max_cost_usd is not None and (
            state["max_cost_usd"] is None or self.max_cost_usd > state["max_cost_usd"]
        ):
            raise ValueError("restoration cannot increase the cost allowance")

    def restore_checkpoint_state(self, state: dict[str, Any]) -> None:
        self.validate_checkpoint_state(state)
        with self._lock:
            self.calls_used = max(self.calls_used, state["calls_used"])
            self.input_tokens = max(self.input_tokens, state["input_tokens"])
            self.output_tokens = max(self.output_tokens, state["output_tokens"])
            self.cache_read_tokens = max(self.cache_read_tokens, state["cache_read_tokens"])
            self.cache_write_tokens = max(self.cache_write_tokens, state["cache_write_tokens"])
            self.cost_usd = max(self.cost_usd, float(state["cost_usd"]))


class _ResourceBudgetStopHook:
    """Stop loop cleanly once a shared ResourceBudget is exhausted."""

    def __init__(self, budget: ResourceBudget) -> None:
        self.budget = budget

    def provenance_config(self) -> dict[str, Any]:
        return {
            "max_calls": self.budget.max_calls,
            "max_tokens": self.budget.max_tokens,
            "max_cost_usd": self.budget.max_cost_usd,
            "model": self.budget.model or None,
        }

    def should_stop(self, state: Any, step_num: int, new_entities: int) -> Any:
        from looplet.hook_decision import HookDecision  # noqa: PLC0415

        reason = self.budget.exhausted_reason()
        if reason is not None:
            return HookDecision(stop=reason)
        return None
