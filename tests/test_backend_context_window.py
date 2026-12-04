"""Tests for per-backend context window adaptation via :class:`ContextBudget`.

Invariants:

1. When a backend exposes ``context_window``, ``ContextBudget.from_backend`` uses it.
2. When a backend exposes both ``context_window`` and
   ``reserved_output_tokens``, the effective ceiling is
   ``context_window - reserved_output_tokens``.
3. An explicit ``context_window`` kwarg overrides any backend value.
4. A backend lacking both attributes falls back to ``default_window`` (128K).
"""

from __future__ import annotations

from looplet.budget import ContextBudget, ThresholdCompactHook


class _BackendWithWindow:
    context_window = 8_000


class _BackendWithReserved:
    context_window = 200_000
    reserved_output_tokens = 20_000


class _PlainBackend:
    """No context_window attribute."""


class TestBackendContextWindowAdaptation:
    def test_uses_backend_context_window(self):
        budget = ContextBudget.from_backend(_BackendWithWindow())
        assert budget.context_window == 8_000

    def test_subtracts_reserved_output(self):
        budget = ContextBudget.from_backend(_BackendWithReserved())
        assert budget.context_window == 180_000  # 200K - 20K

    def test_plain_backend_falls_back_to_default(self):
        budget = ContextBudget.from_backend(_PlainBackend())
        assert budget.context_window == 128_000

    def test_explicit_kwarg_wins_over_backend(self):
        budget = ContextBudget.from_backend(_BackendWithWindow(), context_window=50_000)
        assert budget.context_window == 50_000

    def test_none_llm_uses_default(self):
        budget = ContextBudget.from_backend(None)
        assert budget.context_window == 128_000

    def test_thresholds_recompute_against_effective_window(self):
        """Proportional thresholds and custom buffers apply to the resolved window."""
        proportional = ContextBudget.from_backend(_BackendWithWindow())
        assert proportional.warning_at == 4_800
        assert proportional.error_at == 6_400
        assert proportional.blocking_at == 8_000 - (7_999 // 10)
        custom = ContextBudget.from_backend(_BackendWithWindow(), compact_buffer=500)
        assert custom.blocking_at == 7_500
        hook = ThresholdCompactHook(proportional)
        assert hook.budget is proportional
