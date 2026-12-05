"""Tests and dogfooding for unified ResourceBudget across loops, subagents, and MGP."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from looplet import (
    BaseToolRegistry,
    LoopConfig,
    ResourceBudget,
    ToolSpec,
    run_result,
    run_result_async,
)
from looplet.cost import ModelPrice
from looplet.model_gateway import ModelGatewayClient, ModelGatewayError, ModelGatewayHandle
from looplet.subagent import ChildRunLimitExceeded, ChildRunPolicy, run_sub_loop
from looplet.types import CancelToken


class _UsageBackend:
    """Minimal sync+async backend reporting provider token usage."""

    def __init__(
        self,
        responses: list[str],
        *,
        usage_per_call: dict[str, int],
        model: str = "test-model",
    ) -> None:
        self._responses = list(responses)
        self._usage_per_call = dict(usage_per_call)
        self._model = model
        self.calls = 0
        self.last_usage: dict[str, int] = {}
        self.last_model: str = model
        self.last_response: dict[str, Any] | None = None

    def generate(self, prompt: str, **_kwargs: Any) -> str:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        self.last_usage = dict(self._usage_per_call)
        self.last_model = self._model
        self.last_response = {
            "model": self._model,
            "usage": {
                "input_tokens": self._usage_per_call.get("input", 0),
                "output_tokens": self._usage_per_call.get("output", 0),
            },
        }
        return self._responses[idx]


class _AsyncUsageBackend(_UsageBackend):
    async def generate(self, prompt: str, **_kwargs: Any) -> str:  # type: ignore[override]
        await asyncio.sleep(0)
        return super().generate(prompt)


def _basic_tools() -> BaseToolRegistry:
    reg = BaseToolRegistry()
    reg.register(
        ToolSpec(
            name="ping",
            description="Return ok",
            parameters={},
            execute=lambda: {"ok": True},
        )
    )
    reg.register(
        ToolSpec(
            name="done",
            description="Finish",
            parameters={"summary": "str"},
            execute=lambda summary="ok": {"summary": summary},
        )
    )
    return reg


def test_resource_budget_validation_and_checkpoint_monotonicity() -> None:
    with pytest.raises(ValueError):
        ResourceBudget(max_calls=-1)
    with pytest.raises(ValueError):
        ResourceBudget(max_tokens=-5)
    with pytest.raises(ValueError):
        ResourceBudget(max_cost_usd=float("nan"))
    with pytest.raises(ValueError):
        ResourceBudget(timeout_s=0)

    prices = {"test-model": ModelPrice(input=10.0, output=20.0)}  # $0.00001/in, $0.00002/out
    budget = ResourceBudget(max_calls=5, max_tokens=1000, max_cost_usd=0.05, prices=prices)
    backend = _UsageBackend(["a", "b"], usage_per_call={"input": 100, "output": 50})
    wrapped = budget.wrap(budget.wrap(backend))
    assert wrapped.generate("hello") == "a"
    assert budget.calls_used == 1
    assert budget.total_tokens == 150
    # 100*10/1e6 + 50*20/1e6 = 0.001 + 0.001 = 0.002
    assert budget.cost_usd == pytest.approx(0.002)

    saved = budget.checkpoint_state()
    restored = ResourceBudget(max_calls=5, max_tokens=1000, max_cost_usd=0.05, prices=prices)
    restored.restore_checkpoint_state(saved)
    assert restored.calls_used == 1
    assert restored.total_tokens == 150
    assert restored.cost_usd == pytest.approx(0.002)

    # Cannot raise allowances on restore.
    with pytest.raises(ValueError, match="increase"):
        ResourceBudget(max_calls=6, max_tokens=1000, max_cost_usd=0.05).restore_checkpoint_state(
            saved
        )
    with pytest.raises(ValueError, match="increase"):
        ResourceBudget(max_calls=5, max_tokens=2000, max_cost_usd=0.05).restore_checkpoint_state(
            saved
        )
    with pytest.raises(ValueError, match="increase"):
        ResourceBudget(max_calls=5, max_tokens=1000, max_cost_usd=0.10).restore_checkpoint_state(
            saved
        )


def test_resource_budget_nested_wrappers_sync_and_async() -> None:
    prices = {"m": ModelPrice(input=1000.0, output=1000.0)}  # $0.001 / token
    outer = ResourceBudget(max_tokens=500, prices=prices, model="m")
    inner = ResourceBudget(max_tokens=500, prices=prices, model="m")
    raw = _UsageBackend(["r1", "r2"], usage_per_call={"input": 60, "output": 40}, model="m")
    wrapped = outer.wrap(inner.wrap(outer.wrap(raw)))

    assert wrapped.generate("p1") == "r1"
    assert outer.calls_used == inner.calls_used == 1
    assert outer.total_tokens == inner.total_tokens == 100
    assert outer.cost_usd == pytest.approx(0.1)
    assert inner.cost_usd == pytest.approx(0.1)


async def test_resource_budget_enforces_token_and_cost_limits_in_async_loop() -> None:
    prices = {"m": ModelPrice(input=500.0, output=500.0)}  # $0.0005 / token
    # 100 tokens/call => $0.05/call; max_cost_usd=0.08 stops cleanly after step 2.
    budget = ResourceBudget(max_cost_usd=0.08, prices=prices, model="m")
    backend = _AsyncUsageBackend(
        [
            '{"tool":"ping","args":{}}',
            '{"tool":"ping","args":{}}',
            '{"tool":"done","args":{"summary":"unreachable"}}',
        ],
        usage_per_call={"input": 50, "output": 50},
        model="m",
    )
    res = await run_result_async(
        backend,
        "Run pings within cost cap.",
        _basic_tools(),
        config=LoopConfig(max_steps=6, use_native_tools=False, resource_budget=budget),
    )
    assert res.termination_reason == "model_budget_exhausted"
    assert budget.calls_used == 2
    assert budget.total_tokens == 200
    assert budget.cost_usd == pytest.approx(0.10)


def test_dogfood_shared_resource_budget_across_parent_subagent_and_mgp() -> None:
    """One ResourceBudget caps cumulative tokens/cost across parent, subagent, and MGP tool."""
    prices = {"m": ModelPrice(input=100.0, output=100.0)}
    budget = ResourceBudget(max_tokens=250, prices=prices, model="m")

    class _RoutedUsageBackend(_UsageBackend):
        def __init__(self) -> None:
            super().__init__([], usage_per_call={"input": 60, "output": 40}, model="m")
            self.parent_step = 0

        def generate(self, prompt: str, **_kwargs: Any) -> str:
            self.calls += 1
            self.last_usage = dict(self._usage_per_call)
            self.last_model = self._model
            self.last_response = {
                "model": self._model,
                "usage": {
                    "input_tokens": self._usage_per_call["input"],
                    "output_tokens": self._usage_per_call["output"],
                },
            }
            if prompt == "classify":
                return "classified-by-mgp"
            if "goal" in prompt and "sub" in prompt:
                return '{"tool":"done","args":{"summary":"sub-ok"}}'
            parent_script = [
                '{"tool":"helper_call","args":{"prompt":"classify"}}',
                '{"tool":"delegate","args":{}}',
                '{"tool":"done","args":{"summary":"should-not-run"}}',
            ]
            out = parent_script[min(self.parent_step, len(parent_script) - 1)]
            self.parent_step += 1
            return out

    raw_llm = _RoutedUsageBackend()

    with ModelGatewayHandle.start(backend=raw_llm, export_env=False, budget=budget) as mgp:
        client = ModelGatewayClient(mgp.socket_path)
        try:
            reg = _basic_tools()
            mgp_outputs: list[str] = []

            def helper_call(prompt: str) -> dict[str, Any]:
                out = client.generate(prompt)
                mgp_outputs.append(out)
                return {"mgp_text": out}

            def delegate() -> dict[str, Any]:
                sub_res = run_sub_loop(
                    llm=raw_llm,
                    tools=_basic_tools(),
                    task={"goal": "sub"},
                    config=LoopConfig(max_steps=2, use_native_tools=False),
                    policy=ChildRunPolicy(parent_id="parent-1", model_budget=budget),
                )
                return {"sub_stop": sub_res["stop_reason"], "sub_calls": sub_res["llm_calls"]}

            reg.register(
                ToolSpec(
                    name="helper_call",
                    description="Calls host LLM via MGP",
                    parameters={"prompt": "str"},
                    execute=helper_call,
                )
            )
            reg.register(
                ToolSpec(
                    name="delegate",
                    description="Spawns sub-agent sharing the same ResourceBudget",
                    parameters={},
                    execute=delegate,
                )
            )

            # Call 1 (parent step 1): 100 tokens -> 100 total
            # Call 2 (MGP inside helper_call): 100 tokens -> 200 total
            # Call 3 (parent step 2 -> delegate): 100 tokens -> 300 total (>= 250 max_tokens!)
            # Inside delegate, subagent pre-check sees 300 >= 250 -> ChildRunLimitExceeded (caught as tool error)
            # End of parent step 2: _ResourceBudgetStopHook stops parent loop with model_budget_exhausted!
            res = run_result(
                raw_llm,
                "Use MGP helper and subagent under 250-token cap.",
                reg,
                config=LoopConfig(max_steps=6, use_native_tools=False, resource_budget=budget),
            )

            assert res.termination_reason == "model_budget_exhausted"
            assert budget.calls_used == 3
            assert budget.total_tokens == 300
            assert mgp_outputs == ["classified-by-mgp"]
            assert "token budget exhausted" in (res.steps[1].tool_result.error or "")

            # Any further MGP call over socket is now rejected with ModelGatewayError.
            with pytest.raises(ModelGatewayError, match="token budget exhausted"):
                client.generate("classify")
        finally:
            client.close()


def test_resource_budget_cancel_token_and_deadline_enforced() -> None:
    token = CancelToken()
    budget = ResourceBudget(max_calls=10, cancel_token=token)
    backend = _UsageBackend(["ok"], usage_per_call={"input": 10, "output": 10})
    wrapped = budget.wrap(backend)
    assert wrapped.generate("hi") == "ok"
    token.cancel()
    with pytest.raises(ChildRunLimitExceeded, match="cancelled"):
        wrapped.generate("blocked")

    expired = ResourceBudget(deadline=time.monotonic() - 0.1)
    with pytest.raises(ChildRunLimitExceeded, match="deadline"):
        expired.charge()


def test_resource_budget_pre_exhausted_loop_and_builtin_subagent_tool() -> None:
    from looplet.builtin_tools.subagent import _execute as run_builtin_subagent
    from looplet.types import ToolContext

    exhausted = ResourceBudget(max_calls=0, model="m")
    snap = exhausted.snapshot()
    assert snap["calls_used"] == 0
    assert snap["max_calls"] == 0
    assert exhausted.provenance_config()["max_calls"] == 0

    backend = _UsageBackend(
        ['{"tool":"done","args":{"summary":"x"}}'], usage_per_call={"input": 1, "output": 1}
    )
    res = run_result(
        backend,
        "Should fail before calling model.",
        _basic_tools(),
        config=LoopConfig(max_steps=3, use_native_tools=False, resource_budget=exhausted),
    )
    assert res.termination_reason == "model_budget_exhausted"
    assert backend.calls == 0

    # Builtin subagent tool respects exhausted ResourceBudget cleanly without TypeError.
    ctx = ToolContext(
        metadata={"child_run_policy": ChildRunPolicy(parent_id="p1", model_budget=exhausted)}
    )
    out = run_builtin_subagent(ctx, workspace=".", task="inspect")
    assert out == {"error": "model call budget exhausted"}
