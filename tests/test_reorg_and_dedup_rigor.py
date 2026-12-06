"""Rigorous edge-case, compatibility, and dogfood checks for reorganized looplet modules."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

import looplet.evals as evals_facade
from looplet import (
    AgentPreset,
    ApprovalHook,
    BaseToolRegistry,
    CancelToken,
    DefaultState,
    LoopConfig,
    ResourceBudget,
    SettlementHook,
    SteeringHook,
    SteeringQueue,
    ToolOutputProvenanceHook,
    ToolSpec,
    UntrustedBoundaryHook,
)
from looplet.__main__ import main as cli_main
from looplet.backend_contract import TerminalLLMError
from looplet.budget import BudgetTelemetry, ContextBudget
from looplet.cost import CostTracker, ModelPrice, compute_usage_cost
from looplet.evals import (
    EvalCase,
    EvalContext,
    run_cartridge_evals,
    run_cartridge_evals_async,
    save_eval_run,
)
from looplet.loop import _ScopedLLMProxy, _SyncToAsyncLLM
from looplet.provenance import AsyncRecordingLLMBackend, RecordingLLMBackend
from looplet.subagent import SharedModelBudget
from looplet.testing import MockLLMBackend


def test_evals_facade_exports_and_monkeypatch_seams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every __all__ symbol, lazy diff attr, and facade monkeypatch seam resolves."""
    for name in evals_facade.__all__:
        assert hasattr(evals_facade, name), f"looplet.evals missing {name!r}"

    with pytest.raises(AttributeError):
        getattr(evals_facade, "nonexistent_eval_symbol_xyz")

    calls: list[str] = []
    orig_eval_run = evals_facade.eval_run
    monkeypatch.setattr(
        evals_facade,
        "eval_run",
        lambda evaluators, ctx, **kw: (
            calls.append("eval_run") or orig_eval_run(evaluators, ctx, **kw)
        ),
    )

    ctx = EvalContext(steps=[], task={}, final_output={"ok": True}, stop_reason="done")
    report = evals_facade.eval_assess([lambda c: c.final_output.get("ok") is True], ctx)
    assert report.passed is True
    assert calls == ["eval_run"]

    monkeypatch.setattr(
        evals_facade,
        "eval_discover",
        lambda path, **kw: calls.append("eval_discover") or [],
    )
    assert evals_facade.discover_collectors(tmp_path) == []
    assert "eval_discover" in calls

    monkeypatch.setattr(
        evals_facade,
        "load_cases",
        lambda path: [EvalCase(id="patched-case")],
    )
    dec = evals_facade.parametrize_cases(tmp_path)
    assert callable(dec)


def test_compute_usage_cost_shared_between_cost_tracker_and_resource_budget() -> None:
    """CostTracker and ResourceBudget compute identical USD costs across cache billing modes."""
    prices = {
        "with-cache-rate": ModelPrice(input=2.0, output=8.0, cache_read=0.2, cache_write=2.5),
        "fallback-cache-rate": ModelPrice(input=3.0, output=12.0, cache_read=None),
    }
    usage = {"input": 1000, "output": 500, "cache_read": 2000, "cache_write": 250}

    for model_name in ("with-cache-rate", "fallback-cache-rate", "unknown-model"):
        tracker = CostTracker(model=model_name, prices=prices)
        tracker.record(usage)

        budget = ResourceBudget(model=model_name, prices=prices)
        budget.record_response({"usage": usage})

        direct = compute_usage_cost(usage, model=model_name, prices=prices)
        assert tracker.total_cost == round(direct, 6)
        assert budget.cost_usd == round(direct, 8)


def test_shared_wrap_budgeted_backend_preserves_proxies_deadlines_and_tokens() -> None:
    """_wrap_budgeted_backend handles proxies, idempotent re-wrap, min deadline, and token mismatch."""

    class RawBackend:
        def generate(self, prompt: str, **kwargs: Any) -> str:
            return f"ok:{prompt}"

    raw = RawBackend()
    tok_a = CancelToken()
    tok_b = CancelToken()
    rb = ResourceBudget(max_calls=5)
    sb = SharedModelBudget(5)

    # Idempotent re-wrap picks the tighter deadline and rejects conflicting cancel tokens.
    w1 = rb.wrap(raw, deadline=100.0, cancel_token=tok_a)
    w2 = rb.wrap(w1, deadline=50.0)
    assert w2.deadline == 50.0
    assert w2.cancel_token is tok_a
    with pytest.raises(ValueError, match="cannot replace"):
        rb.wrap(w1, cancel_token=tok_b)

    w_sb = sb.wrap(raw, deadline=80.0, cancel_token=tok_a)
    w_sb2 = sb.wrap(w_sb, deadline=40.0)
    assert w_sb2.deadline == 40.0
    with pytest.raises(ValueError, match="cannot replace"):
        sb.wrap(w_sb, cancel_token=tok_b)

    # Preserves _SyncToAsyncLLM and _ScopedLLMProxy wrappers cleanly.
    async_wrapped = rb.wrap(_SyncToAsyncLLM(raw))
    assert isinstance(async_wrapped, _SyncToAsyncLLM)

    scoped_proxy = _ScopedLLMProxy(raw, raw, scope="test", step_num=1)
    scoped_wrapped = rb.wrap(scoped_proxy)
    assert isinstance(scoped_wrapped, _ScopedLLMProxy)


def test_recording_backends_mirror_capabilities_and_error_details(tmp_path: Path) -> None:
    """_RecordingBase exposes optional capabilities accurately and captures TerminalLLMError/partial blocks."""

    class TextOnlySync:
        def generate(self, prompt: str, **kwargs: Any) -> str:
            return f"text:{prompt}"

    rec_plain = RecordingLLMBackend(TextOnlySync())
    assert not hasattr(rec_plain, "generate_with_tools")
    assert not hasattr(rec_plain, "stream")
    assert rec_plain.generate("hi") == "text:hi"

    class FailingNativeSync:
        def generate(self, prompt: str, **kwargs: Any) -> str:
            raise TerminalLLMError("hard fail", termination_reason="context_overflow")

        def generate_with_tools(self, prompt: str, **kwargs: Any) -> list[dict[str, Any]]:
            exc = TerminalLLMError("partial fail", termination_reason="output_truncated")
            setattr(exc, "_looplet_partial_blocks", [{"type": "text", "text": "partial"}])
            raise exc

        def stream(self, prompt: str, **kwargs: Any):
            yield "chunk1"
            raise TerminalLLMError("stream stop", termination_reason="rate_limited")

    rec = RecordingLLMBackend(FailingNativeSync())
    assert hasattr(rec, "generate_with_tools")
    assert hasattr(rec, "stream")

    with pytest.raises(TerminalLLMError):
        rec.generate("p1")
    with pytest.raises(TerminalLLMError):
        rec.generate_with_tools("p2", tools=[])
    with pytest.raises(TerminalLLMError):
        list(rec.stream("p3"))

    assert rec.calls[0].capture["terminal_error"]["termination_reason"] == "context_overflow"
    assert rec.calls[1].capture["terminal_error"]["termination_reason"] == "output_truncated"
    assert rec.calls[1].response == [{"type": "text", "text": "partial"}]
    assert rec.calls[2].capture["terminal_error"]["termination_reason"] == "rate_limited"
    assert rec.calls[2].response == "chunk1"


async def test_async_recording_backend_error_and_stream_details() -> None:
    """AsyncRecordingLLMBackend captures TerminalLLMError and partial blocks across generate/tools/stream."""

    class FailingNativeAsync:
        async def generate(self, prompt: str, **kwargs: Any) -> str:
            raise TerminalLLMError("async fail", termination_reason="context_overflow")

        async def generate_with_tools(self, prompt: str, **kwargs: Any) -> list[dict[str, Any]]:
            exc = TerminalLLMError("async tool fail", termination_reason="output_truncated")
            setattr(exc, "_looplet_partial_blocks", [{"type": "text", "text": "async-part"}])
            raise exc

        async def stream(self, prompt: str, **kwargs: Any):
            yield "a1"
            raise TerminalLLMError("async stream stop", termination_reason="rate_limited")

    rec = AsyncRecordingLLMBackend(FailingNativeAsync())
    with pytest.raises(TerminalLLMError):
        await rec.generate("p1")
    with pytest.raises(TerminalLLMError):
        await rec.generate_with_tools("p2", tools=[])
    with pytest.raises(TerminalLLMError):
        async for _chunk in rec.stream("p3"):
            pass

    assert rec.calls[0].capture["terminal_error"]["termination_reason"] == "context_overflow"
    assert rec.calls[1].capture["terminal_error"]["termination_reason"] == "output_truncated"
    assert rec.calls[1].response == [{"type": "text", "text": "async-part"}]
    assert rec.calls[2].capture["terminal_error"]["termination_reason"] == "rate_limited"
    assert rec.calls[2].response == "a1"


def test_agent_preset_fork_isolates_new_kernel_and_control_hooks() -> None:
    """Forking an AgentPreset isolates per-run state across all cloned stateful hooks."""
    reg = BaseToolRegistry()
    reg.register(
        ToolSpec(
            name="fetch",
            description="Fetch data",
            parameters={"q": "str"},
            execute=lambda q: {"body": f"evidence line for {q}"},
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

    sq = SteeringQueue()
    parent = AgentPreset(
        config=LoopConfig(
            max_steps=5,
            use_native_tools=False,
            disabled_defaults=["persistence"],
        ),
        hooks=[
            UntrustedBoundaryHook(),
            SettlementHook(reserve_steps=1),
            ToolOutputProvenanceHook(),
            SteeringHook(queue=sq, intercept_dispatch=True),
            ApprovalHook(),
            BudgetTelemetry(ContextBudget.for_window(10_000)),
        ],
        tools=reg,
        state=DefaultState(max_steps=5),
    )

    child1 = parent.fork()
    child2 = parent.fork()

    ub_p = next(h for h in parent.hooks if isinstance(h, UntrustedBoundaryHook))
    ub_1 = next(h for h in child1.hooks if isinstance(h, UntrustedBoundaryHook))
    ub_2 = next(h for h in child2.hooks if isinstance(h, UntrustedBoundaryHook))
    assert ub_1 is not ub_p and ub_2 is not ub_p and ub_1 is not ub_2
    assert len({ub_p.nonce, ub_1.nonce, ub_2.nonce}) == 3

    st_1 = next(h for h in child1.hooks if isinstance(h, SettlementHook))
    st_2 = next(h for h in child2.hooks if isinstance(h, SettlementHook))
    assert st_1 is not st_2

    pv_1 = next(h for h in child1.hooks if isinstance(h, ToolOutputProvenanceHook))
    pv_2 = next(h for h in child2.hooks if isinstance(h, ToolOutputProvenanceHook))
    assert pv_1 is not pv_2

    sh_1 = next(h for h in child1.hooks if isinstance(h, SteeringHook))
    sh_2 = next(h for h in child2.hooks if isinstance(h, SteeringHook))
    assert sh_1 is not sh_2
    assert sh_1.queue is sq and sh_2.queue is sq

    ap_1 = next(h for h in child1.hooks if isinstance(h, ApprovalHook))
    ap_2 = next(h for h in child2.hooks if isinstance(h, ApprovalHook))
    assert ap_1 is not ap_2

    bt_1 = next(h for h in child1.hooks if isinstance(h, BudgetTelemetry))
    bt_2 = next(h for h in child2.hooks if isinstance(h, BudgetTelemetry))
    assert bt_1 is not bt_2

    # Run child1 into settlement and record provenance; child2 must stay clean.
    res1 = child1.run_result(
        MockLLMBackend(
            [
                json.dumps({"tool": "fetch", "args": {"q": "alpha"}}),
                json.dumps({"tool": "fetch", "args": {"q": "beta"}}),
                json.dumps({"tool": "fetch", "args": {"q": "gamma"}}),
                json.dumps({"tool": "fetch", "args": {"q": "blocked-in-settlement"}}),
                json.dumps({"tool": "done", "args": {"summary": "done-1"}}),
            ],
            cycle=False,
        ),
        task={"goal": "Fork 1"},
    )
    assert res1.completed is True
    assert st_1.is_settling is True
    assert st_2.is_settling is False
    assert pv_1.verify_quote("evidence line for alpha").verified is True
    assert pv_2.verify_quote("evidence line for alpha").verified is False

    # Child2 runs cleanly without hitting child1's latched settlement state.
    res2 = child2.run_result(
        MockLLMBackend(
            [
                json.dumps({"tool": "fetch", "args": {"q": "fresh"}}),
                json.dumps({"tool": "done", "args": {"summary": "done-2"}}),
            ],
            cycle=False,
        ),
        task={"goal": "Fork 2"},
    )
    assert res2.completed is True
    assert pv_2.verify_quote("evidence line for fresh").verified is True
    assert len(bt_1.samples) >= 1 and len(bt_2.samples) >= 1 and bt_1.samples is not bt_2.samples


async def test_dogfood_cartridge_sync_async_evals_and_cli_inspect_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Full dogfood: build schema-v2 cartridge with evals, run sync & async evals, inspect via CLI."""
    cdir = tmp_path / "echo.cartridge"
    (cdir / "prompts").mkdir(parents=True)
    (cdir / "tools" / "write_note").mkdir(parents=True)
    (cdir / "tools" / "done").mkdir(parents=True)
    (cdir / "evals" / "cases").mkdir(parents=True)

    (cdir / "cartridge.json").write_text(
        json.dumps({"name": "echo-dogfood", "schema_version": 2}),
        encoding="utf-8",
    )
    (cdir / "config.yaml").write_text(
        "max_steps: 4\ndone_tool: done\n",
        encoding="utf-8",
    )
    (cdir / "runtime.yaml").write_text(
        "use_native_tools: false\n",
        encoding="utf-8",
    )
    (cdir / "prompts" / "system.md").write_text("Write the note and finish.\n", encoding="utf-8")
    (cdir / "tools" / "write_note" / "tool.yaml").write_text(
        "name: write_note\ndescription: Write note\nrequires:\n  - runtime\nparameters:\n  text: str\n",
        encoding="utf-8",
    )
    (cdir / "tools" / "write_note" / "execute.py").write_text(
        "from pathlib import Path\n"
        "def execute(text: str, ctx) -> dict:\n"
        "    root = Path(ctx.resources['runtime']['project_root'])\n"
        "    (root / 'note.txt').write_text(text, encoding='utf-8')\n"
        "    return {'written': text}\n",
        encoding="utf-8",
    )
    (cdir / "tools" / "done" / "tool.yaml").write_text(
        "name: done\ndescription: Finish\nparameters:\n  summary: str\n",
        encoding="utf-8",
    )
    (cdir / "tools" / "done" / "execute.py").write_text(
        "def execute(summary: str = 'ok') -> dict:\n    return {'summary': summary}\n",
        encoding="utf-8",
    )
    (cdir / "evals" / "collect_note.py").write_text(
        "from pathlib import Path\n"
        "def collect_note(state, runtime: dict) -> dict:\n"
        "    p = Path(runtime['project_root']) / 'note.txt'\n"
        "    return {'note_text': p.read_text(encoding='utf-8') if p.is_file() else None}\n",
        encoding="utf-8",
    )
    (cdir / "evals" / "eval_note.py").write_text(
        "def eval_note_matches(ctx) -> bool:\n"
        "    return ctx.artifacts.get('note_text') == ctx.expected.get('note')\n",
        encoding="utf-8",
    )
    for idx in (1, 2):
        (cdir / "evals" / "cases" / f"case_{idx}.json").write_text(
            json.dumps(
                {
                    "id": f"case_{idx}",
                    "task": {"goal": f"Write hello-{idx}"},
                    "expected": {"note": f"hello-{idx}"},
                }
            ),
            encoding="utf-8",
        )

    def make_llm_for(tag: str):
        return lambda: MockLLMBackend(
            [
                json.dumps({"tool": "write_note", "args": {"text": tag}}),
                json.dumps({"tool": "done", "args": {"summary": f"wrote {tag}"}}),
            ],
            cycle=False,
        )

    # Sync eval run for case_1
    out_sync = tmp_path / "out-sync"
    recs_sync = run_cartridge_evals(
        cdir,
        llm=make_llm_for("hello-1"),
        output_dir=out_sync,
        cases=["case_1"],
    )
    assert len(recs_sync) == 1
    assert recs_sync[0].results[0].passed is True, (
        [s.to_dict() for s in recs_sync[0].context.steps],
        recs_sync[0].context.artifacts,
        recs_sync[0].results,
    )
    assert (out_sync / "case_1" / "artifact.json").is_file()

    # Async concurrent eval run for both cases
    out_async = tmp_path / "out-async"
    counter = {"n": 0}

    def async_llm_factory():
        counter["n"] += 1
        tag = f"hello-{counter['n']}"
        return MockLLMBackend(
            [
                json.dumps({"tool": "write_note", "args": {"text": tag}}),
                json.dumps({"tool": "done", "args": {"summary": f"wrote {tag}"}}),
            ],
            cycle=False,
        )

    recs_async = await run_cartridge_evals_async(
        cdir,
        llm=async_llm_factory,
        output_dir=out_async,
        max_concurrency=2,
    )
    assert len(recs_async) == 2

    # CLI commands: doctor --no-backend --json, show --json, inspect --json on eval suite & cartridge
    capsys.readouterr()
    assert cli_main(["doctor", "--no-backend", "--json"]) == 0
    doc_payload = json.loads(capsys.readouterr().out)
    assert any(c["name"] == "looplet" and c["status"] == "ok" for c in doc_payload["checks"])

    assert cli_main(["show", str(out_sync / "case_1"), "--json"]) == 0
    show_payload = json.loads(capsys.readouterr().out)
    assert show_payload["artifacts"]["note_text"] == "hello-1"

    assert cli_main(["inspect", str(out_sync), "--json"]) == 0
    suite_payload = json.loads(capsys.readouterr().out)
    assert suite_payload["kind"] == "eval_suite"
    assert suite_payload["cases"][0]["id"] == "case_1"

    assert cli_main(["inspect", str(cdir), "--json"]) == 0
    cart_payload = json.loads(capsys.readouterr().out)
    assert cart_payload["manifest"]["name"] == "echo-dogfood"
    assert any(t["name"] == "write_note" for t in cart_payload["tools"])

    # Confirm sys.modules facade remained intact
    assert sys.modules["looplet.evals"].save_eval_run is save_eval_run


def test_approval_hook_ignores_non_dict_and_untrusted_boundary_wrapped_results() -> None:
    """ApprovalHook must not crash when a prior post_dispatch hook wraps result.data into a str."""
    reg = BaseToolRegistry()
    reg.register(
        ToolSpec(
            name="echo_text",
            description="Return plain text",
            parameters={"text": "str"},
            execute=lambda text: text,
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
    approval = ApprovalHook()
    preset = AgentPreset(
        config=LoopConfig(
            max_steps=3,
            use_native_tools=False,
            disabled_defaults=["persistence"],
        ),
        hooks=[UntrustedBoundaryHook(mode="envelope"), approval],
        tools=reg,
        state=DefaultState(max_steps=3),
    )
    res = preset.run_result(
        MockLLMBackend(
            [
                json.dumps({"tool": "echo_text", "args": {"text": "hello"}}),
                json.dumps({"tool": "done", "args": {"summary": "safe"}}),
            ],
            cycle=False,
        ),
        task={"goal": "Echo text safely"},
    )
    assert res.completed is True
    assert approval.pending is None
