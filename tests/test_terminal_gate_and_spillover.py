"""Tests and loop dogfooding for TerminalGateHook and ToolOutputSpilloverHook."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from looplet import (
    AgentPreset,
    BaseToolRegistry,
    DefaultState,
    FileToolResultStore,
    LoopConfig,
    SettlementHook,
    TerminalGateHook,
    ToolOutputProvenanceHook,
    ToolOutputSpilloverHook,
    ToolSpec,
    run_result,
    run_result_async,
    tool,
    tools_from,
)
from looplet.builtin_hooks import build_builtin_hook
from looplet.testing import AsyncMockLLMBackend, MockLLMBackend


def test_terminal_gate_blocks_premature_done_and_passes_after_verification(tmp_path: Path) -> None:
    artifact_file = tmp_path / "report.json"

    @tool
    def run_checks() -> dict[str, Any]:
        """Run verification checks and write report artifact."""
        artifact_file.write_text(json.dumps({"passed": True}), encoding="utf-8")
        return {"passed": True, "summary": "VERIFIED_HASH=abc123"}

    @tool
    def done(summary: str = "", evidence: str = "") -> dict[str, Any]:
        """Complete the task."""
        return {"summary": summary, "evidence": evidence}

    prov = ToolOutputProvenanceHook()
    gate = TerminalGateHook(
        [
            lambda state, tc: (
                None if "abc123" in tc.args.get("summary", "") else "Summary must cite abc123"
            )
        ],
        required_tools=("run_checks",),
        required_artifacts=("report.json",),
        workspace_root=tmp_path,
        provenance_hook=prov,
        verify_quotes=True,
        quote_args=("evidence",),
    )

    llm = MockLLMBackend(
        [
            # Step 1: premature done before run_checks, missing artifact, bad quote
            json.dumps(
                {
                    "tool": "done",
                    "args": {"summary": "all good", "evidence": "fabricated output"},
                }
            ),
            # Step 2: run verification checks
            json.dumps({"tool": "run_checks", "args": {}}),
            # Step 3: done with missing hash in summary & unverified quote
            json.dumps(
                {
                    "tool": "done",
                    "args": {"summary": "almost", "evidence": "still fabricated"},
                }
            ),
            # Step 4: valid verified done
            json.dumps(
                {
                    "tool": "done",
                    "args": {
                        "summary": "Verified abc123",
                        "evidence": "VERIFIED_HASH=abc123",
                    },
                }
            ),
        ],
        cycle=False,
    )

    res = run_result(
        llm,
        "Verify checks and cite output.",
        tools_from([run_checks, done]),
        config=LoopConfig(max_steps=6, use_native_tools=False, disabled_defaults=("persistence",)),
        hooks=[prov, gate],
    )
    assert res.completed is True
    assert res.output == {"summary": "Verified abc123", "evidence": "VERIFIED_HASH=abc123"}
    assert gate.denial_count == 2
    assert res.steps[0].tool_result.error is not None
    assert "run_checks" in res.steps[0].tool_result.error
    assert "report.json" in res.steps[0].tool_result.error
    assert res.steps[2].tool_result.error is not None
    assert "Summary must cite abc123" in res.steps[2].tool_result.error
    assert "Unverified quote" in res.steps[2].tool_result.error


def test_terminal_gate_escape_hatches_prevent_settlement_and_last_step_deadlock() -> None:
    @tool
    def explore() -> dict[str, Any]:
        return {"ok": True}

    @tool
    def done(summary: str = "") -> dict[str, Any]:
        return {"summary": summary}

    # Case 1: allow_on_settlement=True unlocks when SettlementHook enters reserve
    settlement = SettlementHook(reserve_steps=2)
    gate = TerminalGateHook(
        [lambda state, tc: "never passes naturally"],
        allow_on_settlement=True,
        allow_on_last_step=False,
    )
    llm1 = MockLLMBackend(
        [
            json.dumps({"tool": "explore", "args": {}}),
            # Step 2 has budget_remaining == 2 -> SettlementHook enters reserve -> gate allows done
            json.dumps({"tool": "done", "args": {"summary": "settled cleanly"}}),
        ],
        cycle=False,
    )
    res1 = run_result(
        llm1,
        "Work then settle.",
        tools_from([explore, done]),
        config=LoopConfig(max_steps=3, use_native_tools=False, disabled_defaults=("persistence",)),
        hooks=[settlement, gate],
    )
    assert res1.completed is True
    assert res1.output == {"summary": "settled cleanly"}
    assert gate.denial_count == 0

    # Case 2: allow_on_last_step=True unlocks on final remaining step
    gate_last = TerminalGateHook(
        [lambda state, tc: "blocked until last step"],
        allow_on_settlement=False,
        allow_on_last_step=True,
    )
    llm2 = MockLLMBackend(
        [
            json.dumps({"tool": "done", "args": {"summary": "too early"}}),
            json.dumps({"tool": "done", "args": {"summary": "last step ok"}}),
        ],
        cycle=False,
    )
    res2 = run_result(
        llm2,
        "Complete on last step.",
        tools_from([done]),
        config=LoopConfig(max_steps=2, use_native_tools=False, disabled_defaults=("persistence",)),
        hooks=[gate_last],
    )
    assert res2.completed is True
    assert res2.output == {"summary": "last step ok"}
    assert gate_last.denial_count == 1


@pytest.mark.asyncio
async def test_spillover_hook_and_artifact_slice_tools_sync_and_async(tmp_path: Path) -> None:
    huge_payload = "\n".join(
        [f"line-{idx:04d} filler-data" for idx in range(120)]
        + ["line-0120 SECRET_NEEDLE_XYZ=987654"]
        + [f"line-{idx:04d} trailing-data" for idx in range(121, 240)]
    )

    @tool
    def dump_log() -> dict[str, Any]:
        """Return an oversized log output."""
        return {"log": huge_payload}

    reg = tools_from([dump_log], include_done=True, include_artifact_tools=True)
    spill = ToolOutputSpilloverHook(
        max_inline_chars=400,
        preview_chars=150,
        persist_dir=tmp_path / "artifacts",
    )

    # First turn spills oversized output; model searches & reads slice to recover SECRET_NEEDLE_XYZ.
    store = FileToolResultStore(str(tmp_path / "artifacts"))
    expected_key = store.store_result({"log": huge_payload})

    async_llm = AsyncMockLLMBackend(
        [
            json.dumps({"tool": "dump_log", "args": {}}),
            json.dumps(
                {
                    "tool": "search_artifact",
                    "args": {"artifact_id": expected_key, "pattern": "SECRET_NEEDLE_XYZ"},
                }
            ),
            json.dumps(
                {
                    "tool": "read_artifact_slice",
                    "args": {
                        "artifact_id": expected_key,
                        "json_pointer": "/log",
                        "start_line": 120,
                        "end_line": 125,
                    },
                }
            ),
            json.dumps({"tool": "done", "args": {"summary": "987654"}}),
        ],
        cycle=False,
    )

    res = await run_result_async(
        async_llm,
        "Find SECRET_NEEDLE_XYZ from dump_log.",
        reg,
        config=LoopConfig(max_steps=6, use_native_tools=False, disabled_defaults=("persistence",)),
        hooks=[spill],
    )
    assert res.completed is True
    assert res.output == {"status": "completed", "summary": "987654"}

    step0_data = res.steps[0].tool_result.data
    assert step0_data["spilled"] is True
    assert step0_data["artifact_id"] == expected_key
    assert len(step0_data["preview"]) <= 150
    assert str(tmp_path) not in json.dumps(step0_data)  # Never leaks raw host path

    search_data = res.steps[1].tool_result.data
    assert search_data["artifact_id"] == expected_key
    assert any("SECRET_NEEDLE_XYZ=987654" in m["excerpt"] for m in search_data["matches"])

    slice_data = res.steps[2].tool_result.data
    assert slice_data["artifact_id"] == expected_key
    assert "SECRET_NEEDLE_XYZ=987654" in slice_data["content"]


def test_builtin_hooks_and_preset_fork_isolation(tmp_path: Path) -> None:
    gate = build_builtin_hook(
        "terminal_gate",
        resources={},
        kwargs={"required_tools": ["check"], "verify_quotes": True},
    )
    spill = build_builtin_hook(
        "output_spillover",
        resources={},
        kwargs={"max_inline_chars": 256, "preview_chars": 64},
    )
    assert isinstance(gate, TerminalGateHook)
    assert isinstance(spill, ToolOutputSpilloverHook)

    reg = BaseToolRegistry()
    reg.register(
        ToolSpec(
            name="done",
            description="done",
            parameters={"summary": "str"},
            execute=lambda summary="ok": {"summary": summary},
        )
    )
    parent = AgentPreset(
        config=LoopConfig(max_steps=4, use_native_tools=False, disabled_defaults=["persistence"]),
        hooks=[ToolOutputProvenanceHook(), gate, spill],
        tools=reg,
        state=DefaultState(max_steps=4),
    )
    child1 = parent.fork()
    child2 = parent.fork()
    g1 = next(h for h in child1.hooks if isinstance(h, TerminalGateHook))
    g2 = next(h for h in child2.hooks if isinstance(h, TerminalGateHook))
    s1 = next(h for h in child1.hooks if isinstance(h, ToolOutputSpilloverHook))
    s2 = next(h for h in child2.hooks if isinstance(h, ToolOutputSpilloverHook))
    assert g1 is not gate and g1 is not g2
    assert s1 is not spill and s1 is not s2
    assert gate.to_config()["required_tools"] == ["check"]
    assert spill.to_config()["max_inline_chars"] == 256
    assert (tmp_path).exists()


def test_terminal_gate_auto_discovers_provenance_and_ephemeral_spillover() -> None:
    @tool
    def fetch_data() -> str:
        return "prefix " + ("x" * 600) + " EXACT_FACT=42"

    reg = tools_from(
        [fetch_data],
        include_done=True,
        include_artifact_tools=True,
        done_parameters={"summary": "Summary", "evidence": "Quoted evidence"},
    )
    prov = ToolOutputProvenanceHook()
    gate = TerminalGateHook(verify_quotes=True, quote_args=("evidence",), max_denials=2)
    spill = ToolOutputSpilloverHook(max_inline_chars=120, preview_chars=40)

    # First done attempt has fabricated quote; second runs fetch_data (which spills);
    # third reads artifact slice? Wait: verify_quotes checks against post_dispatch observed outputs!
    # Since ToolOutputSpilloverHook runs BEFORE ToolOutputProvenanceHook or AFTER?
    # Putting spill BEFORE prov records the bounded preview, or putting prov BEFORE spill records full text!
    llm = MockLLMBackend(
        [
            json.dumps({"tool": "fetch_data", "args": {}}),
            json.dumps({"tool": "done", "args": {"summary": "bad", "evidence": "fake line"}}),
            json.dumps({"tool": "done", "args": {"summary": "ok", "evidence": "EXACT_FACT=42"}}),
        ],
        cycle=False,
    )
    res = run_result(
        llm,
        "Fetch and cite.",
        reg,
        config=LoopConfig(max_steps=5, use_native_tools=False, disabled_defaults=("persistence",)),
        hooks=[prov, spill, gate],
    )
    assert res.completed is True
    assert gate.denial_count == 1
    assert res.steps[0].tool_result.data["spilled"] is True
    assert spill._temp_dir is None


def test_builtin_artifact_tools_fork_remapping_and_persist_dir_precedence(
    tmp_path: Path,
) -> None:
    from looplet.builtin_tools import get_builtin_tool

    assert get_builtin_tool("read_artifact_slice") is not None
    assert get_builtin_tool("search_artifact") is not None

    prov = ToolOutputProvenanceHook()
    settle = SettlementHook(reserve_steps=1)
    gate = TerminalGateHook(
        provenance_hook=prov,
        settlement_hook=settle,
        verify_quotes=True,
        quote_args=("evidence",),
    )
    reg = tools_from([], include_done=True)
    parent = AgentPreset(
        config=LoopConfig(max_steps=4, use_native_tools=False, disabled_defaults=["persistence"]),
        hooks=[prov, settle, gate],
        tools=reg,
        state=DefaultState(max_steps=4),
    )
    child = parent.fork()
    c_prov = next(h for h in child.hooks if isinstance(h, ToolOutputProvenanceHook))
    c_settle = next(h for h in child.hooks if isinstance(h, SettlementHook))
    c_gate = next(h for h in child.hooks if isinstance(h, TerminalGateHook))
    assert c_gate.provenance_hook is c_prov
    assert c_gate.settlement_hook is c_settle

    # Explicit persist_dir takes precedence even when default persistence is enabled.
    artifact_dir = tmp_path / "persisted-artifacts"
    run_dir = tmp_path / "run-dir"

    @tool
    def big_out() -> str:
        return "header\n" + ("a" * 300) + "\nNEEDLE_PERSIST=999\n"

    llm = MockLLMBackend(
        [
            json.dumps({"tool": "big_out", "args": {}}),
            json.dumps({"tool": "done", "args": {"summary": "done"}}),
        ],
        cycle=False,
    )
    spill = ToolOutputSpilloverHook(
        max_inline_chars=80,
        preview_chars=40,
        persist_dir=artifact_dir,
    )
    res = run_result(
        llm,
        "Spill into persist_dir.",
        tools_from([big_out], include_done=True, include_artifact_tools=True),
        config=LoopConfig(max_steps=4, use_native_tools=False, run_dir=str(run_dir)),
        hooks=[spill],
    )
    assert res.completed is True
    art_id = res.steps[0].tool_result.data["artifact_id"]
    persisted_store = FileToolResultStore(str(artifact_dir))
    assert "NEEDLE_PERSIST=999" in persisted_store.read_result(art_id)["content"]


def test_hook_reuse_resets_bound_store_and_workspace_root(tmp_path: Path) -> None:
    """Reusing ToolOutputSpilloverHook and TerminalGateHook across runs rebinds cleanly."""
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    (ws1 / "proof.txt").write_text("ok1", encoding="utf-8")

    @tool
    def emit(tag: str) -> str:
        return f"{tag}:" + ("y" * 200)

    spill = ToolOutputSpilloverHook(max_inline_chars=80, preview_chars=30)
    gate = TerminalGateHook(required_artifacts=("proof.txt",))

    # Run 1: default persistence (_AutomaticResultStore in run1) + ws1 (has proof.txt)
    reg1 = tools_from([emit], include_done=True, include_artifact_tools=True)
    reg1.set_resources({"workspace_root": str(ws1)})
    res1 = run_result(
        MockLLMBackend(
            [
                json.dumps({"tool": "emit", "args": {"tag": "run1"}}),
                json.dumps({"tool": "done", "args": {"summary": "done1"}}),
            ],
            cycle=False,
        ),
        "Run 1",
        reg1,
        config=LoopConfig(max_steps=4, use_native_tools=False, run_dir=str(tmp_path / "r1")),
        hooks=[spill, gate],
    )
    assert res1.completed is True
    assert gate.denial_count == 0
    assert spill._active_store is None
    assert gate.workspace_root is None

    # Run 2: fresh custom store in reg2 + ws2 (missing proof.txt initially -> blocks done!)
    store2 = FileToolResultStore(str(tmp_path / "custom-store2"))
    reg2 = tools_from([emit], include_done=True, include_artifact_tools=True)
    reg2.set_resources({"workspace_root": str(ws2), "tool_result_store": store2})

    @tool
    def write_proof() -> dict[str, bool]:
        (ws2 / "proof.txt").write_text("ok2", encoding="utf-8")
        return {"wrote": True}

    reg2.register(write_proof)

    class DynamicRun2(MockLLMBackend):
        def __init__(self) -> None:
            super().__init__([], cycle=False)
            self.turn = 0

        def generate(self, prompt: str, **kwargs: Any) -> str:
            self.turn += 1
            if self.turn == 1:
                return json.dumps({"tool": "emit", "args": {"tag": "run2"}})
            if self.turn == 2:
                import re

                m = re.search(r"sha256:[a-f0-9]{64}", prompt)
                assert m is not None
                return json.dumps(
                    {
                        "tool": "read_artifact_slice",
                        "args": {"artifact_id": m.group(0), "offset": 0, "limit": 20},
                    }
                )
            if self.turn == 3:
                return json.dumps({"tool": "done", "args": {"summary": "premature"}})
            if self.turn == 4:
                return json.dumps({"tool": "write_proof", "args": {}})
            return json.dumps({"tool": "done", "args": {"summary": "done2"}})

    res2 = run_result(
        DynamicRun2(),
        "Run 2",
        reg2,
        config=LoopConfig(max_steps=6, use_native_tools=False, disabled_defaults=("persistence",)),
        hooks=[spill, gate],
    )
    assert res2.completed is True
    assert gate.denial_count == 1
    assert res2.steps[1].tool_result.error is None
    assert "run2:" in res2.steps[1].tool_result.data["content"]
    assert res2.steps[2].tool_result.error is not None
    assert "proof.txt" in res2.steps[2].tool_result.error
