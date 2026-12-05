"""End-to-end tests for `looplet ps`, `looplet strace`, and the full portable userspace stack."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from looplet import (
    AgentPreset,
    AgentRuntime,
    ApprovalHook,
    DefaultState,
    FileCheckpointStore,
    FileRunStore,
    LoopConfig,
    ProcessSupervisor,
    ResourceBudget,
    run_result,
)
from looplet.__main__ import main as cli_main
from looplet.cost import ModelPrice
from looplet.lep import LEPHookAdapter
from looplet.mcp import MCPToolAdapter
from looplet.model_gateway import ModelGatewayHandle
from looplet.state_service import StateServiceHandle
from looplet.tools import BaseToolRegistry, ToolSpec


def test_cli_ps_and_strace_over_run_store_and_trace_stream(tmp_path: Path, capsys: Any) -> None:
    runs_root = tmp_path / ".looplet" / "runs"
    store = FileRunStore(runs_root)
    reg = BaseToolRegistry()
    reg.register(
        ToolSpec(
            name="ping",
            description="ping",
            parameters={},
            execute=lambda: {"pong": True},
        )
    )
    reg.register(
        ToolSpec(
            name="done",
            description="done",
            parameters={"summary": "str"},
            execute=lambda summary="ok": {"summary": summary},
        )
    )

    from looplet.testing import MockLLMBackend

    preset = AgentPreset(
        config=LoopConfig(
            max_steps=4,
            use_native_tools=False,
            run_dir=str(runs_root / "run-cli-1"),
        ),
        hooks=[],
        tools=reg,
        state=DefaultState(max_steps=4),
    )
    with AgentRuntime(preset, store=store) as rt:
        from looplet.types import RunEnvelope

        res = rt.run(
            MockLLMBackend(
                [
                    '{"tool":"ping","args":{}}',
                    '{"tool":"done","args":{"summary":"cli-ok"}}',
                ],
                cycle=False,
            ),
            task="Test CLI ps/strace",
            envelope=RunEnvelope(run_id="run-cli-1"),
        )
    assert res.completed is True

    # 1) `looplet ps --json`
    capsys.readouterr()
    rc = cli_main(["ps", "--root", str(runs_root), "--json"])
    assert rc == 0
    ps_data = json.loads(capsys.readouterr().out)
    assert len(ps_data["runs"]) == 1
    assert ps_data["runs"][0]["run_id"] == "run-cli-1"
    assert ps_data["runs"][0]["status"] == "completed"
    assert ps_data["runs"][0]["steps"] == 2

    # 2) `looplet ps` human table
    rc = cli_main(["ps", "--root", str(runs_root)])
    assert rc == 0
    table_out = capsys.readouterr().out
    assert "run-cli-1" in table_out
    assert "completed" in table_out

    # 3) `looplet strace` by run_id
    rc = cli_main(["strace", "run-cli-1", "--root", str(runs_root)])
    assert rc == 0
    strace_out = capsys.readouterr().out
    assert "pre_llm_call" in strace_out or "session_start" in strace_out
    assert "done_accepted" in strace_out

    # 4) `looplet strace --follow` live tailing a growing trace.jsonl
    stream_file = tmp_path / "live_trace.jsonl"
    stream_file.write_text(
        json.dumps({"seq": 1, "timestamp": 100.0, "kind": "session_start", "payload": {}}) + "\n",
        encoding="utf-8",
    )

    def _append_later() -> None:
        time.sleep(0.08)
        with stream_file.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "seq": 2,
                        "timestamp": 100.1,
                        "kind": "stop",
                        "payload": {"termination_reason": "done"},
                    }
                )
                + "\n"
            )

    writer = threading.Thread(target=_append_later, daemon=True)
    writer.start()
    rc = cli_main(
        [
            "strace",
            str(stream_file),
            "--follow",
            "--poll-interval",
            "0.02",
            "--timeout",
            "2.0",
            "--json",
        ]
    )
    writer.join(timeout=2.0)
    assert rc == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert [line["kind"] for line in lines] == ["session_start", "stop"]

    # 5) `looplet ps` shows live running FileRunStore runs and honors --status/--limit/validation.
    from looplet.run_records import RunEvent
    from looplet.types import RunEnvelope

    env_live = RunEnvelope(run_id="run-live-2")
    store.create(env_live)
    store.append_event(
        RunEvent(envelope=env_live, sequence=0, timestamp=200.0, kind="post_tool_use")
    )
    assert cli_main(["ps", "--root", str(runs_root), "--status", "running", "--json"]) == 0
    live_ps = json.loads(capsys.readouterr().out)
    assert len(live_ps["runs"]) == 1
    assert live_ps["runs"][0]["run_id"] == "run-live-2"
    assert live_ps["runs"][0]["steps"] == 1

    assert cli_main(["ps", "--root", str(runs_root), "--limit", "1", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["runs"]) == 1

    assert cli_main(["strace", "nonexistent-run", "--root", str(runs_root)]) == 1
    assert cli_main(["strace", str(stream_file), "--poll-interval", "0"]) == 2
    assert cli_main(["strace", str(stream_file), "--max-events", "0"]) == 0


def test_e2e_portable_userspace_mcp_lep_ssp_mgp_budget_and_resume(
    tmp_path: Path, capsys: Any
) -> None:
    """Full kernel dogfood: MCP + LEP + SSP + MGP + ResourceBudget + suspend/resume + CLI."""
    runs_root = tmp_path / "runs"
    ckpt_dir = tmp_path / "checkpoints"

    # 1) Shared State Service (SSP): tracks ledger entries and approval grant state across MCP + LEP.
    ssp_script = tmp_path / "ssp.py"
    ssp_script.write_text(
        "import os\n"
        "from looplet.state_service import StateServiceBase\n"
        "class LedgerSvc(StateServiceBase):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.items = []\n"
        "        self.approved = False\n"
        "    def add_item(self, item):\n"
        "        self.items.append(item)\n"
        "        return list(self.items)\n"
        "    def get_items(self):\n"
        "        return list(self.items)\n"
        "    def set_approved(self, val):\n"
        "        self.approved = bool(val)\n"
        "        return self.approved\n"
        "    def is_approved(self):\n"
        "        return self.approved\n"
        "LedgerSvc().serve(os.environ['LOOPLET_STATE_SOCKET'])\n",
        encoding="utf-8",
    )

    # 2) Out-of-process MCP tool server calling both SSP (shared state) and MGP (host LLM).
    mcp_script = tmp_path / "mcp_tools.py"
    mcp_script.write_text(
        "import json, os, sys\n"
        "from looplet.model_gateway import ModelGatewayClient\n"
        "from looplet.state_service import StateServiceClient\n"
        "ssp = StateServiceClient(os.environ['LOOPLET_STATE_LEDGER'])\n"
        "mgp = ModelGatewayClient(os.environ['LOOPLET_LLM_SOCKET'])\n"
        "TOOLS = [\n"
        "    {'name': 'summarize_to_ledger', 'description': 'Summarize via host LLM and record in SSP', 'inputSchema': {'type': 'object', 'properties': {'note': {'type': 'string'}}, 'required': ['note']}},\n"
        "    {'name': 'publish', 'description': 'Publish ledger (needs approval first)', 'inputSchema': {'type': 'object', 'properties': {}}},\n"
        "]\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    rid, method, params = msg.get('id'), msg.get('method'), msg.get('params') or {}\n"
        "    if rid is None: continue\n"
        "    if method == 'initialize':\n"
        "        res = {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}}, 'serverInfo': {'name': 'portable', 'version': '1'}}\n"
        "    elif method == 'tools/list':\n"
        "        res = {'tools': TOOLS}\n"
        "    elif method == 'tools/call':\n"
        "        name, args = params['name'], params.get('arguments') or {}\n"
        "        if name == 'summarize_to_ledger':\n"
        "            summary = mgp.generate('summarize:' + args['note'])\n"
        "            items = ssp.add_item(summary)\n"
        "            res = {'content': [{'type': 'text', 'text': json.dumps({'items': items})}], 'isError': False}\n"
        "        elif name == 'publish':\n"
        "            if not ssp.is_approved():\n"
        "                out = {'needs_approval': True, 'approval_description': 'Approve publish of ledger'}\n"
        "            else:\n"
        "                out = {'published': ssp.get_items()}\n"
        "            res = {'content': [{'type': 'text', 'text': json.dumps(out)}], 'isError': False}\n"
        "    else:\n"
        "        res = {}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )

    # 3) Out-of-process LEP hook reading SSP shared state to gate `done()` until ledger is non-empty!
    lep_script = tmp_path / "lep_gate.py"
    lep_script.write_text(
        "import os\n"
        "from looplet.hook_decision import HookDecision\n"
        "from looplet.lep import LEPServerBase\n"
        "from looplet.state_service import StateServiceClient\n"
        "ssp = StateServiceClient(os.environ['LOOPLET_STATE_LEDGER'])\n"
        "class LedgerGate(LEPServerBase):\n"
        "    def decide(self, slot, view):\n"
        "        if slot == 'check_done' and not ssp.get_items():\n"
        "            return HookDecision(block='ledger must be populated before done')\n"
        "        return None\n"
        "LedgerGate().serve()\n",
        encoding="utf-8",
    )

    class _ScriptedUsageBackend:
        def __init__(self, parent_outputs: list[str]) -> None:
            self._parent_outputs = list(parent_outputs)
            self._idx = 0
            self.last_usage: dict[str, int] = {}
            self.last_model = "m"
            self.last_response: dict[str, Any] | None = None

        def generate(self, prompt: str, **_kwargs: Any) -> str:
            self.last_usage = {"input": 30, "output": 20}
            self.last_response = {
                "model": "m",
                "usage": {"input_tokens": 30, "output_tokens": 20},
            }
            if prompt.startswith("summarize:"):
                return f"SUM({prompt.split(':', 1)[1]})"
            out = self._parent_outputs[min(self._idx, len(self._parent_outputs) - 1)]
            self._idx += 1
            return out

    prices = {"m": ModelPrice(input=10.0, output=20.0)}
    budget = ResourceBudget(max_calls=10, max_tokens=500, prices=prices, model="m")

    child_pids: tuple[int, ...] = ()
    with ProcessSupervisor() as sup:
        ssp = sup.track(StateServiceHandle.spawn([sys.executable, str(ssp_script)], name="ledger"))
        ssp.export_env()
        mgp = sup.track(ModelGatewayHandle.start(export_env=True, budget=budget))
        lep = sup.track(LEPHookAdapter([sys.executable, str(lep_script)]))
        mcp = sup.track(MCPToolAdapter([sys.executable, str(mcp_script)]))

        reg = BaseToolRegistry()
        mcp.register_all(reg)
        reg.register(
            ToolSpec(
                name="done",
                description="Finish",
                parameters={"summary": "str"},
                execute=lambda summary="ok": {"summary": summary},
            )
        )

        # Phase 1: Summarize via MGP -> record in SSP -> try premature done (blocked by LEP!) ->
        # request publish -> ApprovalHook suspends run!
        phase1_llm = _ScriptedUsageBackend(
            [
                '{"tool":"done","args":{"summary":"too-early"}}',
                '{"tool":"summarize_to_ledger","args":{"note":"alpha"}}',
                '{"tool":"publish","args":{}}',
            ]
        )
        mgp.set_backend(phase1_llm)
        approval = ApprovalHook()
        r1 = run_result(
            phase1_llm,
            "Summarize alpha and publish.",
            reg,
            config=LoopConfig(
                max_steps=8,
                use_native_tools=False,
                checkpoint_dir=str(ckpt_dir),
                run_dir=str(runs_root / "e2e-phase1"),
                resource_budget=budget,
            ),
            hooks=[lep, approval],
        )
        assert r1.termination_reason == "waiting_for_approval"
        assert approval.pending is not None
        assert ssp.client.get_items() == ["SUM(alpha)"]
        # 3 parent calls + 1 MGP call = 4 calls * 50 tokens = 200 tokens
        assert budget.calls_used == 4
        assert budget.total_tokens == 200

        # Phase 2: External operator grants approval in SSP and resumes from checkpoint!
        ssp.client.set_approved(True)
        resumed_cp = FileCheckpointStore(ckpt_dir)
        from looplet import prepare_resume

        cp_ready = prepare_resume(
            resumed_cp,
            approval_decision={"approved": True, "operator": "secops"},
        )
        phase2_llm = _ScriptedUsageBackend(
            [
                '{"tool":"publish","args":{}}',
                '{"tool":"done","args":{"summary":"published-alpha"}}',
            ]
        )
        mgp.set_backend(phase2_llm)
        r2 = run_result(
            phase2_llm,
            "Summarize alpha and publish.",
            reg,
            config=LoopConfig(
                max_steps=8,
                use_native_tools=False,
                initial_checkpoint=cp_ready,
                run_dir=str(runs_root / "e2e-phase2"),
                resource_budget=budget,
            ),
            hooks=[lep],
        )
        assert r2.completed is True
        assert r2.output == {"summary": "published-alpha"}
        assert r2.steps[-2].tool_result.data == {"published": ["SUM(alpha)"]}
        assert budget.calls_used == 6
        assert budget.total_tokens == 300
        child_pids = sup.active_pids()
        assert len(child_pids) == 3  # mcp + lep + ssp

    # Supervisor closed all 3 out-of-process children cleanly on exit!
    assert sup.active_pids() == ()
    for pid in child_pids:
        alive = True
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and alive:
            try:
                os.kill(pid, 0)
                time.sleep(0.02)
            except ProcessLookupError:
                alive = False
        assert not alive

    # Verify CLI `looplet ps` and `looplet strace` inspect both runs cleanly!
    capsys.readouterr()
    assert cli_main(["ps", "--root", str(runs_root), "--json"]) == 0
    ps_out = json.loads(capsys.readouterr().out)
    run_ids = {r["run_id"] for r in ps_out["runs"]}
    assert len(run_ids) >= 2
    assert cli_main(["strace", str(runs_root / "e2e-phase2")]) == 0
    strace_phase2 = capsys.readouterr().out
    assert "run_end" in strace_phase2
    assert "termination_reason=done" in strace_phase2
