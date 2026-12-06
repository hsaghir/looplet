"""Tests and dogfooding for suspend/resume (prepare_resume) and ProcessSupervisor."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from looplet import (
    AgentPreset,
    AgentRuntime,
    ApprovalHook,
    BaseToolRegistry,
    ExecutionSession,
    FileCheckpointStore,
    LoopConfig,
    ProcessSupervisor,
    ToolSpec,
    prepare_resume,
    run_result,
)
from looplet.checkpoint import Checkpoint, UncertainModelCall, UncertainToolEffect
from looplet.lep import LEPHookAdapter
from looplet.mcp import MCPToolAdapter
from looplet.model_gateway import ModelGatewayHandle
from looplet.state_service import StateServiceHandle
from looplet.testing import MockLLMBackend


def _poll_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def test_prepare_resume_safety_guards_and_input_injection(tmp_path: Path) -> None:
    pending_tool_cp = Checkpoint(
        step_number=1,
        session_log_data={"entries": []},
        conversation_data=None,
        config_snapshot={"max_steps": 5},
        tool_results_store={},
        metadata={"pending_calls": [{"tool": "deploy", "args": {}}]},
        run_status="running",
    )
    with pytest.raises(UncertainToolEffect):
        prepare_resume(pending_tool_cp)

    from looplet.assistant_turns import TURN_STATE_KEY

    pending_model_cp = Checkpoint(
        step_number=1,
        session_log_data={"entries": []},
        conversation_data=None,
        config_snapshot={"max_steps": 5},
        tool_results_store={},
        metadata={TURN_STATE_KEY: {"pending_model_call": {"step": 1}}},
        run_status="running",
    )
    with pytest.raises(UncertainModelCall):
        prepare_resume(pending_model_cp)

    completed_cp = Checkpoint(
        step_number=2,
        session_log_data={"entries": []},
        conversation_data=None,
        config_snapshot={"max_steps": 5},
        tool_results_store={},
        metadata={},
        run_status="completed",
        run_phase="terminal",
        termination_reason="done",
    )
    with pytest.raises(ValueError, match="completed"):
        prepare_resume(completed_cp)

    store = FileCheckpointStore(tmp_path / "ckpt")
    stopped_cp = Checkpoint(
        step_number=1,
        session_log_data={"entries": []},
        conversation_data=None,
        config_snapshot={"max_steps": 3, "budget_remaining": 2},
        tool_results_store={},
        metadata={TURN_STATE_KEY: {"terminal_status": "stopped"}},
        run_envelope={"run_id": "run-orig"},
        run_status="stopped",
        run_phase="terminal",
        termination_reason="waiting_for_approval",
    )
    store.save(stopped_cp, "step_1")

    session = ExecutionSession()
    resumed = session.resume_checkpoint(
        store,
        key="step_1",
        source_run_id="run-orig",
        approval_decision={"approved": True, "by": "alice"},
        max_steps=6,
    )
    assert resumed.run_status == "running"
    assert resumed.run_phase == "prompting"
    assert resumed.termination_reason is None
    assert resumed.run_id != "run-orig"
    assert resumed.run_id in session.run_ids
    assert resumed.metadata["resumed_from_run_id"] == "run-orig"
    assert resumed.metadata["resume_input"]["kind"] == "approval"
    assert resumed.config_snapshot["max_steps"] == 6
    assert resumed.config_snapshot["budget_remaining"] == 5
    assert resumed.conversation_data is not None
    assert "alice" in json.dumps(resumed.conversation_data)


def test_dogfood_approval_suspend_and_resume_to_completion(tmp_path: Path) -> None:
    """Suspend a loop via ApprovalHook + FileCheckpointStore, then resume with approval."""
    ckpt_dir = tmp_path / "checkpoints"
    deployed: list[dict[str, Any]] = []
    approved_state = {"granted": False}

    def request_deploy(target: str) -> dict[str, Any]:
        if not approved_state["granted"]:
            return {
                "needs_approval": True,
                "approval_description": f"Deploy to {target}",
                "approval_options": ["approve", "deny"],
            }
        deployed.append({"target": target})
        return {"deployed": target}

    reg = BaseToolRegistry()
    reg.register(
        ToolSpec(
            name="deploy",
            description="Deploy to an environment (requires host approval).",
            parameters={"target": "str"},
            execute=request_deploy,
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

    approval_hook = ApprovalHook()
    llm_phase1 = MockLLMBackend(
        ['{"tool":"deploy","args":{"target":"prod"}}'],
        cycle=False,
    )
    res1 = run_result(
        llm_phase1,
        "Deploy the release to prod.",
        reg,
        config=LoopConfig(
            max_steps=5,
            checkpoint_dir=str(ckpt_dir),
            use_native_tools=False,
        ),
        hooks=[approval_hook],
    )
    assert res1.termination_reason == "waiting_for_approval"
    assert approval_hook.pending is not None
    assert approval_hook.pending.tool == "deploy"
    assert deployed == []

    # Simulate fresh process resuming from disk checkpoint with external approval input.
    store = FileCheckpointStore(ckpt_dir)
    resumed_cp = prepare_resume(
        store,
        approval_decision={"approved": True, "target": "prod", "ticket": "CHG-42"},
    )
    approved_state["granted"] = True

    observed_prompts: list[str] = []

    class _PromptCapturingBackend(MockLLMBackend):
        def generate(self, prompt: str, **kwargs: Any) -> str:
            observed_prompts.append(prompt)
            return super().generate(prompt, **kwargs)

    llm_phase2 = _PromptCapturingBackend(
        [
            '{"tool":"deploy","args":{"target":"prod"}}',
            '{"tool":"done","args":{"summary":"deployed prod under CHG-42"}}',
        ],
        cycle=False,
    )
    res2 = run_result(
        llm_phase2,
        "Deploy the release to prod.",
        reg,
        config=LoopConfig(
            max_steps=5,
            initial_checkpoint=resumed_cp,
            use_native_tools=False,
        ),
    )
    assert res2.termination_reason == "done"
    assert res2.output == {"summary": "deployed prod under CHG-42"}
    assert deployed == [{"target": "prod"}]
    assert any("CHG-42" in p for p in observed_prompts)


def test_dogfood_agent_runtime_resume_with_input_event(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "rt-ckpt"
    reg = BaseToolRegistry()
    reg.register(
        ToolSpec(
            name="wait_webhook",
            description="Pause for external webhook",
            parameters={},
            execute=lambda: {"needs_approval": True, "approval_description": "await webhook"},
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
    from looplet import DefaultState

    preset = AgentPreset(
        config=LoopConfig(max_steps=4, checkpoint_dir=str(ckpt_dir), use_native_tools=False),
        hooks=[ApprovalHook()],
        tools=reg,
        state=DefaultState(max_steps=4),
    )
    with AgentRuntime(preset) as rt1:
        r1 = rt1.run(
            MockLLMBackend(['{"tool":"wait_webhook","args":{}}'], cycle=False),
            task="Wait then finish.",
        )
        assert r1.termination_reason == "waiting_for_approval"

    resumed_preset = AgentPreset(
        config=LoopConfig(max_steps=4, use_native_tools=False),
        hooks=[],
        tools=reg,
        state=DefaultState(max_steps=4),
    )
    with AgentRuntime(resumed_preset) as rt2:
        r2 = rt2.resume(
            MockLLMBackend(['{"tool":"done","args":{"summary":"resumed-ok"}}'], cycle=False),
            FileCheckpointStore(ckpt_dir),
            approval_decision={"approved": True},
            input_event={"webhook": "build_passed", "build_id": 77},
            task="Wait then finish.",
        )
        assert r2.completed is True
        assert r2.output == {"summary": "resumed-ok"}
        assert r2.metadata["resume_input"] == {
            "kind": "event",
            "payload": {"webhook": "build_passed", "build_id": 77},
        }
        assert len(r2.metadata["resume_inputs"]) == 2


def test_agent_runtime_resume_with_file_run_store_allocates_fresh_run_id(tmp_path: Path) -> None:
    from looplet import DefaultState, FileRunStore
    from looplet.types import RunEnvelope

    runs_root = tmp_path / "runs"
    store = FileRunStore(runs_root)
    reg = BaseToolRegistry()
    reg.register(
        ToolSpec(
            name="pause",
            description="Pause for approval",
            parameters={},
            execute=lambda: {"needs_approval": True, "approval_description": "approve me"},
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
    preset1 = AgentPreset(
        config=LoopConfig(max_steps=4, use_native_tools=False),
        hooks=[ApprovalHook()],
        tools=reg,
        state=DefaultState(max_steps=4),
    )
    with AgentRuntime(preset1, store=store, checkpoint_every_n_steps=1) as rt1:
        r1 = rt1.run(
            MockLLMBackend(['{"tool":"pause","args":{}}'], cycle=False),
            task="Pause then resume.",
            envelope=RunEnvelope(run_id="run-store-orig"),
        )
        assert r1.termination_reason == "waiting_for_approval"

    cp = store.load_checkpoint("run-store-orig", "step_1")
    assert cp is not None

    preset2 = AgentPreset(
        config=LoopConfig(max_steps=4, use_native_tools=False),
        hooks=[],
        tools=reg,
        state=DefaultState(max_steps=4),
    )
    with AgentRuntime(preset2, store=store, checkpoint_every_n_steps=1) as rt2:
        r2 = rt2.resume(
            MockLLMBackend(['{"tool":"done","args":{"summary":"store-resumed"}}'], cycle=False),
            cp,
            approval_decision={"approved": True},
            task="Pause then resume.",
        )
        assert r2.completed is True
        assert r2.output == {"summary": "store-resumed"}
        assert r2.run_envelope is not None
        assert r2.run_envelope.run_id != "run-store-orig"
        assert r2.run_envelope.parent_run_id == "run-store-orig"


async def test_dogfood_agent_runtime_resume_async_with_file_run_store(tmp_path: Path) -> None:
    from looplet import DefaultState, FileRunStore
    from looplet.testing import AsyncMockLLMBackend
    from looplet.types import RunEnvelope

    runs_root = tmp_path / "async-runs"
    store = FileRunStore(runs_root)
    reg = BaseToolRegistry()
    reg.register(
        ToolSpec(
            name="pause",
            description="Pause for approval",
            parameters={},
            execute=lambda: {"needs_approval": True, "approval_description": "approve async"},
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
    preset1 = AgentPreset(
        config=LoopConfig(max_steps=4, use_native_tools=False),
        hooks=[ApprovalHook()],
        tools=reg,
        state=DefaultState(max_steps=4),
    )
    with AgentRuntime(preset1, store=store, checkpoint_every_n_steps=1) as rt1:
        r1 = await rt1.run_async(
            AsyncMockLLMBackend(['{"tool":"pause","args":{}}'], cycle=False),
            task="Pause async then resume.",
            envelope=RunEnvelope(run_id="run-async-orig"),
        )
        assert r1.termination_reason == "waiting_for_approval"

    cp = store.load_checkpoint("run-async-orig", "step_1")
    assert cp is not None

    preset2 = AgentPreset(
        config=LoopConfig(max_steps=4, use_native_tools=False),
        hooks=[],
        tools=reg,
        state=DefaultState(max_steps=4),
    )
    with AgentRuntime(preset2, store=store, checkpoint_every_n_steps=1) as rt2:
        r2 = await rt2.resume_async(
            AsyncMockLLMBackend(
                ['{"tool":"done","args":{"summary":"async-resumed"}}'], cycle=False
            ),
            cp,
            approval_decision={"approved": True},
            input_event={"webhook": "ci_green"},
            task="Pause async then resume.",
        )
        assert r2.completed is True
        assert r2.output == {"summary": "async-resumed"}
        assert r2.run_envelope is not None
        assert r2.run_envelope.run_id != "run-async-orig"
        assert r2.run_envelope.parent_run_id == "run-async-orig"
        assert len(r2.metadata["resume_inputs"]) == 2


def test_process_supervisor_kills_all_children_and_process_groups_on_error(tmp_path: Path) -> None:
    """Verify MCP + LEP + SSP (with grandchild!) + MGP clean up atomically on failure."""
    mcp_script = tmp_path / "mcp_srv.py"
    mcp_script.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    rid, method = msg.get('id'), msg.get('method')\n"
        "    if rid is None: continue\n"
        "    if method == 'initialize':\n"
        "        res = {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}}, 'serverInfo': {'name': 't', 'version': '1'}}\n"
        "    elif method == 'tools/list':\n"
        "        res = {'tools': [{'name': 'echo', 'description': 'e', 'inputSchema': {'type': 'object', 'properties': {}}}]}\n"
        "    else:\n"
        "        res = {'content': [{'type': 'text', 'text': 'ok'}], 'isError': False}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )

    lep_script = tmp_path / "lep_srv.py"
    lep_script.write_text(
        "from looplet.lep import LEPServerBase\n"
        "class AllowAll(LEPServerBase):\n"
        "    def decide(self, slot, view):\n"
        "        return None\n"
        "AllowAll().serve()\n",
        encoding="utf-8",
    )

    grandchild_pid_file = tmp_path / "grandchild.pid"
    ssp_script = tmp_path / "ssp_srv.py"
    ssp_script.write_text(
        "import os, subprocess, sys\n"
        "from pathlib import Path\n"
        "from looplet.state_service import StateServiceBase\n"
        f"gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"Path({str(grandchild_pid_file)!r}).write_text(str(gc.pid))\n"
        "class Svc(StateServiceBase):\n"
        "    def ping(self):\n"
        "        return 'pong'\n"
        "Svc().serve(os.environ['LOOPLET_STATE_SOCKET'])\n",
        encoding="utf-8",
    )

    pids: list[int] = []
    grandchild_pid: int | None = None

    class _BadClose:
        def close(self) -> None:
            raise RuntimeError("boom during close")

    with pytest.raises(RuntimeError, match="abrupt failure"):
        with ProcessSupervisor() as sup:
            mcp = sup.track(MCPToolAdapter([sys.executable, str(mcp_script)]))
            lep = sup.track(LEPHookAdapter([sys.executable, str(lep_script)]))
            ssp = sup.track(
                StateServiceHandle.spawn([sys.executable, str(ssp_script)], name="testsvc")
            )
            mgp = sup.track(ModelGatewayHandle.start(export_env=False))
            sup.track(_BadClose(), label="bad_closer")

            assert ssp.client.ping() == "pong"
            assert len(mcp.tools()) == 1
            assert mgp.socket_path
            lep.pre_loop(None, None, None)

            pids = list(sup.active_pids())
            assert len(pids) == 3  # mcp + lep + ssp
            grandchild_pid = int(grandchild_pid_file.read_text())
            assert _poll_pid_alive(grandchild_pid)
            raise RuntimeError("abrupt failure")

    # Give kernel a brief moment to reap killed process group members.
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and (
        any(_poll_pid_alive(p) for p in pids)
        or (grandchild_pid is not None and _poll_pid_alive(grandchild_pid))
    ):
        time.sleep(0.02)

    assert all(not _poll_pid_alive(p) for p in pids), f"leaked pids: {pids}"
    assert grandchild_pid is not None and not _poll_pid_alive(grandchild_pid)
    assert sup.active_pids() == ()
