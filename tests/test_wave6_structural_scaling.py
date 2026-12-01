"""Wave 6 structural scaling tests: fast_clone isolation and SQLite reader pooling."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from looplet._checkpoint_storage import CheckpointDocuments
from looplet.backend_contract import fast_clone
from looplet.checkpoint import Checkpoint
from looplet.context_projection import ContextProjection
from looplet.conversation import ContentBlock, Message, MessageRole
from looplet.run_records import RunEvent
from looplet.run_store import MemoryRunStore
from looplet.types import (
    ErrorKind,
    RunEnvelope,
    RunPhase,
    RunResult,
    RunStatus,
    ToolCall,
    ToolError,
    ToolResult,
)


def test_fast_clone_preserves_types_and_isolates_mutations() -> None:
    nested: dict[Any, Any] = {
        "list": [1, {"a": (2, 3)}],
        42: ["x", b"bytes"],
    }
    cloned = fast_clone(nested)
    assert cloned == nested
    assert isinstance(cloned["list"][1]["a"], tuple)
    assert 42 in cloned

    cloned["list"][1]["a"] = (9, 9)
    cloned[42].append("mutated")
    assert nested["list"][1]["a"] == (2, 3)
    assert nested[42] == ["x", b"bytes"]

    # Deep nesting > 64 falls back to copy.deepcopy safely.
    deep: Any = "leaf"
    for _ in range(70):
        deep = [deep]
    deep_cloned = fast_clone(deep)
    assert deep_cloned == deep
    assert deep_cloned is not deep


def test_context_projection_detaches_messages_and_metadata() -> None:
    msg_meta = {"nested": ["orig"]}
    tc_args = {"path": "a.py"}
    tr_data = {"ok": True, "items": [1, 2]}
    block_data = {"text": "hello"}
    msg = Message(
        role=MessageRole.ASSISTANT,
        content=[ContentBlock(kind="text", data=block_data)],
        tool_call=ToolCall(tool="read", args=tc_args, metadata={"k": [1]}),
        tool_result=ToolResult(
            tool="read",
            args_summary="read",
            data=tr_data,
            warnings=["w"],
            metadata={"m": [2]},
        ),
        metadata=msg_meta,
    )
    task = {"goal": "test", "tags": ["a"]}
    summary = {"facts": {"x": [1]}}

    proj = ContextProjection(
        messages=(msg,),
        default_prompt="prompt",
        step_num=1,
        task=task,
        tool_catalog="",
        state_summary=summary,
    )

    # Mutate original inputs after projection creation.
    msg_meta["nested"].append("mut")
    tc_args["path"] = "b.py"
    tr_data["items"].append(3)
    block_data["text"] = "changed"
    task["tags"].append("b")
    summary["facts"]["x"].append(2)

    projected_msg = proj.messages[0]
    assert isinstance(projected_msg, Message)
    assert projected_msg.metadata["nested"] == ["orig"]
    assert projected_msg.tool_call is not None
    assert projected_msg.tool_call.args == {"path": "a.py"}
    assert projected_msg.tool_result is not None
    assert projected_msg.tool_result.data == {"ok": True, "items": [1, 2]}
    assert isinstance(projected_msg.content, list)
    assert projected_msg.content[0].data == {"text": "hello"}
    assert proj.task["tags"] == ["a"]
    assert proj.state_summary is not None
    assert proj.state_summary["facts"]["x"] == [1]


def test_memory_run_store_isolation_under_fast_clone() -> None:
    store = MemoryRunStore()
    env = RunEnvelope(run_id="run-1")
    store.create(env, metadata={"tags": ["init"]})

    payload = {"items": [1, 2]}
    event = RunEvent(envelope=env, sequence=0, timestamp=1.0, kind="step", payload=payload)
    store.append_event(event)
    payload["items"].append(999)

    cp = Checkpoint(
        step_number=1,
        session_log_data={"steps": [1]},
        conversation_data={"messages": []},
        config_snapshot={"max_steps": 5},
        tool_results_store={},
        metadata={"note": ["a"]},
        domain_state={"k": [1]},
    )
    key = store.save_checkpoint("run-1", cp)
    cp.metadata["note"].append("mut")

    loaded_cp = store.load_checkpoint("run-1", key)
    assert loaded_cp is not None
    assert loaded_cp.metadata == {"note": ["a"]}

    loaded_events = store.events("run-1")
    assert loaded_events[0].payload == {"items": [1, 2]}

    done_rec = store.complete(
        "run-1",
        RunResult(
            output={"ok": True},
            status=RunStatus.COMPLETED,
            phase=list(RunPhase)[-1],
            termination_reason="done",
            steps=(),
        ),
    )
    assert done_rec.status == "completed"
    assert store.load("run-1") is not None


def test_checkpoint_documents_pools_read_connection_and_invalidates(tmp_path: Path) -> None:
    writer = CheckpointDocuments(tmp_path)
    root1 = writer.save({"step": 1, "items": [1, 2, 3]}, {"step": 1})

    reader = CheckpointDocuments(tmp_path)
    assert reader.load(root1) == {"step": 1, "items": [1, 2, 3]}
    conn1 = reader._read_connection
    assert conn1 is not None

    # Repeated loads reuse the same pooled SQLite read-only connection.
    assert reader.load(root1, summary_only=True) == {"step": 1}
    assert reader._read_connection is conn1

    # Writes from another handle are visible on the pooled read connection.
    root2 = writer.save({"step": 2, "items": [1, 2, 3, 4]}, {"step": 2})
    assert reader.load(root2) == {"step": 2, "items": [1, 2, 3, 4]}
    assert reader._read_connection is conn1

    # Replacing the database file (new inode) invalidates the pooled connection.
    writer.close()
    alt_dir = tmp_path / "alt"
    alt_dir.mkdir()
    alt_writer = CheckpointDocuments(alt_dir)
    root_alt = alt_writer.save({"step": 99}, {"step": 99})
    alt_writer.close()
    for suffix in ("-wal", "-shm"):
        sidecar = tmp_path / f".checkpoint-records.sqlite3{suffix}"
        if sidecar.exists():
            sidecar.unlink()
    os.replace(alt_dir / ".checkpoint-records.sqlite3", tmp_path / ".checkpoint-records.sqlite3")

    assert reader.load(root_alt) == {"step": 99}
    assert reader._read_connection is not None
    assert reader._read_connection is not conn1

    reader.close()
    assert reader._read_connection is None
    assert writer._write_connection is None


def test_review_fixes_error_detail_run_envelope_and_close_cache_reset(tmp_path: Path) -> None:
    # 1. ToolError.context and recovery_hint are detached by ContextProjection.
    err_ctx: dict[str, Any] = {"attempt": [1]}
    err_hint: dict[str, Any] = {"action": ["retry"]}
    msg = Message(
        role=MessageRole.TOOL,
        content="failed",
        tool_result=ToolResult(
            tool="read",
            args_summary="read",
            data=None,
            error="boom",
            error_detail=ToolError(
                kind=list(ErrorKind)[0],
                message="boom",
                retriable=True,
                context=err_ctx,
                recovery_hint=err_hint,
            ),
        ),
    )

    fake_cls = type(
        "Message",
        (),
        {"__init__": lambda self, label: setattr(self, "metadata", {"label": label})},
    )
    custom: Any = fake_cls("keep")
    proj = ContextProjection(
        messages=(msg, custom),
        default_prompt="p",
        step_num=1,
        task={},
        tool_catalog="",
    )
    err_ctx["attempt"].append(2)
    err_hint["action"].append("mut")
    custom.metadata["label"] = "changed"
    assert proj.messages[0].tool_result.error_detail.context == {"attempt": [1]}
    assert proj.messages[0].tool_result.error_detail.recovery_hint == {"action": ["retry"]}
    assert proj.messages[1].metadata == {"label": "keep"}

    # 2. Checkpoint.run_envelope dict is isolated in MemoryRunStore.
    store = MemoryRunStore()
    env = RunEnvelope(run_id="run-env")
    store.create(env)
    cp_env: dict[str, Any] = {"run_id": "run-env", "tags": ["v1"]}
    cp = Checkpoint(
        step_number=1,
        session_log_data={},
        conversation_data={},
        config_snapshot={},
        tool_results_store={},
        metadata={},
        run_envelope=cp_env,
    )
    key = store.save_checkpoint("run-env", cp)
    cp_env["tags"].append("mutated")
    loaded = store.load_checkpoint("run-env", key)
    assert loaded is not None and loaded.run_envelope == {"run_id": "run-env", "tags": ["v1"]}

    # 3. CheckpointDocuments.close() resets caches and unlinked DB closes stale reader.
    writer = CheckpointDocuments(tmp_path)
    root = writer.save({"step": 1}, {"step": 1})
    assert writer._verified_digests
    writer.close()
    assert writer._data_version is None
    assert not writer._verified_digests
    assert not writer._spine_cache

    reader = CheckpointDocuments(tmp_path)
    assert reader.load(root) == {"step": 1}
    assert reader._read_connection is not None
    (tmp_path / ".checkpoint-records.sqlite3").unlink()
    try:
        reader.load(root)
    except ValueError:
        pass
    assert reader._read_connection is None
