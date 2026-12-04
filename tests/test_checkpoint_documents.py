"""Tests for incremental CheckpointDocuments storage and checkpoint participants."""

from __future__ import annotations

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest

from looplet import (
    AsyncMockLLMBackend,
    BaseToolRegistry,
    Block,
    CancelToken,
    DefaultState,
    HookDecision,
    LoopConfig,
    MockLLMBackend,
    RunEnvelope,
    ToolResult,
    ToolSpec,
    async_composable_loop,
    composable_loop,
    register_done_tool,
)
from looplet.checkpoint import (
    Checkpoint,
    CheckpointHook,
    CheckpointStore,
    FileCheckpointStore,
    resume_loop_state,
)
from looplet.session import SessionLog


def test_checkpoint_documents_share_history_and_preserve_old_snapshots(tmp_path):
    import sqlite3

    from looplet._checkpoint_storage import CheckpointDocuments

    documents = CheckpointDocuments(tmp_path)
    history = []
    roots = []
    sizes = []
    for number in range(80):
        history.append({"number": number, "payload": "evidence" * 100})
        roots.append(documents.save({"history": history}, {"step_number": number}))
        if number in (19, 39, 79):
            with sqlite3.connect(documents.path) as connection:
                sizes.append(
                    connection.execute("SELECT sum(length(payload)) FROM records").fetchone()[0]
                )
    assert documents.load(roots[19])["history"] == history[:20]
    assert documents.load(roots[-1])["history"] == history
    assert documents.load(roots[19], summary_only=True) == {"step_number": 19}
    assert sizes[1] < sizes[0] * 2.5
    assert sizes[2] < sizes[1] * 2.5
    assert sizes[2] < 1_000_000


def test_checkpoint_documents_check_shared_nodes_once_per_transaction(tmp_path, monkeypatch):
    from looplet._checkpoint_storage import CheckpointDocuments

    documents = CheckpointDocuments(tmp_path)
    original_connect = documents._connect
    inserts = []

    def connect(*, write):
        connection = original_connect(write=write)

        def trace(statement):
            if statement.startswith("INSERT OR IGNORE INTO records"):
                inserts.append(statement)

        connection.set_trace_callback(trace)
        return connection

    monkeypatch.setattr(documents, "_connect", connect)
    shared = {"number": 42, "payload": "complete evidence" * 100}
    payload = {"first": [shared] * 40, "second": [shared] * 40}
    first = documents.save(payload, {})
    with original_connect(write=False) as connection:
        distinct = connection.execute("SELECT count(*) FROM records").fetchone()[0]
    assert len(inserts) == distinct
    inserts.clear()
    assert documents.save(payload, {}) == first
    assert len(inserts) == distinct
    shared["number"] = 43
    latest = documents.save(payload, {})
    assert documents.load(first)["first"][0]["number"] == 42
    assert documents.load(latest) == payload
    documents.verify(latest, set())


def test_checkpoint_documents_reuse_unchanged_owned_sequences(tmp_path, monkeypatch):
    from looplet._checkpoint_storage import CheckpointDocuments, CheckpointSequence
    from looplet._storage import DiskBackedList

    records = DiskBackedList(dict, dict)
    documents = CheckpointDocuments(tmp_path)
    encoded = []
    written = []
    original_put = documents._put

    def encode(record):
        encoded.append(record["number"])
        return record

    def put(connection, value):
        written.append(value)
        return original_put(connection, value)

    monkeypatch.setattr(CheckpointDocuments, "_put", staticmethod(put))
    roots = []
    expected = []
    for number in range(80):
        record = {"number": number, "payload": "complete evidence" * 100}
        records.append(record)
        expected.append(record)
        roots.append(
            documents.save(
                {"history": CheckpointSequence(records, encode)}, {"step_number": number}
            )
        )

    assert encoded == list(range(80))
    assert len(written) < 80 * 20
    assert documents.load(roots[19]) == {"history": expected[:20]}
    assert documents.load(roots[-1]) == {"history": expected}
    documents.verify(roots[19], set())
    documents.verify(roots[-1], set())


@pytest.mark.parametrize(
    "operation", ["cached", "evicted", "assigned", "slice", "insert", "delete", "sort", "clear"]
)
def test_owned_checkpoint_sequence_tracks_record_mutations(tmp_path, operation):
    from looplet._checkpoint_storage import CheckpointDocuments, CheckpointSequence
    from looplet._storage import DiskBackedList

    original = [{"number": number, "payload": "original"} for number in range(40)]
    expected = [dict(record) for record in original]
    records = DiskBackedList(dict, dict, [dict(record) for record in original])
    documents = CheckpointDocuments(tmp_path)
    encoded = []

    def encode(record):
        encoded.append(record["number"])
        return record

    first = documents.save({"history": CheckpointSequence(records, encode)}, {})
    encoded.clear()
    if operation in {"cached", "evicted"}:
        position = 39 if operation == "cached" else 0
        records[position]["payload"] = "edited"
        expected[position]["payload"] = "edited"
        if operation == "evicted":
            records[1]
    elif operation == "assigned":
        records[0] = expected[0] = {"number": 100, "payload": "replacement"}
    elif operation == "slice":
        records[2:4] = expected[2:4] = [
            {"number": 100, "payload": "first replacement"},
            {"number": 101, "payload": "second replacement"},
        ]
    elif operation == "insert":
        records.insert(1, {"number": 100, "payload": "inserted"})
        expected.insert(1, {"number": 100, "payload": "inserted"})
    elif operation == "delete":
        del records[1]
        del expected[1]
    elif operation == "sort":
        records.sort(key=lambda record: record["number"], reverse=True)
        expected.reverse()
    else:
        records.clear()
        expected.clear()
    latest = documents.save({"history": CheckpointSequence(records, encode)}, {})
    assert len(encoded) == (
        1
        if operation in {"cached", "evicted", "assigned"}
        else 2
        if operation == "slice"
        else len(expected)
    )
    assert documents.load(first) == {"history": original}
    assert documents.load(latest) == {"history": expected}
    documents.verify(latest, set())


def test_owned_checkpoint_sequence_preserves_fixed_counts_and_encoder_identity(tmp_path):
    from looplet._checkpoint_storage import CheckpointDocuments, CheckpointSequence
    from looplet._storage import DiskBackedList

    records = DiskBackedList(dict, dict, [{"number": number} for number in range(20)])
    documents = CheckpointDocuments(tmp_path)
    encoded = []

    def encode(record):
        encoded.append(record["number"])
        return record

    fixed = CheckpointSequence(records, encode)
    first = documents.save({"history": fixed}, {})
    records.extend({"number": number} for number in range(20, 40))
    documents.save({"history": CheckpointSequence(records, encode)}, {})
    documents.save({"history": fixed}, {})
    records[0] = {"number": 100}
    documents.save({"history": fixed}, {})
    encoded.clear()
    latest = documents.save({"history": CheckpointSequence(records, encode)}, {})
    assert encoded == list(range(20, 40))
    assert documents.load(latest) == {
        "history": [{"number": 100}, *[{"number": number} for number in range(1, 40)]]
    }
    assert documents.load(first) == {"history": [{"number": number} for number in range(20)]}
    changed = documents.save(
        {"history": CheckpointSequence(records, lambda record: record["number"])}, {}
    )
    assert documents.load(changed) == {"history": [100, *range(1, 40)]}

    records.clear()
    with pytest.raises(IndexError, match="record index out of range"):
        documents.save({"history": fixed}, {})
    assert documents.load(latest) == {
        "history": [{"number": 100}, *[{"number": number} for number in range(1, 40)]]
    }
    records.append({"number": 200})
    current = documents.save({"history": CheckpointSequence(records, encode)}, {})
    assert documents.load(current) == {"history": [{"number": 200}]}
    documents.verify(current, set())


def test_owned_checkpoint_sequence_rolls_back_cursor_with_failed_snapshot(tmp_path):
    from looplet._checkpoint_storage import CheckpointDocuments, CheckpointSequence
    from looplet._storage import DiskBackedList

    records = DiskBackedList(dict, dict, [{"number": 0}])
    documents = CheckpointDocuments(tmp_path)
    encoded = []

    def encode(record):
        encoded.append(record["number"])
        return record

    first = documents.save({"history": CheckpointSequence(records, encode)}, {})
    records.append({"number": 1})
    with pytest.raises(ValueError, match="non-JSON-safe"):
        documents.save({"history": CheckpointSequence(records, encode), "invalid": object()}, {})
    encoded.clear()
    latest = documents.save({"history": CheckpointSequence(records, encode)}, {})
    assert encoded == [1]
    assert documents.load(first) == {"history": [{"number": 0}]}
    assert documents.load(latest) == {"history": [{"number": 0}, {"number": 1}]}


def test_owned_checkpoint_sequence_revalidates_after_external_record_changes(tmp_path):
    import sqlite3

    from looplet._checkpoint_storage import CheckpointDocuments, CheckpointSequence
    from looplet._storage import DiskBackedList

    records = DiskBackedList(dict, dict, [{"number": 0}, {"number": 1}])
    documents = CheckpointDocuments(tmp_path)
    encode = dict
    first = documents.save({"history": CheckpointSequence(records, encode)}, {})
    payload = json.dumps(["value", 0], separators=(",", ":")).encode()
    with sqlite3.connect(documents.path) as connection:
        assert (
            connection.execute(
                "UPDATE records SET payload = ? WHERE payload = ?", (b"[]", payload)
            ).rowcount
            == 1
        )
    with pytest.raises(ValueError, match="hash mismatch"):
        documents.save({"history": CheckpointSequence(records, encode)}, {})
    with sqlite3.connect(documents.path) as connection:
        assert (
            connection.execute(
                "UPDATE records SET payload = ? WHERE payload = ?", (payload, b"[]")
            ).rowcount
            == 1
        )
    assert documents.save({"history": CheckpointSequence(records, encode)}, {}) == first
    documents.verify(first, set())


def test_checkpoint_writer_refuses_replaced_record_database(tmp_path):
    from looplet._checkpoint_storage import CheckpointDocuments

    documents = CheckpointDocuments(tmp_path / "original")
    documents.save({"original": True}, {})
    replacement = CheckpointDocuments(tmp_path / "replacement")
    replacement.save({"replacement": True}, {})
    replacement.path.replace(documents.path)
    before = documents.path.read_bytes()
    with pytest.raises(ValueError, match="database was replaced"):
        documents.save({"new": True}, {})
    assert documents.path.read_bytes() == before


def test_owned_checkpoint_sequence_reuses_tree_paths_across_second_fanout(tmp_path):
    from looplet._checkpoint_storage import CheckpointDocuments, CheckpointSequence
    from looplet._storage import DiskBackedList

    records = DiskBackedList(dict, dict, [{"number": number} for number in range(1024)])
    documents = CheckpointDocuments(tmp_path)
    first = documents.save({"history": CheckpointSequence(records, dict)}, {})
    records.extend({"number": number} for number in range(1024, 1057))
    records[31] = {"number": -1}
    latest = documents.save({"history": CheckpointSequence(records, dict)}, {})
    expected = [{"number": number} for number in range(1057)]
    expected[31] = {"number": -1}
    assert documents.load(latest) == {"history": expected}
    assert latest == documents.save({"history": expected}, {})
    assert documents.load(first) == {"history": [{"number": number} for number in range(1024)]}
    documents.verify(latest, set())


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), object()])
def test_checkpoint_documents_reject_invalid_values_without_partial_publication(tmp_path, invalid):
    from looplet._checkpoint_storage import CheckpointDocuments

    documents = CheckpointDocuments(tmp_path)
    original = documents.save({"saved": True}, {})
    with pytest.raises(ValueError):
        documents.save({"saved": True, "invalid": invalid}, {})
    assert documents.load(original) == {"saved": True}


def test_checkpoint_documents_validate_hashes_and_missing_records(tmp_path):
    import sqlite3

    from looplet._checkpoint_storage import CheckpointDocuments

    documents = CheckpointDocuments(tmp_path)
    root = documents.save({"saved": True}, {})
    with sqlite3.connect(documents.path) as connection:
        connection.execute("UPDATE records SET payload = ? WHERE digest = ?", (b"[]", root))
    with pytest.raises(ValueError, match="hash mismatch"):
        documents.load(root)
    with pytest.raises(ValueError, match="missing"):
        documents.load("0" * 64)


def test_checkpoint_documents_preserve_portable_json_semantics(tmp_path):
    from looplet._checkpoint_storage import CheckpointDocuments

    documents = CheckpointDocuments(tmp_path)
    payload = {1: (1, 2), "nested": {None: True, False: "value"}, "unicode": "\u2028"}
    root = documents.save(payload, {})
    assert documents.load(root) == json.loads(json.dumps(payload))
    recursive = []
    recursive.append(recursive)
    with pytest.raises(ValueError, match="circular"):
        documents.save({"recursive": recursive}, {})


@pytest.mark.parametrize("invalid_node", [["value", "not a list"], ["object", []]])
def test_checkpoint_documents_verify_rejects_invalid_list_chunks(tmp_path, invalid_node):
    import sqlite3

    from looplet._checkpoint_storage import CheckpointDocuments

    documents = CheckpointDocuments(tmp_path)
    documents.save({}, {})
    with sqlite3.connect(documents.path) as connection:
        child = documents._put(connection, invalid_node)
        root = documents._put(connection, ["concat", [child]])
    with pytest.raises(ValueError, match="invalid checkpoint list chunk"):
        documents.verify(root, set())


def test_incremental_overwrite_verifies_records_without_reconstructing_history(
    tmp_path, monkeypatch
):
    from looplet._checkpoint_storage import CheckpointDocuments
    from looplet.checkpoint import _IncrementalCheckpointStore

    full_reads = []
    original_load = CheckpointDocuments.load

    def load(documents, root, *, summary_only=False, **options):
        if not summary_only and options.get("fields") is None:
            full_reads.append(root)
        return original_load(documents, root, summary_only=summary_only, **options)

    monkeypatch.setattr(CheckpointDocuments, "load", load)
    store = _IncrementalCheckpointStore(tmp_path)
    entries = []
    for number in range(12):
        entries.append({"number": number, "payload": "complete evidence" * 100})
        store.save(Checkpoint(number, {"entries": entries}, None, {}, {}, {}), "model_turn")
    assert full_reads == []
    restored = store.load("model_turn")
    assert restored is not None
    assert restored.session_log_data == {"entries": entries}


@pytest.mark.parametrize("reader", ["load_latest", "load_latest_for_resume"])
def test_incremental_discovery_only_reconstructs_the_selected_snapshot(
    tmp_path, monkeypatch, reader
):
    from looplet._checkpoint_storage import CheckpointDocuments
    from looplet.checkpoint import _IncrementalCheckpointStore

    store = _IncrementalCheckpointStore(tmp_path)
    entries = []
    for number in range(24):
        entries.append({"number": number, "payload": "complete evidence" * 100})
        store.save(Checkpoint(number, {"entries": entries}, None, {}, {}, {}), key=f"step_{number}")
    original_load = CheckpointDocuments.load
    full_reads = []

    def load(documents, root, *, summary_only=False, fields=None):
        if not summary_only and fields is None:
            full_reads.append(root)
        return original_load(documents, root, summary_only=summary_only, fields=fields)

    monkeypatch.setattr(CheckpointDocuments, "load", load)
    checkpoint = getattr(FileCheckpointStore(tmp_path), reader)()
    assert checkpoint is not None
    assert checkpoint.step_number == 23
    assert checkpoint.session_log_data["entries"] == entries
    assert len(full_reads) == 1
    manifest = json.loads((tmp_path / "step_0.json").read_text())
    assert set(manifest) == {"schema", "root"}
    assert (tmp_path / "step_0.json").stat().st_size < 200
    with pytest.raises(ValueError, match="missing step_number"):
        Checkpoint.from_dict(manifest)
    portable = checkpoint.to_dict()
    assert Checkpoint.from_dict(portable).session_log_data == {"entries": entries}


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("session_log_data", []),
        ("conversation_data", []),
        ("config_snapshot", []),
        ("tool_results_store", []),
        ("metadata", []),
        ("domain_state", []),
        ("run_envelope", {"run_id": "other"}),
        ("step_number", "invalid"),
    ],
)
def test_incremental_overwrite_preserves_structurally_corrupt_existing_record(
    tmp_path, field, invalid
):
    from looplet._checkpoint_storage import CheckpointDocuments
    from looplet.checkpoint import _IncrementalCheckpointStore

    store = _IncrementalCheckpointStore(tmp_path)
    original = Checkpoint(1, {}, None, {}, {}, {}, run_envelope={"run_id": "selected"})
    store.save(original, "model_turn")
    path = tmp_path / "selected__model_turn.json"
    manifest = json.loads(path.read_text())
    documents = CheckpointDocuments(tmp_path)
    summary = documents.load(manifest["root"], summary_only=True)
    payload = original.to_dict()
    payload[field] = invalid
    manifest["root"] = documents.save(payload, summary)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(ValueError):
        store.save(original, "model_turn")
    assert path.read_bytes() == before


def test_incremental_overwrite_refuses_corrupt_unselected_history(tmp_path):
    import sqlite3

    from looplet._checkpoint_storage import CheckpointDocuments
    from looplet.checkpoint import _IncrementalCheckpointStore

    store = _IncrementalCheckpointStore(tmp_path)
    evidence = "old evidence that is not reused by the replacement"
    store.save(Checkpoint(1, {"entries": [evidence]}, None, {}, {}, {}), "model_turn")
    path = tmp_path / "model_turn.json"
    before = path.read_bytes()
    documents = CheckpointDocuments(tmp_path)
    payload = json.dumps(["value", evidence], separators=(",", ":")).encode()
    with sqlite3.connect(documents.path) as connection:
        changed = connection.execute(
            "UPDATE records SET payload = ? WHERE payload = ?", (b"[]", payload)
        ).rowcount
    assert changed == 1
    with pytest.raises(ValueError, match="hash mismatch"):
        store.save(Checkpoint(2, {}, None, {}, {}, {}), "model_turn")
    assert path.read_bytes() == before


def test_incremental_corruption_is_fail_closed_and_run_scoped(tmp_path):
    import sqlite3

    from looplet._checkpoint_storage import CheckpointDocuments
    from looplet.checkpoint import _IncrementalCheckpointStore

    store = _IncrementalCheckpointStore(tmp_path)
    for run_id in ("first", "second"):
        store.save(
            Checkpoint(1, {}, None, {}, {}, {}, run_envelope={"run_id": run_id}), key="step_1"
        )
    manifest = json.loads((tmp_path / "first__step_1.json").read_text())
    documents = CheckpointDocuments(tmp_path)
    with sqlite3.connect(documents.path) as connection:
        connection.execute(
            "UPDATE records SET payload = ? WHERE digest = ?", (b"[]", manifest["root"])
        )
    with pytest.raises(ValueError, match="Cannot safely resume"):
        store.load_latest_for_resume(run_id="first")
    restored = store.load_latest_for_resume(run_id="second")
    assert restored is not None and restored.run_id == "second"


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_default_incremental_pending_checkpoint_refuses_an_implicit_retry(
    tmp_path, monkeypatch, asynchronous
):
    from looplet import tools_from
    from looplet.checkpoint import UncertainToolEffect

    effects = []

    def source():
        effects.append("executed")
        return {"answer": 42}

    tools = tools_from([source], include_done=True)
    backend_type = AsyncMockLLMBackend if asynchronous else MockLLMBackend
    driver = async_composable_loop if asynchronous else composable_loop
    original_save = FileCheckpointStore.save

    def interrupt(store, checkpoint, key):
        original_save(store, checkpoint, key)
        if checkpoint.metadata.get("pending_calls"):
            raise RuntimeError("interrupted after pending commit")

    monkeypatch.setattr(FileCheckpointStore, "save", interrupt)
    arguments = dict(
        tools=tools,
        config=LoopConfig(max_steps=2, use_native_tools=False, run_dir=str(tmp_path)),
    )
    with pytest.raises(RuntimeError, match="interrupted after pending commit"):
        iterator = driver(backend_type(['{"tool":"source","args":{}}']), **arguments)
        if asynchronous:
            async for _step in iterator:
                pass
        else:
            list(iterator)
    assert effects == []
    monkeypatch.setattr(FileCheckpointStore, "save", original_save)
    backend = backend_type(['{"tool":"source","args":{}}'])
    original = {path.name: path.read_bytes() for path in (tmp_path / "checkpoints").glob("*.json")}
    with pytest.raises(UncertainToolEffect):
        iterator = driver(backend, **arguments)
        if asynchronous:
            async for _step in iterator:
                pass
        else:
            list(iterator)
    assert backend.calls == 0
    assert effects == []
    assert {
        path.name: path.read_bytes() for path in (tmp_path / "checkpoints").glob("*.json")
    } == original


@pytest.mark.parametrize("custom_state", [False, True])
def test_assistant_capture_uses_durable_refs_without_scanning_default_history(
    tmp_path, monkeypatch, custom_state
):
    from types import SimpleNamespace

    from looplet._storage import DiskBackedList
    from looplet.assistant_turns import _AssistantTurns
    from looplet.checkpoint import _IncrementalCheckpointStore
    from looplet.conversation import Conversation
    from looplet.harness import _restore_step
    from looplet.types import Step, ToolCall, ToolResult

    class CustomState(DefaultState):
        pass

    state = CustomState(max_steps=100) if custom_state else DefaultState(max_steps=100)
    state.steps = DiskBackedList(
        lambda step: step.to_full_dict(),
        _restore_step,
        [
            Step(
                number=number,
                tool_call=ToolCall(tool="source", args={}),
                tool_result=ToolResult(tool="source", args_summary="", data={"number": number}),
            )
            for number in ([80, 4] if custom_state else range(80))
        ],
        weight=DefaultState._step_charge,
    )
    config = LoopConfig(max_steps=100, max_model_calls=100)
    reference = {"immutable_catalog": "host-owned-reference"}
    context = SimpleNamespace(
        state=state,
        config=config,
        session_log=SessionLog(),
        conversation=Conversation(),
        tools=SimpleNamespace(checkpoint_results=lambda: reference),
        run_envelope=None,
        termination_reason=None,
        phase=SimpleNamespace(value="starting"),
        status=SimpleNamespace(value="created"),
    )
    indexes = []
    original_get = DiskBackedList.__getitem__

    def get(records, index):
        indexes.append(index)
        return original_get(records, index)

    monkeypatch.setattr(DiskBackedList, "__getitem__", get)
    store = _IncrementalCheckpointStore(tmp_path)
    turns = _AssistantTurns(state, config)
    checkpoint = turns.capture(context, None, checkpoint_store=store)
    assert checkpoint.step_number == (80 if custom_state else 79)
    assert checkpoint.tool_results_store == reference
    assert checkpoint.config_snapshot["budget_remaining"] == (98 if custom_state else 20)
    if not custom_state:
        assert indexes == [-1]
    store.save(checkpoint, "model_turn")
    restored = store.load("model_turn")
    assert restored is not None
    assert len(restored.metadata["assistant_steps"]) == (2 if custom_state else 80)
    assert isinstance(turns.capture(context, None).metadata["assistant_steps"], list)


def test_checkpoint_participants_capture_detached_state_and_budget():
    from looplet.checkpoint import CheckpointParticipant, CheckpointParticipants
    from looplet.subagent import SharedModelBudget

    state = {"items": [1]}
    budget = SharedModelBudget(3)
    budget.charge()
    restored = []
    participants = CheckpointParticipants(
        [
            CheckpointParticipant(
                "cache",
                "1",
                lambda ctx: state,
                lambda ctx, value: None,
                lambda ctx, value: restored.append(value),
            ),
            CheckpointParticipant.from_object("budget", "1", budget),
        ],
        identity="run-a/config-a",
    )
    saved = participants.capture(None)
    state["items"].append(2)
    assert saved["participants"]["cache"]["state"] == {"items": [1]}
    budget.charge()
    participants.restore(None, saved)
    assert restored == [{"items": [1]}]
    assert budget.remaining == 1
    restored[0]["items"].append(3)
    assert saved["participants"]["cache"]["state"] == {"items": [1]}


@pytest.mark.parametrize("invalid", ["identity", "version", "missing", "state"])
def test_checkpoint_participants_validate_all_before_any_restore(invalid):
    from looplet.checkpoint import CheckpointParticipant, CheckpointParticipants

    effects = []

    def validate(ctx, state):
        if state != {"count": 1}:
            raise ValueError("invalid component state")

    participants = CheckpointParticipants(
        [
            CheckpointParticipant(
                name,
                "1",
                lambda ctx: {"count": 1},
                validate,
                lambda ctx, state: effects.append(state),
            )
            for name in ("first", "second")
        ],
        identity="run-a",
    )
    saved = participants.capture(None)
    if invalid == "identity":
        saved["identity"] = "another-run"
    elif invalid == "version":
        saved["participants"]["second"]["version"] = "unknown"
    elif invalid == "missing":
        del saved["participants"]["second"]
    else:
        saved["participants"]["second"]["state"] = {"count": 2}
    with pytest.raises(ValueError):
        participants.restore(None, saved)
    assert effects == []


@pytest.mark.parametrize("invalid_state", [{"value": float("nan")}, {"nested": {1: "lossy key"}}])
def test_checkpoint_participants_reject_non_json_state(invalid_state):
    from looplet.checkpoint import CheckpointParticipant, CheckpointParticipants

    participants = CheckpointParticipants(
        [
            CheckpointParticipant(
                "state",
                "1",
                lambda ctx: invalid_state,
                lambda ctx, state: None,
                lambda ctx, state: None,
            )
        ],
        identity="run-a",
    )
    with pytest.raises(ValueError, match="JSON"):
        participants.capture(None)


def test_checkpoint_participants_failed_restore_cannot_be_reused():
    from looplet.checkpoint import (
        CheckpointParticipant,
        CheckpointParticipants,
        CheckpointRestoreError,
    )

    effects = []

    def fail(ctx, state):
        raise RuntimeError("external component unavailable")

    participants = CheckpointParticipants(
        [
            CheckpointParticipant(
                "first",
                "1",
                lambda ctx: {},
                lambda ctx, state: None,
                lambda ctx, state: effects.append("restored"),
            ),
            CheckpointParticipant("second", "1", lambda ctx: {}, lambda ctx, state: None, fail),
        ],
        identity="run-a",
    )
    saved = participants.capture(None)
    with pytest.raises(CheckpointRestoreError, match="discard"):
        participants.restore(None, saved)
    assert effects == ["restored"]
    with pytest.raises(CheckpointRestoreError):
        participants.restore(None, saved)
    with pytest.raises(CheckpointRestoreError):
        participants.capture(None)
    assert effects == ["restored"]
