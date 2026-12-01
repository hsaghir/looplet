"""Wave 7 tests: FileRunStore incremental events.jsonl cache and fast_clone coverage."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from looplet.evals import EvalReport
from looplet.run_records import RunEvent
from looplet.run_store import FileRunStore
from looplet.tools import BaseToolRegistry, ToolSpec
from looplet.types import RunEnvelope


def test_file_run_store_incremental_events_cache_and_invalidation(tmp_path: Path) -> None:
    store = FileRunStore(tmp_path)
    env = RunEnvelope(run_id="run-inc")
    store.create(env)

    # Append 3 events and warm cache.
    for i in range(3):
        store.append_event(
            RunEvent(
                envelope=env,
                sequence=i,
                timestamp=float(i + 1),
                kind="step",
                payload={"i": i, "tags": [f"t{i}"]},
            )
        )
    ev1 = store.events("run-inc")
    assert [e.sequence for e in ev1] == [0, 1, 2]
    assert "run-inc" in store._events_cache
    _, _, offset1, _, cached1 = store._events_cache["run-inc"]
    assert offset1 > 0
    assert len(cached1) == 3

    # Exact cache hit isolates mutations on returned event payloads.
    ev1[0].payload["tags"].append("tampered")
    ev2 = store.events("run-inc")
    assert ev2[0].payload["tags"] == ["t0"]
    assert store._events_cache["run-inc"][2] == offset1

    # Incremental append advances byte offset without re-parsing earlier records.
    store.append_event(
        RunEvent(
            envelope=env,
            sequence=3,
            timestamp=4.0,
            kind="step",
            payload={"i": 3, "tags": ["t3"]},
        )
    )
    ev3 = store.events("run-inc")
    assert [e.sequence for e in ev3] == [0, 1, 2, 3]
    _, _, offset2, _, cached2 = store._events_cache["run-inc"]
    assert offset2 > offset1
    assert len(cached2) == 4

    # Partial trailing line without trailing newline is parsed without advancing cached offset.
    events_path = store._file("run-inc", "events.jsonl")
    partial_event = RunEvent(
        envelope=env,
        sequence=4,
        timestamp=5.0,
        kind="step",
        payload={"i": 4},
    )
    with events_path.open("ab") as handle:
        handle.write(json.dumps(partial_event.to_dict()).encode("utf-8"))
    ev4 = store.events("run-inc")
    assert [e.sequence for e in ev4] == [0, 1, 2, 3, 4]
    assert store._events_cache["run-inc"][2] == offset2

    # In-place overwrite on the SAME inode to a larger size is detected via tail signature.
    rewritten_lines = [
        json.dumps(
            RunEvent(
                envelope=env,
                sequence=100 + k,
                timestamp=float(100 + k),
                kind="rewritten",
                payload={"rewritten": k, "pad": "x" * 60},
            ).to_dict()
        )
        + "\n"
        for k in range(6)
    ]
    with events_path.open("w", encoding="utf-8") as handle:
        handle.writelines(rewritten_lines)
    ev_rewritten = store.events("run-inc")
    assert [e.sequence for e in ev_rewritten] == [100, 101, 102, 103, 104, 105]
    assert all(e.kind == "rewritten" for e in ev_rewritten)

    # Replacing the file (new inode / truncated) invalidates cache cleanly.
    replacement = tmp_path / "replacement.jsonl"
    replacement.write_text(
        json.dumps(
            RunEvent(
                envelope=env,
                sequence=99,
                timestamp=99.0,
                kind="replaced",
                payload={"fresh": True},
            ).to_dict()
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(replacement, events_path)
    ev5 = store.events("run-inc")
    assert len(ev5) == 1
    assert ev5[0].sequence == 99
    assert ev5[0].payload == {"fresh": True}

    # Deleting events.jsonl evicts the cache entry.
    events_path.unlink()
    assert store.events("run-inc") == ()
    assert "run-inc" not in store._events_cache


def test_tool_schema_and_result_store_fast_clone_isolation() -> None:
    spec = ToolSpec(
        name="search",
        description="Search index.",
        parameters={"query": {"type": "string", "enum": ["a", "b"]}},
        execute=lambda ctx, **kw: {"ok": True},
    )
    schema1 = spec.to_api_schema()
    schema1["input_schema"]["properties"]["query"]["enum"].append("mutated")
    schema2 = spec.to_api_schema()
    assert schema2["input_schema"]["properties"]["query"]["enum"] == ["a", "b"]

    reg = BaseToolRegistry()
    reg._evidence_results["r1"] = {"rows": [{"k": [1, 2]}]}
    got = reg.get_result("r1")
    got["rows"][0]["k"].append(3)
    assert reg.get_result("r1") == {"rows": [{"k": [1, 2]}]}

    snap = reg.checkpoint_results()
    snap["r1"]["rows"][0]["k"].append(99)
    assert reg.get_result("r1") == {"rows": [{"k": [1, 2]}]}


def test_eval_report_fast_clone_isolation() -> None:
    raw: dict[str, Any] = {
        "passed": True,
        "version": 2,
        "integrity_failures": [],
        "grader_manifest": [{"name": "g1", "tags": ["core"]}],
        "cases": [{"id": "c1", "results": [{"name": "g1", "state": "pass", "required": True}]}],
    }
    report = EvalReport(raw)
    raw["grader_manifest"][0]["tags"].append("mutated")
    raw["cases"][0]["results"][0]["state"] = "fail"

    assert report.grader_manifest[0]["tags"] == ["core"]
    assert report.cases[0]["results"][0]["state"] == "pass"

    dumped = report.to_dict()
    dumped["grader_manifest"][0]["tags"].append("again")
    assert report.grader_manifest[0]["tags"] == ["core"]
