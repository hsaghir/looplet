"""Small host-owned stores for run records and evidence references."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import weakref
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator, Mapping, Protocol, Sequence, runtime_checkable

from looplet.artifact_compat import _artifact_path
from looplet.backend_contract import fast_clone
from looplet.checkpoint import Checkpoint, validate_checkpoint_identity
from looplet.run_records import ArtifactRef, RunEvent, RunRecord
from looplet.types import RunEnvelope, RunResult

__all__ = ["RunStore", "MemoryRunStore", "FileRunStore"]


def _clone_event(event: RunEvent) -> RunEvent:
    return RunEvent(
        envelope=event.envelope,
        sequence=event.sequence,
        timestamp=event.timestamp,
        kind=event.kind,
        payload=fast_clone(event.payload),
        artifact_refs=event.artifact_refs,
    )


def _clone_checkpoint(checkpoint: Checkpoint) -> Checkpoint:
    return replace(
        checkpoint,
        session_log_data=fast_clone(checkpoint.session_log_data),
        conversation_data=fast_clone(checkpoint.conversation_data),
        config_snapshot=fast_clone(checkpoint.config_snapshot),
        tool_results_store=fast_clone(checkpoint.tool_results_store),
        metadata=fast_clone(checkpoint.metadata),
        domain_state=fast_clone(checkpoint.domain_state),
        run_envelope=fast_clone(checkpoint.run_envelope),
    )


_TERMINAL_STATUSES = frozenset({"completed", "stopped", "failed", "cancelled"})


def _clone_record(record: RunRecord, *, events: tuple[RunEvent, ...] | None = None) -> RunRecord:
    return replace(
        record,
        metadata=fast_clone(record.metadata),
        result=fast_clone(record.result),
        events=(
            events if events is not None else tuple(_clone_event(event) for event in record.events)
        ),
    )


class _RunLock:
    """Weakly referenceable per-run reentrant lock holder."""

    __slots__ = ("lock", "__weakref__")

    def __init__(self) -> None:
        self.lock = threading.RLock()


def _checkpoint_key_sort_key(item: tuple[int, str]) -> tuple[int, int, int]:
    idx, key = item
    if key.startswith("step_"):
        suffix = key[5:]
        if suffix.isdigit() or (suffix.startswith("-") and suffix[1:].isdigit()):
            return (0, int(suffix), idx)
    return (1, 0, idx)


def _ordered_checkpoint_keys(existing: Sequence[str], new_key: str) -> tuple[str, ...]:
    unique = list(dict.fromkeys((*existing, new_key)))
    return tuple(key for _, key in sorted(enumerate(unique), key=_checkpoint_key_sort_key))


class _InterProcessFileLock:
    """Small standard-library advisory lock for file-store transactions."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._handle: Any = None

    def __enter__(self) -> "_InterProcessFileLock":
        handle = _artifact_path(self._path.parent, self._path.name).open("a+b")
        try:
            if handle.seek(0, os.SEEK_END) == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            if os.name == "posix":
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            elif os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            else:  # pragma: no cover - unsupported platform fallback
                raise OSError(f"FileRunStore locking is unsupported on {os.name!r}")
        except BaseException:
            handle.close()
            raise
        self._handle = handle
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._handle is None:
            return
        try:
            if os.name == "posix":
                import fcntl

                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            elif os.name == "nt":
                import msvcrt

                self._handle.seek(0)
                msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            self._handle.close()
            self._handle = None


@runtime_checkable
class RunStore(Protocol):
    """Persistence contract for a logical run; evidence remains separate."""

    def create(
        self,
        envelope: RunEnvelope,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> RunRecord: ...

    def append_event(self, event: RunEvent) -> None: ...

    def save_checkpoint(self, run_id: str, checkpoint: Checkpoint) -> str: ...

    def load_checkpoint(self, run_id: str, key: str) -> Checkpoint | None: ...

    def complete(
        self,
        run_id: str,
        result: RunResult,
        *,
        artifacts: Sequence[ArtifactRef] = (),
    ) -> RunRecord: ...

    def load(self, run_id: str) -> RunRecord | None: ...

    def events(self, run_id: str) -> tuple[RunEvent, ...]: ...


class MemoryRunStore:
    """Thread-safe in-memory store for tests and short-lived hosts."""

    def __init__(self) -> None:
        self._records: dict[str, RunRecord] = {}
        self._events: dict[str, list[RunEvent]] = {}
        self._checkpoints: dict[tuple[str, str], Checkpoint] = {}
        self._lock = threading.RLock()

    def create(
        self, envelope: RunEnvelope, *, metadata: Mapping[str, Any] | None = None
    ) -> RunRecord:
        with self._lock:
            if envelope.run_id in self._records:
                raise FileExistsError(f"run already exists: {envelope.run_id}")
            record = RunRecord.create(envelope, metadata=metadata)
            self._records[envelope.run_id] = _clone_record(record)
            self._events[envelope.run_id] = []
            return record

    def append_event(self, event: RunEvent) -> None:
        with self._lock:
            record = self._require(event.envelope.run_id if event.envelope else "")
            updated = record.with_updates(
                status="running" if record.status == "created" else record.status,
                updated_at=event.timestamp,
            )
            self._records[record.run_id] = updated
            self._events.setdefault(record.run_id, []).append(_clone_event(event))

    def save_checkpoint(self, run_id: str, checkpoint: Checkpoint) -> str:
        with self._lock:
            record = self._require(run_id)
            if record.status in _TERMINAL_STATUSES:
                raise RuntimeError(f"cannot save checkpoint for terminal run {run_id!r}")
            if checkpoint.run_id is None:
                checkpoint = replace(checkpoint, run_envelope={"run_id": run_id})
            else:
                validate_checkpoint_identity(checkpoint, run_id)
            key = f"step_{checkpoint.step_number}"
            self._records[run_id] = record.with_updates(
                updated_at=max(record.updated_at, checkpoint.created_at),
                checkpoint_keys=_ordered_checkpoint_keys(record.checkpoint_keys, key),
            )
            self._checkpoints[(run_id, key)] = _clone_checkpoint(checkpoint)
            return key

    def load_checkpoint(self, run_id: str, key: str) -> Checkpoint | None:
        with self._lock:
            checkpoint = self._checkpoints.get((run_id, Path(key).name))
            if checkpoint is not None:
                validate_checkpoint_identity(checkpoint, run_id)
            return None if checkpoint is None else _clone_checkpoint(checkpoint)

    def complete(
        self,
        run_id: str,
        result: RunResult,
        *,
        artifacts: Sequence[ArtifactRef] = (),
    ) -> RunRecord:
        if result.status.value not in _TERMINAL_STATUSES:
            raise ValueError(
                f"complete() requires a terminal RunStatus, got {result.status.value!r}"
            )
        with self._lock:
            record = self._require(run_id)
            if record.status in _TERMINAL_STATUSES:
                raise RuntimeError(f"run {run_id!r} is already terminal ({record.status!r})")
            updated = RunRecord(
                run_id=record.run_id,
                envelope=record.envelope,
                status=result.status.value,
                metadata=dict(record.metadata),
                created_at=record.created_at,
                updated_at=time.time(),
                result=result.to_dict(full=True),
                checkpoint_keys=record.checkpoint_keys,
                artifact_refs=tuple(artifacts),
                events=(),
            )
            self._records[run_id] = _clone_record(updated)
            return _clone_record(
                updated,
                events=tuple(_clone_event(e) for e in self._events.get(run_id, ())),
            )

    def load(self, run_id: str) -> RunRecord | None:
        with self._lock:
            record = self._records.get(run_id)
            if record is None:
                return None
            return _clone_record(
                record,
                events=tuple(_clone_event(e) for e in self._events.get(run_id, ())),
            )

    def events(self, run_id: str) -> tuple[RunEvent, ...]:
        with self._lock:
            self._require(run_id)
            return tuple(_clone_event(e) for e in self._events.get(run_id, ()))

    def _require(self, run_id: str) -> RunRecord:
        record = self._records.get(run_id)
        if record is None:
            raise KeyError(f"unknown run: {run_id}")
        return record


class FileRunStore:
    """Durable run store using locked ``run.json``, events, and checkpoints.

    Each public operation takes both an in-process lock and an advisory
    process lock, so separate workers sharing a directory cannot lose a
    read/modify/write update. The lock file is an implementation detail and
    is safe to retain with the store directory.
    """

    def __init__(self, directory: str | Path) -> None:
        from collections import OrderedDict

        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._io_gate = threading.BoundedSemaphore(4)
        self._run_locks: weakref.WeakValueDictionary[str, _RunLock] = weakref.WeakValueDictionary()
        self._recent_run_locks: OrderedDict[str, _RunLock] = OrderedDict()
        self._header_cache: OrderedDict[str, tuple[int, int, RunRecord]] = OrderedDict()
        self._events_cache: OrderedDict[
            str, tuple[tuple[int, int], int, int, bytes, tuple[RunEvent, ...]]
        ] = OrderedDict()

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self._io_gate:
            with _InterProcessFileLock(self.directory / ".run-store.lock"):
                yield

    def _get_run_lock(self, run_id: str) -> _RunLock:
        with self._lock:
            holder = self._run_locks.get(run_id)
            if holder is None:
                holder = _RunLock()
                self._run_locks[run_id] = holder
            self._recent_run_locks.pop(run_id, None)
            self._recent_run_locks[run_id] = holder
            while len(self._recent_run_locks) > 256:
                self._recent_run_locks.popitem(last=False)
            return holder

    @contextmanager
    def _locked_run(self, run_id: str) -> Iterator[Path | None]:
        holder = self._get_run_lock(run_id)
        with holder.lock, self._io_gate:
            root = self._root(run_id)
            if not root.is_dir():
                yield None
                return
            with _InterProcessFileLock(root / ".run.lock"):
                yield root

    def create(
        self, envelope: RunEnvelope, *, metadata: Mapping[str, Any] | None = None
    ) -> RunRecord:
        holder = self._get_run_lock(envelope.run_id)
        with holder.lock, self._locked():
            root = self._root(envelope.run_id)
            try:
                root.mkdir()
            except FileExistsError as error:
                raise FileExistsError(f"run already exists: {envelope.run_id}") from error
            path = self._file(envelope.run_id, "run.json")
            record = RunRecord.create(envelope, metadata=metadata)
            self._write_record(envelope.run_id, path, record)
            self._file(envelope.run_id, "events.jsonl").touch()
            (root / "checkpoints").mkdir(exist_ok=True)
            return record

    def append_event(self, event: RunEvent) -> None:
        if event.envelope is None:
            raise ValueError("stored run events require a run envelope")
        run_id = event.envelope.run_id
        with self._locked_run(run_id) as root:
            if root is None:
                raise KeyError(f"unknown run: {run_id}")
            status = self._status_unlocked(run_id)
            with self._file(run_id, "events.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event.to_dict(), default=str) + "\n")
                handle.flush()
            if status == "created":
                record = self._require_unlocked(run_id)
                updated = record.with_updates(status="running", updated_at=event.timestamp)
                self._write_record(run_id, self._file(run_id, "run.json"), updated, sync=False)
            else:
                with self._lock:
                    cached = self._header_cache.get(run_id)
                    if cached is not None:
                        mtime_ns, size, hdr = cached
                        self._header_cache[run_id] = (
                            mtime_ns,
                            size,
                            hdr.with_updates(updated_at=max(hdr.updated_at, event.timestamp)),
                        )

    def save_checkpoint(self, run_id: str, checkpoint: Checkpoint) -> str:
        with self._locked_run(run_id) as root:
            if root is None:
                raise KeyError(f"unknown run: {run_id}")
            record = self._require_unlocked(run_id)
            if record.status in _TERMINAL_STATUSES:
                raise RuntimeError(f"cannot save checkpoint for terminal run {run_id!r}")
            if checkpoint.run_id is None:
                checkpoint = replace(checkpoint, run_envelope={"run_id": run_id})
            else:
                validate_checkpoint_identity(checkpoint, run_id)
            key = f"step_{checkpoint.step_number}"
            path = self._file(run_id, f"checkpoints/{key}.json")
            self._write(path, checkpoint.to_dict(), sync=False)
            updated = record.with_updates(
                updated_at=max(record.updated_at, checkpoint.created_at),
                checkpoint_keys=_ordered_checkpoint_keys(record.checkpoint_keys, key),
            )
            self._write_record(run_id, self._file(run_id, "run.json"), updated, sync=False)
            return key

    def load_checkpoint(self, run_id: str, key: str) -> Checkpoint | None:
        with self._locked_run(run_id) as root:
            if root is None:
                return None
            path = self._file(run_id, f"checkpoints/{Path(key).name}.json")
            if not path.is_file():
                return None
            checkpoint = Checkpoint.from_dict(json.loads(path.read_text(encoding="utf-8")))
            validate_checkpoint_identity(checkpoint, run_id)
            return checkpoint

    def complete(
        self,
        run_id: str,
        result: RunResult,
        *,
        artifacts: Sequence[ArtifactRef] = (),
    ) -> RunRecord:
        if result.status.value not in _TERMINAL_STATUSES:
            raise ValueError(
                f"complete() requires a terminal RunStatus, got {result.status.value!r}"
            )
        with self._locked_run(run_id) as root:
            if root is None:
                raise KeyError(f"unknown run: {run_id}")
            record = self._require_unlocked(run_id)
            if record.status in _TERMINAL_STATUSES:
                raise RuntimeError(f"run {run_id!r} is already terminal ({record.status!r})")
            events_path = self._file(run_id, "events.jsonl")
            if events_path.is_file():
                with events_path.open("r+", encoding="utf-8") as handle:
                    os.fsync(handle.fileno())
            events = self._events_unlocked(run_id)
            result_dict = result.to_dict(full=True)
            steps = result_dict.get("steps")
            if isinstance(steps, list) and steps:
                from looplet.provenance import _TraceBlobStore

                bstore = _TraceBlobStore(root / "blobs", trace_root=root)
                compacted_steps: list[Any] = []
                changed = False
                for step in steps:
                    if isinstance(step, dict) and isinstance(step.get("tool_result"), dict):
                        tr = step["tool_result"]
                        if "data" in tr:
                            large = bstore.put_large_data(tr["data"])
                            if large is not None:
                                digest, nbytes, preview = large
                                new_tr = {k: v for k, v in tr.items() if k != "data"}
                                new_tr["data_blob_ref"] = digest
                                new_tr["data_bytes"] = nbytes
                                new_tr["data_preview"] = preview
                                compacted_steps.append({**step, "tool_result": new_tr})
                                changed = True
                                continue
                    compacted_steps.append(step)
                if changed:
                    result_dict = {**result_dict, "steps": compacted_steps}
            updated = RunRecord(
                run_id=record.run_id,
                envelope=record.envelope,
                status=result.status.value,
                metadata=dict(record.metadata),
                created_at=record.created_at,
                updated_at=time.time(),
                result=result_dict,
                checkpoint_keys=record.checkpoint_keys,
                artifact_refs=tuple(artifacts),
                events=events,
            )
            self._write_record(run_id, self._file(run_id, "run.json"), updated)
            return self._rehydrate_record_blobs_unlocked(run_id, updated)

    def load(self, run_id: str) -> RunRecord | None:
        with self._locked_run(run_id) as root:
            if root is None:
                with self._lock:
                    self._header_cache.pop(run_id, None)
                return None
            return self._load_unlocked(run_id)

    def events(self, run_id: str) -> tuple[RunEvent, ...]:
        with self._locked_run(run_id) as root:
            if root is None:
                return ()
            return self._events_unlocked(run_id)

    def _root(self, run_id: str) -> Path:
        safe = Path(run_id).name
        if safe != run_id or not safe or safe in {".", ".."}:
            raise ValueError("run_id must be a non-empty path-safe name")
        root = self.directory / safe
        if root.is_symlink():
            raise ValueError("run_id must identify a real directory, not a symlink")
        return root

    def _file(self, run_id: str, filename: str) -> Path:
        return _artifact_path(self._root(run_id), filename)

    def _write_record(
        self, run_id: str, path: Path, record: RunRecord, *, sync: bool = True
    ) -> None:
        serialized = json.dumps(record.to_dict(), indent=2, default=str) + "\n"
        self._write_text(path, serialized, sync=sync)
        st = path.stat()
        detached = RunRecord.from_dict(json.loads(serialized), events=())
        with self._lock:
            self._header_cache.pop(run_id, None)
            self._header_cache[run_id] = (st.st_mtime_ns, st.st_size, detached)
            while len(self._header_cache) > 64:
                self._header_cache.popitem(last=False)

    def _status_unlocked(self, run_id: str) -> str:
        path = self._file(run_id, "run.json")
        if not path.is_file():
            with self._lock:
                self._header_cache.pop(run_id, None)
            raise KeyError(f"unknown run: {run_id}")
        st = path.stat()
        with self._lock:
            cached = self._header_cache.get(run_id)
            if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                self._header_cache.move_to_end(run_id)
                return cached[2].status
        return self._require_unlocked(run_id).status

    def _rehydrate_record_blobs_unlocked(self, run_id: str, record: RunRecord) -> RunRecord:
        res = record.result
        if not isinstance(res, dict):
            return record
        steps = res.get("steps")
        if not isinstance(steps, list) or not any(
            isinstance(s, dict)
            and isinstance(s.get("tool_result"), dict)
            and "data_blob_ref" in s["tool_result"]
            for s in steps
        ):
            return record
        from looplet.provenance import _rehydrate_step_blobs

        root = self._root(run_id)
        blob_roots = [root / "blobs"]
        cache: dict[str, Any] = {}
        hydrated_steps: list[Any] = []
        for s in steps:
            if isinstance(s, dict) and isinstance(s.get("tool_result"), dict):
                s_copy = {**s, "tool_result": dict(s["tool_result"])}
                _rehydrate_step_blobs(blob_roots, s_copy, cache)
                hydrated_steps.append(s_copy)
            else:
                hydrated_steps.append(s)
        return replace(record, result={**res, "steps": hydrated_steps})

    def _load_unlocked(self, run_id: str, *, include_events: bool = True) -> RunRecord | None:
        path = self._file(run_id, "run.json")
        if not path.is_file():
            with self._lock:
                self._header_cache.pop(run_id, None)
            return None
        st = path.stat()
        with self._lock:
            cached = self._header_cache.get(run_id)
            if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                self._header_cache.move_to_end(run_id)
                header: RunRecord | None = _clone_record(cached[2])
            else:
                header = None
        if header is None:
            header = RunRecord.from_dict(
                json.loads(path.read_text(encoding="utf-8")),
                events=(),
            )
            with self._lock:
                self._header_cache.pop(run_id, None)
                self._header_cache[run_id] = (st.st_mtime_ns, st.st_size, _clone_record(header))
                while len(self._header_cache) > 64:
                    self._header_cache.popitem(last=False)
        header = self._rehydrate_record_blobs_unlocked(run_id, header)
        if not include_events:
            return header
        ev = self._events_unlocked(run_id)
        updated_at = (
            max(header.updated_at, max(e.timestamp for e in ev)) if ev else header.updated_at
        )
        return replace(header, events=ev, updated_at=updated_at)

    def _events_unlocked(self, run_id: str) -> tuple[RunEvent, ...]:
        path = self._file(run_id, "events.jsonl")
        if not path.is_file():
            with self._lock:
                self._events_cache.pop(run_id, None)
            return ()
        st = path.stat()
        file_id = (st.st_dev, st.st_ino)
        mtime_ns = st.st_mtime_ns
        size = st.st_size
        base_events: tuple[RunEvent, ...] = ()
        start_offset = 0
        expected_tail = b""
        with self._lock:
            cached = self._events_cache.get(run_id)
            if cached is not None:
                c_id, c_mtime, c_offset, c_tail, c_events = cached
                if c_id == file_id and c_mtime == mtime_ns and c_offset == size:
                    self._events_cache.move_to_end(run_id)
                    return tuple(_clone_event(e) for e in c_events)
                if c_id == file_id and size > c_offset and c_offset > 0:
                    base_events = c_events
                    start_offset = c_offset
                    expected_tail = c_tail
        new_complete: list[RunEvent] = []
        trailing: list[RunEvent] = []
        new_offset = start_offset
        tail_buf = expected_tail
        with path.open("rb") as handle:
            if start_offset:
                handle.seek(start_offset - len(expected_tail))
                if handle.read(len(expected_tail)) != expected_tail:
                    handle.seek(0)
                    base_events = ()
                    new_offset = 0
                    tail_buf = b""
            for raw_line in handle:
                text = raw_line.decode("utf-8")
                if raw_line.endswith(b"\n"):
                    new_offset += len(raw_line)
                    tail_buf = (tail_buf + raw_line)[-64:]
                    if text.strip():
                        new_complete.append(RunEvent.from_dict(json.loads(text)))
                elif text.strip():
                    trailing.append(RunEvent.from_dict(json.loads(text)))
        merged = base_events + tuple(new_complete) if new_complete else base_events
        with self._lock:
            self._events_cache.pop(run_id, None)
            self._events_cache[run_id] = (file_id, mtime_ns, new_offset, tail_buf, merged)
            while len(self._events_cache) > 64:
                self._events_cache.popitem(last=False)
        result = tuple(_clone_event(e) for e in merged)
        if trailing:
            return result + tuple(trailing)
        return result

    def _require_unlocked(self, run_id: str) -> RunRecord:
        record = self._load_unlocked(run_id, include_events=False)
        if record is None:
            raise KeyError(f"unknown run: {run_id}")
        return record

    @staticmethod
    def _write_text(path: Path, text: str, *, sync: bool = True) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                if sync:
                    os.fsync(handle.fileno())
            os.replace(temp_name, path)
        finally:
            Path(temp_name).unlink(missing_ok=True)

    @staticmethod
    def _write(path: Path, value: Mapping[str, Any], *, sync: bool = True) -> None:
        FileRunStore._write_text(path, json.dumps(value, indent=2, default=str) + "\n", sync=sync)
