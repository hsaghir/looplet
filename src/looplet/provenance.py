"""Provenance - capture exactly what the LLM saw and what the agent did.

Two layers:

* **LLM-call provenance** (:class:`RecordingLLMBackend`,
  :class:`AsyncRecordingLLMBackend`) - wrap any :class:`LLMBackend` and
  record every prompt, system prompt, tool schema list, raw response,
  duration, and any error. Dump to a promptflow-style directory of
  ``call_NN_prompt.txt`` / ``call_NN_response.txt`` files plus a
  ``manifest.jsonl`` for machine consumption.

* **Trajectory provenance** (:class:`TrajectoryRecorder`) - a
  :class:`LoopHook` that records a structured :class:`Trajectory` for an
  entire run: per-step timing, tool-call / tool-result dicts, the
  context briefing shown to the LLM, termination reason, and optional
  :class:`Span` tree from an embedded :class:`Tracer`. Dump as a single
  ``trajectory.json`` plus ``steps/step_NN.json`` files.

* :class:`ProvenanceSink` bundles both into a single 3-line drop-in::

        sink = ProvenanceSink(dir="traces/run_1/")
        llm = sink.wrap_llm(AnthropicBackend(...))
        for step in composable_loop(llm=llm, hooks=[sink.trajectory_hook()], ...):
            ...
        sink.flush()

Design notes:

- No third-party dependencies.
- Works for sync or async loops (both ``RecordingLLMBackend`` variants
  implement their matching protocol).
- ``generate_with_tools`` is surfaced only when the wrapped backend
  provides it (so ``hasattr(llm, "generate_with_tools")`` stays honest
  for native-tools detection).
- Recorders spool complete records to private temporary disk and load
    them lazily. ``max_chars_per_call`` bounds readable projections only.
- A user-supplied ``redact`` callable can scrub secrets from prompts
  and responses before storage.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import logging
import os
import re
import time
from collections import deque
from collections.abc import MutableSequence, Sequence
from contextlib import aclosing, contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Callable, Iterator
from uuid import uuid4

from looplet._backend_contract import (
    MUTABLE_CAPABILITIES,
    TerminalLLMError,
    backend_attribute,
    invoke_backend,
    json_snapshot,
)
from looplet._storage import DiskBackedList
from looplet.artifact_compat import (
    _artifact_path,
    _atomic_write,
    _read_artifact,
    _validate_model_call_files,
    begin_artifact_write,
    write_artifact_descriptor,
)
from looplet.backend_contract import (
    _capture_model_request,
    _ModelRequestCapture,
    _record_request_capture,
    _record_response_capture,
)
from looplet.telemetry import Span, Tracer

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_CALL_ARTIFACT = re.compile(r"call_\d+_(?:prompt|response)\.txt")
_CALL_RESPONSE_ARTIFACT = re.compile(r"call_(\d+)_response\.txt")
_STEP_ARTIFACT = re.compile(r"step_\d+\.json")
_ATTEMPT_ARTIFACT = re.compile(r".+\.(?:intent|outcome|dispatch-\d+)\.json")
_BLOB_ARTIFACT = re.compile(r"[0-9a-f]{64}\.json")


def _clear_call_artifacts(root: Path) -> None:
    for path in root.iterdir():
        if path.is_file() and _CALL_ARTIFACT.fullmatch(path.name):
            path.unlink()
    (root / "manifest.jsonl").unlink(missing_ok=True)


TRACE_EVENT_SCHEMA = "looplet.trace-event.v1"
LARGE_RESULT_BLOB_BYTES = 8192


def _clear_model_attempts(attempt_dir: Path) -> None:
    if attempt_dir.is_symlink():
        raise ValueError(f"Invalid model attempt directory: {attempt_dir}")
    if not attempt_dir.is_dir():
        return
    for entry in attempt_dir.iterdir():
        if not entry.is_symlink() and entry.is_file() and _ATTEMPT_ARTIFACT.fullmatch(entry.name):
            entry.unlink()
    blobs = attempt_dir / "blobs"
    if blobs.is_symlink():
        raise ValueError(f"Invalid model attempt directory: {blobs}")
    if blobs.is_dir():
        for blob in blobs.iterdir():
            if not blob.is_symlink() and blob.is_file() and _BLOB_ARTIFACT.fullmatch(blob.name):
                blob.unlink()


def _clear_trace_blobs_and_stream(trace_dir: Path) -> None:
    if trace_dir.is_symlink():
        raise ValueError(f"Invalid trace directory: {trace_dir}")
    if not trace_dir.is_dir():
        return
    for artifact_name in ("trace.jsonl", "trajectory.json", "manifest.jsonl", "artifact.json"):
        target = trace_dir / artifact_name
        if target.is_symlink():
            raise ValueError(f"Invalid trace artifact path: {target}")
        target.unlink(missing_ok=True)
    for path in trace_dir.iterdir():
        if not path.is_symlink() and path.is_file() and _CALL_ARTIFACT.fullmatch(path.name):
            path.unlink()
    steps_dir = trace_dir / "steps"
    if steps_dir.is_symlink():
        raise ValueError(f"Invalid trace steps directory: {steps_dir}")
    if steps_dir.is_dir():
        for step_file in steps_dir.iterdir():
            if (
                not step_file.is_symlink()
                and step_file.is_file()
                and _STEP_ARTIFACT.fullmatch(step_file.name)
            ):
                step_file.unlink()
    blobs = trace_dir / "blobs"
    if blobs.is_symlink():
        raise ValueError(f"Invalid trace blob directory: {blobs}")
    if blobs.is_dir():
        for blob in blobs.iterdir():
            if not blob.is_symlink() and blob.is_file() and _BLOB_ARTIFACT.fullmatch(blob.name):
                blob.unlink()


def _model_attempt_root(directory: Path, *, anchor: Path | None = None) -> Path:
    if directory.is_symlink():
        raise ValueError(f"Invalid model attempt directory: {directory}")
    if directory.name == "blobs" and directory.parent.name == "model-attempts":
        if directory.parent.is_symlink():
            raise ValueError(f"Invalid model attempt directory: {directory.parent}")
        if directory.parent.parent.is_symlink():
            raise ValueError(f"Invalid model attempt directory: {directory.parent.parent}")
    elif directory.name in {"blobs", "model-attempts"} and directory.parent.is_symlink():
        raise ValueError(f"Invalid model attempt directory: {directory.parent}")
    if anchor is not None:
        if anchor.is_symlink():
            raise ValueError(f"Invalid model attempt directory: {anchor}")
        try:
            rel = directory.relative_to(anchor)
        except ValueError:
            pass
        else:
            cur = anchor
            for part in rel.parts:
                cur = cur / part
                if cur.is_symlink():
                    raise ValueError(f"Invalid model attempt directory: {cur}")
    return directory


def _ensure_private_dir(directory: Path, *, anchor: Path | None = None) -> Path:
    root = _model_attempt_root(directory, anchor=anchor)
    existed = root.exists()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not existed and os.name == "posix":
        try:
            os.chmod(root, 0o700)
        except OSError:
            pass
    return root


def _canonical_blob_json(item: Any) -> str:
    return json.dumps(
        item,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _resolve_blob_roots(base_dir: Path) -> list[Path]:
    if base_dir.is_symlink():
        raise ValueError(f"Invalid model attempt directory: {base_dir}")
    attempts_subdir = base_dir / "model-attempts"
    if attempts_subdir.is_symlink():
        raise ValueError(f"Invalid model attempt directory: {attempts_subdir}")
    candidates: list[Path] = []
    for candidate in (
        base_dir / "blobs",
        attempts_subdir / "blobs",
        base_dir.parent / "blobs" if base_dir.name == "model-attempts" else None,
    ):
        if candidate is None:
            continue
        _model_attempt_root(candidate)
        if candidate not in candidates:
            candidates.append(candidate)
    return candidates


def _load_cas_blob(blob_roots: Sequence[Path], ref: Any, blob_cache: dict[str, Any]) -> Any:
    if not isinstance(ref, str) or not re.fullmatch(r"[0-9a-f]{64}", ref):
        raise ValueError(f"Invalid model attempt blob digest: {ref!r}")
    if ref not in blob_cache:
        blob_file: Path | None = None
        for root in blob_roots:
            _model_attempt_root(root)
            if root.is_dir():
                candidate = _artifact_path(root, f"{ref}.json")
                if candidate.exists():
                    blob_file = candidate
                    break
        if blob_file is None:
            primary = blob_roots[0] if blob_roots else Path(".")
            blob_file = _artifact_path(primary, f"{ref}.json")
        raw_bytes = blob_file.read_bytes()
        if hashlib.sha256(raw_bytes).hexdigest() != ref:
            raise ValueError(f"Corrupt model attempt blob: {ref}")
        blob_cache[ref] = json.loads(raw_bytes.decode("utf-8"))
    return json_snapshot(blob_cache[ref])


def _load_attempt_blob(blob_root: Path, ref: Any, blob_cache: dict[str, Any]) -> Any:
    roots = [_model_attempt_root(blob_root)]
    if blob_root.name == "blobs" and blob_root.parent.name == "model-attempts":
        trace_blobs = blob_root.parent.parent / "blobs"
        if not trace_blobs.is_symlink() and not blob_root.parent.parent.is_symlink():
            roots.append(trace_blobs)
    return _load_cas_blob(roots, ref, blob_cache)


_SKIP_SPOOL_REHYDRATE: ContextVar[bool] = ContextVar("looplet_skip_spool_rehydrate", default=False)


@contextmanager
def _without_spool_rehydrate() -> Iterator[None]:
    token = _SKIP_SPOOL_REHYDRATE.set(True)
    try:
        yield
    finally:
        _SKIP_SPOOL_REHYDRATE.reset(token)


class _TraceBlobStore:
    """Thread-safe content-addressed JSON blob store under ``<trace_dir>/blobs``."""

    def __init__(
        self,
        blob_root: Path,
        *,
        mirror_root: Path | None = None,
        trace_root: Path | None = None,
    ) -> None:
        self.blob_root = blob_root
        self.mirror_root = mirror_root
        self.trace_root = trace_root or blob_root.parent
        self._lock = Lock()
        self._ensured_dirs: set[Path] = set()
        self._written: set[tuple[Path, str]] = set()
        self._list_memos: dict[str, list[tuple[Any, str]]] = {}
        self._single_memos: dict[str, tuple[Any, str]] = {}

    def _ensure_dir_unlocked(self, directory: Path) -> Path:
        if directory in self._ensured_dirs:
            _model_attempt_root(directory, anchor=self.trace_root)
            return directory
        root = _ensure_private_dir(directory, anchor=self.trace_root)
        self._ensured_dirs.add(root)
        return root

    def _mirror_blob_unlocked(self, src_path: Path, digest: str, blob_text: str | None) -> None:
        if self.mirror_root is None:
            return
        if (self.mirror_root, digest) in self._written:
            return
        mroot = self._ensure_dir_unlocked(self.mirror_root)
        dst_path = _artifact_path(mroot, f"{digest}.json")
        if not dst_path.exists():
            try:
                os.link(src_path, dst_path)
            except OSError:
                text = blob_text if blob_text is not None else src_path.read_text(encoding="utf-8")
                _atomic_write(dst_path, text, sync=False)
        self._written.add((mroot, digest))

    def export_to(self, target_root: Path) -> "_TraceBlobStore":
        """Return a store rooted at ``target_root`` carrying over any written blobs."""
        if self.blob_root == target_root:
            return self
        dest = _TraceBlobStore(target_root)
        with self._lock:
            src_root = self.blob_root
            if src_root.is_dir():
                dest_root = dest._ensure_dir_unlocked(target_root)
                for src_file in sorted(src_root.iterdir(), key=lambda p: p.name):
                    if (
                        not src_file.is_file()
                        or src_file.is_symlink()
                        or src_file.suffix != ".json"
                    ):
                        continue
                    dst_file = _artifact_path(dest_root, src_file.name)
                    if not dst_file.exists():
                        try:
                            os.link(src_file, dst_file)
                        except OSError:
                            _atomic_write(
                                dst_file, src_file.read_text(encoding="utf-8"), sync=False
                            )
                    dest._written.add((dest_root, src_file.stem))
        return dest

    def put_unlocked(self, item: Any, *, sync: bool = False, mirror: bool = False) -> str:
        root = self._ensure_dir_unlocked(self.blob_root)
        try:
            blob_text = _canonical_blob_json(item)
        except (TypeError, ValueError):
            blob_text = _canonical_blob_json(json_snapshot(item))
        digest = hashlib.sha256(blob_text.encode("ascii")).hexdigest()
        if (root, digest) not in self._written:
            blob_path = _artifact_path(root, f"{digest}.json")
            if not blob_path.exists():
                _atomic_write(blob_path, blob_text, sync=sync)
            self._written.add((root, digest))
            if mirror:
                self._mirror_blob_unlocked(blob_path, digest, blob_text)
        elif (
            mirror
            and self.mirror_root is not None
            and (self.mirror_root, digest) not in self._written
        ):
            self._mirror_blob_unlocked(root / f"{digest}.json", digest, blob_text)
        return digest

    def put_single(self, item: Any, slot: str, *, mirror: bool = False) -> str:
        with self._lock:
            return self.put_single_unlocked(item, slot, mirror=mirror)

    def put_single_unlocked(self, item: Any, slot: str, *, mirror: bool = False) -> str:
        root = self._ensure_dir_unlocked(self.blob_root)
        prev = self._single_memos.get(slot)
        if prev is not None and prev[0] == item and (root, prev[1]) in self._written:
            digest = prev[1]
            if (
                mirror
                and self.mirror_root is not None
                and (self.mirror_root, digest) not in self._written
            ):
                self._mirror_blob_unlocked(root / f"{digest}.json", digest, None)
            return digest
        digest = self.put_unlocked(item, sync=False, mirror=mirror)
        self._single_memos[slot] = (item, digest)
        return digest

    def put_list_unlocked(self, items: list[Any], slot: str, *, mirror: bool = False) -> list[str]:
        root = self._ensure_dir_unlocked(self.blob_root)
        memo = self._list_memos.setdefault(slot, [])
        refs: list[str] = []
        new_memo: list[tuple[Any, str]] = []
        mroot = self.mirror_root if mirror else None
        for pos, item in enumerate(items):
            if pos < len(memo) and (memo[pos][0] is item or memo[pos][0] == item):
                digest = memo[pos][1]
                if (root, digest) not in self._written:
                    blob_path = _artifact_path(root, f"{digest}.json")
                    if not blob_path.exists():
                        _atomic_write(blob_path, _canonical_blob_json(item), sync=False)
                    self._written.add((root, digest))
                if mroot is not None and (mroot, digest) not in self._written:
                    self._mirror_blob_unlocked(root / f"{digest}.json", digest, None)
            else:
                digest = self.put_unlocked(item, sync=False, mirror=mirror)
            refs.append(digest)
            new_memo.append((item, digest))
        memo[:] = new_memo
        return refs

    def put_large_data(
        self, data: Any, *, threshold_bytes: int = LARGE_RESULT_BLOB_BYTES
    ) -> tuple[str, int, str] | None:
        if data is None or isinstance(data, (bool, int, float)):
            return None
        if isinstance(data, str) and len(data) * 4 < threshold_bytes:
            return None
        blob_text = _canonical_blob_json(data)
        raw_bytes = blob_text.encode("ascii")
        if len(raw_bytes) <= threshold_bytes:
            return None
        digest = hashlib.sha256(raw_bytes).hexdigest()
        preview_src = data if isinstance(data, str) else blob_text
        preview = preview_src[:200] + ("..." if len(preview_src) > 200 else "")
        with self._lock:
            root = self._ensure_dir_unlocked(self.blob_root)
            if (root, digest) not in self._written:
                blob_path = _artifact_path(root, f"{digest}.json")
                if not blob_path.exists():
                    _atomic_write(blob_path, blob_text, sync=False)
                self._written.add((root, digest))
        return digest, len(raw_bytes), preview

    def compact_provider_request_unlocked(
        self,
        preq: dict[str, Any],
        *,
        slot_prefix: str = "provider",
        min_seq_len: int = 1,
        mirror: bool = False,
        compact_list_manifest: bool = False,
    ) -> dict[str, Any]:
        out = dict(preq)
        ptools = out.get("tools")
        if isinstance(ptools, list) and ptools:
            tdigest = self.put_single_unlocked(ptools, f"{slot_prefix}_tools", mirror=mirror)
            out.pop("tools", None)
            out["tools_blob_ref"] = tdigest
        for list_key, ref_key, manifest_key in (
            ("messages", "message_blob_refs", "messages_manifest_blob_ref"),
            ("input", "input_blob_refs", "input_manifest_blob_ref"),
        ):
            seq = out.get(list_key)
            if isinstance(seq, list) and len(seq) >= min_seq_len:
                refs = self.put_list_unlocked(seq, f"{slot_prefix}_{list_key}", mirror=mirror)
                out.pop(list_key, None)
                if compact_list_manifest and len(refs) > 12:
                    out[manifest_key] = self.put_unlocked(refs, sync=False, mirror=False)
                else:
                    out[ref_key] = refs
            elif (
                compact_list_manifest
                and ref_key in out
                and isinstance(out[ref_key], list)
                and len(out[ref_key]) > 12
            ):
                refs = out.pop(ref_key)
                out[manifest_key] = self.put_unlocked(refs, sync=False, mirror=False)
        return out

    def compact_request_unlocked(
        self,
        req: dict[str, Any],
        *,
        slot_prefix: str = "req",
        min_msg_len: int = 1,
        mirror: bool = False,
        compact_list_manifest: bool = False,
    ) -> dict[str, Any]:
        out = dict(req)
        rtools = out.get("tools")
        if isinstance(rtools, list) and rtools:
            tdigest = self.put_single_unlocked(rtools, f"{slot_prefix}_tools", mirror=mirror)
            out.pop("tools", None)
            out["tools_blob_ref"] = tdigest
        conv_in = out.get("conversation_input")
        if isinstance(conv_in, dict):
            conv_obj = conv_in.get("conversation")
            if isinstance(conv_obj, dict):
                msgs = conv_obj.get("messages")
                if isinstance(msgs, list) and len(msgs) >= min_msg_len:
                    refs = self.put_list_unlocked(msgs, f"{slot_prefix}_conv_msgs", mirror=mirror)
                    new_conv = {k: v for k, v in conv_obj.items() if k != "messages"}
                    if compact_list_manifest and len(refs) > 12:
                        new_conv["messages_manifest_blob_ref"] = self.put_unlocked(
                            refs, sync=False, mirror=False
                        )
                    else:
                        new_conv["message_blob_refs"] = refs
                    out["conversation_input"] = {**conv_in, "conversation": new_conv}
                elif (
                    compact_list_manifest
                    and "message_blob_refs" in conv_obj
                    and isinstance(conv_obj["message_blob_refs"], list)
                    and len(conv_obj["message_blob_refs"]) > 12
                ):
                    new_conv = dict(conv_obj)
                    refs = new_conv.pop("message_blob_refs")
                    new_conv["messages_manifest_blob_ref"] = self.put_unlocked(
                        refs, sync=False, mirror=False
                    )
                    out["conversation_input"] = {**conv_in, "conversation": new_conv}
        return out

    def compact_capture(
        self,
        capture: dict[str, Any],
        *,
        slot_prefix: str = "disk",
        min_conv_msgs: int = 5,
        min_provider_msgs: int = 3,
        mirror: bool = False,
        compact_list_manifest: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(capture, dict) or not capture:
            return capture
        req = capture.get("request")
        preq = capture.get("provider_request")
        needs_req = False
        if isinstance(req, dict):
            rtools = req.get("tools")
            conv_in = req.get("conversation_input")
            conv_obj = conv_in.get("conversation") if isinstance(conv_in, dict) else None
            msgs = conv_obj.get("messages") if isinstance(conv_obj, dict) else None
            needs_req = (
                bool(isinstance(rtools, list) and rtools)
                or bool(isinstance(msgs, list) and len(msgs) >= min_conv_msgs)
                or bool(
                    compact_list_manifest
                    and isinstance(conv_obj, dict)
                    and isinstance(conv_obj.get("message_blob_refs"), list)
                    and len(conv_obj["message_blob_refs"]) > 12
                )
            )
        needs_preq = False
        if isinstance(preq, dict):
            ptools = preq.get("tools")
            pmsgs = preq.get("messages")
            pinput = preq.get("input")
            needs_preq = (
                bool(isinstance(ptools, list) and ptools)
                or bool(isinstance(pmsgs, list) and len(pmsgs) >= min_provider_msgs)
                or bool(isinstance(pinput, list) and len(pinput) >= min_provider_msgs)
                or bool(
                    compact_list_manifest
                    and (
                        (
                            isinstance(preq.get("message_blob_refs"), list)
                            and len(preq["message_blob_refs"]) > 12
                        )
                        or (
                            isinstance(preq.get("input_blob_refs"), list)
                            and len(preq["input_blob_refs"]) > 12
                        )
                    )
                )
            )
        if not needs_req and not needs_preq:
            return capture
        out = dict(capture)
        with self._lock:
            if needs_req and isinstance(req, dict):
                out["request"] = self.compact_request_unlocked(
                    req,
                    slot_prefix=f"{slot_prefix}_req",
                    min_msg_len=min_conv_msgs,
                    mirror=mirror,
                    compact_list_manifest=compact_list_manifest,
                )
            if needs_preq and isinstance(preq, dict):
                out["provider_request"] = self.compact_provider_request_unlocked(
                    preq,
                    slot_prefix=f"{slot_prefix}_preq",
                    min_seq_len=min_provider_msgs,
                    mirror=mirror,
                    compact_list_manifest=compact_list_manifest,
                )
        return out

    def reset(
        self,
        blob_root: Path | None = None,
        *,
        mirror_root: Path | None = None,
        trace_root: Path | None = None,
    ) -> None:
        with self._lock:
            if blob_root is not None:
                self.blob_root = blob_root
                self.mirror_root = mirror_root
                self.trace_root = trace_root or blob_root.parent
            self._ensured_dirs.clear()
            self._written.clear()
            self._list_memos.clear()
            self._single_memos.clear()


class _TraceEventStream:
    """Live append-only JSONL stream at ``<trace_dir>/trace.jsonl``."""

    def __init__(
        self,
        trace_dir: Path,
        *,
        run_id: str | None = None,
        on_first_emit: Callable[[], None] | None = None,
    ) -> None:
        self.trace_dir = trace_dir
        self.run_id = run_id or uuid4().hex[:12]
        self._on_first_emit = on_first_emit
        self._lock = Lock()
        self._seq = 0
        self._handle: Any = None
        self._prepared = False
        self._broken = False

    def set_run_id(self, run_id: str) -> None:
        with self._lock:
            self.run_id = run_id

    def prepare_first_emit(self) -> None:
        with self._lock:
            self._prepare_first_emit_unlocked()

    def _prepare_first_emit_unlocked(self) -> None:
        if not self._prepared and self._seq == 0 and self._handle is None:
            if self._on_first_emit is not None:
                self._on_first_emit()
            self._prepared = True

    def _close_unlocked(self) -> None:
        if self._handle is not None:
            try:
                self._handle.close()
            except OSError:
                pass
            self._handle = None

    def emit(self, kind: str, payload: dict[str, Any], *, sync: bool = False) -> int:
        with self._lock:
            if self._broken:
                raise OSError(
                    f"Trace stream is unavailable after prior write failure: {self.trace_dir}"
                )
            seq = self._seq
            record = {
                "schema": TRACE_EVENT_SCHEMA,
                "seq": seq,
                "timestamp": time.time(),
                "run_id": self.run_id,
                "kind": kind,
                "payload": payload,
            }
            try:
                line = (
                    json.dumps(
                        record,
                        ensure_ascii=True,
                        allow_nan=False,
                        separators=(",", ":"),
                        default=str,
                    )
                    + "\n"
                )
            except ValueError:
                record["payload"] = json_snapshot(payload)
                line = (
                    json.dumps(
                        record,
                        ensure_ascii=True,
                        allow_nan=False,
                        separators=(",", ":"),
                        default=str,
                    )
                    + "\n"
                )
            if self._handle is None:
                self._prepare_first_emit_unlocked()
                root = _ensure_private_dir(self.trace_dir)
                trace_path = _artifact_path(root, "trace.jsonl")
                if seq == 0 and trace_path.exists() and trace_path.stat().st_size > 0:
                    raise FileExistsError(
                        f"Trace already exists in {self.trace_dir}. Use a new directory, "
                        "omit dir for a unique path, or set overwrite=True to replace it."
                    )
                open_flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(trace_path, open_flags, 0o600)
                self._handle = os.fdopen(fd, "a", encoding="utf-8")
            try:
                self._handle.write(line)
                self._handle.flush()
                if sync:
                    os.fsync(self._handle.fileno())
            except OSError:
                self._broken = True
                self._close_unlocked()
                raise
            self._seq = seq + 1
            if kind == "run_end":
                self._close_unlocked()
            return seq

    def reset(self, trace_dir: Path | None = None, *, run_id: str | None = None) -> None:
        with self._lock:
            self._close_unlocked()
            if trace_dir is not None:
                self.trace_dir = trace_dir
            self.run_id = run_id or uuid4().hex[:12]
            self._seq = 0
            self._prepared = False
            self._broken = False


def _rehydrate_attempt_provider_request(
    root: Path, provider_req: Any, blob_cache: dict[str, Any]
) -> None:
    _rehydrate_provider_request_blobs(_resolve_blob_roots(root), provider_req, blob_cache)


def _rehydrate_provider_request_blobs(
    blob_roots: Sequence[Path], provider_req: Any, blob_cache: dict[str, Any]
) -> None:
    if not isinstance(provider_req, dict):
        return
    if "tools_blob_ref" in provider_req and "tools" not in provider_req:
        provider_req["tools"] = _load_cas_blob(
            blob_roots, provider_req.pop("tools_blob_ref"), blob_cache
        )
    for list_key, ref_key, manifest_key in (
        ("messages", "message_blob_refs", "messages_manifest_blob_ref"),
        ("input", "input_blob_refs", "input_manifest_blob_ref"),
    ):
        if manifest_key in provider_req and list_key not in provider_req:
            manifest_ref = provider_req.pop(manifest_key)
            refs = _load_cas_blob(blob_roots, manifest_ref, blob_cache)
            if not isinstance(refs, list):
                raise ValueError(f"Invalid {manifest_key} in model attempt")
            provider_req[list_key] = [_load_cas_blob(blob_roots, ref, blob_cache) for ref in refs]
        elif ref_key in provider_req and list_key not in provider_req:
            refs = provider_req.pop(ref_key)
            if not isinstance(refs, list):
                raise ValueError(f"Invalid {ref_key} in model attempt")
            provider_req[list_key] = [_load_cas_blob(blob_roots, ref, blob_cache) for ref in refs]


def _rehydrate_attempt_conversation(root: Path, req: Any, blob_cache: dict[str, Any]) -> None:
    _rehydrate_request_blobs(_resolve_blob_roots(root), req, blob_cache)


def _rehydrate_request_blobs(
    blob_roots: Sequence[Path], req: Any, blob_cache: dict[str, Any]
) -> None:
    if not isinstance(req, dict):
        return
    if "tools_blob_ref" in req and "tools" not in req:
        req["tools"] = _load_cas_blob(blob_roots, req.pop("tools_blob_ref"), blob_cache)
    conv_in = req.get("conversation_input")
    if not isinstance(conv_in, dict):
        return
    conv_obj = conv_in.get("conversation")
    if not isinstance(conv_obj, dict):
        return
    if "messages_manifest_blob_ref" in conv_obj and "messages" not in conv_obj:
        manifest_ref = conv_obj.pop("messages_manifest_blob_ref")
        refs = _load_cas_blob(blob_roots, manifest_ref, blob_cache)
        if not isinstance(refs, list):
            raise ValueError("Invalid messages_manifest_blob_ref in model attempt")
        conv_obj["messages"] = [_load_cas_blob(blob_roots, ref, blob_cache) for ref in refs]
    elif "message_blob_refs" in conv_obj and "messages" not in conv_obj:
        refs = conv_obj.pop("message_blob_refs")
        if not isinstance(refs, list):
            raise ValueError("Invalid message_blob_refs in model attempt")
        conv_obj["messages"] = [_load_cas_blob(blob_roots, ref, blob_cache) for ref in refs]


def _rehydrate_capture_blobs(
    blob_roots: Sequence[Path], capture: Any, blob_cache: dict[str, Any]
) -> None:
    if not isinstance(capture, dict):
        return
    _rehydrate_request_blobs(blob_roots, capture.get("request"), blob_cache)
    _rehydrate_provider_request_blobs(blob_roots, capture.get("provider_request"), blob_cache)


def _rehydrate_step_blobs(
    blob_roots: Sequence[Path], step: Any, blob_cache: dict[str, Any]
) -> None:
    if not isinstance(step, dict):
        return
    tr = step.get("tool_result")
    if not isinstance(tr, dict):
        return
    if "data_blob_ref" in tr and "data" not in tr:
        ref = tr.pop("data_blob_ref")
        tr.pop("data_bytes", None)
        tr.pop("data_preview", None)
        tr["data"] = _load_cas_blob(blob_roots, ref, blob_cache)


def _rehydrate_trajectory_doc(
    base_dir: Path, doc: dict[str, Any], blob_cache: dict[str, Any] | None = None
) -> dict[str, Any]:
    cache = blob_cache if blob_cache is not None else {}
    roots = _resolve_blob_roots(base_dir)
    steps = doc.get("steps")
    if isinstance(steps, list):
        for step in steps:
            _rehydrate_step_blobs(roots, step, cache)
    calls = doc.get("llm_calls")
    if isinstance(calls, list):
        for call in calls:
            if isinstance(call, dict):
                _rehydrate_capture_blobs(roots, call.get("capture"), cache)
    return doc


def load_trace_events(directory: str | Path, *, rehydrate: bool = True) -> list[dict[str, Any]]:
    """Load structured events from ``<directory>/trace.jsonl``.

    Tolerates a single unterminated trailing line caused by an abrupt
    crash mid-write while validating sequence monotonicity and SHA-256
    blob digests on all complete records.
    """
    base = Path(directory)
    trace_path = _artifact_path(base, "trace.jsonl")
    if not trace_path.exists():
        raise FileNotFoundError(f"No trace.jsonl in {base}")
    raw_text = trace_path.read_text(encoding="utf-8")
    raw_lines = raw_text.splitlines(keepends=True)
    events: list[dict[str, Any]] = []
    blob_roots = _resolve_blob_roots(base)
    blob_cache: dict[str, Any] = {}
    intents_by_attempt: dict[str, dict[str, Any]] = {}
    dispatches_by_attempt: dict[tuple[str, str], dict[str, Any]] = {}

    for idx, line in enumerate(raw_lines):
        is_last = idx == len(raw_lines) - 1
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            if is_last and not line.endswith("\n"):
                break
            raise ValueError(f"Invalid trace.jsonl record at line {idx + 1}: {exc}") from exc
        if (
            not isinstance(event, dict)
            or event.get("schema") != TRACE_EVENT_SCHEMA
            or type(event.get("seq")) is not int
            or event["seq"] != len(events)
            or not isinstance(event.get("kind"), str)
            or not isinstance(event.get("payload"), dict)
        ):
            raise ValueError(f"Invalid trace.jsonl envelope at line {idx + 1}")
        payload = event["payload"]
        kind = event["kind"]
        if rehydrate:
            if kind == "llm_intent":
                _rehydrate_request_blobs(blob_roots, payload.get("request"), blob_cache)
                att_id = payload.get("attempt_id")
                if isinstance(att_id, str):
                    intents_by_attempt[att_id] = payload
            elif kind == "llm_dispatch":
                _rehydrate_provider_request_blobs(
                    blob_roots, payload.get("provider_request"), blob_cache
                )
                att_id = payload.get("attempt_id")
                dkey = payload.get("dispatch_key")
                if isinstance(att_id, str) and isinstance(dkey, str):
                    dispatches_by_attempt[(att_id, dkey)] = payload
            elif kind == "llm_outcome":
                cap = payload.get("capture")
                att_id = payload.get("attempt_id")
                if isinstance(cap, dict):
                    if (
                        "request" not in cap
                        and cap.get("request_ref") == "intent"
                        and isinstance(att_id, str)
                        and att_id in intents_by_attempt
                    ):
                        cap.pop("request_ref", None)
                        cap["request"] = json_snapshot(intents_by_attempt[att_id].get("request"))
                    else:
                        _rehydrate_request_blobs(blob_roots, cap.get("request"), blob_cache)
                    pref = cap.get("provider_request_ref")
                    if (
                        "provider_request" not in cap
                        and isinstance(pref, str)
                        and isinstance(att_id, str)
                        and (att_id, pref) in dispatches_by_attempt
                    ):
                        cap.pop("provider_request_ref", None)
                        cap["provider_request"] = json_snapshot(
                            dispatches_by_attempt[(att_id, pref)].get("provider_request")
                        )
                    else:
                        _rehydrate_provider_request_blobs(
                            blob_roots, cap.get("provider_request"), blob_cache
                        )
            elif kind == "step":
                _rehydrate_step_blobs(blob_roots, payload, blob_cache)
        events.append(event)
    return events


def load_trajectory(directory: str | Path, *, rehydrate: bool = True) -> dict[str, Any]:
    """Load ``trajectory.json`` with blob rehydration, or recover from ``trace.jsonl``.

    When a run crashed before ``flush()`` wrote ``trajectory.json``, this
    reconstructs the trajectory from ``trace.jsonl`` + ``blobs/`` with
    ``termination_reason='incomplete'`` and ``metadata['recovered_from_trace_jsonl']=True``,
    preserving all committed steps, LLM outcomes, compactions, epochs, and
    unfinished LLM intents without fabricating missing provider outcomes.
    """
    base = Path(directory)
    if not base.exists():
        raise FileNotFoundError(f"Trace directory does not exist: {base}")
    traj_path = _artifact_path(base, "trajectory.json")
    if traj_path.is_file():
        data = json.loads(traj_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Invalid trajectory.json in {base}: expected object")
        return _rehydrate_trajectory_doc(base, data) if rehydrate else data

    trace_path = _artifact_path(base, "trace.jsonl")
    if not trace_path.is_file():
        raise FileNotFoundError(f"No trajectory.json or trace.jsonl in {base}")

    events = load_trace_events(base, rehydrate=rehydrate)
    run_id = events[0]["run_id"] if events else base.name
    started_at = events[0]["timestamp"] if events else 0.0
    ended_at = 0.0
    task: dict[str, Any] = {}
    termination_reason = "incomplete"
    session_log_text = ""
    metadata: dict[str, Any] = {"recovered_from_trace_jsonl": True}
    spans: list[dict[str, Any]] = []
    steps_by_num: dict[int, dict[str, Any]] = {}
    llm_calls: list[dict[str, Any]] = []
    epochs: list[dict[str, Any]] = []
    compactions: list[dict[str, Any]] = []
    intents_seen: dict[str, dict[str, Any]] = {}
    outcomes_seen: set[str] = set()

    for ev in events:
        kind = ev["kind"]
        p = ev["payload"]
        if kind == "run_start":
            run_id = p.get("run_id", run_id)
            started_at = float(p.get("started_at", started_at))
            if isinstance(p.get("task"), dict):
                task = dict(p["task"])
            if isinstance(p.get("metadata"), dict):
                metadata.update(p["metadata"])
            if isinstance(p.get("harness_snapshot"), dict):
                metadata["harness_snapshot"] = dict(p["harness_snapshot"])
        elif kind == "harness_epoch":
            epochs.append(dict(p))
        elif kind == "compaction":
            compactions.append(dict(p))
        elif kind == "llm_intent":
            att_id = p.get("attempt_id")
            if isinstance(att_id, str):
                intents_seen[att_id] = p
        elif kind == "llm_outcome":
            att_id = p.get("attempt_id")
            if isinstance(att_id, str):
                outcomes_seen.add(att_id)
            call_entry = p.get("call")
            if isinstance(call_entry, dict):
                merged = dict(call_entry)
                if "capture" in p:
                    merged["capture"] = p["capture"]
                llm_calls.append(merged)
        elif kind == "step":
            snum = p.get("step_num")
            if isinstance(snum, int):
                steps_by_num[snum] = dict(p)
        elif kind == "span":
            spans.append(dict(p))
        elif kind == "run_end":
            ended_at = float(p.get("ended_at", ev["timestamp"]))
            termination_reason = str(p.get("termination_reason", "unknown"))
            session_log_text = str(p.get("session_log_text", ""))
            if isinstance(p.get("metadata"), dict):
                metadata.update(p["metadata"])
            metadata["recovered_from_trace_jsonl"] = True

    if len(epochs) > 1 and "harness_epochs" not in metadata:
        metadata["harness_epochs"] = epochs
    if compactions and "compactions" not in metadata:
        metadata["compactions"] = compactions
    unfinished = [
        {
            "attempt_id": att_id,
            "request_id": info.get("request_id"),
            "started_at": info.get("started_at"),
            "step_num": info.get("step_num"),
            "scope": info.get("scope"),
        }
        for att_id, info in intents_seen.items()
        if att_id not in outcomes_seen
    ]
    if unfinished:
        metadata["unfinished_attempts"] = unfinished

    ordered_steps = [steps_by_num[k] for k in sorted(steps_by_num)]
    llm_calls.sort(key=lambda c: int(c.get("index", 0)))
    return {
        "run_id": run_id,
        "started_at": started_at,
        "ended_at": ended_at,
        "task": task,
        "termination_reason": termination_reason,
        "session_log_text": session_log_text,
        "metadata": metadata,
        "step_count": len(ordered_steps),
        "llm_call_count": len(llm_calls),
        "spans": spans,
        "steps": ordered_steps,
        "llm_calls": llm_calls,
    }


_ATTEMPT_ID_LOCK = Lock()
_LAST_ATTEMPT_KEY: tuple[int, int] = (0, 0)


def _new_attempt_id() -> str:
    """Return a 32-hex-char attempt ID monotonic in admission order."""
    global _LAST_ATTEMPT_KEY
    now_ms = (time.time_ns() // 1_000_000) & 0xFFFFFFFFFFFF
    with _ATTEMPT_ID_LOCK:
        last_ms, seq = _LAST_ATTEMPT_KEY
        if now_ms > last_ms:
            seq = 0
        else:
            now_ms = last_ms
            seq += 1
            if seq > 0xFFFF:
                now_ms = (now_ms + 1) & 0xFFFFFFFFFFFF
                seq = 0
        _LAST_ATTEMPT_KEY = (now_ms, seq)
    return f"{now_ms:012x}{seq:04x}{os.urandom(8).hex()}"


def load_model_attempts(directory: str | Path) -> list[dict[str, Any]]:
    """Read durable attempts independently of trajectory or manifest export.

    Missing outcomes remain ``None``; an intent or pre-dispatch callback does
    not attest that a provider received a request. Records are sorted by ID
    (monotonic in admission order for SDK-generated attempts).
    """
    base = Path(directory)
    grouped: dict[str, dict[str, Any]] = {}
    root = _model_attempt_root(base / "model-attempts")
    if root.is_dir():
        for path in sorted(root.glob("*.json")):
            match = re.fullmatch(
                r"([0-9a-f]{32})\.(intent|outcome|dispatch-\d{4})\.json", path.name
            )
            if match is None:
                raise ValueError(f"Invalid model attempt filename: {path.name}")
            attempt_id, kind = match.groups()
            payload = json.loads(_artifact_path(root, path.name).read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or (
                payload.get("schema"),
                payload.get("attempt_id"),
                payload.get("kind"),
            ) != ("looplet.model-attempt.v1", attempt_id, kind):
                raise ValueError(f"Invalid model attempt record: {path.name}")
            grouped.setdefault(attempt_id, {})[kind] = payload
    elif base.is_dir() and _artifact_path(base, "trace.jsonl").exists():
        events = load_trace_events(base, rehydrate=True)
        for ev in events:
            p = ev["payload"]
            att_id = p.get("attempt_id")
            if not isinstance(att_id, str):
                continue
            if ev["kind"] == "llm_intent":
                grouped.setdefault(att_id, {})["intent"] = {
                    "schema": "looplet.model-attempt.v1",
                    "kind": "intent",
                    **p,
                }
            elif ev["kind"] == "llm_dispatch":
                dkey = str(p.get("dispatch_key") or "dispatch-0001")
                grouped.setdefault(att_id, {})[dkey] = {
                    "schema": "looplet.model-attempt.v1",
                    "kind": dkey,
                    "attempt_id": att_id,
                    "provider_request": p.get("provider_request"),
                    "scope": p.get("scope"),
                }
            elif ev["kind"] == "llm_outcome":
                grouped.setdefault(att_id, {})["outcome"] = {
                    "schema": "looplet.model-attempt.v1",
                    "kind": "outcome",
                    "attempt_id": att_id,
                    "capture": p.get("capture"),
                    "scope": p.get("scope"),
                    "response_complete": p.get("response_complete"),
                }

    blob_cache: dict[str, Any] = {}
    attempts = []
    for attempt_id, records in sorted(grouped.items()):
        if "intent" not in records:
            raise ValueError(f"Model attempt has no committed intent: {attempt_id}")
        intent = records["intent"]
        _rehydrate_attempt_conversation(root, intent.get("request"), blob_cache)
        dispatch_keys = [kind for kind in sorted(records) if kind.startswith("dispatch-")]
        for dkey in dispatch_keys:
            _rehydrate_attempt_provider_request(
                root, records[dkey].get("provider_request"), blob_cache
            )
        outcome = records.get("outcome")
        if isinstance(outcome, dict) and isinstance(outcome.get("capture"), dict):
            cap = outcome["capture"]
            if "request" not in cap and cap.get("request_ref") == "intent":
                cap.pop("request_ref", None)
                cap["request"] = json_snapshot(intent.get("request"))
            else:
                _rehydrate_attempt_conversation(root, cap.get("request"), blob_cache)
            pref = cap.get("provider_request_ref")
            if (
                "provider_request" not in cap
                and isinstance(pref, str)
                and pref in records
                and isinstance(records[pref], dict)
            ):
                cap.pop("provider_request_ref", None)
                cap["provider_request"] = json_snapshot(records[pref].get("provider_request"))
            else:
                _rehydrate_attempt_provider_request(root, cap.get("provider_request"), blob_cache)
        attempts.append(
            {
                "attempt_id": attempt_id,
                "intent": intent,
                "prepared_requests": [records[kind] for kind in dispatch_keys],
                "outcome": outcome,
            }
        )
    return attempts


__all__ = [
    "LARGE_RESULT_BLOB_BYTES",
    "LLMCall",
    "TRACE_EVENT_SCHEMA",
    "load_model_attempts",
    "load_trace_events",
    "load_trajectory",
    "RecordingLLMBackend",
    "AsyncRecordingLLMBackend",
    "StepRecord",
    "Trajectory",
    "TrajectoryRecorder",
    "ProvenanceSink",
    "replay_loop",
]


# ── LLM-call provenance ─────────────────────────────────────────────


@dataclass
class LLMCall:
    """One LLM invocation captured by a recording backend.

    Fields mirror the inputs and outputs of the LLM protocol. ``response``
    is the raw return value - a string for ``generate`` or a list of
    content blocks for ``generate_with_tools``. ``duration_ms`` is
    measured around the wrapped call. ``error`` is a short string when
    the wrapped backend raised; it does not include the traceback.
    """

    index: int
    timestamp: float
    duration_ms: float
    method: str  # "generate" | "generate_with_tools"
    prompt: str
    system_prompt: str
    response: Any  # str for generate; list[dict] for generate_with_tools
    temperature: float | None = None
    max_tokens: int = 2000
    tools: list[dict[str, Any]] | None = None
    step_num: int | None = None
    error: str | None = None
    scope: str | None = None
    """When set, identifies the origin of this call within the loop.

    ``None`` (default) means a loop-level call (prompt → LLM → parse).
    ``"tool:<name>"`` means the call was made inside a tool via
    ``ctx.llm.generate()``.  Used by provenance consumers to group
    and filter calls by origin."""
    metadata: dict[str, Any] = field(default_factory=dict)
    capture: dict[str, Any] = field(default_factory=dict)
    """Untruncated, redacted request/response snapshot for structured reconstruction."""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "index": self.index,
            "timestamp": self.timestamp,
            "duration_ms": round(self.duration_ms, 2),
            "method": self.method,
            "prompt_chars": len(self.prompt),
            "response_chars": len(self.response) if isinstance(self.response, str) else None,
            "response_blocks": len(self.response) if isinstance(self.response, list) else None,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "tool_count": len(self.tools) if self.tools else 0,
            "step_num": self.step_num,
            "error": self.error,
            "scope": self.scope,
            "metadata": dict(self.metadata),
            "capture": self.capture,
        }
        return d


def _truncate(s: str, limit: int) -> str:
    if limit <= 0 or len(s) <= limit:
        return s
    keep = max(0, limit - 40)
    return s[:keep] + f"\n... [truncated {len(s) - keep} chars] ..."


def _redact_value(
    value: Any, redact: Callable[[str], str] | None, *, preserve_opaque: bool = False
) -> Any:
    if redact is None:
        return value
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, redact, preserve_opaque=preserve_opaque) for item in value]
    if isinstance(value, dict):
        redacted = {
            _redact_value(key, redact): _redact_value(item, redact, preserve_opaque=preserve_opaque)
            for key, item in value.items()
        }
        kind = value.get("kind", value.get("type"))
        if (
            preserve_opaque
            and redacted != value
            and (
                (isinstance(kind, str) and kind in {"thinking", "redacted_thinking", "reasoning"})
                or "signature" in value
                or "encrypted_content" in value
            )
        ):
            raise TerminalLLMError(
                "Upstream redaction cannot alter opaque provider state",
                termination_reason="unsupported_context",
            )
        return redacted
    if redact is not None and value is not None and not isinstance(value, (bool, int, float)):
        return redact(str(value))
    return value


def _recorded_json(value: Any, redact: Callable[[str], str] | None) -> str:
    if redact is not None:
        value = _redact_value(value, redact)
    return json.dumps(value, indent=2, default=str)


def _recorded_model_json(value: dict[str, Any], redact: Callable[[str], str] | None) -> str:
    if redact is not None:
        value = _redact_model_record(value, redact)
    return json.dumps(value, indent=2, default=str)


def _redact_model_record(
    value: dict[str, Any], redact: Callable[[str], str] | None
) -> dict[str, Any]:
    """Redact model evidence without changing SDK-issued linkage identifiers."""
    if redact is None:
        return value
    redacted = _redact_value(value, redact)
    for source, target in (
        (value, redacted),
        (value.get("capture", {}), redacted.get("capture", {})),
    ):
        if not isinstance(source, dict) or not isinstance(target, dict):
            continue
        for field_name in ("request_id", "attempt_id"):
            if field_name in source:
                target[field_name] = source[field_name]
        replay_source = source.get("replay_source")
        target_replay = target.get("replay_source")
        if isinstance(replay_source, dict) and isinstance(target_replay, dict):
            for field_name in ("request_id", "attempt_id"):
                if field_name in replay_source:
                    target_replay[field_name] = replay_source[field_name]
    return redacted


def _recording_backend(backend: Any) -> _RecordingBase | None:
    for _ in range(8):
        if isinstance(backend, _RecordingBase):
            return backend
        attributes = getattr(backend, "__dict__", {})
        backend = next(
            (
                attributes[name]
                for name in ("backend", "_backend", "_inner")
                if attributes.get(name) is not None
            ),
            None,
        )
        if backend is None:
            break
    return None


def _has_replay_backend(backend: Any) -> bool:
    for _ in range(8):
        if isinstance(backend, _ReplayLLMBackend):
            return True
        attributes = getattr(backend, "__dict__", {})
        backend = next(
            (
                attributes[name]
                for name in ("backend", "_backend", "_inner")
                if attributes.get(name) is not None
            ),
            None,
        )
        if backend is None:
            break
    return False


class _PreparedRequestCallbacks:
    _lock = Lock()

    def __init__(self, previous: Callable[[], None] | None) -> None:
        self.previous = previous
        self.active_scopes = 0
        self.observer: ContextVar[Callable[[], None] | None] = ContextVar(
            "looplet_prepared_request_observer", default=None
        )

    def __call__(self) -> None:
        if self.previous is not None:
            self.previous()
        observer = self.observer.get()
        if observer is not None:
            observer()


class _ModelCallIdentity:
    def __init__(self) -> None:
        self._path: ContextVar[tuple[str, ...]] = ContextVar(
            "looplet_model_call_path", default=("loop",)
        )
        self._ordinals: dict[tuple[str, ...], int] = {}
        self._lock = Lock()

    @contextmanager
    def scope(self, scope: str, step_num: int | None) -> Iterator[None]:
        token = self._path.set((*self._path.get(), f"{scope}:{step_num}"))
        try:
            yield
        finally:
            self._path.reset(token)

    def next(self) -> str:
        path = self._path.get()
        with self._lock:
            ordinal = self._ordinals.get(path, 0)
            self._ordinals[path] = ordinal + 1
        return "/".join((*path, str(ordinal)))

    def reset(self) -> None:
        with self._lock:
            self._ordinals.clear()


class _RecordingBase:
    """Shared state for sync/async recording backends."""

    _unbound_conversation = object()

    def __init__(
        self,
        backend: Any,
        *,
        max_chars_per_call: int = 200_000,
        redact: Callable[[str], str] | None = None,
        redact_upstream: bool = True,
        attempt_directory: str | Path | None = None,
        blob_store: _TraceBlobStore | None = None,
        trace_stream: _TraceEventStream | None = None,
        compact_blobs: bool = False,
    ) -> None:
        self._backend = backend
        self._attempt_directory = Path(attempt_directory) if attempt_directory is not None else None
        self._max_chars = max_chars_per_call
        self._redact = redact
        # When True (default), ``redact`` is also applied to the prompt
        # and system_prompt BEFORE they are forwarded to the wrapped
        # backend - so secrets never leave the process, not just the
        # trace.  Set to False to record-only.
        self._redact_upstream = redact_upstream
        self._compact_blobs = compact_blobs
        if blob_store is not None:
            self._blob_store: _TraceBlobStore | None = blob_store
        elif self._attempt_directory is not None:
            if self._attempt_directory.name == "model-attempts":
                self._blob_store = _TraceBlobStore(
                    self._attempt_directory.parent / "blobs",
                    mirror_root=self._attempt_directory / "blobs",
                )
            else:
                self._blob_store = _TraceBlobStore(self._attempt_directory / "blobs")
        else:
            self._blob_store = None
        self._trace_stream = trace_stream
        self.calls: MutableSequence[LLMCall] = DiskBackedList(
            self._serialize_call_for_spool,
            self._deserialize_call_from_spool,
        )
        self._calls_lock = Lock()
        self._call_identity = _ModelCallIdentity()
        self._call_scope: ContextVar[str | None] = ContextVar("looplet_call_scope", default=None)
        self._scoped_step_num: ContextVar[int | None] = ContextVar(
            "looplet_scoped_step_num", default=None
        )
        self._model_call_context: ContextVar[dict[str, Any] | None] = ContextVar(
            "looplet_model_call_context", default=None
        )
        self._conversation_input: ContextVar[dict[str, Any] | None] = ContextVar(
            "looplet_recorded_conversation_input"
        )
        # Set by a TrajectoryRecorder hook so captured calls link back to
        # the step they happened in; optional.
        self.current_step_num: int | None = None

    def _serialize_call_for_spool(self, call: LLMCall) -> dict[str, Any]:
        raw = dict(vars(call))
        if self._blob_store is not None and not self._blob_store.blob_root.is_symlink():
            if isinstance(raw.get("tools"), list) and raw["tools"]:
                raw["_tools_blob_ref"] = self._blob_store.put_single(
                    raw.pop("tools"), "spool_call_tools"
                )
            if isinstance(raw.get("capture"), dict):
                raw["capture"] = self._blob_store.compact_capture(
                    raw["capture"],
                    slot_prefix="spool",
                    min_conv_msgs=5 if self._compact_blobs else 1_000_000_000,
                    min_provider_msgs=3,
                    compact_list_manifest=True,
                )
        return raw

    def _deserialize_call_from_spool(self, value: dict[str, Any]) -> LLMCall:
        restored = dict(value)
        if self._blob_store is not None and (
            "_tools_blob_ref" in restored or isinstance(restored.get("capture"), dict)
        ):
            skip_cap = _SKIP_SPOOL_REHYDRATE.get()
            roots = [self._blob_store.blob_root]
            if self._blob_store.mirror_root is not None:
                roots.append(self._blob_store.mirror_root)
            cache: dict[str, Any] = {}
            if "_tools_blob_ref" in restored:
                tref = restored.pop("_tools_blob_ref")
                memo_tools = self._blob_store._single_memos.get("spool_call_tools")
                if skip_cap and memo_tools is not None and memo_tools[1] == tref:
                    restored["tools"] = memo_tools[0]
                else:
                    restored["tools"] = _load_cas_blob(roots, tref, cache)
            if not skip_cap and isinstance(restored.get("capture"), dict):
                cap = dict(restored["capture"])
                if isinstance(cap.get("request"), dict):
                    cap["request"] = dict(cap["request"])
                    if isinstance(cap["request"].get("conversation_input"), dict):
                        ci = dict(cap["request"]["conversation_input"])
                        if isinstance(ci.get("conversation"), dict):
                            ci["conversation"] = dict(ci["conversation"])
                        cap["request"]["conversation_input"] = ci
                if isinstance(cap.get("provider_request"), dict):
                    cap["provider_request"] = dict(cap["provider_request"])
                _rehydrate_capture_blobs(roots, cap, cache)
                restored["capture"] = cap
        return LLMCall(**restored)

    def __getattr__(self, name: str) -> Any:
        return backend_attribute(self._backend, name)

    def for_backend(self, backend: Any) -> _RecordingBase:
        """Record a router-selected backend into this run's existing call stream."""
        if backend is self:
            return self
        asynchronous = any(
            inspect.iscoroutinefunction(getattr(backend, method, None))
            for method in ("generate", "generate_with_tools")
        )
        cls = AsyncRecordingLLMBackend if asynchronous else RecordingLLMBackend
        recorder = cls(
            backend,
            max_chars_per_call=self._max_chars,
            redact=self._redact,
            redact_upstream=self._redact_upstream,
            attempt_directory=self._attempt_directory,
            blob_store=self._blob_store,
            trace_stream=self._trace_stream,
            compact_blobs=self._compact_blobs,
        )
        recorder.calls = self.calls
        recorder._calls_lock = self._calls_lock
        recorder._call_identity = self._call_identity
        recorder.current_step_num = self.current_step_num
        recorder._call_scope = self._call_scope
        recorder._scoped_step_num = self._scoped_step_num
        recorder._model_call_context = self._model_call_context
        recorder._conversation_input = self._conversation_input
        return recorder

    def __setattr__(self, name: str, value: Any) -> None:
        if name in MUTABLE_CAPABILITIES and "_backend" in self.__dict__:
            setattr(self._backend, name, value)
        else:
            object.__setattr__(self, name, value)

    @contextmanager
    def _scope_calls(self, scope: str, *, step_num: int | None = None) -> Iterator[None]:
        token = self._call_scope.set(self._call_scope.get() or scope)
        outer_step = self._scoped_step_num.get()
        step_token = self._scoped_step_num.set(outer_step if outer_step is not None else step_num)
        try:
            with self._call_identity.scope(scope, step_num):
                nested_scope: Callable[..., Any] | None = getattr(
                    self._backend, "_scope_calls", None
                )
                if callable(nested_scope):
                    with nested_scope(scope, step_num=step_num):
                        yield
                else:
                    yield
        finally:
            self._scoped_step_num.reset(step_token)
            self._call_scope.reset(token)

    def _upstream(self, s: str) -> str:
        """Scrub a prompt before it is sent to the wrapped backend."""
        if self._redact is not None and self._redact_upstream:
            return self._redact(s)
        return s

    def set_model_turn_context(self, context: dict[str, Any]) -> None:
        self._model_call_context.set(json_snapshot(context))
        method = getattr(self._backend, "set_model_turn_context", None)
        if callable(method):
            method(context)

    def set_conversation_input(self, snapshot: dict[str, Any] | None) -> Any:
        return self._set_detached_conversation_input(json_snapshot(snapshot))

    def _set_detached_conversation_input(self, detached: dict[str, Any] | None) -> Any:
        method = getattr(self._backend, "set_conversation_input", None)
        if not callable(method):
            if detached is not None:
                raise TerminalLLMError(
                    "Backend lacks conversation input support",
                    termination_reason="unsupported_context",
                )
            self._conversation_input.set(None)
            return None
        if self._redact_upstream and self._redact is not None:
            detached = _redact_value(detached, self._redact, preserve_opaque=True)
        self._conversation_input.set(detached)
        fast = getattr(self._backend, "_set_detached_conversation_input", None)
        if callable(fast):
            return fast(detached)
        return method(json_snapshot(detached))

    def apply_context_compaction(self, snapshot: dict[str, Any]) -> Any:
        method = getattr(self._backend, "apply_context_compaction", None)
        if not callable(method):
            return False
        detached = json_snapshot(snapshot)
        if self._redact_upstream:
            detached = _redact_value(detached, self._redact, preserve_opaque=True)
        return method(detached)

    def _scrub(self, s: str, *, already_redacted: bool = False) -> str:
        out = self._redact(s) if (self._redact is not None and not already_redacted) else s
        return _truncate(out, self._max_chars)

    def _redact_native_response(self, value: Any) -> Any:
        return _redact_value(value, self._redact)

    def _ensure_blob_store(self, root: Path) -> _TraceBlobStore:
        if self._blob_store is not None:
            return self._blob_store.export_to(root / "blobs")
        return _TraceBlobStore(root / "blobs")

    def _write_attempt(self, attempt_id: str, kind: str, value: dict[str, Any]) -> dict[str, Any]:
        if self._trace_stream is not None:
            self._trace_stream.prepare_first_emit()
        pre = {
            "schema": "looplet.model-attempt.v1",
            "kind": kind,
            "attempt_id": attempt_id,
            **value,
        }
        if kind not in {"intent", "outcome"} and self._redact is not None:
            pre = _redact_model_record(json_snapshot(pre), self._redact)
        bstore = self._blob_store
        mirror = self._attempt_directory is not None
        if bstore is not None:
            if kind == "intent" and isinstance(pre.get("request"), dict):
                with bstore._lock:
                    pre["request"] = bstore.compact_request_unlocked(
                        pre["request"],
                        slot_prefix="attempt_intent",
                        min_msg_len=1,
                        mirror=mirror,
                    )
            elif kind.startswith("dispatch-") and isinstance(pre.get("provider_request"), dict):
                with bstore._lock:
                    pre["provider_request"] = bstore.compact_provider_request_unlocked(
                        pre["provider_request"],
                        slot_prefix="attempt_dispatch",
                        min_seq_len=1,
                        mirror=mirror,
                    )
            elif kind == "outcome" and isinstance(pre.get("capture"), dict):
                cap = pre["capture"]
                new_cap = dict(cap)
                if "request" in new_cap:
                    new_cap.pop("request", None)
                    new_cap["request_ref"] = "intent"
                dispatch_ref = value.get("_provider_request_ref")
                if isinstance(dispatch_ref, str) and "provider_request" in new_cap:
                    new_cap.pop("provider_request", None)
                    new_cap["provider_request_ref"] = dispatch_ref
                    pre.pop("_provider_request_ref", None)
                elif isinstance(new_cap.get("provider_request"), dict):
                    with bstore._lock:
                        new_cap["provider_request"] = bstore.compact_provider_request_unlocked(
                            new_cap["provider_request"],
                            slot_prefix="attempt_outcome",
                            min_seq_len=1,
                            mirror=mirror,
                        )
                pre["capture"] = new_cap
        pre.pop("_provider_request_ref", None)
        payload = json_snapshot(pre)
        if self._attempt_directory is not None:
            if bstore is not None:
                with bstore._lock:
                    root = bstore._ensure_dir_unlocked(self._attempt_directory)
                    policy_key = root / ".gitignore"
                    if policy_key not in bstore._ensured_dirs:
                        policy = _artifact_path(root, ".gitignore")
                        if not policy.exists():
                            _atomic_write(policy, "*\n", sync=False)
                        bstore._ensured_dirs.add(policy_key)
            else:
                root = _model_attempt_root(self._attempt_directory)
                root.mkdir(mode=0o700, parents=True, exist_ok=True)
                policy = _artifact_path(root, ".gitignore")
                if not policy.exists():
                    _atomic_write(policy, "*\n", sync=False)
            record = _artifact_path(root, f"{attempt_id}.{kind}.json")
            _atomic_write(
                record,
                json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":")),
                sync=(kind == "intent"),
            )
        return payload

    def _write_dispatch(self, attempt_id: str, number: int, request: Any) -> None:
        dispatch_key = f"dispatch-{number:04d}"
        payload = self._write_attempt(
            attempt_id,
            dispatch_key,
            {
                "provider_request": request,
                "scope": "backend_pre_dispatch_callback_not_provider_delivery_attestation",
            },
        )
        if self._trace_stream is not None:
            trace_preq = payload.get("provider_request")
            if self._blob_store is not None and isinstance(trace_preq, dict):
                with self._blob_store._lock:
                    trace_preq = self._blob_store.compact_provider_request_unlocked(
                        trace_preq,
                        slot_prefix="trace_dispatch",
                        min_seq_len=1,
                        mirror=False,
                        compact_list_manifest=True,
                    )
            self._trace_stream.emit(
                "llm_dispatch",
                {
                    "attempt_id": attempt_id,
                    "dispatch_key": dispatch_key,
                    "provider_request": trace_preq,
                    "scope": payload.get("scope"),
                },
            )

    def _begin_attempt(
        self,
        *,
        method: str,
        prompt: str,
        system_prompt: str,
        max_tokens: int,
        temperature: float | None,
        tools: list[dict[str, Any]] | None,
        options: dict[str, Any],
        request_id: str | None = None,
    ) -> str | None:
        if self._attempt_directory is None and self._trace_stream is None:
            return None
        attempt_id = _new_attempt_id()
        if options:
            options = {k: v for k, v in options.items() if k not in {"on_chunk", "on_tool_call"}}
        recorded_prompt = (
            prompt if self._redact_upstream or self._redact is None else self._redact(prompt)
        )
        recorded_system = (
            system_prompt
            if self._redact_upstream or self._redact is None
            else self._redact(system_prompt)
        )
        conv_snapshot = self._conversation_input.get(None)
        recorded_conv = (
            conv_snapshot
            if self._redact_upstream or self._redact is None
            else _redact_value(conv_snapshot, self._redact)
        )
        scoped_step = self._scoped_step_num.get()
        effective_step_num = scoped_step if scoped_step is not None else self.current_step_num
        payload = self._write_attempt(
            attempt_id,
            "intent",
            {
                "started_at": time.time(),
                "request_id": request_id,
                "execution": _redact_value(self._model_call_context.get(), self._redact),
                "scope": "logical_request_intent_not_provider_delivery_attestation",
                "request": {
                    "method": method,
                    "prompt": recorded_prompt,
                    "system_prompt": recorded_system,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "tools": _redact_value(tools, self._redact),
                    "options": _redact_value(options, self._redact),
                    "conversation_input": recorded_conv,
                },
            },
        )
        if self._trace_stream is not None:
            trace_req = payload.get("request")
            if self._blob_store is not None and isinstance(trace_req, dict):
                with self._blob_store._lock:
                    trace_req = self._blob_store.compact_request_unlocked(
                        trace_req,
                        slot_prefix="trace_intent",
                        min_msg_len=1,
                        mirror=False,
                        compact_list_manifest=True,
                    )
            self._trace_stream.emit(
                "llm_intent",
                {
                    "attempt_id": attempt_id,
                    "request_id": request_id,
                    "started_at": payload.get("started_at"),
                    "step_num": effective_step_num,
                    "call_scope": self._call_scope.get(),
                    "execution": payload.get("execution"),
                    "scope": payload.get("scope"),
                    "request": trace_req,
                },
                sync=False,
            )
        return attempt_id

    @contextmanager
    def _capture_dispatch(
        self,
        attempt_id: str | None,
        prepared_requests: list[Any],
        native_capture: _ModelRequestCapture | None = None,
        *,
        persist_prepared: bool = True,
    ) -> Iterator[_ModelRequestCapture]:
        conversation_input = self._conversation_input.get(self._unbound_conversation)
        if conversation_input is not self._unbound_conversation:
            fast_bind = getattr(self._backend, "_set_detached_conversation_input", None)
            if callable(fast_bind):
                fast_bind(conversation_input)
            else:
                bind_conversation = getattr(self._backend, "set_conversation_input", None)
                if callable(bind_conversation):
                    bind_conversation(json_snapshot(conversation_input))
        with _capture_model_request(native_capture) as captured:
            setter = getattr(self._backend, "set_request_attempt_callback", None)
            if not callable(setter):
                yield captured
                return

            def prepared() -> None:
                request = json_snapshot(getattr(self._backend, "last_request", None))
                prepared_requests.append(request)
                if persist_prepared and attempt_id is not None:
                    self._write_dispatch(attempt_id, len(prepared_requests), request)

            with _PreparedRequestCallbacks._lock:
                previous = getattr(self._backend, "request_attempt_callback", None)
                callbacks = (
                    previous
                    if isinstance(previous, _PreparedRequestCallbacks)
                    else _PreparedRequestCallbacks(previous)
                )
                if callbacks is not previous:
                    setter(callbacks)
                callbacks.active_scopes += 1
            token = callbacks.observer.set(prepared)
            try:
                yield captured
            finally:
                callbacks.observer.reset(token)
                with _PreparedRequestCallbacks._lock:
                    callbacks.active_scopes -= 1
                    if not callbacks.active_scopes:
                        setter(callbacks.previous)

    async def _capture_io(self, operation: Callable[[], Any]) -> Any:
        import asyncio

        if self._attempt_directory is None and self._trace_stream is None:
            return operation()
        pending = asyncio.get_running_loop().run_in_executor(
            None,
            copy_context().run,
            operation,
        )
        cancelled: asyncio.CancelledError | None = None
        while True:
            try:
                result = await asyncio.shield(pending)
                break
            except asyncio.CancelledError as failure:
                if cancelled is None:
                    cancelled = failure
            except Exception as failure:
                if cancelled is not None:
                    raise cancelled from failure
                raise
        if cancelled is not None:
            raise cancelled
        return result

    def _record(
        self,
        *,
        method: str,
        prompt: str,
        system_prompt: str,
        response: Any,
        temperature: float | None,
        max_tokens: int,
        tools: list[dict[str, Any]] | None,
        started_at: float,
        error: str | None = None,
        termination_reason: str | None = None,
        options: dict[str, Any] | None = None,
        attempt_id: str | None = None,
        failure: BaseException | None = None,
        prepared_requests: list[Any] | None = None,
        native_capture: _ModelRequestCapture | None = None,
        persist: bool = True,
        request_id: str | None = None,
    ) -> LLMCall:
        duration_ms = (time.time() - started_at) * 1000.0
        execution = self._model_call_context.get()
        self._model_call_context.set(None)
        if options:
            options = {k: v for k, v in options.items() if k not in {"on_chunk", "on_tool_call"}}
        if isinstance(response, str):
            stored_response: Any = self._scrub(response)
        elif isinstance(response, list):
            stored_response = self._redact_native_response(response)
        else:
            stored_response = response
        if native_capture is not None and (
            native_capture.provider_request is not None or native_capture.replay_source is not None
        ):
            provider_request = native_capture.provider_request
            provider_response = native_capture.provider_response
            stop_reason = native_capture.stop_reason
            usage = native_capture.usage or {}
        else:
            provider_request = prepared_requests[-1] if prepared_requests else None
            if not prepared_requests and (error is None or attempt_id is None):
                provider_request = getattr(self._backend, "last_request", None)
            provider_response = (
                getattr(self._backend, "last_response", None) if error is None else None
            )
            stop_reason = (
                getattr(self._backend, "last_stop_reason", None) if error is None else None
            )
            usage = getattr(self._backend, "last_usage", {}) if error is None else {}
        scoped_step = self._scoped_step_num.get()
        effective_step_num = scoped_step if scoped_step is not None else self.current_step_num
        redacted_prompt = (
            prompt if self._redact_upstream or self._redact is None else self._redact(prompt)
        )
        redacted_system = (
            system_prompt
            if self._redact_upstream or self._redact is None
            else self._redact(system_prompt)
        )
        conv_snapshot = self._conversation_input.get(None)
        redacted_conv = (
            conv_snapshot
            if self._redact_upstream or self._redact is None
            else _redact_value(conv_snapshot, self._redact)
        )
        redacted_tools = json_snapshot(_redact_value(tools, self._redact))
        redacted_options = _redact_value(options or {}, self._redact)
        redacted_response = (
            self._redact(response)
            if isinstance(response, str) and self._redact is not None
            else stored_response
            if isinstance(response, list)
            else _redact_value(response, self._redact)
        )
        redacted_error = (
            self._redact(error) if error is not None and self._redact is not None else error
        )
        redacted_replay_source = None
        if native_capture is not None and native_capture.replay_source is not None:
            raw_rs = json_snapshot(native_capture.replay_source)
            redacted_replay_source = _redact_value(raw_rs, self._redact)
            if isinstance(raw_rs, dict) and isinstance(redacted_replay_source, dict):
                for id_field in ("request_id", "attempt_id"):
                    if id_field in raw_rs:
                        redacted_replay_source[id_field] = raw_rs[id_field]
        detached_provider_req = (
            provider_request if prepared_requests else json_snapshot(provider_request)
        )
        call = LLMCall(
            index=len(self.calls),
            timestamp=started_at,
            duration_ms=duration_ms,
            method=method,
            prompt=_truncate(redacted_prompt, self._max_chars),
            system_prompt=_truncate(redacted_system, self._max_chars),
            response=(
                _truncate(redacted_response, self._max_chars)
                if isinstance(response, str)
                else stored_response
            ),
            temperature=temperature,
            max_tokens=max_tokens,
            tools=redacted_tools,
            step_num=effective_step_num,
            error=_truncate(redacted_error, self._max_chars)
            if redacted_error is not None
            else None,
            scope=self._call_scope.get(),
            capture={
                "schema": "looplet.model-call.v2" if execution else "looplet.model-call.v1",
                **({"request_id": request_id} if request_id is not None else {}),
                **(
                    {"replay_source": redacted_replay_source}
                    if redacted_replay_source is not None
                    else {}
                ),
                **(
                    {"execution": json_snapshot(_redact_value(execution, self._redact))}
                    if execution
                    else {}
                ),
                "request": {
                    "method": method,
                    "prompt": redacted_prompt,
                    "system_prompt": redacted_system,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "tools": redacted_tools,
                    "options": json_snapshot(redacted_options),
                    "conversation_input": redacted_conv,
                },
                "response": json_snapshot(redacted_response),
                "provider_request": _redact_value(detached_provider_req, self._redact),
                "provider_response": (
                    _redact_value(json_snapshot(provider_response), self._redact)
                    if (
                        error is None
                        or (
                            native_capture is not None
                            and native_capture.provider_response is not None
                        )
                    )
                    else None
                ),
                "stop_reason": (
                    json_snapshot(_redact_value(stop_reason, self._redact))
                    if (
                        error is None
                        or (native_capture is not None and native_capture.stop_reason is not None)
                    )
                    else None
                ),
                "usage": (
                    _redact_value(json_snapshot(usage), self._redact)
                    if (error is None or (native_capture is not None and bool(usage)))
                    else {}
                ),
                "error": redacted_error,
                **(
                    {
                        "terminal_error": {
                            "schema": "looplet.terminal-error.v1",
                            "termination_reason": json_snapshot(
                                _redact_value(termination_reason, self._redact)
                            ),
                        }
                    }
                    if termination_reason is not None
                    else {}
                ),
            },
        )
        if attempt_id is not None:
            assert call.capture is not None
            call.capture["attempt_id"] = attempt_id
        if persist:
            self._commit_call(call, attempt_id, failure)
        return call

    def _commit_call(
        self,
        call: LLMCall,
        attempt_id: str | None,
        failure: BaseException | None,
        prepared_requests: list[Any] | None = None,
    ) -> None:
        with self._calls_lock:
            call.index = len(self.calls)
            self.calls.append(call)
        if attempt_id is not None:
            try:
                for number, request in enumerate(prepared_requests or (), 1):
                    self._write_dispatch(attempt_id, number, request)
                slim_capture = (
                    {k: v for k, v in call.capture.items() if k != "request"}
                    | ({"request_ref": "intent"} if "request" in call.capture else {})
                    if isinstance(call.capture, dict)
                    else call.capture
                )
                outcome_payload = self._write_attempt(
                    attempt_id,
                    "outcome",
                    {
                        "capture": slim_capture,
                        "scope": "logical_outcome_and_backend_reported_provider_envelopes",
                        "response_complete": call.error is None,
                    },
                )
                if self._trace_stream is not None:
                    call_summary = call.to_dict()
                    call_summary.pop("capture", None)
                    if self._redact is not None and call_summary["metadata"]:
                        call_summary["metadata"] = _redact_value(
                            call_summary["metadata"], self._redact
                        )
                    trace_cap = outcome_payload.get("capture")
                    if self._blob_store is not None and isinstance(trace_cap, dict):
                        trace_cap = self._blob_store.compact_capture(
                            trace_cap,
                            slot_prefix="trace_outcome",
                            min_conv_msgs=1,
                            min_provider_msgs=1,
                            compact_list_manifest=True,
                        )
                    self._trace_stream.emit(
                        "llm_outcome",
                        {
                            "attempt_id": attempt_id,
                            "call": call_summary,
                            "capture": trace_cap,
                            "scope": outcome_payload.get("scope"),
                            "response_complete": call.error is None,
                        },
                    )
            except Exception as capture_failure:
                if failure is None:
                    raise
                failure.add_note(
                    f"Attempt outcome persistence failed: {type(capture_failure).__name__}: "
                    f"{capture_failure}"
                )

    def _compact_entry_for_disk(
        self, entry: dict[str, Any], bstore: _TraceBlobStore
    ) -> dict[str, Any]:
        cap = entry.get("capture")
        if not isinstance(cap, dict) or not cap:
            return entry
        compacted = bstore.compact_capture(
            cap,
            slot_prefix="manifest",
            min_conv_msgs=5 if self._compact_blobs else 1_000_000_000,
            min_provider_msgs=3,
        )
        if compacted is cap:
            return entry
        out = dict(entry)
        out["capture"] = compacted
        return out

    # ── disk IO ─────────────────────────────────────────────────

    def save(self, directory: str | Path, *, publish_descriptor: bool = True) -> Path:
        """Write captured calls as ``call_NN_prompt.txt`` / ``_response.txt``.

        Also writes ``manifest.jsonl`` with one :class:`LLMCall` summary
        per line. Returns the resolved directory path.
        """
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        if publish_descriptor:
            begin_artifact_write(root)
        _clear_call_artifacts(root)
        manifest = root / "manifest.jsonl"
        bstore = self._ensure_blob_store(root)
        tools_cache: tuple[Any, str] | None = None
        with _without_spool_rehydrate(), manifest.open("w", encoding="utf-8") as mf:
            for c in self.calls:
                idx = f"{c.index:02d}"
                tools_text: str | None = None
                if c.tools:
                    if tools_cache is not None and tools_cache[0] == c.tools:
                        tools_text = tools_cache[1]
                    else:
                        tools_text = json.dumps(c.tools, indent=2)
                        tools_cache = (c.tools, tools_text)
                (root / f"call_{idx}_prompt.txt").write_text(
                    _format_prompt_block(c, tools_json=tools_text), encoding="utf-8"
                )
                (root / f"call_{idx}_response.txt").write_text(
                    _format_response_block(c), encoding="utf-8"
                )
                entry = c.to_dict()
                if self._redact is not None and entry["metadata"]:
                    entry["metadata"] = _redact_value(entry["metadata"], self._redact)
                entry = self._compact_entry_for_disk(entry, bstore)
                mf.write(json.dumps(entry, default=str) + "\n")
        if publish_descriptor:
            write_artifact_descriptor(root, kind="provenance", components=("model_calls",))
        return root

    def reset(self) -> None:
        self.calls.clear()
        self._call_identity.reset()
        self.current_step_num = None
        self._scoped_step_num.set(None)
        self._conversation_input.set(None)
        if self._blob_store is not None:
            self._blob_store.reset()


def _format_prompt_block(call: LLMCall, *, tools_json: str | None = None) -> str:
    parts = [f"# call {call.index:02d} - method={call.method}"]
    if call.step_num is not None:
        parts.append(f"# step={call.step_num}")
    parts.append(
        f"# temperature={call.temperature} max_tokens={call.max_tokens} "
        f"tools={len(call.tools) if call.tools else 0}"
    )
    if call.system_prompt:
        parts.append("\n## SYSTEM PROMPT\n")
        parts.append(call.system_prompt)
    parts.append("\n## USER PROMPT\n")
    parts.append(call.prompt)
    if call.tools:
        parts.append("\n## TOOLS\n")
        parts.append(tools_json if tools_json is not None else json.dumps(call.tools, indent=2))
    return "\n".join(parts)


def _format_response_block(call: LLMCall) -> str:
    parts = [
        f"# call {call.index:02d} - duration={call.duration_ms:.1f}ms "
        f"error={'yes' if call.error else 'no'}",
    ]
    if call.error:
        parts.append(f"\n## ERROR\n{call.error}")
    if isinstance(call.response, str):
        parts.append("\n## RESPONSE\n")
        parts.append(call.response if call.response else "(empty)")
    elif isinstance(call.response, list):
        parts.append("\n## RESPONSE (content blocks)\n")
        parts.append(json.dumps(call.response, indent=2, default=str))
    else:
        parts.append("\n## RESPONSE (repr)\n")
        parts.append(repr(call.response))
    return "\n".join(parts)


class RecordingLLMBackend(_RecordingBase):
    """Wrap any :class:`LLMBackend` and capture every call.

    Example::

        from looplet.provenance import RecordingLLMBackend

        llm = RecordingLLMBackend(AnthropicBackend(api_key=...))
        for step in composable_loop(llm=llm, ...):
            ...
        llm.save("traces/run_1/")
        print(f"{len(llm.calls)} LLM calls captured")

    ``generate_with_tools`` is only surfaced when the wrapped backend
    provides it, so :class:`NativeToolBackend` detection via ``hasattr``
    keeps working unchanged.
    """

    def __init__(
        self,
        backend: Any,
        *,
        max_chars_per_call: int = 200_000,
        redact: Callable[[str], str] | None = None,
        redact_upstream: bool = True,
        attempt_directory: str | Path | None = None,
        blob_store: _TraceBlobStore | None = None,
        trace_stream: _TraceEventStream | None = None,
        compact_blobs: bool = False,
    ) -> None:
        super().__init__(
            backend,
            max_chars_per_call=max_chars_per_call,
            redact=redact,
            redact_upstream=redact_upstream,
            attempt_directory=attempt_directory,
            blob_store=blob_store,
            trace_stream=trace_stream,
            compact_blobs=compact_blobs,
        )
        if hasattr(backend, "generate_with_tools"):
            self.generate_with_tools = self._generate_with_tools_impl
        if hasattr(backend, "stream") and getattr(backend, "stream_in_loop", True):
            self.stream = self._stream_impl
            self.stream_in_loop = True

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        **options: Any,
    ) -> str:
        started = time.time()
        error: str | None = None
        failure: BaseException | None = None
        termination_reason: str | None = None
        response: str = ""
        upstream_prompt = self._upstream(prompt)
        upstream_system = self._upstream(system_prompt)
        request_id = self._call_identity.next()
        attempt_id = self._begin_attempt(
            method="generate",
            prompt=upstream_prompt,
            system_prompt=upstream_system,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=None,
            options=options,
            request_id=request_id,
        )
        prepared_requests: list[Any] = []
        native_capture = None
        try:
            with self._capture_dispatch(attempt_id, prepared_requests) as native_capture:
                response = invoke_backend(
                    self._backend.generate,
                    upstream_prompt,
                    {
                        **options,
                        "max_tokens": max_tokens,
                        "system_prompt": upstream_system,
                        "temperature": temperature,
                    },
                )
            return response
        except BaseException as exc:
            failure = exc
            error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, TerminalLLMError):
                termination_reason = exc.termination_reason
            raise
        finally:
            self._record(
                method="generate",
                prompt=upstream_prompt,
                system_prompt=upstream_system,
                response=response,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=None,
                started_at=started,
                error=error,
                termination_reason=termination_reason,
                options=options,
                attempt_id=attempt_id,
                failure=failure,
                prepared_requests=prepared_requests,
                native_capture=native_capture,
                request_id=request_id,
            )

    def _generate_with_tools_impl(
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        **options: Any,
    ) -> list[dict[str, Any]]:
        started = time.time()
        error: str | None = None
        failure: BaseException | None = None
        termination_reason: str | None = None
        response: list[dict[str, Any]] = []
        upstream_prompt = self._upstream(prompt)
        upstream_system = self._upstream(system_prompt)
        request_id = self._call_identity.next()
        attempt_id = self._begin_attempt(
            method="generate_with_tools",
            prompt=upstream_prompt,
            system_prompt=upstream_system,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            options=options,
            request_id=request_id,
        )
        prepared_requests: list[Any] = []
        native_capture = None
        try:
            with self._capture_dispatch(attempt_id, prepared_requests) as native_capture:
                response = invoke_backend(
                    self._backend.generate_with_tools,
                    upstream_prompt,
                    {
                        **options,
                        "tools": tools,
                        "max_tokens": max_tokens,
                        "system_prompt": upstream_system,
                        "temperature": temperature,
                    },
                )
            return response
        except BaseException as exc:
            failure = exc
            error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, TerminalLLMError):
                termination_reason = exc.termination_reason
            partial_blocks = getattr(exc, "_looplet_partial_blocks", None)
            if not response and isinstance(partial_blocks, list) and partial_blocks:
                response = partial_blocks
            raise
        finally:
            self._record(
                method="generate_with_tools",
                prompt=upstream_prompt,
                system_prompt=upstream_system,
                response=response,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
                started_at=started,
                error=error,
                termination_reason=termination_reason,
                options=options,
                attempt_id=attempt_id,
                failure=failure,
                prepared_requests=prepared_requests,
                native_capture=native_capture,
                request_id=request_id,
            )

    def _stream_impl(
        self,
        prompt: str,
        *,
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        **options: Any,
    ) -> Iterator[str]:
        started = time.time()
        error: str | None = None
        failure: BaseException | None = None
        termination_reason: str | None = None
        chunks: list[str] = []
        upstream_prompt = self._upstream(prompt)
        upstream_system = self._upstream(system_prompt)
        request_id = self._call_identity.next()
        attempt_id = self._begin_attempt(
            method="generate",
            prompt=upstream_prompt,
            system_prompt=upstream_system,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=None,
            options=options,
            request_id=request_id,
        )
        prepared_requests: list[Any] = []
        native_capture = _ModelRequestCapture()
        try:
            with self._capture_dispatch(attempt_id, prepared_requests, native_capture):
                stream_iter = invoke_backend(
                    self._backend.stream,
                    upstream_prompt,
                    {
                        **options,
                        "max_tokens": max_tokens,
                        "system_prompt": upstream_system,
                        "temperature": temperature,
                    },
                )
                iterator = iter(stream_iter)
            try:
                while True:
                    with self._capture_dispatch(attempt_id, prepared_requests, native_capture):
                        try:
                            chunk = next(iterator)
                        except StopIteration:
                            break
                    chunks.append(chunk)
                    yield chunk
            finally:
                with self._capture_dispatch(attempt_id, prepared_requests, native_capture):
                    close = getattr(stream_iter, "close", None)
                    if close is not None:
                        close()
        except BaseException as exc:
            failure = exc
            error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, TerminalLLMError):
                termination_reason = exc.termination_reason
            raise
        finally:
            self._record(
                method="generate",
                prompt=upstream_prompt,
                system_prompt=upstream_system,
                response="".join(chunks),
                temperature=temperature,
                max_tokens=max_tokens,
                tools=None,
                started_at=started,
                error=error,
                termination_reason=termination_reason,
                options=options,
                attempt_id=attempt_id,
                failure=failure,
                prepared_requests=prepared_requests,
                native_capture=native_capture,
                request_id=request_id,
            )


class AsyncRecordingLLMBackend(_RecordingBase):
    """Async counterpart to :class:`RecordingLLMBackend`."""

    def __init__(
        self,
        backend: Any,
        *,
        max_chars_per_call: int = 200_000,
        redact: Callable[[str], str] | None = None,
        redact_upstream: bool = True,
        attempt_directory: str | Path | None = None,
        blob_store: _TraceBlobStore | None = None,
        trace_stream: _TraceEventStream | None = None,
        compact_blobs: bool = False,
    ) -> None:
        super().__init__(
            backend,
            max_chars_per_call=max_chars_per_call,
            redact=redact,
            redact_upstream=redact_upstream,
            attempt_directory=attempt_directory,
            blob_store=blob_store,
            trace_stream=trace_stream,
            compact_blobs=compact_blobs,
        )
        if hasattr(backend, "generate_with_tools"):
            self.generate_with_tools = self._generate_with_tools_impl
        if hasattr(backend, "stream") and getattr(backend, "stream_in_loop", True):
            self.stream = self._stream_impl
            self.stream_in_loop = True

    async def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        **options: Any,
    ) -> str:
        import inspect

        started = time.time()
        error: str | None = None
        failure: BaseException | None = None
        termination_reason: str | None = None
        response: str = ""
        upstream_prompt = self._upstream(prompt)
        upstream_system = self._upstream(system_prompt)
        request_id = self._call_identity.next()
        attempt_id = await self._capture_io(
            lambda: self._begin_attempt(
                method="generate",
                prompt=upstream_prompt,
                system_prompt=upstream_system,
                max_tokens=max_tokens,
                temperature=temperature,
                tools=None,
                options=options,
                request_id=request_id,
            )
        )
        prepared_requests: list[Any] = []
        native_capture = None
        try:
            with self._capture_dispatch(
                attempt_id, prepared_requests, persist_prepared=False
            ) as native_capture:
                pending = invoke_backend(
                    self._backend.generate,
                    upstream_prompt,
                    {
                        **options,
                        "max_tokens": max_tokens,
                        "system_prompt": upstream_system,
                        "temperature": temperature,
                    },
                )
                response = await pending if inspect.isawaitable(pending) else pending
            return response
        except BaseException as exc:
            failure = exc
            error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, TerminalLLMError):
                termination_reason = exc.termination_reason
            raise
        finally:
            try:
                call = self._record(
                    method="generate",
                    prompt=upstream_prompt,
                    system_prompt=upstream_system,
                    response=response,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    tools=None,
                    started_at=started,
                    error=error,
                    termination_reason=termination_reason,
                    options=options,
                    attempt_id=attempt_id,
                    failure=failure,
                    prepared_requests=prepared_requests,
                    native_capture=native_capture,
                    persist=False,
                    request_id=request_id,
                )
                await self._capture_io(
                    lambda: self._commit_call(call, attempt_id, failure, prepared_requests)
                )
            finally:
                self._model_call_context.set(None)

    async def _generate_with_tools_impl(
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        **options: Any,
    ) -> list[dict[str, Any]]:
        import inspect

        started = time.time()
        error: str | None = None
        failure: BaseException | None = None
        termination_reason: str | None = None
        response: list[dict[str, Any]] = []
        upstream_prompt = self._upstream(prompt)
        upstream_system = self._upstream(system_prompt)
        request_id = self._call_identity.next()
        attempt_id = await self._capture_io(
            lambda: self._begin_attempt(
                method="generate_with_tools",
                prompt=upstream_prompt,
                system_prompt=upstream_system,
                max_tokens=max_tokens,
                temperature=temperature,
                tools=tools,
                options=options,
                request_id=request_id,
            )
        )
        prepared_requests: list[Any] = []
        native_capture = None
        try:
            with self._capture_dispatch(
                attempt_id, prepared_requests, persist_prepared=False
            ) as native_capture:
                pending = invoke_backend(
                    self._backend.generate_with_tools,
                    upstream_prompt,
                    {
                        **options,
                        "tools": tools,
                        "max_tokens": max_tokens,
                        "system_prompt": upstream_system,
                        "temperature": temperature,
                    },
                )
                response = await pending if inspect.isawaitable(pending) else pending
            return response
        except BaseException as exc:
            failure = exc
            partial_blocks = getattr(exc, "_looplet_partial_blocks", None)
            if not response and isinstance(partial_blocks, list) and partial_blocks:
                response = partial_blocks
            error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, TerminalLLMError):
                termination_reason = exc.termination_reason
            raise
        finally:
            try:
                call = self._record(
                    method="generate_with_tools",
                    prompt=upstream_prompt,
                    system_prompt=upstream_system,
                    response=response,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    tools=tools,
                    started_at=started,
                    error=error,
                    termination_reason=termination_reason,
                    options=options,
                    attempt_id=attempt_id,
                    failure=failure,
                    prepared_requests=prepared_requests,
                    native_capture=native_capture,
                    persist=False,
                    request_id=request_id,
                )
                await self._capture_io(
                    lambda: self._commit_call(call, attempt_id, failure, prepared_requests)
                )
            finally:
                self._model_call_context.set(None)

    async def _stream_impl(
        self,
        prompt: str,
        *,
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        **options: Any,
    ) -> Any:
        import inspect

        started = time.time()
        error: str | None = None
        failure: BaseException | None = None
        termination_reason: str | None = None
        chunks: list[str] = []
        upstream_prompt = self._upstream(prompt)
        upstream_system = self._upstream(system_prompt)
        request_id = self._call_identity.next()
        attempt_id = await self._capture_io(
            lambda: self._begin_attempt(
                method="generate",
                prompt=upstream_prompt,
                system_prompt=upstream_system,
                max_tokens=max_tokens,
                temperature=temperature,
                tools=None,
                options=options,
                request_id=request_id,
            )
        )
        prepared_requests: list[Any] = []
        native_capture = _ModelRequestCapture()
        try:
            with self._capture_dispatch(
                attempt_id, prepared_requests, native_capture, persist_prepared=False
            ):
                stream_out = invoke_backend(
                    self._backend.stream,
                    upstream_prompt,
                    {
                        **options,
                        "max_tokens": max_tokens,
                        "system_prompt": upstream_system,
                        "temperature": temperature,
                    },
                )
                if inspect.isawaitable(stream_out):
                    stream_out = await stream_out
                asynchronous = hasattr(stream_out, "__aiter__")
                iterator = aiter(stream_out) if asynchronous else iter(stream_out)
            try:
                while True:
                    with self._capture_dispatch(
                        attempt_id, prepared_requests, native_capture, persist_prepared=False
                    ):
                        try:
                            chunk = await anext(iterator) if asynchronous else next(iterator)
                        except (StopAsyncIteration, StopIteration):
                            break
                    chunks.append(chunk)
                    yield chunk
            finally:
                with self._capture_dispatch(
                    attempt_id, prepared_requests, native_capture, persist_prepared=False
                ):
                    close = getattr(stream_out, "aclose", None) or getattr(
                        stream_out, "close", None
                    )
                    if close is not None:
                        pending = close()
                        if inspect.isawaitable(pending):
                            await pending
        except BaseException as exc:
            failure = exc
            error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, TerminalLLMError):
                termination_reason = exc.termination_reason
            raise
        finally:
            try:
                call = self._record(
                    method="generate",
                    prompt=upstream_prompt,
                    system_prompt=upstream_system,
                    response="".join(chunks),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    tools=None,
                    started_at=started,
                    error=error,
                    termination_reason=termination_reason,
                    options=options,
                    attempt_id=attempt_id,
                    failure=failure,
                    prepared_requests=prepared_requests,
                    native_capture=native_capture,
                    persist=False,
                    request_id=request_id,
                )
                await self._capture_io(
                    lambda: self._commit_call(call, attempt_id, failure, prepared_requests)
                )
            finally:
                self._model_call_context.set(None)


# ── Trajectory provenance ───────────────────────────────────────────


@dataclass
class StepRecord:
    """One loop iteration, structured for trajectory storage."""

    step_num: int
    timestamp: float
    duration_ms: float
    pretty: str
    tool_call: dict[str, Any]
    tool_result: dict[str, Any]
    context_before: str = ""
    llm_call_indices: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_num": self.step_num,
            "timestamp": self.timestamp,
            "duration_ms": round(self.duration_ms, 2),
            "pretty": self.pretty,
            "tool_call": self.tool_call,
            "tool_result": self.tool_result,
            "context_before": self.context_before,
            "llm_call_indices": list(self.llm_call_indices),
            "metadata": dict(self.metadata),
        }


@dataclass
class Trajectory:
    """Complete record of one agent loop run."""

    run_id: str
    started_at: float
    ended_at: float | None = None
    task: dict[str, Any] = field(default_factory=dict)
    steps: MutableSequence[StepRecord] = field(default_factory=list)
    llm_calls: MutableSequence[LLMCall] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)
    termination_reason: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)
    session_log_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "task": self.task,
            "termination_reason": self.termination_reason,
            "session_log_text": self.session_log_text,
            "metadata": self.metadata,
            "step_count": len(self.steps),
            "llm_call_count": len(self.llm_calls),
            "spans": [s.to_dict() for s in self.spans],
            "steps": [s.to_dict() for s in self.steps],
            "llm_calls": [c.to_dict() for c in self.llm_calls],
        }


class TrajectoryRecorder:
    """Hook that captures a :class:`Trajectory` across one loop run.

    Install via the ``hooks=`` list on :func:`composable_loop`. Optionally
    pair with a :class:`RecordingLLMBackend` - the recorder will stamp
    ``current_step_num`` on it before each prompt so captured calls link
    back to the step they belonged to.

    Example::

        rec = TrajectoryRecorder()
        for step in composable_loop(llm=llm, hooks=[rec], ...):
            ...
        rec.save("traces/run_1/")
    """

    def __init__(
        self,
        *,
        recording_llm: _RecordingBase | None = None,
        capture_context: bool = True,
        tracer: Tracer | None = None,
        output_dir: str | Path | None = None,
        harness_snapshot: dict[str, Any] | None = None,
        redact: Callable[[str], str] | None = None,
        blob_store: _TraceBlobStore | None = None,
        trace_stream: _TraceEventStream | None = None,
        compact_blobs: bool = False,
    ) -> None:
        self.trajectory = Trajectory(
            run_id=uuid4().hex[:12],
            started_at=time.time(),
            steps=DiskBackedList(vars, lambda value: StepRecord(**value)),
        )
        self._recording_llm = recording_llm
        self._capture_context = capture_context
        self._tracer: Tracer | None = tracer if tracer is not None else Tracer()
        self._loop_span: Span | None = None
        self._pending_context: str = ""
        self._pending_llm_start: int = 0
        self._step_start_time: float = 0.0
        self._output_dir: Path | None = Path(output_dir) if output_dir is not None else None
        self._harness_snapshot = dict(harness_snapshot) if harness_snapshot is not None else None
        self._loop_ctx: Any = None
        self._harness_epochs: list[dict[str, Any]] = []
        self._last_epoch_key: tuple[Any, ...] | None = None
        self._last_exec_objs: dict[str, Any] = {}
        self._exec_revisions: dict[str, int] = {}
        self._last_tool_sigs: dict[str, tuple[Any, ...]] = {}
        # When set, every JSON document written to disk is redacted
        # through this callable. The recorder still captures the
        # un-redacted in-memory trajectory so callers that want raw
        # data can read ``self.trajectory`` directly; only the
        # on-disk artefact is scrubbed.
        self._redact = redact
        self._blob_store = blob_store
        self._trace_stream = trace_stream
        self._compact_blobs = compact_blobs
        if self._trace_stream is not None:
            self._trace_stream.set_run_id(self.trajectory.run_id)

    def _emit_step_trace_event(
        self, step_record: StepRecord, bstore: _TraceBlobStore | None
    ) -> None:
        if self._trace_stream is None:
            return
        step_payload = _redact_value(step_record.to_dict(), self._redact)
        if bstore is not None and isinstance(step_payload.get("tool_result"), dict):
            tr = dict(step_payload["tool_result"])
            if "data" in tr:
                large = bstore.put_large_data(tr["data"])
                if large is not None:
                    digest, nbytes, preview = large
                    tr.pop("data", None)
                    tr["data_blob_ref"] = digest
                    tr["data_bytes"] = nbytes
                    tr["data_preview"] = preview
                    step_payload = {**step_payload, "tool_result": tr}
        self._trace_stream.emit("step", step_payload)

    def _compact_step_dict_for_disk(
        self, step_dict: dict[str, Any], bstore: _TraceBlobStore
    ) -> dict[str, Any]:
        redacted = _redact_value(step_dict, self._redact)
        if not self._compact_blobs or not isinstance(redacted.get("tool_result"), dict):
            return redacted
        tr = redacted["tool_result"]
        if "data" not in tr:
            return redacted
        large = bstore.put_large_data(tr["data"])
        if large is None:
            return redacted
        digest, nbytes, preview = large
        new_tr = {k: v for k, v in tr.items() if k != "data"}
        new_tr["data_blob_ref"] = digest
        new_tr["data_bytes"] = nbytes
        new_tr["data_preview"] = preview
        return {**redacted, "tool_result": new_tr}

    # ── hook methods ────────────────────────────────────────────

    def bind(self, loop_ctx: Any) -> None:
        self._loop_ctx = loop_ctx

    def _record_harness_epoch(self, step_num: int | None) -> None:
        if self._loop_ctx is None:
            return
        config = getattr(self._loop_ctx, "config", None)
        tools = getattr(self._loop_ctx, "tools", None)
        if config is None or tools is None or not hasattr(tools, "tool_view"):
            return
        sys_prompt = str(getattr(config, "system_prompt", "") or "")
        sys_sha = hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()
        view = tools.tool_view()
        raw_specs = getattr(tools, "tool_specs", {}) or {}
        tool_origins = {
            name: spec.origin
            for name, spec in raw_specs.items()
            if getattr(spec, "origin", None) is not None
        }
        curr_exec_objs: dict[str, Any] = {}
        curr_tool_sigs: dict[str, tuple[Any, ...]] = {}
        for name, spec in raw_specs.items():
            exec_obj = getattr(spec, "execute", spec)
            curr_exec_objs[name] = exec_obj
            if name not in self._exec_revisions:
                self._exec_revisions[name] = 0
            elif self._last_exec_objs.get(name) is not exec_obj:
                self._exec_revisions[name] += 1
            schema_json = json.dumps(
                spec.to_api_schema() if hasattr(spec, "to_api_schema") else {},
                sort_keys=True,
                default=str,
            )
            curr_tool_sigs[name] = (
                getattr(spec, "origin", None),
                spec.spec_text() if hasattr(spec, "spec_text") else "",
                schema_json,
                self._exec_revisions[name],
            )
        for stale_name in list(self._exec_revisions):
            if stale_name not in curr_exec_objs:
                self._exec_revisions.pop(stale_name, None)
        epoch_key = (
            sys_sha,
            view.version,
            tuple(sorted(curr_tool_sigs.items())),
        )
        if epoch_key == self._last_epoch_key:
            self._last_exec_objs = curr_exec_objs
            return
        curr_tools = list(view.names)
        entry: dict[str, Any] = {
            "epoch": len(self._harness_epochs),
            "step_num": step_num if step_num is not None else 1,
            "system_prompt_sha256": sys_sha,
            "tool_view_version": view.version,
            "tools": curr_tools,
        }
        if tool_origins:
            entry["tool_origins"] = tool_origins
        if self._harness_epochs:
            prev_list = self._harness_epochs[-1]["tools"]
            prev_set = set(prev_list)
            curr_set = set(curr_tools)
            entry["added_tools"] = [name for name in curr_tools if name not in prev_set]
            entry["removed_tools"] = [name for name in prev_list if name not in curr_set]
            updated = [
                name
                for name in curr_tools
                if name in prev_set and self._last_tool_sigs.get(name) != curr_tool_sigs.get(name)
            ]
            if updated:
                entry["updated_tools"] = updated
        self._harness_epochs.append(entry)
        self._last_epoch_key = epoch_key
        self._last_exec_objs = curr_exec_objs
        self._last_tool_sigs = curr_tool_sigs
        if self._trace_stream is not None:
            self._trace_stream.emit("harness_epoch", _redact_value(dict(entry), self._redact))

    def pre_loop(self, state: Any, session_log: Any, context: Any) -> None:
        if self._loop_span is None and self._tracer is not None:
            self._loop_span = self._tracer.start_span("loop.run")
        # Capture the task from state so trajectory.json includes it
        # for round-tripping via EvalContext.from_trajectory_dir().
        task = getattr(state, "task", None)
        if task is not None and isinstance(task, dict):
            self.trajectory.task = dict(task)
        if self._trace_stream is not None:
            self._trace_stream.set_run_id(self.trajectory.run_id)
            self._trace_stream.emit(
                "run_start",
                _redact_value(
                    {
                        "run_id": self.trajectory.run_id,
                        "started_at": self.trajectory.started_at,
                        "task": dict(self.trajectory.task),
                        "metadata": dict(self.trajectory.metadata),
                        "harness_snapshot": (
                            dict(self._harness_snapshot)
                            if self._harness_snapshot is not None
                            else None
                        ),
                    },
                    self._redact,
                ),
            )

    def pre_prompt(
        self,
        state: Any,
        session_log: Any,
        context: Any,
        step_num: int,
    ) -> str | None:
        if self._recording_llm is not None:
            self._recording_llm.current_step_num = step_num
        if self._capture_context and context is not None:
            # ``context`` is whatever the domain's briefing builder returns;
            # stringify defensively so we never raise from a hook.
            try:
                self._pending_context = str(context)
            except Exception:  # pragma: no cover - defensive
                self._pending_context = ""
        self._pending_llm_start = (
            len(self._recording_llm.calls) if self._recording_llm is not None else 0
        )
        self._step_start_time = time.time()
        return None

    def post_dispatch(
        self,
        state: Any,
        session_log: Any,
        tool_call: Any,
        tool_result: Any,
        step_num: int,
    ) -> str | None:
        from looplet._backend_contract import json_snapshot

        duration_ms = (time.time() - self._step_start_time) * 1000.0
        pretty = ""
        if state is not None and hasattr(state, "steps") and state.steps:
            last = state.steps[-1]
            if hasattr(last, "pretty"):
                pretty = last.pretty()
        llm_indices: list[int] = []
        if self._recording_llm is not None:
            with _without_spool_rehydrate():
                llm_indices = [
                    call.index
                    for call in self._recording_llm.calls[self._pending_llm_start :]
                    if call.scope is None or call.step_num in (None, step_num)
                ]
        tc_dict = (
            tool_call.to_dict()
            if hasattr(tool_call, "to_dict")
            else {
                "tool": getattr(tool_call, "tool", "?"),
                "args": getattr(tool_call, "args", {}),
            }
        )
        tr_dict = (
            tool_result.to_full_dict()
            if hasattr(tool_result, "to_full_dict")
            else tool_result.to_dict()
            if hasattr(tool_result, "to_dict")
            else {
                "tool": getattr(tool_result, "tool", "?"),
                "error": getattr(tool_result, "error", None),
            }
        )
        record = StepRecord(
            step_num=step_num,
            timestamp=self._step_start_time,
            duration_ms=duration_ms,
            pretty=pretty,
            tool_call=json_snapshot(tc_dict),
            tool_result=json_snapshot(tr_dict),
            context_before=self._pending_context,
            llm_call_indices=llm_indices,
        )
        self.trajectory.steps.append(record)
        self._emit_step_trace_event(record, self._blob_store)
        self._pending_context = ""
        return None

    def on_event(self, payload: Any) -> None:
        from looplet.events import LifecycleEvent  # noqa: PLC0415

        event = getattr(payload, "event", None)
        if event == LifecycleEvent.PRE_LLM_CALL:
            extra = getattr(payload, "extra", None)
            if isinstance(extra, dict) and "subagent_id" in extra:
                return
            self._record_harness_epoch(getattr(payload, "step_num", None))
            return
        if event == LifecycleEvent.POST_COMPACT:
            if self._trace_stream is not None:
                extra = getattr(payload, "extra", None)
                self._trace_stream.emit(
                    "compaction",
                    _redact_value(
                        {
                            "step_num": getattr(payload, "step_num", None),
                            "extra": dict(extra) if isinstance(extra, dict) else {},
                        },
                        self._redact,
                    ),
                )
            return
        if event == LifecycleEvent.SUBAGENT_STOP:
            extra = getattr(payload, "extra", None)
            extra_dict = dict(extra) if isinstance(extra, dict) else {}
            subagents = self.trajectory.metadata.setdefault("subagents", [])
            if isinstance(subagents, list):
                subagents.append(
                    {
                        "subagent_id": getattr(payload, "subagent_id", None)
                        or extra_dict.get("subagent_id"),
                        "parent_id": extra_dict.get("parent_id"),
                        "termination_reason": getattr(payload, "termination_reason", None),
                        "step_count": extra_dict.get("step_count", 0),
                        "llm_calls": extra_dict.get("llm_calls", 0),
                        "recovered": extra_dict.get("recovered", False),
                    }
                )

    def on_loop_end(self, state: Any, session_log: Any, context: Any, llm: Any) -> int:
        from looplet._backend_contract import json_snapshot

        self.trajectory.ended_at = time.time()
        if session_log is not None and hasattr(session_log, "render"):
            try:
                self.trajectory.session_log_text = str(session_log.render() or "")
            except Exception:  # noqa: BLE001
                logger.warning("Failed to render session log for trajectory", exc_info=True)
        if self._harness_snapshot is not None:
            self.trajectory.metadata["harness_snapshot"] = dict(self._harness_snapshot)
        if self._recording_llm is not None:
            if isinstance(self._recording_llm.calls, DiskBackedList):
                self.trajectory.llm_calls = self._recording_llm.calls.clone()
            else:
                self.trajectory.llm_calls = DiskBackedList(
                    vars, lambda value: LLMCall(**value), self._recording_llm.calls
                )
        if self._tracer is not None and self._loop_span is not None:
            self._tracer.end_span(self._loop_span)
            self.trajectory.spans = list(self._tracer.root_spans)
        # Refresh tool_call/tool_result ``metadata`` on already-captured
        # StepRecords from the live ``state.steps`` objects. Hooks that
        # run *after* TrajectoryRecorder in the post_dispatch chain can
        # mutate ``tool_call.metadata`` / ``tool_result.metadata`` (which
        # the docstrings advertise as the documented annotation point);
        # without this sweep, those mutations are silently lost when the
        # recorder snapshotted via ``to_dict()`` before the tagger ran.
        if state is not None and hasattr(state, "steps"):
            live_steps = iter(state.steps)
            live = next(live_steps, None)
            for index, sr in enumerate(self.trajectory.steps):
                while live is not None and getattr(live, "number", 0) < sr.step_num:
                    live = next(live_steps, None)
                if live is None or getattr(live, "number", None) != sr.step_num:
                    continue
                live_tc = getattr(live, "tool_call", None)
                live_tr = getattr(live, "tool_result", None)
                live_tc_meta = getattr(live_tc, "metadata", None) if live_tc is not None else None
                live_tr_meta = getattr(live_tr, "metadata", None) if live_tr is not None else None
                live_step_meta = getattr(live, "metadata", None)
                if live_tc_meta:
                    sr.tool_call["metadata"] = json_snapshot(live_tc_meta)
                if live_tr_meta:
                    sr.tool_result["metadata"] = json_snapshot(live_tr_meta)
                if live_step_meta:
                    sr.metadata = json_snapshot(live_step_meta)
                self.trajectory.steps[index] = sr
        # Sweep ``state.steps`` for any Step that was yielded but not
        # routed through ``post_dispatch`` - notably the ``done`` step,
        # which the loop handles on its own termination path.
        captured_nums = {record.step_num for record in self.trajectory.steps}
        newly_captured: list[StepRecord] = []
        if state is not None and hasattr(state, "steps"):
            for st in state.steps:
                num = getattr(st, "number", None)
                if num is None or num in captured_nums:
                    continue
                tc = getattr(st, "tool_call", None)
                tr = getattr(st, "tool_result", None)
                tc_dict = tc.to_dict() if tc is not None and hasattr(tc, "to_dict") else {}
                tr_dict = (
                    tr.to_full_dict()
                    if tr is not None and hasattr(tr, "to_full_dict")
                    else tr.to_dict()
                    if tr is not None and hasattr(tr, "to_dict")
                    else {}
                )
                pretty = st.pretty() if hasattr(st, "pretty") else ""
                llm_indices = []
                if self._recording_llm is not None:
                    call_id = getattr(tc, "call_id", None)
                    with _without_spool_rehydrate():
                        for call in self._recording_llm.calls:
                            native_match = (
                                call_id
                                and isinstance(call.response, list)
                                and any(
                                    isinstance(block, dict) and block.get("id") == call_id
                                    for block in call.response
                                )
                            )
                            if call.step_num == num or native_match:
                                llm_indices.append(call.index)
                        if not llm_indices and st is state.steps[-1]:
                            llm_indices = [
                                call.index
                                for call in self._recording_llm.calls[self._pending_llm_start :]
                                if call.scope is None or call.step_num in (None, num)
                            ]
                terminal_sr = StepRecord(
                    step_num=num,
                    timestamp=0.0,
                    duration_ms=0.0,
                    pretty=pretty,
                    tool_call=json_snapshot(tc_dict),
                    tool_result=json_snapshot(tr_dict),
                    context_before="",
                    llm_call_indices=llm_indices,
                    metadata=json_snapshot(getattr(st, "metadata", {}) or {}),
                )
                self.trajectory.steps.append(terminal_sr)
                newly_captured.append(terminal_sr)
        if any(
            previous.step_num > current.step_num
            for previous, current in pairwise(self.trajectory.steps)
        ):
            if isinstance(self.trajectory.steps, DiskBackedList):
                self.trajectory.steps.sort(key=lambda step: step.step_num)
            else:
                self.trajectory.steps[:] = sorted(
                    self.trajectory.steps, key=lambda step: step.step_num
                )
        for terminal_sr in newly_captured:
            self._emit_step_trace_event(terminal_sr, self._blob_store)
        # The loop records the authoritative reason before on_loop_end,
        # including custom primary/secondary terminal sentinels. Keep the
        # old inference only for callers that invoke this hook manually.
        state_stop_reason = getattr(state, "_stop_reason", None) if state is not None else None
        if state_stop_reason:
            self.trajectory.termination_reason = str(state_stop_reason)
        elif self.trajectory.steps:
            last_tool = self.trajectory.steps[-1].tool_call.get("tool", "")
            if last_tool == "done":
                self.trajectory.termination_reason = "done"
            elif self.trajectory.steps[-1].tool_result.get("error"):
                self.trajectory.termination_reason = "error"
            else:
                self.trajectory.termination_reason = "max_steps_or_stop"
        else:
            self.trajectory.termination_reason = "no_steps"

        if state is not None:
            run_stats = getattr(state, "_looplet_run_stats", {})
            if isinstance(run_stats, dict):
                self.trajectory.metadata["run_stats"] = json_snapshot(run_stats)
            for key in ("run_status", "run_phase"):
                value = getattr(state, key, None)
                if value is not None:
                    self.trajectory.metadata[key] = getattr(value, "value", str(value))
            self.trajectory.metadata["termination_reason"] = self.trajectory.termination_reason
            for key in (
                "run_envelope",
                "policy_decisions",
                "looplet_assistant_turns",
                "usage_total",
                "replay",
                "replay_policy_override",
                "harness_reloads",
            ):
                value = getattr(state, key, None)
                if value is None:
                    state_metadata = getattr(state, "metadata", None)
                    if isinstance(state_metadata, dict):
                        value = state_metadata.get(key)
                if value is not None:
                    if hasattr(value, "to_dict"):
                        value = value.to_dict()
                    self.trajectory.metadata[key] = json_snapshot(value)
        if len(self._harness_epochs) > 1:
            self.trajectory.metadata["harness_epochs"] = json_snapshot(self._harness_epochs)

        if self._trace_stream is not None:
            for sp in self.trajectory.spans:
                self._trace_stream.emit("span", _redact_value(sp.to_dict(), self._redact))
            self._trace_stream.emit(
                "run_end",
                _redact_value(
                    {
                        "ended_at": self.trajectory.ended_at,
                        "termination_reason": self.trajectory.termination_reason,
                        "step_count": len(self.trajectory.steps),
                        "llm_call_count": len(self.trajectory.llm_calls),
                        "session_log_text": self.trajectory.session_log_text,
                        "metadata": dict(self.trajectory.metadata),
                    },
                    self._redact,
                ),
            )

        # Auto-save when output_dir was specified at construction time.
        if self._output_dir is not None:
            self.save(self._output_dir)

        return 0

    # ── summary ─────────────────────────────────────────────────

    def summary(self) -> str:
        """One-line human-readable summary of the run.

        Example output::

            5 steps, 2 failed, done, 12.3s

        Call after the loop finishes (or mid-run for progress).
        """
        t = self.trajectory
        n = len(t.steps)
        fails = sum(1 for s in t.steps if s.tool_result.get("error"))
        elapsed = (t.ended_at - t.started_at) if t.ended_at else 0
        parts = [f"{n} steps"]
        if fails:
            parts.append(f"{fails} failed")
        parts.append(f"{t.termination_reason or 'running'}")
        if elapsed > 0:
            parts.append(f"{elapsed:.1f}s")
        return ", ".join(parts)

    # ── disk IO ─────────────────────────────────────────────────

    def _ensure_blob_store(self, root: Path) -> _TraceBlobStore:
        if self._blob_store is not None:
            return self._blob_store.export_to(root / "blobs")
        if self._recording_llm is not None:
            return self._recording_llm._ensure_blob_store(root)
        return _TraceBlobStore(root / "blobs")

    def save(self, directory: str | Path, *, publish_descriptor: bool = True) -> Path:
        """Write ``trajectory.json`` + per-step files + (optional) LLM calls.

        Layout::

            <dir>/
              trajectory.json         # full trajectory as one JSON doc
              steps/step_00.json      # per-step records for easy diffing
              steps/step_01.json
              ...
              call_00_prompt.txt      # if recording_llm was attached
              call_00_response.txt
              manifest.jsonl
        """
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        if publish_descriptor:
            begin_artifact_write(root)
        _clear_call_artifacts(root)
        bstore = self._ensure_blob_store(root)
        trajectory = self.trajectory
        fields = {
            "run_id": trajectory.run_id,
            "started_at": trajectory.started_at,
            "ended_at": trajectory.ended_at,
            "task": trajectory.task,
            "termination_reason": trajectory.termination_reason,
            "session_log_text": trajectory.session_log_text,
            "metadata": trajectory.metadata,
            "step_count": len(trajectory.steps),
            "llm_call_count": len(trajectory.llm_calls),
            "spans": [s.to_dict() for s in trajectory.spans],
        }
        shared_redactor = (
            self._recording_llm is not None and self._recording_llm._redact is self._redact
        )
        steps_dir = root / "steps"
        steps_dir.mkdir(exist_ok=True)
        for path in steps_dir.iterdir():
            if path.is_file() and _STEP_ARTIFACT.fullmatch(path.name):
                path.unlink()
        with (
            _without_spool_rehydrate(),
            (root / "trajectory.json").open("w", encoding="utf-8") as stream,
        ):
            stream.write("{")
            for name, value in fields.items():
                stream.write(json.dumps(name) + ": " + _recorded_json(value, self._redact) + ",\n")
            for name, records in (("steps", trajectory.steps), ("llm_calls", trajectory.llm_calls)):
                stream.write(json.dumps(name) + ": [")
                for index, record in enumerate(records):
                    if index:
                        stream.write(",\n")
                    if name == "llm_calls":
                        entry = record.to_dict()
                        if shared_redactor:
                            if self._redact is not None and entry["metadata"]:
                                entry["metadata"] = _redact_value(entry["metadata"], self._redact)
                            target_entry = entry
                        else:
                            target_entry = (
                                _redact_model_record(entry, self._redact)
                                if self._redact is not None
                                else entry
                            )
                        cap = target_entry.get("capture")
                        if isinstance(cap, dict) and cap:
                            compacted_cap = bstore.compact_capture(
                                cap,
                                slot_prefix="traj",
                                min_conv_msgs=5 if self._compact_blobs else 1_000_000_000,
                                min_provider_msgs=3,
                            )
                            if compacted_cap is not cap:
                                target_entry = {**target_entry, "capture": compacted_cap}
                        stream.write(json.dumps(target_entry, default=str))
                    else:
                        compacted_step = self._compact_step_dict_for_disk(record.to_dict(), bstore)
                        step_text = json.dumps(compacted_step, indent=2, default=str)
                        stream.write(step_text)
                        (steps_dir / f"step_{record.step_num:02d}.json").write_text(
                            step_text,
                            encoding="utf-8",
                        )
                stream.write("],\n" if name == "steps" else "]\n")
            stream.write("}\n")
        if self._recording_llm is not None:
            self._recording_llm.save(root, publish_descriptor=False)
        components = ["trajectory"]
        if self._recording_llm is not None:
            components.append("model_calls")
        if publish_descriptor:
            write_artifact_descriptor(root, kind="provenance", components=components)
        return root


# ── Unified sink ────────────────────────────────────────────────────


class ProvenanceSink:
    """3-line facade: wrap the LLM, add the hook, flush on exit.

    Omitting ``dir`` selects a unique path under ``.looplet/traces``.
    Existing evidence requires ``overwrite=True``. Repeated flushes of one
    run remain supported. Automatic paths change after ``reset()``.

    Example::

        sink = ProvenanceSink(dir="traces/run_1/")
        llm = sink.wrap_llm(AnthropicBackend(...))
        for step in composable_loop(llm=llm, hooks=[sink.trajectory_hook()], ...):
            ...
        sink.flush()

    With ``redact``, prompt strings are scrubbed before the provider call
    as well as in saved evidence. Use ``redact_upstream=False`` only when
    the provider may receive the original input and scrubbing is record-only.

    The sink is safe to reuse across runs - call :meth:`reset` between
    them, or construct a fresh sink per run (cheaper and clearer).
    ``metadata`` is copied into the trajectory when its hook is created.
    :meth:`wrap_llm` and :meth:`trajectory_hook` may be called in either
    order before execution.
    """

    def __init__(
        self,
        dir: str | Path | None = None,
        *,
        overwrite: bool = False,
        max_chars_per_call: int = 200_000,
        redact: Callable[[str], str] | None = None,
        redact_upstream: bool = True,
        capture_context: bool = True,
        metadata: dict[str, Any] | None = None,
        compact_blobs: bool = False,
    ) -> None:
        self._automatic_dir = dir is None
        self._dir = Path(dir) if dir is not None else Path(".looplet/traces") / uuid4().hex
        self._overwrite = overwrite
        self._flushed = False
        self._owns_attempts = False
        self._owns_trace_stream = False
        self._cleared_overwrite = False
        self._check_directory()
        self._max_chars = max_chars_per_call
        self._redact = redact
        self._redact_upstream = redact_upstream
        self._capture_context = capture_context
        self._compact_blobs = compact_blobs
        self._metadata = dict(metadata or {})
        self._blob_store = _TraceBlobStore(
            self._dir / "blobs",
            mirror_root=self._dir / "model-attempts" / "blobs",
            trace_root=self._dir,
        )
        self._trace_stream = _TraceEventStream(
            self._dir,
            on_first_emit=self._on_first_stream_emit,
        )
        self._recording_llm: _RecordingBase | None = None
        self._hook: TrajectoryRecorder | None = None

    def _on_first_stream_emit(self) -> None:
        self._check_directory()
        self._prepare_overwrite_if_needed()
        self._owns_trace_stream = True
        self._owns_attempts = True

    def _check_directory(self) -> None:
        if self._overwrite or self._flushed or not self._dir.is_dir():
            return
        if any(
            path.name in {"trajectory.json", "manifest.jsonl"}
            or (path.name == "trace.jsonl" and not self._owns_trace_stream)
            or _CALL_ARTIFACT.fullmatch(path.name)
            or (
                path.name == "model-attempts"
                and not self._owns_attempts
                and any(path.glob("*.intent.json"))
            )
            for path in self._dir.iterdir()
        ):
            raise FileExistsError(
                f"Trace already exists in {self._dir}. Use a new directory, "
                "omit dir for a unique path, or set overwrite=True to replace it."
            )

    def _prepare_overwrite_if_needed(self) -> None:
        if self._overwrite and not self._cleared_overwrite:
            _clear_model_attempts(self._dir / "model-attempts")
            _clear_trace_blobs_and_stream(self._dir)
            self._blob_store.reset(
                self._dir / "blobs",
                mirror_root=self._dir / "model-attempts" / "blobs",
                trace_root=self._dir,
            )
            self._cleared_overwrite = True

    def wrap_llm(self, backend: Any, *, async_: bool | None = None) -> Any:
        """Wrap ``backend`` in a recording backend and stash a reference.

        A previously created trajectory hook is bound to this wrapper.
        Pass ``async_=True`` to force the async variant; otherwise the
        sink inspects both generation methods. A coroutine function on
        either method selects the async wrapper, including mixed backends.
        """
        import inspect

        if async_ is None:
            async_ = any(
                inspect.iscoroutinefunction(getattr(backend, method, None))
                for method in ("generate", "generate_with_tools")
            )
        cls: type[_RecordingBase] = AsyncRecordingLLMBackend if async_ else RecordingLLMBackend
        self._prepare_overwrite_if_needed()
        if self._overwrite:
            self._owns_attempts = True
            self._owns_trace_stream = True
        self._recording_llm = cls(
            backend,
            max_chars_per_call=self._max_chars,
            redact=self._redact,
            redact_upstream=self._redact_upstream,
            attempt_directory=self._dir / "model-attempts",
            blob_store=self._blob_store,
            trace_stream=self._trace_stream,
            compact_blobs=self._compact_blobs,
        )
        if self._hook is not None:
            self._hook._recording_llm = self._recording_llm
        return self._recording_llm

    def trajectory_hook(self) -> TrajectoryRecorder:
        """Create (or return the cached) :class:`TrajectoryRecorder`."""
        if self._hook is None:
            self._prepare_overwrite_if_needed()
            if self._overwrite:
                self._owns_trace_stream = True
            self._hook = TrajectoryRecorder(
                recording_llm=self._recording_llm,
                capture_context=self._capture_context,
                redact=self._redact,
                blob_store=self._blob_store,
                trace_stream=self._trace_stream,
                compact_blobs=self._compact_blobs,
            )
            self._hook.trajectory.metadata.update(self._metadata)
        return self._hook

    def flush(self) -> Path:
        """Write everything to disk and return the directory path."""
        self._check_directory()
        self._prepare_overwrite_if_needed()
        if self._hook is not None:
            output = self._hook.save(self._dir)
        elif self._recording_llm is not None:
            output = self._recording_llm.save(self._dir)
        else:
            self._dir.mkdir(parents=True, exist_ok=True)
            output = self._dir
        self._flushed = True
        return output

    async def flush_async(self) -> Path:
        """Flush provenance artifacts on a worker thread without blocking the event loop."""
        from looplet.checkpoint import _run_persistence

        return await _run_persistence(self.flush)

    def reset(self) -> None:
        if self._recording_llm is not None:
            self._recording_llm.reset()
        self._hook = None
        self._flushed = False
        self._owns_attempts = False
        self._owns_trace_stream = False
        self._cleared_overwrite = False
        if self._automatic_dir:
            self._dir = Path(".looplet/traces") / uuid4().hex
            self._blob_store.reset(
                self._dir / "blobs",
                mirror_root=self._dir / "model-attempts" / "blobs",
                trace_root=self._dir,
            )
            self._trace_stream.reset(self._dir)
            if self._recording_llm is not None:
                self._recording_llm._attempt_directory = self._dir / "model-attempts"
        else:
            self._blob_store.reset(
                self._dir / "blobs",
                mirror_root=self._dir / "model-attempts" / "blobs",
                trace_root=self._dir,
            )
            self._trace_stream.reset(self._dir)


# ── Replay ──────────────────────────────────────────────────────────


class _ReplayLLMBackend:
    """Internal LLM backend that selects captured responses by request identity.

    Used by :func:`replay_loop`. Not exported in ``__init__.__all__`` -
    most users should call :func:`replay_loop` instead. Surface it via
    ``from looplet.provenance import _ReplayLLMBackend`` if you need
    low-level control.

    Exhaustion and protocol mismatches raise :class:`TerminalLLMError`.
    Recorded ordinary failures raise :class:`RuntimeError`.
    Public replay loops record these failures instead of raising them.
    """

    def __init__(self, calls: list[dict[str, Any]], *, source_trace: str | None = None) -> None:
        self._calls = calls
        self._source_trace = source_trace
        self._index = 0
        self._call_identity = _ModelCallIdentity()
        self._calls_by_id = (
            {call["request_id"]: call for call in calls}
            if all("request_id" in call for call in calls)
            else None
        )
        self._lock = Lock()
        # Surface ``generate_with_tools`` only if any recorded call used
        # it - keeps ``hasattr`` detection honest for the loop.
        if any(c.get("method") == "generate_with_tools" for c in calls):
            self.generate_with_tools = self._generate_with_tools_impl

    def _scope_calls(self, scope: str, *, step_num: int | None = None) -> Any:
        return self._call_identity.scope(scope, step_num)

    def _next(self, expected_method: str) -> dict[str, Any]:
        with self._lock:
            return self._next_call(expected_method)

    def _next_call(self, expected_method: str) -> dict[str, Any]:
        if self._index >= len(self._calls):
            raise TerminalLLMError(
                f"replay exhausted: loop asked for call #{self._index + 1} "
                f"but only {len(self._calls)} were recorded. Reduce the "
                f"loop's max_steps or re-record the trace.",
                termination_reason="replay_exhausted",
            )
        if self._calls_by_id is None:
            call = self._calls[self._index]
        else:
            request_id = self._call_identity.next()
            call = self._calls_by_id.pop(request_id, None)
            if call is None:
                raise TerminalLLMError(
                    f"replay has no recorded request for identity {request_id!r}",
                    termination_reason="replay_exhausted",
                )
        if call.get("method") != expected_method:
            raise TerminalLLMError(
                f"replay mismatch at call #{self._index}: recorded "
                f"method={call.get('method')!r} but loop called "
                f"{expected_method!r}. Your tool registry or hooks may "
                f"have diverged from the recorded run.",
                termination_reason="llm_error",
            )
        self._index += 1
        self.last_stop_reason = call.get("stop_reason")
        self.last_usage = call.get("usage") or {}
        self.last_request = call.get("provider_request")
        self.last_response = call.get("provider_response")
        if self.last_request is not None:
            _record_request_capture(self.last_request)
        _record_response_capture(
            self.last_response,
            self.last_stop_reason,
            self.last_usage,
            replay_source={
                "trace": self._source_trace,
                "call_index": call.get("index", self._index - 1),
                "request_id": call.get("request_id"),
                "attempt_id": call.get("attempt_id"),
            },
        )
        return call

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
    ) -> str:
        call = self._next("generate")
        self._raise_recorded_error(call)
        response = call.get("response", "")
        if not isinstance(response, str):
            # Defensive: the manifest should always hold a string for
            # generate(), but tolerate callers that loaded raw dicts.
            return json.dumps(response, default=str)
        return response

    def _generate_with_tools_impl(
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
    ) -> list[dict[str, Any]]:
        call = self._next("generate_with_tools")
        self._raise_recorded_error(call)
        response = call.get("response", [])
        if isinstance(response, list):
            return response
        # Defensive: recorded as a JSON string, decode back.
        try:
            decoded = json.loads(response) if isinstance(response, str) else []
            return decoded if isinstance(decoded, list) else []
        except Exception:
            return []

    @staticmethod
    def _raise_recorded_error(call: dict[str, Any]) -> None:
        error = call.get("error")
        if error:
            terminal = call.get("terminal_error")
            if terminal is not None:
                raise TerminalLLMError(
                    f"replayed LLM call failed: {error}",
                    termination_reason=terminal["termination_reason"],
                )
            raise RuntimeError(f"replayed LLM call failed: {error}")


def _load_trace_calls(trace_dir: Path) -> list[dict[str, Any]]:
    return _load_trace_evidence(trace_dir)[0]


def _load_trace_evidence(
    trace_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Read the call stream from ``trace_dir``.

    Prefers ``manifest.jsonl`` (which contains structured metadata per
    call) and joins in the body text from ``call_NN_response.txt``. If
    the manifest is missing, falls back to the response files alone
    (every call treated as ``generate`` returning the file contents).
    """
    descriptor, entries = _read_artifact(
        trace_dir,
        expected_kinds=("eval_run", "provenance"),
    )
    if descriptor is not None and "model_calls" not in descriptor["components"]:
        raise ValueError(f"Saved artifact in {trace_dir} does not declare a model_calls component")
    manifest = _artifact_path(trace_dir, "manifest.jsonl")
    calls: list[dict[str, Any]] = []
    request_ids: set[str] = set()
    blob_roots = _resolve_blob_roots(trace_dir)
    blob_cache: dict[str, Any] = {}
    if manifest.exists():
        if entries is None:
            entries = _validate_model_call_files(trace_dir, manifest, require_projections=False)
        for line_number, entry in enumerate(entries, start=1):
            idx = entry["index"]
            method = entry.get("method", "generate")
            capture = entry.get("capture")
            if entry.get("scope") is not None and not (
                isinstance(capture, dict) and capture.get("request_id") is not None
            ):
                raise ValueError(
                    "Recorded helper calls lack request identities. Re-record the trace."
                )
            if capture is not None and capture != {}:
                if (
                    not isinstance(capture, dict)
                    or capture.get("schema")
                    not in {"looplet.model-call.v1", "looplet.model-call.v2"}
                    or not isinstance(capture.get("request"), dict)
                    or capture["request"].get("method") != method
                    or "response" not in capture
                ):
                    raise ValueError(f"invalid structured capture in {manifest} line {line_number}")
                terminal = capture.get("terminal_error")
                if terminal is not None and (
                    not isinstance(terminal, dict)
                    or set(terminal) != {"schema", "termination_reason"}
                    or terminal.get("schema") != "looplet.terminal-error.v1"
                    or not isinstance(terminal.get("termination_reason"), str)
                    or not terminal["termination_reason"]
                    or not isinstance(capture.get("error"), str)
                    or not capture["error"]
                ):
                    raise ValueError(
                        f"invalid terminal error capture in {manifest} line {line_number}"
                    )
                if capture.get("schema") == "looplet.model-call.v2":
                    from looplet.assistant_turns import TURN_STATE_SCHEMA

                    execution = capture.get("execution")
                    if (
                        not isinstance(execution, dict)
                        or execution.get("required_semantics") != TURN_STATE_SCHEMA
                    ):
                        raise ValueError("unsupported required model-call semantics")
                response = capture["response"]
                valid_response = (
                    isinstance(response, str)
                    if method == "generate"
                    else isinstance(response, list)
                    and all(isinstance(block, dict) for block in response)
                )
                if not valid_response:
                    raise ValueError(
                        f"invalid structured response in {manifest} line {line_number}"
                    )
                request_id = capture.get("request_id")
                if request_id is not None:
                    if not isinstance(request_id, str) or not request_id:
                        raise ValueError(
                            f"invalid request identity in {manifest} line {line_number}"
                        )
                    if request_id in request_ids:
                        raise ValueError(
                            f"duplicate request identity in {manifest} line {line_number}"
                        )
                    request_ids.add(request_id)
                rehydrated_capture = json_snapshot(capture)
                _rehydrate_capture_blobs(blob_roots, rehydrated_capture, blob_cache)
                calls.append({**rehydrated_capture, "index": idx, "method": method})
                continue
            response_txt = _read_call_body(trace_dir, idx)
            if response_txt is None:
                raise FileNotFoundError(
                    f"missing recorded response for {manifest} line {line_number}: "
                    f"call_{idx:02d}_response.txt"
                )
            if method == "generate_with_tools":
                # The on-disk .txt file contains a JSON content-block
                # dump after the "## RESPONSE (content blocks)" header.
                try:
                    response: Any = _extract_content_blocks(response_txt)
                except ValueError as exc:
                    raise ValueError(
                        f"invalid recorded response for {manifest} line {line_number}: {exc}"
                    ) from exc
            else:
                response = _extract_response_text(response_txt)
            calls.append(
                {
                    "index": idx,
                    "method": method,
                    "response": response,
                    "error": entry.get("error"),
                }
            )
    else:
        # Fallback: scan call_NN_response.txt files.
        response_files: list[tuple[int, Path]] = []
        for candidate in trace_dir.iterdir():
            match = _CALL_RESPONSE_ARTIFACT.fullmatch(candidate.name)
            if match is not None:
                path = _artifact_path(trace_dir, candidate.name)
                if path.is_file():
                    response_files.append((int(match.group(1)), path))
        response_files.sort(key=lambda item: item[0])
        for expected_index, (index, path) in enumerate(response_files):
            if index != expected_index:
                raise ValueError(
                    f"non-contiguous recorded responses in {trace_dir}: "
                    f"expected index {expected_index}, got {index}"
                )
            body = path.read_text(encoding="utf-8")
            calls.append(
                {
                    "index": index,
                    "method": "generate",
                    "response": _extract_response_text(body),
                    "error": _extract_recorded_error(body),
                }
            )
    if not calls:
        raise FileNotFoundError(
            f"no recorded calls found in {trace_dir} - expected "
            f"manifest.jsonl or call_NN_response.txt files"
        )
    if any("request_id" in call for call in calls) and not all(
        "request_id" in call for call in calls
    ):
        raise ValueError("Recorded calls mix identified and positional requests")
    return calls, descriptor


def _read_call_body(trace_dir: Path, idx: int | None) -> str | None:
    if idx is None:
        return None
    path = _artifact_path(trace_dir, f"call_{idx:02d}_response.txt")
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def _extract_response_text(body: str | None) -> str:
    """Pull the response payload out of a ``call_NN_response.txt`` body.

    The on-disk format begins with ``# call NN ...`` metadata and then
    has a ``## RESPONSE`` header. Strip everything up to that header.
    """
    if not body:
        return ""
    marker = "## RESPONSE\n"
    if marker in body:
        return body.split(marker, 1)[1].lstrip("\n")
    return body


def _extract_recorded_error(body: str | None) -> str | None:
    if not body or "## ERROR\n" not in body:
        return None
    error = body.split("## ERROR\n", 1)[1]
    if "\n## RESPONSE" in error:
        error = error.split("\n## RESPONSE", 1)[0]
    return error.strip() or None


def _extract_content_blocks(body: str | None) -> list[dict[str, Any]]:
    if not body:
        raise ValueError("content-block response is empty")
    marker = "## RESPONSE (content blocks)\n"
    if marker not in body:
        raise ValueError("content-block response header is missing")
    payload = body.split(marker, 1)[1].strip()
    try:
        decoded = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError(f"content blocks are not valid JSON: {exc}") from exc
    if not isinstance(decoded, list) or any(not isinstance(block, dict) for block in decoded):
        raise ValueError("content blocks must be an array of objects")
    return decoded


class _RecordedToolReplayHook:
    """Intercept selected tool calls during replay and return their recorded ToolResult."""

    def __init__(self, recorded_steps: list[dict[str, Any]], stub_tools: set[str] | bool) -> None:
        self._stub_tools = stub_tools
        self._by_tool_queue: dict[str, deque[tuple[int, dict[str, Any]]]] = {}
        self._by_tool_call_id: dict[tuple[str, str], deque[tuple[int, dict[str, Any]]]] = {}
        self._consumed_ordinals: set[int] = set()
        for ordinal, step in enumerate(recorded_steps):
            tc = step.get("tool_call") or {}
            tr = step.get("tool_result") or {}
            tname = tc.get("tool") or tr.get("tool")
            if isinstance(tname, str) and tname:
                pair = (ordinal, step)
                self._by_tool_queue.setdefault(tname, deque()).append(pair)
                cid = tc.get("call_id") or tr.get("call_id")
                if isinstance(cid, str) and cid:
                    self._by_tool_call_id.setdefault((tname, cid), deque()).append(pair)

    def _should_stub(self, tool_name: str) -> bool:
        if self._stub_tools is True:
            return True
        if isinstance(self._stub_tools, set):
            return tool_name in self._stub_tools
        return False

    def pre_dispatch(
        self,
        state: Any,
        session_log: Any,
        tool_call: Any,
        step_num: int,
    ) -> Any:
        from looplet.types import ToolResult  # noqa: PLC0415

        if not self._should_stub(tool_call.tool):
            return None
        tr_dict = None
        selected: tuple[int, dict[str, Any]] | None = None
        if tool_call.call_id:
            id_queue = self._by_tool_call_id.get((tool_call.tool, tool_call.call_id))
            while id_queue:
                candidate = id_queue.popleft()
                if candidate[0] not in self._consumed_ordinals:
                    selected = candidate
                    break
        if selected is None:
            queue = self._by_tool_queue.get(tool_call.tool)
            while queue:
                candidate = queue.popleft()
                if candidate[0] not in self._consumed_ordinals:
                    selected = candidate
                    break
        if selected is not None:
            self._consumed_ordinals.add(selected[0])
            tr_dict = selected[1].get("tool_result")
        if tr_dict is None:
            raise ValueError(f"No recorded result for stubbed tool {tool_call.tool!r}")
        return ToolResult(
            tool=tool_call.tool,
            args_summary=str(tr_dict.get("args", "")),
            data=copy.deepcopy(tr_dict.get("data")),
            error=tr_dict.get("error"),
            duration_ms=float(tr_dict.get("duration_ms", 0.0)),
            result_key=tr_dict.get("result_key"),
            call_id=tool_call.call_id,
            warnings=list(tr_dict.get("warnings") or []),
            metadata={**dict(tr_dict.get("metadata") or {}), "replayed_from_trace": True},
        )


def replay_loop(
    trace_dir: str | Path,
    *,
    tools: Any,
    state: Any | None = None,
    hooks: list[Any] | None = None,
    config: Any | None = None,
    task: dict[str, Any] | None = None,
    recording_sink: ProvenanceSink | None = None,
    max_steps: int | None = None,
    assistant_turn_policy: Callable[..., Any] | None = None,
    policy_override_name: str | None = None,
    stub_tools: Sequence[str] | bool = (),
) -> Any:
    """Replay a captured trace through a fresh agent loop.

    Reads the recorded LLM calls from ``trace_dir`` (as written by
    :meth:`RecordingLLMBackend.save` or :meth:`ProvenanceSink.flush`)
    and yields :class:`Step`\\s from :func:`composable_loop` using a
    replay backend that selects recorded responses by invocation address.

    The user's tool registry, hooks, permission engine, and state are
    the ones passed in - this is what makes replay useful: change those
    and diff the step output without spending a dollar on the LLM.

    Args:
        trace_dir: Directory containing ``manifest.jsonl`` +
            ``call_NN_response.txt`` files.
        tools: Tool registry for the replay loop.
        state: Optional :class:`AgentState`. Defaults to a fresh
            :class:`DefaultState` sized to the replay budget.
        hooks: Optional synchronous hooks to install on the replay loop.
            Use :func:`async_replay_loop` for async hooks or tools.
        config: Optional :class:`LoopConfig` - if omitted, a default is
            constructed from the recorded tool-step count and protocol.
            Call-only captures count native tool calls or text responses.
        task: Optional task dict. Defaults to the saved trajectory task,
            or ``{}`` when none was saved. An explicit ``{}`` stays empty.
        recording_sink: Optional sink for fresh replay prompts, responses,
            and steps. Flush it after closing the replay.
        max_steps: Optional positive step limit. Overrides the recorded
            budget or a supplied configuration without mutating that configuration.
        stub_tools: Tool names whose saved results replace live execution,
            or ``True`` for all tools. A selected call with no recorded result
            raises ``ValueError`` rather than executing live.

    Yields:
        :class:`Step` objects from the replay.

    Exhaustion stops the run with status ``failed`` and termination reason
    ``replay_exhausted``. A protocol mismatch uses the normal model-call
    failure path and reason ``llm_error``. Neither raises to the caller.
    Pass ``state`` and inspect ``RunResult.from_state(state)`` after iteration.

    Raises:
        FileNotFoundError: ``trace_dir`` has no manifest or response files.
        ValueError: Saved replay defaults have an invalid shape or a selected
            tool stub has no recorded result.

    Example::

        from looplet.provenance import replay_loop

        for step in replay_loop("traces/run_1/", tools=my_tools):
            print(step.pretty())
    """
    from looplet.loop import composable_loop  # noqa: PLC0415

    evidence = _load_replay_evidence(
        trace_dir,
        load_trajectory=config is None or task is None or bool(stub_tools),
        max_steps=max_steps,
    )
    yield from composable_loop(
        **_prepare_replay(
            evidence,
            tools=tools,
            state=state,
            hooks=hooks,
            config=config,
            task=task,
            recording_sink=recording_sink,
            max_steps=max_steps,
            assistant_turn_policy=assistant_turn_policy,
            policy_override_name=policy_override_name,
            stub_tools=stub_tools,
        )
    )


async def async_replay_loop(
    trace_dir: str | Path,
    *,
    tools: Any,
    state: Any | None = None,
    hooks: list[Any] | None = None,
    config: Any | None = None,
    task: dict[str, Any] | None = None,
    recording_sink: ProvenanceSink | None = None,
    max_steps: int | None = None,
    assistant_turn_policy: Callable[..., Any] | None = None,
    policy_override_name: str | None = None,
    stub_tools: Sequence[str] | bool = (),
) -> Any:
    """Replay captured model responses through the async agent loop.

    Accepts the same arguments, saved defaults, and evidence formats as
    :func:`replay_loop`. Async hooks and tools are awaited by
    :func:`async_composable_loop`; synchronous hooks and tools also work.
    Model responses stay fixed while fresh tool and hook effects execute.
    No live model service is called.

    Yields :class:`Step` objects. Loading and validation errors match
    :func:`replay_loop`. Use ``contextlib.aclosing`` when stopping early
    so the underlying async loop is closed with the replay iterator.
    """
    from looplet.async_loop import async_composable_loop  # noqa: PLC0415
    from looplet.checkpoint import _run_persistence

    evidence = await _run_persistence(
        _load_replay_evidence,
        trace_dir,
        load_trajectory=config is None or task is None or bool(stub_tools),
        max_steps=max_steps,
    )
    arguments = _prepare_replay(
        evidence,
        tools=tools,
        state=state,
        hooks=hooks,
        config=config,
        task=task,
        recording_sink=recording_sink,
        max_steps=max_steps,
        assistant_turn_policy=assistant_turn_policy,
        policy_override_name=policy_override_name,
        stub_tools=stub_tools,
    )
    async with aclosing(async_composable_loop(**arguments)) as iterator:
        async for step in iterator:
            yield step


def _load_replay_evidence(
    trace_dir: str | Path,
    *,
    load_trajectory: bool,
    max_steps: int | None,
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("max_steps must be a positive integer")
    trace_path = Path(trace_dir)
    if not trace_path.exists():
        raise FileNotFoundError(f"trace directory does not exist: {trace_path}")
    calls, descriptor = _load_trace_evidence(trace_path)
    requires_policy = any(
        call.get("execution", {}).get("assistant_policy_required") is True for call in calls
    )
    trajectory: dict[str, Any] = {}
    if load_trajectory or requires_policy:
        trajectory_path = _artifact_path(trace_path, "trajectory.json")
        if trajectory_path.is_file() and (
            descriptor is None or "trajectory" in descriptor["components"]
        ):
            trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
            if not isinstance(trajectory, dict):
                raise ValueError("trajectory.json must contain an object")
            _rehydrate_trajectory_doc(trace_path, trajectory)
    return trace_path, calls, trajectory


def _prepare_replay(
    evidence: tuple[Path, list[dict[str, Any]], dict[str, Any]],
    *,
    tools: Any,
    state: Any | None,
    hooks: list[Any] | None,
    config: Any | None,
    task: dict[str, Any] | None,
    recording_sink: ProvenanceSink | None = None,
    max_steps: int | None = None,
    assistant_turn_policy: Callable[..., Any] | None = None,
    policy_override_name: str | None = None,
    stub_tools: Sequence[str] | bool = (),
) -> dict[str, Any]:
    from looplet.loop import LoopConfig  # noqa: PLC0415
    from looplet.types import DefaultState  # noqa: PLC0415

    trace_path, calls, trajectory = evidence
    requires_policy = any(
        call.get("execution", {}).get("assistant_policy_required") is True for call in calls
    )
    backend = _ReplayLLMBackend(calls, source_trace=str(trace_path))
    if config is None:
        recorded_steps = trajectory.get("step_count")
        if recorded_steps is not None and (
            isinstance(recorded_steps, bool)
            or not isinstance(recorded_steps, int)
            or recorded_steps < 0
        ):
            raise ValueError("trajectory.step_count must be a non-negative integer")
        fallback_steps = sum(
            max(
                sum(block.get("type") == "tool_use" for block in call["response"])
                if call["method"] == "generate_with_tools"
                else 1,
                1,
            )
            for call in calls
        )
        metadata = trajectory.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("trajectory.metadata must be an object")
        run_stats = metadata.get("run_stats", {})
        if not isinstance(run_stats, dict):
            raise ValueError("trajectory.metadata.run_stats must be an object")
        turn_config = run_stats.get("model_turn_config", {})
        if not isinstance(turn_config, dict) or set(turn_config) - {
            "allow_text_completion",
            "max_turn_continuations",
            "max_tokens",
            "done_tool",
            "done_tools",
            "max_model_calls",
            "max_assistant_turns",
            "requires_assistant_turn_policy",
        }:
            raise ValueError("Invalid recorded model_turn_config")
        if (
            "allow_text_completion" in turn_config
            and type(turn_config["allow_text_completion"]) is not bool
        ):
            raise ValueError("Recorded allow_text_completion must be boolean")
        if (
            "requires_assistant_turn_policy" in turn_config
            and type(turn_config["requires_assistant_turn_policy"]) is not bool
        ):
            raise ValueError("Recorded requires_assistant_turn_policy must be boolean")
        for name, minimum in (
            ("max_tokens", 1),
            ("max_turn_continuations", 0),
            ("max_model_calls", 1),
            ("max_assistant_turns", 1),
        ):
            if name != "max_turn_continuations" and turn_config.get(name) is None:
                continue
            if name in turn_config and (
                type(turn_config[name]) is not int or turn_config[name] < minimum
            ):
                raise ValueError(f"Recorded {name} must be an integer >= {minimum}")
        if "done_tool" in turn_config and (
            not isinstance(turn_config["done_tool"], str) or not turn_config["done_tool"]
        ):
            raise ValueError("Recorded done_tool must be a nonempty string")
        done_tools = turn_config.get("done_tools", [])
        if not isinstance(done_tools, list) or any(
            not isinstance(name, str) or not name for name in done_tools
        ):
            raise ValueError("Recorded done_tools must be a list of nonempty strings")
        config = LoopConfig(
            max_steps=recorded_steps or fallback_steps,
            use_native_tools=calls[0]["method"] == "generate_with_tools",
            **turn_config,
        )
    replay_config: LoopConfig = config
    if max_steps is not None or replay_config.router is not None:
        replay_config = replace(
            replay_config,
            max_steps=replay_config.max_steps if max_steps is None else max_steps,
            router=None,
        )
    if task is None:
        recorded_task = trajectory.get("task")
        if recorded_task is not None and not isinstance(recorded_task, dict):
            raise ValueError("trajectory.task must be an object")
        task = recorded_task if recorded_task is not None else {}
    if state is None:
        state = DefaultState(max_steps=replay_config.max_steps)
    state.metadata["replay"] = {
        "schema": "looplet.replay.v1",
        "source_trace": str(trace_path),
        "usage_origin": "captured",
    }
    binding = assistant_turn_policy or replay_config.assistant_turn_policy
    if requires_policy or replay_config.requires_assistant_turn_policy:
        if binding is None:
            raise ValueError("assistant-turn replay requires an explicit host policy binding")
        from looplet.assistant_turns import TURN_STATE_KEY

        metadata = trajectory.get("metadata", {})
        turns = metadata.get(TURN_STATE_KEY, {}) if isinstance(metadata, dict) else {}
        recorded_decisions = turns.get("decisions") if isinstance(turns, dict) else None
        if not isinstance(recorded_decisions, list):
            raise ValueError("assistant-turn replay requires recorded decisions")
        binding = _checked_replay_policy(binding, recorded_decisions, policy_override_name)
    elif policy_override_name is not None:
        if binding is None:
            raise ValueError("a named replay override requires a host policy binding")
        binding = _checked_replay_policy(binding, [], policy_override_name)
    if binding is not None:
        replay_config = replace(replay_config, assistant_turn_policy=binding)
    if policy_override_name is not None:
        state.metadata["replay_policy_override"] = policy_override_name
    effective_hooks = list(hooks or ())
    if stub_tools:
        recorded_steps = trajectory.get("steps")
        if not isinstance(recorded_steps, list):
            raise ValueError("stub_tools replay requires recorded steps in trajectory.json")
        stub_set: set[str] | bool = (
            True if stub_tools is True else {str(name) for name in stub_tools}
        )
        effective_hooks.insert(0, _RecordedToolReplayHook(recorded_steps, stub_set))
    if recording_sink is not None:
        backend = recording_sink.wrap_llm(backend)
        recorder = recording_sink.trajectory_hook()
        if not any(hook is recorder for hook in effective_hooks):
            effective_hooks.append(recorder)
    return {
        "llm": backend,
        "tools": tools,
        "task": task,
        "state": state,
        "hooks": effective_hooks,
        "config": replay_config,
    }


def _checked_replay_policy(
    binding: Callable[..., Any], decisions: list[Any], override_name: str | None
) -> Callable[..., Any]:
    from looplet.assistant_turns import AssistantTurnDecision

    if override_name is not None and (
        not isinstance(override_name, str) or not override_name.strip() or len(override_name) > 128
    ):
        raise ValueError("policy_override_name must contain at most 128 nonempty characters")
    cursor = 0

    def check(decision: Any) -> AssistantTurnDecision:
        nonlocal cursor
        if not isinstance(decision, AssistantTurnDecision):
            raise TypeError("replay policy must return AssistantTurnDecision")
        if override_name is None:
            if cursor >= len(decisions):
                raise ValueError("recorded assistant decisions exhausted")
            expected = decisions[cursor]
            digest = hashlib.sha256(decision.feedback.encode("utf-8")).hexdigest()
            if not isinstance(expected, dict) or (
                expected.get("action"),
                expected.get("feedback_hash"),
            ) != (decision.action, digest):
                raise ValueError(
                    "assistant replay decision differs; supply an explicit named policy override"
                )
        cursor += 1
        return decision

    def policy(context: Any) -> Any:
        decision = binding(context)
        if inspect.isawaitable(decision):

            async def resolve() -> AssistantTurnDecision:
                return check(await decision)

            return resolve()
        return check(decision)

    return policy
