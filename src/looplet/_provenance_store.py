"""Content-addressed trace blob store, event stream, and artifact loaders."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Iterator
from uuid import uuid4

from looplet.artifact_compat import (
    _artifact_path,
    _atomic_write,
)
from looplet.backend_contract import json_snapshot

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


def _loopos_sink_config() -> tuple[str, str, str, str | None, str | None] | None:
    """Return ``(url, tenant_id, run_id, api_key, cap_token)`` when attached to LoopOS."""
    url = os.environ.get("LOOPOS_URL", "").strip().rstrip("/")
    run_id = os.environ.get("LOOPOS_RUN_ID", "").strip()
    if not url or not run_id:
        return None
    tenant_id = os.environ.get("LOOPOS_TENANT_ID", "local").strip() or "local"
    api_key = os.environ.get("LOOPOS_API_KEY", "").strip() or None
    cap_token = os.environ.get("LOOPOS_CAPABILITY_TOKEN", "").strip() or None
    return url, tenant_id, run_id, api_key, cap_token


def _emit_to_loopos(kind: str, payload: dict[str, Any], step_num: int | None = None) -> bool:
    """Best-effort publish of one semantic Looplet event to LoopOS ``trace.append``."""
    cfg = _loopos_sink_config()
    if cfg is None:
        return False
    import urllib.request

    url, tenant_id, run_id, api_key, cap_token = cfg
    args: dict[str, Any] = {
        "run_id": run_id,
        "kind": f"looplet.{kind}",
        "role": "runtime",
        "data": payload,
    }
    if isinstance(step_num, int):
        args["step_num"] = step_num
    body = json.dumps(
        {"syscall": "trace.append", "args": args},
        ensure_ascii=True,
        default=str,
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if cap_token:
        headers["X-Looplet-Capability"] = cap_token
    req = urllib.request.Request(
        f"{url}/v1/syscalls/invoke?tenant_id={tenant_id}",
        data=body,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=2.0):
            return True
    except Exception:
        return False


class _TraceEventStream:
    """Live append-only JSONL stream at ``<trace_dir>/trace.jsonl`` (and optional LoopOS sink)."""

    def __init__(
        self,
        trace_dir: Path,
        *,
        run_id: str | None = None,
        on_first_emit: Callable[[], None] | None = None,
        local_enabled: bool = True,
    ) -> None:
        self.trace_dir = trace_dir
        self.run_id = run_id or uuid4().hex[:12]
        self._on_first_emit = on_first_emit
        self._local_enabled = local_enabled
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
            if not self._local_enabled:
                self._seq += 1
                step_num = payload.get("step_num") if isinstance(payload, dict) else None
                _emit_to_loopos(
                    kind, payload, step_num=step_num if isinstance(step_num, int) else None
                )
                return seq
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
