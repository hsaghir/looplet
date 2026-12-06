"""Optional host-owned storage for complete, content-addressed tool results."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from itertools import islice, zip_longest
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from looplet._storage import DiskBackedDict
from looplet.backend_contract import json_snapshot

_CHECKPOINT_REFERENCE = "__looplet_file_result_store_v1__"


@dataclass
class FileToolResultStore:
    """Retain source results and reusable text views in a host-selected directory.

    ``max_bytes`` bounds encoded source and cache content, excluding the small
    catalog. Atomic replacement is not a write-ahead journal or an fsync guarantee.
    Raw steps, snapshots, and reading a selected JSON value can still use memory.
    Share one instance for concurrent calls; a directory has one active writer.
    """

    directory: str
    max_bytes: int | None = None
    _root: Path = field(init=False, repr=False, compare=False)
    _catalog: Any = field(init=False, repr=False, compare=False)
    _used_bytes: int = field(init=False, repr=False, compare=False)
    _lock: Any = field(init=False, repr=False, compare=False)
    _view_lengths: dict[str, int] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _checkpoint_log: Path | None = field(default=None, init=False, repr=False, compare=False)
    _checkpoint_rowid: int = field(default=0, init=False, repr=False, compare=False)
    _checkpoint_bytes: int = field(default=0, init=False, repr=False, compare=False)
    _checkpoint_digest: Any = field(
        default_factory=hashlib.sha256, init=False, repr=False, compare=False
    )
    _catalog_mutations: int = field(default=0, init=False, repr=False, compare=False)
    _checkpoint_synced_mutations: int = field(default=-1, init=False, repr=False, compare=False)
    _checkpoint_cached_ref: dict[str, Any] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.max_bytes is not None and (type(self.max_bytes) is not int or self.max_bytes < 0):
            raise ValueError("max_bytes must be a nonnegative integer or None")
        self.directory = str(Path(self.directory).resolve())
        self._root = Path(self.directory)
        self._root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._lock = RLock()
        catalog = self._root / ".catalog.json"
        self._catalog = DiskBackedDict(
            lambda value: value, lambda value: value, self._root / ".catalog.sqlite3"
        )
        if not self._catalog and catalog.exists():
            with self._catalog.transaction():
                self._catalog.update(json.loads(catalog.read_text(encoding="utf-8")))
        for key in self._catalog:
            self._path(key)
        self._used_bytes = sum(
            path.stat().st_size
            for path in self._root.glob("*.json")
            if re.fullmatch(r"[a-f0-9]{64}", path.stem)
        ) + sum(path.stat().st_size for path in (self._root / ".views").glob("*.txt"))

    def _path(self, key: str) -> Path:
        if not isinstance(key, str) or re.fullmatch(r"sha256:[a-f0-9]{64}", key) is None:
            raise ValueError("Expected an opaque sha256 result key")
        return self._root / (key.removeprefix("sha256:") + ".json")

    @staticmethod
    def _write(path: Path, payload: bytes) -> None:
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=".write-", delete=False
            ) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _save_catalog(self) -> None:
        self._catalog.flush()

    def _put(self, data: Any) -> str:
        snapshot = json_snapshot(data)
        payload = json.dumps(snapshot, sort_keys=True).encode("utf-8")
        key = "sha256:" + hashlib.sha256(payload).hexdigest()
        if key in self._catalog:
            return key
        path = self._path(key)
        if not path.exists():
            if self.max_bytes is not None and self._used_bytes + len(payload) > self.max_bytes:
                raise OSError("Tool result store content quota exceeded")
            self._write(path, payload)
            self._used_bytes += len(payload)
        elif path.read_bytes() != payload:
            raise ValueError("Retained result content does not match its key")
        entry: dict[str, Any] = {"result_key": key, "type": type(snapshot).__name__}
        if isinstance(snapshot, (str, list, dict)):
            entry["size"] = len(snapshot)
        self._catalog[key] = entry
        self._catalog_mutations += 1
        return key

    def store_result(self, data: Any) -> str:
        """Store a detached source value; identical values share a key."""
        with self._lock, self._catalog.transaction():
            key = self._put(data)
            self._save_catalog()
            return key

    def get_result(self, key: str) -> Any:
        with self._lock:
            self._path(key)
            if key not in self._catalog:
                raise KeyError(key)
            return self._read_source(key)

    def _read_source(self, key: str) -> Any:
        payload = self._path(key).read_bytes()
        if "sha256:" + hashlib.sha256(payload).hexdigest() != key:
            raise ValueError("Retained result content does not match its key")
        return json.loads(payload)

    def list_results(
        self, *, offset: int = 0, limit: int = 10, end_offset: int | None = None
    ) -> dict[str, Any]:
        from looplet.builtin_tools.tool_results import _integer

        _integer(offset, "offset")
        _integer(limit, "limit", maximum=20)
        if end_offset is not None:
            _integer(end_offset, "end_offset")
        if not limit:
            raise ValueError("limit must be positive")
        with self._lock:
            total = len(self._catalog)
            boundary = total if end_offset is None else min(total, end_offset)
            take = max(0, min(offset + limit, boundary) - offset)
            if take <= 0:
                entries: list[Any] = []
            elif hasattr(self._catalog, "slice_values"):
                entries = self._catalog.slice_values(offset, take)
            else:
                entries = list(islice(self._catalog.values(), offset, offset + take))
            end = offset + len(entries)
            return {
                "results": [dict(entry) for entry in entries],
                "total_results": boundary,
                "end_offset": boundary,
                "next_offset": end if end < boundary else None,
            }

    def _text(self, key: str, pointer: str) -> str | Path:
        from looplet.builtin_tools.tool_results import _text

        with self._lock:
            self._path(key)
            if key not in self._catalog:
                raise KeyError(key)
            digest = hashlib.sha256(json.dumps([key, pointer]).encode("utf-8")).hexdigest()
            path = self._root / ".views" / (digest + ".txt")
            if path.exists():
                return path
            text = _text(self.get_result(key), pointer)
            payload = text.encode("utf-8")
            if self.max_bytes is None or self._used_bytes + len(payload) <= self.max_bytes:
                try:
                    path.parent.mkdir(exist_ok=True, mode=0o700)
                    self._write(path, payload)
                except OSError:
                    return text
                self._used_bytes += len(payload)
                if len(self._view_lengths) >= 64:
                    self._view_lengths.pop(next(iter(self._view_lengths)))
                self._view_lengths[path.name] = len(text)
                return path
            return text

    @staticmethod
    def _skip(stream: Any, characters: int) -> None:
        while characters > 0:
            content = stream.read(min(characters, 65536))
            if not content:
                break
            characters -= len(content)

    def _view_length(self, path: Path) -> int:
        if path.name not in self._view_lengths:
            if len(self._view_lengths) >= 64:
                self._view_lengths.pop(next(iter(self._view_lengths)))
            with path.open(encoding="utf-8", newline="") as stream:
                self._view_lengths[path.name] = sum(
                    len(chunk) for chunk in iter(lambda: stream.read(65536), "")
                )
        return self._view_lengths[path.name]

    def read_result(
        self,
        key: str,
        *,
        json_pointer: str = "",
        offset: int = 0,
        limit: int = 2000,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> dict[str, Any]:
        from looplet.builtin_tools.tool_results import read_result

        if start_line is not None or end_line is not None:
            from looplet.builtin_tools.tool_results import _integer

            _integer(offset, "offset")
            _integer(limit, "limit", maximum=8000)
            if not limit:
                raise ValueError("limit must be positive")
            s_line = 1 if start_line is None else start_line
            if type(s_line) is not int or s_line < 1:
                raise ValueError("start_line must be a positive 1-based integer")
            if end_line is not None and (type(end_line) is not int or end_line < s_line):
                raise ValueError("end_line must be an integer >= start_line")
            view = self._text(key, json_pointer)
            if isinstance(view, Path):
                char_offset = 0
                total_chars = 0
                total_lines = 0
                cur_line = 1
                collected: list[str] = []
                collected_chars = 0
                pending_cr = False
                with view.open(encoding="utf-8", newline="") as stream:
                    while True:
                        chunk = stream.read(65536)
                        if not chunk:
                            break
                        idx = 0
                        if pending_cr:
                            pending_cr = False
                            if chunk[0] == "\n":
                                total_chars += 1
                                if cur_line < s_line:
                                    char_offset += 1
                                elif (
                                    end_line is None or cur_line <= end_line
                                ) and collected_chars < limit:
                                    collected.append("\n")
                                    collected_chars += 1
                                idx = 1
                            total_lines = cur_line
                            cur_line += 1
                        n_len = len(chunk)
                        while idx < n_len:
                            nl = chunk.find("\n", idx)
                            cr = chunk.find("\r", idx)
                            if nl == -1 and cr == -1:
                                seg = chunk[idx:]
                                seg_len = len(seg)
                                total_chars += seg_len
                                total_lines = cur_line
                                if cur_line < s_line:
                                    char_offset += seg_len
                                elif (
                                    end_line is None or cur_line <= end_line
                                ) and collected_chars < limit:
                                    take = seg[: limit - collected_chars]
                                    collected.append(take)
                                    collected_chars += len(take)
                                break
                            if cr != -1 and (nl == -1 or cr < nl):
                                if cr + 1 == n_len:
                                    seg_end = n_len
                                    pending_cr = True
                                elif chunk[cr + 1] == "\n":
                                    seg_end = cr + 2
                                else:
                                    seg_end = cr + 1
                            else:
                                seg_end = nl + 1
                            seg = chunk[idx:seg_end]
                            seg_len = len(seg)
                            total_chars += seg_len
                            if cur_line < s_line:
                                char_offset += seg_len
                            elif (
                                end_line is None or cur_line <= end_line
                            ) and collected_chars < limit:
                                take = seg[: limit - collected_chars]
                                collected.append(take)
                                collected_chars += len(take)
                            if not pending_cr:
                                total_lines = cur_line
                                cur_line += 1
                            idx = seg_end
                    if pending_cr:
                        total_lines = cur_line
                e_line = total_lines if end_line is None else end_line
                if e_line < s_line:
                    raise ValueError("end_line must be an integer >= start_line")
                content = "".join(collected)
                end_char = char_offset + len(content)
                return {
                    "result_key": key,
                    "json_pointer": json_pointer,
                    "start_line": s_line,
                    "end_line": min(e_line, total_lines),
                    "total_lines": total_lines,
                    "offset": char_offset,
                    "offset_unit": "characters",
                    "total_chars": total_chars,
                    "content": content,
                    "next_offset": end_char if end_char < total_chars else None,
                }
            result = read_result(
                view,
                result_key=key,
                json_pointer="",
                offset=offset,
                limit=limit,
                start_line=start_line,
                end_line=end_line,
            )
            result["json_pointer"] = json_pointer
            return result

        result = read_result(
            "",
            result_key=key,
            json_pointer="",
            offset=offset,
            limit=limit,
        )
        view = self._text(key, json_pointer)
        if isinstance(view, Path):
            with view.open(encoding="utf-8", newline="") as stream:
                self._skip(stream, offset)
                content = stream.read(limit)
            total = self._view_length(view)
            end = offset + len(content)
            result.update(
                content=content, total_chars=total, next_offset=end if end < total else None
            )
        else:
            result = read_result(view, result_key=key, json_pointer="", offset=offset, limit=limit)
        result["json_pointer"] = json_pointer
        return result

    def search_result(
        self, key: str, query: str, *, json_pointer: str = "", offset: int = 0, limit: int = 5
    ) -> dict[str, Any]:
        from looplet.builtin_tools.tool_results import search_result

        result = search_result(
            "",
            result_key=key,
            query=query,
            json_pointer="",
            offset=offset,
            limit=limit,
        )
        result["json_pointer"] = json_pointer
        view = self._text(key, json_pointer)
        if not isinstance(view, Path):
            result = search_result(
                view, result_key=key, query=query, json_pointer="", offset=offset, limit=limit
            )
            result["json_pointer"] = json_pointer
            return result
        result["total_chars"] = self._view_length(view)
        base = max(0, offset - 80)
        cursor = offset
        continuation = None
        buffer = ""
        with view.open(encoding="utf-8", newline="") as stream:
            self._skip(stream, base)
            while True:
                chunk = stream.read(65536)
                buffer += chunk
                safe_end = max(0, len(buffer) - len(query) - 80) if chunk else len(buffer) + 1
                while True:
                    found = buffer.find(query, max(0, cursor - base))
                    if found < 0:
                        break
                    if len(result["matches"]) == limit:
                        result["next_offset"] = continuation
                        return result
                    if found >= safe_end:
                        break
                    result["matches"].append(
                        {
                            "offset": base + found,
                            "excerpt": buffer[max(0, found - 80) : found + len(query) + 80],
                        }
                    )
                    cursor = base + found + len(query)
                    continuation = cursor
                if not chunk:
                    break
                cursor = max(cursor, base + safe_end)
                discard = max(0, cursor - base - 80)
                buffer = buffer[discard:]
                base += discard
        return result

    def snapshot_results(self) -> dict[str, Any]:
        with self._lock:
            return {key: self.get_result(key) for key in self._catalog}

    def checkpoint_results(self) -> dict[str, Any]:
        """Bind an append-only catalog prefix without loading source values."""
        with self._lock:
            if (
                self._checkpoint_cached_ref is not None
                and self._checkpoint_log is not None
                and self._checkpoint_synced_mutations == self._catalog_mutations
                and self._checkpoint_log.is_file()
                and self._checkpoint_log.stat().st_size == self._checkpoint_bytes
            ):
                return {
                    _CHECKPOINT_REFERENCE: dict(self._checkpoint_cached_ref[_CHECKPOINT_REFERENCE])
                }
            directory = self._root / ".snapshots"
            directory.mkdir(exist_ok=True, mode=0o700)
            if self._checkpoint_log is None:
                path = directory / ("catalog-" + uuid4().hex + ".jsonl")
                path.touch(mode=0o600, exist_ok=False)
                self._checkpoint_log = path
            digest = self._checkpoint_digest.copy()
            position = self._checkpoint_rowid
            length = self._checkpoint_bytes
            with self._checkpoint_log.open("ab") as stream:
                if stream.tell() != length:
                    raise ValueError("Checkpoint result catalog length changed")
                try:
                    for position, _key, entry in self._catalog.items_after(position):
                        payload = json.dumps(entry, sort_keys=True).encode("utf-8") + b"\n"
                        stream.write(payload)
                        digest.update(payload)
                        length += len(payload)
                    stream.flush()
                except BaseException:
                    stream.truncate(self._checkpoint_bytes)
                    raise
            self._checkpoint_rowid = position
            self._checkpoint_bytes = length
            self._checkpoint_digest = digest
            ref = {
                _CHECKPOINT_REFERENCE: {
                    "directory": self.directory,
                    "catalog": self._checkpoint_log.name,
                    "bytes": length,
                    "sha256": digest.hexdigest(),
                }
            }
            self._checkpoint_synced_mutations = self._catalog_mutations
            self._checkpoint_cached_ref = ref
            return {_CHECKPOINT_REFERENCE: dict(ref[_CHECKPOINT_REFERENCE])}

    @staticmethod
    def _checkpoint_source(snapshot: dict[str, Any]) -> tuple[FileToolResultStore, Path, int]:
        reference = snapshot.get(_CHECKPOINT_REFERENCE)
        if not isinstance(reference, dict) or set(reference) not in (
            {"sha256", "directory"},
            {"sha256", "directory", "catalog", "bytes"},
        ):
            raise ValueError("Invalid checkpoint result store reference")
        checksum = reference["sha256"]
        if not isinstance(checksum, str) or re.fullmatch(r"[a-f0-9]{64}", checksum) is None:
            raise ValueError("Invalid checkpoint result catalog digest")
        if not isinstance(reference["directory"], str):
            raise ValueError("Invalid checkpoint result store directory")
        directory = Path(reference["directory"]).resolve()
        if not directory.is_dir():
            raise ValueError("Checkpoint result store is unavailable")
        if "catalog" in reference:
            name, length = reference["catalog"], reference["bytes"]
            if (
                not isinstance(name, str)
                or re.fullmatch(r"catalog-[a-f0-9]{32}\.jsonl", name) is None
            ):
                raise ValueError("Invalid checkpoint result catalog name")
            if type(length) is not int or length < 0:
                raise ValueError("Invalid checkpoint result catalog length")
            path = directory / ".snapshots" / name
        else:
            path = directory / ".snapshots" / (checksum + ".jsonl")
            length = path.stat().st_size
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            remaining = length
            while remaining:
                payload = stream.read(min(remaining, 65536))
                if not payload:
                    raise ValueError("Checkpoint result catalog is incomplete")
                digest.update(payload)
                remaining -= len(payload)
            if digest.hexdigest() != checksum:
                raise ValueError("Checkpoint result catalog digest does not match")
        return FileToolResultStore(str(directory)), path, length

    @staticmethod
    def _checkpoint_entries(path: Path, length: int) -> Any:
        with path.open("rb") as stream:
            remaining = length
            while remaining:
                line = stream.readline(min(remaining, 65536))
                if not line.endswith(b"\n"):
                    raise ValueError("Invalid checkpoint result catalog entry")
                remaining -= len(line)
                yield json.loads(line)

    @staticmethod
    def checkpoint_values(snapshot: dict[str, Any]) -> Any:
        """Iterate verified source values for explicit restore into another store."""
        source, path, length = FileToolResultStore._checkpoint_source(snapshot)
        for entry in FileToolResultStore._checkpoint_entries(path, length):
            key = entry["result_key"]
            yield key, source._read_source(key)

    def _reset_checkpoint_catalog(self) -> None:
        self._checkpoint_log = None
        self._checkpoint_rowid = 0
        self._checkpoint_bytes = 0
        self._checkpoint_digest = hashlib.sha256()
        self._checkpoint_synced_mutations = -1
        self._checkpoint_cached_ref = None

    def restore_results(self, snapshot: dict[str, Any]) -> None:
        if set(snapshot) == {_CHECKPOINT_REFERENCE}:
            source, path, length = self._checkpoint_source(snapshot)
            if source._root == self._root:
                with self._lock:
                    keys = (entry["result_key"] for entry in self._checkpoint_entries(path, length))
                    if any(left != right for left, right in zip_longest(keys, self._catalog)):
                        raise ValueError("Restore an earlier catalog into a separate result store")
                    for key in self._catalog:
                        self.get_result(key)
                return
            with self._lock, self._catalog.transaction():
                self._catalog.clear()
                for entry in self._checkpoint_entries(path, length):
                    key = entry["result_key"]
                    if self._put(source._read_source(key)) != key:
                        raise ValueError("Checkpoint result content does not match its key")
                self._save_catalog()
                self._reset_checkpoint_catalog()
            return
        with self._lock, self._catalog.transaction():
            self._catalog.clear()
            for key, data in snapshot.items():
                if self._put(data) != key:
                    raise ValueError("Checkpoint result content does not match its key")
            self._save_catalog()
            self._reset_checkpoint_catalog()


_DEFAULT_SPILLOVER_SKIP_TOOLS = frozenset(
    {
        "done",
        "list_tool_results",
        "read_tool_result",
        "search_tool_result",
        "recall_result",
        "read_artifact_slice",
        "search_artifact",
    }
)


class ToolOutputSpilloverHook:
    """Automatic ``post_dispatch`` artifact spillover for large arbitrary tool outputs.

    When a tool returns data whose serialized size exceeds
    ``max_inline_chars``, the full payload is written into a
    :class:`FileToolResultStore` addressed by an opaque ``artifact_id``
    (``sha256:...``) without exposing raw host filesystem paths. The inline
    tool result is replaced via ``HookDecision(updated_result=...)`` with a
    bounded preview and instructions to inspect slices via
    ``read_artifact_slice`` / ``search_artifact`` (or ``read_tool_result`` /
    ``search_tool_result``).
    """

    def __init__(
        self,
        *,
        max_inline_chars: int = 8000,
        preview_chars: int = 2000,
        store: FileToolResultStore | None = None,
        persist_dir: str | Path | None = None,
        max_bytes: int | None = None,
        excluded_tools: tuple[str, ...] | list[str] | set[str] | frozenset[str] = (),
    ) -> None:
        if type(max_inline_chars) is not int or max_inline_chars < 64:
            raise ValueError("max_inline_chars must be an integer >= 64")
        if type(preview_chars) is not int or preview_chars < 0:
            raise ValueError("preview_chars must be a nonnegative integer")
        self.max_inline_chars = max_inline_chars
        self.preview_chars = min(preview_chars, max_inline_chars)
        self._explicit_store = store
        self.persist_dir = str(Path(persist_dir).resolve()) if persist_dir is not None else None
        self.max_bytes = max_bytes
        self.excluded_tools: frozenset[str] = frozenset(
            str(t).strip() for t in excluded_tools if str(t).strip()
        )
        self._loop_ctx: Any = None
        self._active_store: FileToolResultStore | None = store
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._terminal_tools: frozenset[str] = frozenset({"done"})

    def to_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "max_inline_chars": self.max_inline_chars,
            "preview_chars": self.preview_chars,
            "excluded_tools": sorted(self.excluded_tools),
        }
        if self.persist_dir is not None:
            cfg["persist_dir"] = self.persist_dir
        if self.max_bytes is not None:
            cfg["max_bytes"] = self.max_bytes
        return cfg

    def provenance_config(self) -> dict[str, Any]:
        return self.to_config()

    def _ensure_store(self) -> FileToolResultStore:
        resources = getattr(self._loop_ctx, "resources", None)

        def _bind_resource(store: FileToolResultStore) -> None:
            if not isinstance(resources, dict):
                return
            existing = resources.get("tool_result_store")
            if existing is None or type(existing).__name__ == "_AutomaticResultStore":
                resources["tool_result_store"] = store

        if self._active_store is not None:
            _bind_resource(self._active_store)
            return self._active_store
        if self._explicit_store is not None:
            self._active_store = self._explicit_store
            _bind_resource(self._active_store)
            return self._active_store
        if self.persist_dir is not None:
            created = FileToolResultStore(self.persist_dir, max_bytes=self.max_bytes)
            self._active_store = created
            _bind_resource(created)
            return created
        if isinstance(resources, dict) and resources.get("tool_result_store") is not None:
            self._active_store = resources["tool_result_store"]
            assert self._active_store is not None
            return self._active_store
        self._temp_dir = tempfile.TemporaryDirectory(prefix="looplet-spillover-")
        created = FileToolResultStore(self._temp_dir.name, max_bytes=self.max_bytes)
        self._active_store = created
        _bind_resource(created)
        return created

    def bind(self, loop_ctx: Any) -> None:
        self._loop_ctx = loop_ctx
        config = getattr(loop_ctx, "config", None)
        if config is not None:
            names = {
                getattr(config, "done_tool", "done"),
                *(getattr(config, "done_tools", ()) or ()),
            }
            self._terminal_tools = frozenset(str(n) for n in names if n) or frozenset({"done"})
        else:
            self._terminal_tools = frozenset({"done"})
        self._ensure_store()

    def on_loop_end(self, state: Any, session_log: Any, context: Any, llm: Any) -> int:
        del state, session_log, context, llm
        resources = getattr(self._loop_ctx, "resources", None)
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            except OSError:
                pass
            self._temp_dir = None
            if (
                isinstance(resources, dict)
                and resources.get("tool_result_store") is self._active_store
            ):
                resources.pop("tool_result_store", None)
        self._active_store = self._explicit_store
        self._loop_ctx = None
        self._terminal_tools = frozenset({"done"})
        return 0

    def post_dispatch(
        self,
        state: Any,
        session_log: Any,
        tool_call: Any,
        tool_result: Any,
        step_num: int,
    ) -> Any:
        from dataclasses import replace  # noqa: PLC0415

        from looplet.hook_decision import HookDecision  # noqa: PLC0415

        del state, session_log, step_num
        tool_name = str(getattr(tool_call, "tool", "") or getattr(tool_result, "tool", ""))
        if (
            not tool_name
            or tool_name.startswith("__")
            or tool_name in self._terminal_tools
            or tool_name in _DEFAULT_SPILLOVER_SKIP_TOOLS
            or tool_name in self.excluded_tools
        ):
            return None
        meta = getattr(tool_result, "metadata", None) or {}
        if meta.get("result_is_view"):
            return None
        data = getattr(tool_result, "data", None)
        if data is None:
            return None
        if isinstance(data, dict) and data.get("spilled") and data.get("artifact_id"):
            return None
        raw = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, default=str)
        if len(raw) <= self.max_inline_chars:
            return None

        store = self._ensure_store()
        artifact_id = store.store_result(data)
        preview = raw[: self.preview_chars]
        spilled_payload = {
            "spilled": True,
            "artifact_id": artifact_id,
            "result_key": artifact_id,
            "total_chars": len(raw),
            "preview": preview,
            "note": (
                f"Output exceeded {self.max_inline_chars} chars ({len(raw)} chars total) "
                f"and was saved as artifact {artifact_id}. "
                "Call read_artifact_slice(artifact_id=..., offset=..., limit=...) "
                "or search_artifact(artifact_id=..., pattern=...) to inspect full content."
            ),
        }
        updated = replace(tool_result, data=spilled_payload, result_key=artifact_id)
        return HookDecision(
            updated_result=updated,
            metadata={"spilled_artifact_id": artifact_id, "total_chars": len(raw)},
        )
