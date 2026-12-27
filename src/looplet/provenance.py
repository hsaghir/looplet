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

import hashlib
import inspect
import json
import logging
import time
from collections.abc import MutableSequence
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Callable, Iterator
from uuid import uuid4

from looplet._provenance_replay import (  # noqa: F401
    _checked_replay_policy,
    _extract_content_blocks,
    _extract_recorded_error,
    _extract_response_text,
    _load_replay_evidence,
    _load_trace_calls,
    _load_trace_evidence,
    _prepare_replay,
    _read_call_body,
    _RecordedToolReplayHook,
    _ReplayLLMBackend,
    async_replay_loop,
    replay_loop,
)
from looplet._provenance_store import (  # noqa: F401
    _ATTEMPT_ARTIFACT,
    _BLOB_ARTIFACT,
    _CALL_ARTIFACT,
    _CALL_RESPONSE_ARTIFACT,
    _SKIP_SPOOL_REHYDRATE,
    _STEP_ARTIFACT,
    LARGE_RESULT_BLOB_BYTES,
    TRACE_EVENT_SCHEMA,
    _canonical_blob_json,
    _clear_call_artifacts,
    _clear_model_attempts,
    _clear_trace_blobs_and_stream,
    _ensure_private_dir,
    _load_attempt_blob,
    _load_cas_blob,
    _model_attempt_root,
    _new_attempt_id,
    _rehydrate_attempt_conversation,
    _rehydrate_attempt_provider_request,
    _rehydrate_capture_blobs,
    _rehydrate_provider_request_blobs,
    _rehydrate_request_blobs,
    _rehydrate_step_blobs,
    _rehydrate_trajectory_doc,
    _resolve_blob_roots,
    _TraceBlobStore,
    _TraceEventStream,
    _without_spool_rehydrate,
    load_model_attempts,
    load_trace_events,
    load_trajectory,
)
from looplet._storage import DiskBackedList
from looplet.artifact_compat import (
    _artifact_path,
    _atomic_write,
    begin_artifact_write,
    write_artifact_descriptor,
)
from looplet.backend_contract import (
    MUTABLE_CAPABILITIES,
    TerminalLLMError,
    _capture_model_request,
    _ModelRequestCapture,
    backend_attribute,
    invoke_backend,
    json_snapshot,
)
from looplet.telemetry import Span, Tracer

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

__all__ = [
    "LARGE_RESULT_BLOB_BYTES",
    "LLMCall",
    "OutputQuoteVerification",
    "TRACE_EVENT_SCHEMA",
    "ToolOutputProvenanceHook",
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
            "response_chars": _response_char_count(self.response),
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


def _response_char_count(response: Any) -> int:
    if isinstance(response, str):
        return len(response)
    if isinstance(response, list):
        total = 0
        for item in response:
            if isinstance(item, str):
                total += len(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    total += len(item["text"])
                elif "input" in item:
                    try:
                        total += len(json.dumps(item["input"], ensure_ascii=False))
                    except Exception:
                        total += len(str(item["input"]))
                else:
                    try:
                        total += len(json.dumps(item, ensure_ascii=False))
                    except Exception:
                        total += len(str(item))
            else:
                total += len(str(item))
        return total
    if response is None:
        return 0
    return len(str(response))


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
        if hasattr(backend, "generate_with_tools"):
            self.generate_with_tools = self._generate_with_tools_impl  # type: ignore[attr-defined]
        if hasattr(backend, "stream") and getattr(backend, "stream_in_loop", True):
            self.stream = self._stream_impl  # type: ignore[attr-defined]
            self.stream_in_loop = True

    @staticmethod
    def _call_error_details(
        exc: BaseException, response: Any = None
    ) -> tuple[str, str | None, Any]:
        error = f"{type(exc).__name__}: {exc}"
        termination_reason = exc.termination_reason if isinstance(exc, TerminalLLMError) else None
        if not response:
            partial_blocks = getattr(exc, "_looplet_partial_blocks", None)
            if isinstance(partial_blocks, list) and partial_blocks:
                response = partial_blocks
        return error, termination_reason, response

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
            error, termination_reason, _ = self._call_error_details(exc)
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
            error, termination_reason, response = self._call_error_details(exc, response)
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
            error, termination_reason, _ = self._call_error_details(exc)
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
            error, termination_reason, _ = self._call_error_details(exc)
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
            error, termination_reason, response = self._call_error_details(exc, response)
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
            error, termination_reason, _ = self._call_error_details(exc)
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
        from looplet.backend_contract import json_snapshot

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
        from looplet.backend_contract import json_snapshot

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
        enabled: bool | None = None,
    ) -> None:
        from looplet.harness import is_persistence_disabled

        self._enabled = (not is_persistence_disabled()) if enabled is None else bool(enabled)
        self._automatic_dir = dir is None
        self._dir = Path(dir) if dir is not None else Path(".looplet/traces") / uuid4().hex
        self._overwrite = overwrite
        self._flushed = False
        self._owns_attempts = False
        self._owns_trace_stream = False
        self._cleared_overwrite = False
        self._max_chars = max_chars_per_call
        self._redact = redact
        self._redact_upstream = redact_upstream
        self._capture_context = capture_context
        self._compact_blobs = compact_blobs
        self._metadata = dict(metadata or {})
        if self._enabled:
            self._check_directory()
            self._blob_store: _TraceBlobStore | None = _TraceBlobStore(
                self._dir / "blobs",
                mirror_root=self._dir / "model-attempts" / "blobs",
                trace_root=self._dir,
            )
            self._trace_stream: _TraceEventStream | None = _TraceEventStream(
                self._dir,
                on_first_emit=self._on_first_stream_emit,
                local_enabled=True,
            )
        else:
            self._blob_store = None
            from looplet._provenance_store import _loopos_sink_config

            self._trace_stream = (
                _TraceEventStream(self._dir, local_enabled=False)
                if _loopos_sink_config() is not None
                else None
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
        if not self._enabled or self._blob_store is None:
            return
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
        if not self._enabled:
            return backend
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
            if self._enabled:
                self._prepare_overwrite_if_needed()
                if self._overwrite:
                    self._owns_trace_stream = True
            self._hook = TrajectoryRecorder(
                recording_llm=self._recording_llm,
                capture_context=self._capture_context if self._enabled else False,
                redact=self._redact,
                blob_store=self._blob_store,
                trace_stream=self._trace_stream,
                compact_blobs=self._compact_blobs,
            )
            self._hook.trajectory.metadata.update(self._metadata)
        return self._hook

    def flush(self) -> Path:
        """Write everything to disk and return the directory path."""
        if not self._enabled:
            self._flushed = True
            return self._dir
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
            if self._blob_store is not None:
                self._blob_store.reset(
                    self._dir / "blobs",
                    mirror_root=self._dir / "model-attempts" / "blobs",
                    trace_root=self._dir,
                )
            if self._trace_stream is not None:
                self._trace_stream.reset(self._dir)
            if self._recording_llm is not None:
                self._recording_llm._attempt_directory = self._dir / "model-attempts"
        else:
            if self._blob_store is not None:
                self._blob_store.reset(
                    self._dir / "blobs",
                    mirror_root=self._dir / "model-attempts" / "blobs",
                    trace_root=self._dir,
                )
            if self._trace_stream is not None:
                self._trace_stream.reset(self._dir)


# ── Verbatim tool-output provenance verification ────────────────────


@dataclass(frozen=True)
class OutputQuoteVerification:
    """Result of checking a cited quote against recorded tool outputs."""

    verified: bool
    reason: str
    matched_step: int | None = None
    matched_tool: str | None = None
    echoed_from_input: bool = False


def _extract_strings(value: Any, *, depth: int = 0) -> list[str]:
    if depth >= 6 or value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, dict):
        out: list[str] = []
        for k, v in value.items():
            if isinstance(k, str) and k.startswith("__"):
                continue
            out.extend(_extract_strings(v, depth=depth + 1))
        return out
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            out.extend(_extract_strings(item, depth=depth + 1))
        return out
    return [str(value)]


def _render_tool_output_text(tool_result: Any) -> str:
    parts: list[str] = []
    data = getattr(tool_result, "data", None)
    if data is not None:
        if isinstance(data, str):
            parts.append(data)
        else:
            parts.extend(_extract_strings(data))
            try:
                parts.append(json.dumps(data, ensure_ascii=False, default=str))
            except (TypeError, ValueError):
                parts.append(str(data))
    error = getattr(tool_result, "error", None)
    if isinstance(error, str) and error:
        parts.append(error)
    return "\n".join(parts)


class ToolOutputProvenanceHook:
    """Record tool call inputs and outputs to verify verbatim evidence quotes.

    Prevents an agent from citing fabricated observations or paraphrased
    claims as verified tool evidence, and detects quotes that were merely
    echoed from an earlier tool input (e.g. ``echo``/heredoc/file write).
    """

    def __init__(
        self,
        *,
        excluded_tools: tuple[str, ...] | list[str] = (),
        min_line_chars: int = 8,
        max_lines: int = 20,
    ) -> None:
        if type(min_line_chars) is not int or min_line_chars < 1:
            raise ValueError("min_line_chars must be a positive integer")
        if type(max_lines) is not int or max_lines < 1:
            raise ValueError("max_lines must be a positive integer")
        self.excluded_tools: frozenset[str] = frozenset(str(t) for t in excluded_tools)
        self.min_line_chars = min_line_chars
        self.max_lines = max_lines
        self._lock = Lock()
        self._inputs: list[tuple[int, str]] = []
        self._outputs: list[tuple[int, str, str, frozenset[str]]] = []

    def to_config(self) -> dict[str, Any]:
        return {
            "excluded_tools": sorted(self.excluded_tools),
            "min_line_chars": self.min_line_chars,
            "max_lines": self.max_lines,
        }

    def provenance_config(self) -> dict[str, Any]:
        return self.to_config()

    def reset(self) -> None:
        with self._lock:
            self._inputs.clear()
            self._outputs.clear()

    def bind(self, loop_ctx: Any) -> None:
        if loop_ctx is not None:
            setattr(loop_ctx, "_provenance_hook", self)

    def pre_loop(self, state: Any, session_log: Any, context: Any) -> None:
        del state, session_log, context
        self.reset()

    def pre_dispatch(
        self,
        state: Any,
        session_log: Any,
        tool_call: Any,
        step_num: int,
    ) -> None:
        del state, session_log
        tool_name = str(getattr(tool_call, "tool", ""))
        if not tool_name or tool_name.startswith("__") or tool_name in self.excluded_tools:
            return None
        args = getattr(tool_call, "args", None)
        if not args:
            return None
        joined = "\n".join(_extract_strings(args))
        if joined:
            with self._lock:
                self._inputs.append((step_num, joined))
        return None

    def post_dispatch(
        self,
        state: Any,
        session_log: Any,
        tool_call: Any,
        tool_result: Any,
        step_num: int,
    ) -> None:
        del state, session_log
        tool_name = str(getattr(tool_call, "tool", "") or getattr(tool_result, "tool", ""))
        if not tool_name or tool_name.startswith("__") or tool_name in self.excluded_tools:
            return None
        text = _render_tool_output_text(tool_result)
        if not text:
            return None
        lines = frozenset(line.strip() for line in text.splitlines() if line.strip())
        with self._lock:
            self._outputs.append((step_num, tool_name, text, lines))
        return None

    def verify_quote(self, quote: str) -> OutputQuoteVerification:
        """Verify that every non-empty line in ``quote`` appears in one tool output."""
        if not isinstance(quote, str) or not quote.strip():
            return OutputQuoteVerification(verified=False, reason="evidence quote is empty")
        lines: list[str] = []
        seen: set[str] = set()
        for raw in quote.splitlines():
            trimmed = raw.strip()
            if trimmed and trimmed not in seen:
                seen.add(trimmed)
                lines.append(trimmed)
        if not lines:
            return OutputQuoteVerification(verified=False, reason="evidence quote is empty")
        if len(lines) > self.max_lines:
            return OutputQuoteVerification(
                verified=False,
                reason=f"evidence quote exceeds max_lines={self.max_lines}",
            )
        substantive = [line for line in lines if len(line) >= self.min_line_chars]

        with self._lock:
            outputs = list(self._outputs)
            inputs = list(self._inputs)

        matched_step: int | None = None
        matched_tool: str | None = None
        for step_num, tool_name, text, exact_lines in outputs:
            if not substantive and not all(line in exact_lines for line in lines):
                continue
            if all(
                (line in text) if len(line) >= self.min_line_chars else (line in exact_lines)
                for line in lines
            ):
                matched_step = step_num
                matched_tool = tool_name
                break

        if matched_step is None:
            return OutputQuoteVerification(
                verified=False,
                reason="quoted lines were not found in any recorded tool output",
            )

        check_lines = substantive or lines
        echoed = any(
            in_step <= matched_step and all(line in in_text for line in check_lines)
            for in_step, in_text in inputs
        )
        if echoed:
            return OutputQuoteVerification(
                verified=False,
                reason="quoted text appeared in an earlier tool input (echoed input is not an observation)",
                matched_step=matched_step,
                matched_tool=matched_tool,
                echoed_from_input=True,
            )

        return OutputQuoteVerification(
            verified=True,
            reason="matched recorded tool output",
            matched_step=matched_step,
            matched_tool=matched_tool,
            echoed_from_input=False,
        )
