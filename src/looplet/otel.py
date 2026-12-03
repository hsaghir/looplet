"""Zero-dependency OpenTelemetry (OTLP) and GenAI semantic-convention telemetry.

Provides standards-compliant observability without adding third-party core
runtime dependencies:

- W3C Trace Context (``TRACEPARENT`` / ``TRACESTATE``) parsing, formatting,
  and ``ContextVar`` propagation into subprocess tools and MCP servers.
- :class:`OTelGenAIHook`: ``LoopHook`` emitting OTel GenAI Semantic Convention
  spans (``invoke_agent`` -> ``chat`` / ``execute_tool``) and metrics with
  privacy-first defaults (prompts, responses, and tool payloads omitted unless
  explicitly enabled).
- :class:`OTLPFileExporter`: writes OTLP JSON lines to a local ``.jsonl`` file.
- :class:`OTLPHttpExporter`: stdlib ``urllib.request`` OTLP/HTTP JSON exporter
  honoring ``OTEL_EXPORTER_OTLP_*`` environment variables.
- :class:`OTelSDKBridge`: duck-typed bridge to ``opentelemetry.trace.Tracer``
  compatible with both :class:`OTelGenAIHook` and :class:`TracingHook`.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from looplet.events import EventPayload, LifecycleEvent

__all__ = [
    "TraceContext",
    "OTLPSpan",
    "InMemoryOTLPExporter",
    "OTLPFileExporter",
    "OTLPHttpExporter",
    "OTelSDKBridge",
    "OTelGenAIHook",
    "new_trace_id",
    "new_span_id",
    "format_traceparent",
    "parse_traceparent",
    "current_trace_context",
    "set_trace_context",
    "reset_trace_context",
    "trace_context_env",
]

logger = logging.getLogger(__name__)

# OTLP protobuf enum values (opentelemetry.proto.trace.v1)
SPAN_KIND_INTERNAL = 1
SPAN_KIND_CLIENT = 3
STATUS_CODE_UNSET = 0
STATUS_CODE_OK = 1
STATUS_CODE_ERROR = 2

_TRACEPARENT_RE = re.compile(
    r"^\s*([0-9a-fA-F]{2})-([0-9a-fA-F]{32})-([0-9a-fA-F]{16})-([0-9a-fA-F]{2})\s*$"
)
_LOCALHOST_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

_ACTIVE_TRACE_CONTEXT: ContextVar["TraceContext | None"] = ContextVar(
    "looplet_otel_trace_context", default=None
)


# ── W3C Trace Context ────────────────────────────────────────────


def new_trace_id() -> str:
    """Generate a non-zero 128-bit W3C trace ID as 32 lowercase hex chars."""
    while True:
        tid = os.urandom(16).hex()
        if tid != "0" * 32:
            return tid


def new_span_id() -> str:
    """Generate a non-zero 64-bit W3C span ID as 16 lowercase hex chars."""
    while True:
        sid = os.urandom(8).hex()
        if sid != "0" * 16:
            return sid


def format_traceparent(trace_id: str, span_id: str, *, trace_flags: str = "01") -> str:
    """Format a W3C ``traceparent`` header value."""
    return f"00-{trace_id.lower()}-{span_id.lower()}-{trace_flags.lower()}"


@dataclass(frozen=True)
class TraceContext:
    """Immutable W3C Trace Context (``traceparent`` + optional ``tracestate``)."""

    trace_id: str
    span_id: str
    trace_flags: str = "01"
    tracestate: str | None = None

    def __post_init__(self) -> None:
        tid = self.trace_id.lower()
        sid = self.span_id.lower()
        flags = self.trace_flags.lower()
        if len(tid) != 32 or tid == "0" * 32 or not all(c in "0123456789abcdef" for c in tid):
            raise ValueError(f"Invalid W3C trace_id: {self.trace_id!r}")
        if len(sid) != 16 or sid == "0" * 16 or not all(c in "0123456789abcdef" for c in sid):
            raise ValueError(f"Invalid W3C span_id: {self.span_id!r}")
        if len(flags) != 2 or not all(c in "0123456789abcdef" for c in flags):
            raise ValueError(f"Invalid W3C trace_flags: {self.trace_flags!r}")
        object.__setattr__(self, "trace_id", tid)
        object.__setattr__(self, "span_id", sid)
        object.__setattr__(self, "trace_flags", flags)

    @property
    def traceparent(self) -> str:
        return format_traceparent(self.trace_id, self.span_id, trace_flags=self.trace_flags)

    def child(self, span_id: str | None = None) -> "TraceContext":
        return TraceContext(
            trace_id=self.trace_id,
            span_id=span_id or new_span_id(),
            trace_flags=self.trace_flags,
            tracestate=self.tracestate,
        )


def parse_traceparent(header: str | None, *, tracestate: str | None = None) -> TraceContext | None:
    """Parse a W3C ``traceparent`` header, returning ``None`` if invalid."""
    if not isinstance(header, str) or not header.strip():
        return None
    match = _TRACEPARENT_RE.match(header)
    if match is None:
        return None
    version, trace_id, span_id, flags = match.groups()
    if version.lower() == "ff":
        return None
    if trace_id == "0" * 32 or span_id == "0" * 16:
        return None
    clean_state = tracestate.strip() if isinstance(tracestate, str) and tracestate.strip() else None
    return TraceContext(
        trace_id=trace_id.lower(),
        span_id=span_id.lower(),
        trace_flags=flags.lower(),
        tracestate=clean_state,
    )


def current_trace_context() -> TraceContext | None:
    """Return the active W3C :class:`TraceContext` for this task/thread, if any."""
    return _ACTIVE_TRACE_CONTEXT.get()


def set_trace_context(ctx: TraceContext | None) -> Token[TraceContext | None]:
    """Bind the active W3C :class:`TraceContext` for this task/thread."""
    return _ACTIVE_TRACE_CONTEXT.set(ctx)


def reset_trace_context(token: Token[TraceContext | None]) -> None:
    """Restore a previously captured :class:`TraceContext` token."""
    _ACTIVE_TRACE_CONTEXT.reset(token)


def trace_context_env() -> dict[str, str]:
    """Return ``TRACEPARENT`` (and optional ``TRACESTATE``) env vars when active."""
    ctx = _ACTIVE_TRACE_CONTEXT.get()
    if ctx is None:
        return {}
    out = {"TRACEPARENT": ctx.traceparent}
    if ctx.tracestate:
        out["TRACESTATE"] = ctx.tracestate
    return out


# ── OTLP JSON Encoding Helpers ───────────────────────────────────


def _encode_any_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        if math.isfinite(value):
            return {"doubleValue": value}
        return {"stringValue": str(value)}
    if isinstance(value, str):
        return {"stringValue": value}
    if isinstance(value, (list, tuple)):
        return {"arrayValue": {"values": [_encode_any_value(item) for item in value]}}
    return {"stringValue": str(value)}


def _encode_attributes(attrs: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not attrs:
        return []
    encoded: list[dict[str, Any]] = []
    for key in sorted(attrs):
        val = attrs[key]
        if val is None:
            continue
        encoded.append({"key": str(key), "value": _encode_any_value(val)})
    return encoded


def _truncate_utf8(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    suffix = b"...[truncated]"
    if max_bytes <= len(suffix):
        return raw[:max_bytes].decode("utf-8", errors="ignore")
    cut = raw[: max_bytes - len(suffix)].decode("utf-8", errors="ignore")
    return cut + "...[truncated]"


def _looplet_version() -> str:
    try:
        from looplet import __version__

        return str(__version__)
    except Exception:  # noqa: BLE001
        return "0.0.0"


@dataclass
class OTLPSpan:
    """In-memory span ready for OTLP JSON serialization."""

    trace_id: str
    span_id: str
    name: str
    start_time_ns: int
    end_time_ns: int | None = None
    parent_span_id: str | None = None
    kind: int = SPAN_KIND_INTERNAL
    attributes: dict[str, Any] = field(default_factory=dict)
    status_code: int = STATUS_CODE_OK
    status_message: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def duration_ms(self) -> float | None:
        if self.end_time_ns is None:
            return None
        return max(0.0, (self.end_time_ns - self.start_time_ns) / 1_000_000.0)

    def to_otlp_dict(self) -> dict[str, Any]:
        end_ns = self.end_time_ns if self.end_time_ns is not None else time.time_ns()
        payload: dict[str, Any] = {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "name": self.name,
            "kind": self.kind,
            "startTimeUnixNano": str(self.start_time_ns),
            "endTimeUnixNano": str(max(end_ns, self.start_time_ns)),
            "attributes": _encode_attributes(self.attributes),
            "status": {"code": self.status_code},
        }
        if self.parent_span_id:
            payload["parentSpanId"] = self.parent_span_id
        if self.status_message:
            payload["status"]["message"] = self.status_message
        if self.events:
            payload["events"] = [
                {
                    "timeUnixNano": str(ev["time_ns"]),
                    "name": str(ev["name"]),
                    "attributes": _encode_attributes(ev.get("attributes")),
                }
                for ev in self.events
            ]
        return payload


def build_otlp_traces_payload(
    spans: Sequence[OTLPSpan],
    *,
    resource_attributes: Mapping[str, Any] | None = None,
    scope_name: str = "looplet",
) -> dict[str, Any]:
    """Encode spans into an OTLP ``ExportTraceServiceRequest`` JSON dict."""
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": _encode_attributes(resource_attributes)},
                "scopeSpans": [
                    {
                        "scope": {"name": scope_name, "version": _looplet_version()},
                        "spans": [span.to_otlp_dict() for span in spans],
                    }
                ],
            }
        ]
    }


def build_otlp_metrics_payload(
    metrics: Sequence[dict[str, Any]],
    *,
    resource_attributes: Mapping[str, Any] | None = None,
    scope_name: str = "looplet",
) -> dict[str, Any]:
    """Encode metric records into an OTLP ``ExportMetricsServiceRequest`` JSON dict."""
    return {
        "resourceMetrics": [
            {
                "resource": {"attributes": _encode_attributes(resource_attributes)},
                "scopeMetrics": [
                    {
                        "scope": {"name": scope_name, "version": _looplet_version()},
                        "metrics": list(metrics),
                    }
                ],
            }
        ]
    }


def _make_sum_metric(
    name: str,
    *,
    unit: str,
    value: int | float,
    start_time_ns: int,
    time_ns: int,
    attributes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    dp: dict[str, Any] = {
        "attributes": _encode_attributes(attributes),
        "startTimeUnixNano": str(start_time_ns),
        "timeUnixNano": str(max(time_ns, start_time_ns)),
    }
    if isinstance(value, int) and not isinstance(value, bool):
        dp["asInt"] = str(value)
    else:
        dp["asDouble"] = float(value)
    return {
        "name": name,
        "unit": unit,
        "sum": {
            "dataPoints": [dp],
            "aggregationTemporality": 1,  # DELTA
            "isMonotonic": True,
        },
    }


# ── Exporters ────────────────────────────────────────────────────


class InMemoryOTLPExporter:
    """In-memory exporter capturing OTLP spans, metrics, and encoded payloads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.spans: list[OTLPSpan] = []
        self.trace_payloads: list[dict[str, Any]] = []
        self.metric_payloads: list[dict[str, Any]] = []

    def export_spans(
        self,
        spans: Sequence[OTLPSpan],
        *,
        resource_attributes: Mapping[str, Any] | None = None,
    ) -> None:
        if not spans:
            return
        payload = build_otlp_traces_payload(spans, resource_attributes=resource_attributes)
        with self._lock:
            self.spans.extend(spans)
            self.trace_payloads.append(payload)

    def export_metrics(
        self,
        metrics: Sequence[dict[str, Any]],
        *,
        resource_attributes: Mapping[str, Any] | None = None,
    ) -> None:
        if not metrics:
            return
        payload = build_otlp_metrics_payload(metrics, resource_attributes=resource_attributes)
        with self._lock:
            self.metric_payloads.append(payload)


class OTLPFileExporter:
    """Append OTLP JSON lines (``ExportTraceServiceRequest`` / metrics) to disk.

    Matches local file-exporter workflows (such as Copilot's
    ``COPILOT_OTEL_FILE_EXPORTER_PATH``) with zero external dependencies.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        metrics_path: str | Path | None = None,
    ) -> None:
        self.path = Path(path)
        self.metrics_path = Path(metrics_path) if metrics_path is not None else self.path
        self._lock = threading.Lock()
        self.exported_spans: int = 0
        self.exported_metrics: int = 0

    def _append_jsonl(self, target: Path, payload: dict[str, Any]) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n"
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(target, flags, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as handle:
            handle.write(line)

    def export_spans(
        self,
        spans: Sequence[OTLPSpan],
        *,
        resource_attributes: Mapping[str, Any] | None = None,
    ) -> None:
        if not spans:
            return
        payload = build_otlp_traces_payload(spans, resource_attributes=resource_attributes)
        with self._lock:
            self._append_jsonl(self.path, payload)
            self.exported_spans += len(spans)

    def export_metrics(
        self,
        metrics: Sequence[dict[str, Any]],
        *,
        resource_attributes: Mapping[str, Any] | None = None,
    ) -> None:
        if not metrics:
            return
        payload = build_otlp_metrics_payload(metrics, resource_attributes=resource_attributes)
        with self._lock:
            self._append_jsonl(self.metrics_path, payload)
            self.exported_metrics += len(metrics)


def _parse_otlp_headers_env(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    headers: dict[str, str] = {}
    for pair in raw.split(","):
        if "=" not in pair:
            continue
        key, value = pair.split("=", 1)
        k = urllib.parse.unquote(key.strip())
        v = urllib.parse.unquote(value.strip())
        if k:
            headers[k] = v
    return headers


def _validate_otlp_url(url: str, *, allow_insecure_http: bool) -> str:
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme not in {"http", "https"} or not host:
        raise ValueError(f"OTLP endpoint must be an http(s) URL with a host, got {url!r}")
    if scheme == "http" and not allow_insecure_http and host not in _LOCALHOST_HOSTS:
        raise ValueError(
            "OTLPHttpExporter refuses cleartext http:// to non-localhost hosts; "
            "use https:// or pass allow_insecure_http=True explicitly"
        )
    return url


def _join_otlp_signal(base: str, suffix: str) -> str:
    stripped = base.rstrip("/")
    if stripped.endswith(suffix):
        return stripped
    return f"{stripped}{suffix}"


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse 3xx redirects to prevent HTTPS-to-HTTP downgrade and SSRF."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        del fp, newurl
        raise urllib.error.HTTPError(req.full_url, code, f"Redirect refused: {msg}", headers, None)


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


class OTLPHttpExporter:
    """Zero-dependency OTLP/HTTP JSON exporter using ``urllib.request``.

    Honors ``OTEL_EXPORTER_OTLP_ENDPOINT``, ``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT``,
    ``OTEL_EXPORTER_OTLP_METRICS_ENDPOINT``, and ``OTEL_EXPORTER_OTLP_HEADERS``.
    Cleartext ``http://`` is permitted for localhost collectors and refused for
    remote hosts unless ``allow_insecure_http=True``.
    Export errors are logged and counted rather than crashing the agent loop.
    """

    def __init__(
        self,
        endpoint: str | None = None,
        *,
        traces_endpoint: str | None = None,
        metrics_endpoint: str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 5.0,
        allow_insecure_http: bool = False,
    ) -> None:
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a positive finite number")
        base = endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
        env_traces = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        env_metrics = os.environ.get("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT")

        raw_traces = (
            traces_endpoint
            or env_traces
            or (_join_otlp_signal(base, "/v1/traces") if base else None)
        )
        raw_metrics = (
            metrics_endpoint
            or env_metrics
            or (_join_otlp_signal(base, "/v1/metrics") if base else None)
        )
        if not raw_traces and not raw_metrics:
            raise ValueError(
                "OTLPHttpExporter requires endpoint, traces_endpoint, or "
                "OTEL_EXPORTER_OTLP_ENDPOINT"
            )
        self.traces_endpoint = (
            _validate_otlp_url(raw_traces, allow_insecure_http=allow_insecure_http)
            if raw_traces
            else None
        )
        self.metrics_endpoint = (
            _validate_otlp_url(raw_metrics, allow_insecure_http=allow_insecure_http)
            if raw_metrics
            else None
        )
        merged_headers = _parse_otlp_headers_env(os.environ.get("OTEL_EXPORTER_OTLP_HEADERS"))
        if headers:
            merged_headers.update({str(k): str(v) for k, v in headers.items()})
        self._headers = merged_headers
        self.timeout = float(timeout)
        self._lock = threading.Lock()
        self.exported_spans: int = 0
        self.dropped_spans: int = 0
        self.exported_metrics: int = 0
        self.dropped_metrics: int = 0
        self.last_error: str | None = None

    def _post_json(self, url: str, payload: dict[str, Any]) -> bool:
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        req_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **self._headers,
        }
        req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
        try:
            with _NO_REDIRECT_OPENER.open(req, timeout=self.timeout) as resp:
                status = getattr(resp, "status", 200)
                if status >= 400:
                    raise urllib.error.HTTPError(url, status, "OTLP error", resp.headers, None)
            return True
        except Exception as exc:  # noqa: BLE001
            err_kind = type(exc).__name__
            if isinstance(exc, urllib.error.HTTPError):
                err_kind = f"HTTPError({exc.code})"
            with self._lock:
                self.last_error = err_kind
            logger.warning("OTLPHttpExporter POST failed (%s)", err_kind)
            return False

    def export_spans(
        self,
        spans: Sequence[OTLPSpan],
        *,
        resource_attributes: Mapping[str, Any] | None = None,
    ) -> None:
        if not spans or not self.traces_endpoint:
            return
        payload = build_otlp_traces_payload(spans, resource_attributes=resource_attributes)
        ok = self._post_json(self.traces_endpoint, payload)
        with self._lock:
            if ok:
                self.exported_spans += len(spans)
            else:
                self.dropped_spans += len(spans)

    def export_metrics(
        self,
        metrics: Sequence[dict[str, Any]],
        *,
        resource_attributes: Mapping[str, Any] | None = None,
    ) -> None:
        if not metrics or not self.metrics_endpoint:
            return
        payload = build_otlp_metrics_payload(metrics, resource_attributes=resource_attributes)
        ok = self._post_json(self.metrics_endpoint, payload)
        with self._lock:
            if ok:
                self.exported_metrics += len(metrics)
            else:
                self.dropped_metrics += len(metrics)


class _BridgedSpanHandle:
    """Thin handle wrapping a real OpenTelemetry SDK span for ``TracingHook``."""

    def __init__(self, otel_span: Any, start_time: float) -> None:
        self._otel_span = otel_span
        self.start_time = start_time
        self.end_time: float | None = None


class OTelSDKBridge:
    """Duck-typed bridge to an ``opentelemetry.trace.Tracer`` instance.

    Works in two roles without importing ``opentelemetry`` in core:

    1. Passed to :class:`looplet.telemetry.TracingHook` (implements
       ``start_span`` and ``end_span``).
    2. Passed as ``exporter=`` to :class:`OTelGenAIHook` (implements
       ``export_spans`` by replaying finished spans into ``otel_tracer``).
    """

    def __init__(self, otel_tracer: Any) -> None:
        self._otel = otel_tracer

    def start_span(
        self, name: str, *, attributes: dict[str, Any] | None = None
    ) -> _BridgedSpanHandle:
        now = time.time()
        otel_span = self._otel.start_span(name, attributes=dict(attributes or {}))
        return _BridgedSpanHandle(otel_span, start_time=now)

    def end_span(self, span: Any, *, status: str = "ok") -> None:
        otel_span = getattr(span, "_otel_span", span)
        if status != "ok":
            set_status = getattr(otel_span, "set_status", None)
            if callable(set_status):
                try:
                    from opentelemetry.trace import StatusCode  # type: ignore[import-not-found]

                    set_status(StatusCode.ERROR, str(status))
                except Exception:  # noqa: BLE001
                    set_status(status)
        end_time = getattr(span, "end_time", None)
        end_fn = getattr(otel_span, "end", None)
        if callable(end_fn):
            if isinstance(end_time, (int, float)):
                try:
                    end_fn(end_time=int(end_time * 1_000_000_000))
                    return
                except TypeError:
                    pass
            end_fn()

    def export_spans(
        self,
        spans: Sequence[OTLPSpan],
        *,
        resource_attributes: Mapping[str, Any] | None = None,
    ) -> None:
        del resource_attributes
        for span in spans:
            try:
                otel_span = self._otel.start_span(
                    span.name,
                    start_time=span.start_time_ns,
                    attributes=dict(span.attributes),
                )
            except TypeError:
                otel_span = self._otel.start_span(span.name, attributes=dict(span.attributes))
            if span.status_code == STATUS_CODE_ERROR:
                set_status = getattr(otel_span, "set_status", None)
                if callable(set_status):
                    try:
                        from opentelemetry.trace import StatusCode  # type: ignore[import-not-found]

                        set_status(StatusCode.ERROR, span.status_message or "error")
                    except Exception:  # noqa: BLE001
                        set_status(span.status_message or "error")
            end_fn = getattr(otel_span, "end", None)
            if callable(end_fn):
                end_ns = span.end_time_ns if span.end_time_ns is not None else time.time_ns()
                try:
                    end_fn(end_time=end_ns)
                except TypeError:
                    end_fn()


# ── OTel GenAI Semantic Convention Hook ──────────────────────────


def _extract_usage_counts(usage: Any) -> dict[str, int]:
    """Extract normalized token counts from looplet or provider usage shapes."""
    if usage is None:
        return {}
    from looplet.cost import extract_usage  # noqa: PLC0415

    def _has_any(*keys: str) -> bool:
        for key in keys:
            raw = usage.get(key) if isinstance(usage, Mapping) else getattr(usage, key, None)
            if raw is not None and not isinstance(raw, bool):
                try:
                    int(raw)
                    return True
                except (TypeError, ValueError):
                    continue
        return False

    normalized = extract_usage({"usage": usage})
    out: dict[str, int] = {}
    if (
        _has_any("input", "input_tokens", "prompt_tokens", "prompt_token_count")
        or normalized["input"] > 0
    ):
        out["input"] = normalized["input"]
    if (
        _has_any(
            "output",
            "output_tokens",
            "completion_tokens",
            "response_token_count",
            "candidates_token_count",
        )
        or normalized["output"] > 0
    ):
        out["output"] = normalized["output"]
    if normalized["cache_read"] > 0:
        out["cache_read"] = normalized["cache_read"]
    if normalized["cache_write"] > 0:
        out["cache_write"] = normalized["cache_write"]
    return out


class OTelGenAIHook:
    """LoopHook emitting OTel GenAI Semantic Convention spans, metrics, and TRACEPARENT.

    Attach via ``hooks=[OTelGenAIHook(exporter)]`` on sync or async loops.
    By default, prompts, responses, tool arguments, and tool results are NOT
    captured to preserve redaction safety. Observability errors are swallowed
    and logged so tracing never interrupts or denies agent execution.
    """

    def __init__(
        self,
        exporter: Any,
        *,
        agent_name: str = "looplet",
        service_name: str = "looplet",
        provider_name: str | None = None,
        model_name: str | None = None,
        conversation_id: str | None = None,
        parent_traceparent: str | None = None,
        parent_tracestate: str | None = None,
        inherit_env_traceparent: bool = True,
        capture_prompts: bool = False,
        capture_responses: bool = False,
        capture_tool_args: bool = False,
        max_tool_result_bytes: int = 0,
        redact: Callable[[str], str] | None = None,
        resource_attributes: Mapping[str, Any] | None = None,
        span_attributes: Mapping[str, Any] | None = None,
        emit_metrics: bool = True,
    ) -> None:
        if (
            isinstance(max_tool_result_bytes, bool)
            or not isinstance(max_tool_result_bytes, int)
            or max_tool_result_bytes < 0
        ):
            raise ValueError("max_tool_result_bytes must be a non-negative integer")
        self._exporter = exporter
        self._agent_name = agent_name
        self._provider_name = provider_name
        self._model_name = model_name
        self._conversation_id = conversation_id
        self._parent_traceparent = parent_traceparent
        self._parent_tracestate = parent_tracestate
        self._inherit_env_traceparent = inherit_env_traceparent
        self._capture_prompts = bool(capture_prompts)
        self._capture_responses = bool(capture_responses)
        self._capture_tool_args = bool(capture_tool_args)
        self._max_tool_result_bytes = int(max_tool_result_bytes)
        self._redact = redact
        self._resource_attributes: dict[str, Any] = {
            "service.name": service_name,
            "telemetry.sdk.name": "looplet",
            "telemetry.sdk.language": "python",
            "telemetry.sdk.version": _looplet_version(),
            **(dict(resource_attributes) if resource_attributes else {}),
        }
        self._span_attributes: dict[str, Any] = dict(span_attributes) if span_attributes else {}
        self._emit_metrics = bool(emit_metrics)

        self._lock = threading.RLock()
        self._trace_id: str | None = None
        self._tracestate: str | None = None
        self._resolved_conversation_id: str | None = None
        self._root_span: OTLPSpan | None = None
        self._root_token: Token[TraceContext | None] | None = None
        self._llm_span: OTLPSpan | None = None
        self._llm_token: Token[TraceContext | None] | None = None
        self._tool_spans: dict[str, tuple[OTLPSpan, Token[TraceContext | None] | None]] = {}
        self._tool_stack: list[tuple[OTLPSpan, Token[TraceContext | None] | None]] = []
        self._compact_span: OTLPSpan | None = None
        self._subagent_spans: dict[str, OTLPSpan] = {}
        self._finished_spans: list[OTLPSpan] = []
        self._pending_metrics: list[dict[str, Any]] = []
        self._in_loop: bool = False

    def pre_loop(self, state: Any, session_log: Any, context: Any, tools: Any = None) -> None:
        """Mark hook as loop-managed so sibling STOP hooks still observe TRACEPARENT."""
        del state, session_log, context, tools
        with self._lock:
            self._in_loop = True

    @property
    def trace_id(self) -> str | None:
        return self._trace_id

    @property
    def root_traceparent(self) -> str | None:
        if self._trace_id is None or self._root_span is None:
            return None
        return format_traceparent(self._trace_id, self._root_span.span_id)

    def _safe_text(self, value: Any, *, max_bytes: int = 16_384) -> str:
        text = (
            value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
        )
        if self._redact is not None:
            text = self._redact(text)
        return _truncate_utf8(text, max_bytes)

    def _resolve_parent_context(self) -> TraceContext | None:
        if self._parent_traceparent:
            return parse_traceparent(self._parent_traceparent, tracestate=self._parent_tracestate)
        active = current_trace_context()
        if active is not None:
            return active
        if self._inherit_env_traceparent:
            return parse_traceparent(
                os.environ.get("TRACEPARENT"),
                tracestate=self._parent_tracestate or os.environ.get("TRACESTATE"),
            )
        return None

    def _ensure_root_span(self, payload: EventPayload | None = None) -> OTLPSpan:
        if self._root_span is not None:
            return self._root_span
        parent = self._resolve_parent_context()
        self._trace_id = parent.trace_id if parent is not None else new_trace_id()
        self._tracestate = parent.tracestate if parent is not None else self._parent_tracestate
        span_id = new_span_id()
        attrs: dict[str, Any] = {
            **self._span_attributes,
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": self._agent_name,
        }
        if self._provider_name:
            attrs["gen_ai.provider.name"] = self._provider_name
        if self._model_name:
            attrs["gen_ai.request.model"] = self._model_name
        conv_id = self._conversation_id
        if conv_id is None and payload is not None and isinstance(payload.run_envelope, dict):
            conv_id = payload.run_envelope.get("run_id") or payload.run_envelope.get("session_id")
        self._resolved_conversation_id: str | None = str(conv_id) if conv_id else None
        if self._resolved_conversation_id:
            attrs["gen_ai.conversation.id"] = self._resolved_conversation_id
        span = OTLPSpan(
            trace_id=self._trace_id,
            span_id=span_id,
            parent_span_id=parent.span_id if parent is not None else None,
            name=f"invoke_agent {self._agent_name}",
            kind=SPAN_KIND_INTERNAL,
            start_time_ns=time.time_ns(),
            attributes=attrs,
        )
        self._root_span = span
        self._root_token = set_trace_context(
            TraceContext(
                trace_id=self._trace_id,
                span_id=span_id,
                tracestate=self._tracestate,
            )
        )
        return span

    def _safe_reset_token(self, token: Token[TraceContext | None] | None) -> None:
        if token is None:
            return
        try:
            reset_trace_context(token)
        except ValueError:
            # Async tasks may enter and exit in different context copies.
            if self._trace_id and self._root_span is not None:
                set_trace_context(
                    TraceContext(
                        trace_id=self._trace_id,
                        span_id=self._root_span.span_id,
                        tracestate=self._tracestate,
                    )
                )

    def on_event(self, payload: EventPayload) -> None:
        """Observe loop lifecycle events and record OTel GenAI spans & metrics."""
        try:
            with self._lock:
                self._handle_event(payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "OTelGenAIHook suppressed error on %s: %s", payload.event, type(exc).__name__
            )
        return None

    def _handle_event(self, payload: EventPayload) -> None:
        ev = payload.event
        if ev == LifecycleEvent.SESSION_START:
            self._ensure_root_span(payload)
            return

        if ev == LifecycleEvent.PRE_LLM_CALL:
            root = self._ensure_root_span(payload)
            # Close any stale unclosed LLM span before opening a new one.
            if self._llm_span is not None:
                self._finish_llm_span(status_code=STATUS_CODE_ERROR, status_message="interrupted")
            model = self._model_name or "unknown"
            attrs: dict[str, Any] = {
                **self._span_attributes,
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": model,
                "looplet.step_num": payload.step_num,
            }
            if self._provider_name:
                attrs["gen_ai.provider.name"] = self._provider_name
            if self._resolved_conversation_id:
                attrs["gen_ai.conversation.id"] = self._resolved_conversation_id
            if payload.model_turn_id:
                attrs["looplet.model_turn_id"] = payload.model_turn_id
            if self._capture_prompts and payload.prompt:
                attrs["gen_ai.prompt.preview"] = self._safe_text(payload.prompt)
            span_id = new_span_id()
            span = OTLPSpan(
                trace_id=root.trace_id,
                span_id=span_id,
                parent_span_id=root.span_id,
                name=f"chat {model}" if model != "unknown" else "chat",
                kind=SPAN_KIND_CLIENT,
                start_time_ns=time.time_ns(),
                attributes=attrs,
            )
            self._llm_span = span
            self._llm_token = set_trace_context(
                TraceContext(
                    trace_id=root.trace_id,
                    span_id=span_id,
                    tracestate=self._tracestate,
                )
            )
            return

        if ev == LifecycleEvent.POST_LLM_RESPONSE:
            self._finish_llm_span(payload=payload)
            return

        if ev == LifecycleEvent.PRE_TOOL_USE:
            root = self._ensure_root_span(payload)
            tc = payload.tool_call
            tool_name = getattr(tc, "tool", None) or "unknown"
            call_id = getattr(tc, "call_id", None) or ""
            attrs = {
                **self._span_attributes,
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": str(tool_name),
                "looplet.step_num": payload.step_num,
            }
            if self._resolved_conversation_id:
                attrs["gen_ai.conversation.id"] = self._resolved_conversation_id
            if call_id:
                attrs["gen_ai.tool.call.id"] = str(call_id)
            if self._capture_tool_args and tc is not None:
                args = getattr(tc, "args", None)
                if args is not None:
                    attrs["gen_ai.tool.call.arguments"] = self._safe_text(args)
            span_id = new_span_id()
            span = OTLPSpan(
                trace_id=root.trace_id,
                span_id=span_id,
                parent_span_id=root.span_id,
                name=f"execute_tool {tool_name}",
                kind=SPAN_KIND_INTERNAL,
                start_time_ns=time.time_ns(),
                attributes=attrs,
            )
            tok = set_trace_context(
                TraceContext(
                    trace_id=root.trace_id,
                    span_id=span_id,
                    tracestate=self._tracestate,
                )
            )
            if call_id:
                self._tool_spans[str(call_id)] = (span, tok)
            else:
                self._tool_stack.append((span, tok))
            return

        if ev in (LifecycleEvent.POST_TOOL_USE, LifecycleEvent.POST_TOOL_FAILURE):
            self._finish_tool_span(payload, is_failure=(ev == LifecycleEvent.POST_TOOL_FAILURE))
            return

        if ev == LifecycleEvent.PRE_COMPACT:
            root = self._ensure_root_span(payload)
            self._compact_span = OTLPSpan(
                trace_id=root.trace_id,
                span_id=new_span_id(),
                parent_span_id=root.span_id,
                name="looplet.compact",
                kind=SPAN_KIND_INTERNAL,
                start_time_ns=time.time_ns(),
                attributes={
                    **self._span_attributes,
                    "looplet.messages_before": payload.messages_before,
                },
            )
            return

        if ev == LifecycleEvent.POST_COMPACT:
            if self._compact_span is not None:
                span = self._compact_span
                self._compact_span = None
                span.end_time_ns = time.time_ns()
                if payload.messages_after is not None:
                    span.attributes["looplet.messages_after"] = payload.messages_after
                self._finished_spans.append(span)
            return

        if ev == LifecycleEvent.SUBAGENT_START:
            root = self._ensure_root_span(payload)
            sub_id = str(payload.subagent_id or f"subagent-{len(self._subagent_spans) + 1}")
            parent_ctx = current_trace_context()
            parent_id = (
                parent_ctx.span_id
                if parent_ctx is not None and parent_ctx.trace_id == root.trace_id
                else root.span_id
            )
            self._subagent_spans[sub_id] = OTLPSpan(
                trace_id=root.trace_id,
                span_id=new_span_id(),
                parent_span_id=parent_id,
                name=f"invoke_agent {sub_id}",
                kind=SPAN_KIND_INTERNAL,
                start_time_ns=time.time_ns(),
                attributes={
                    **self._span_attributes,
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.agent.name": sub_id,
                    "looplet.subagent_id": sub_id,
                },
            )
            return

        if ev == LifecycleEvent.SUBAGENT_STOP:
            sub_id = str(payload.subagent_id or "")
            span = self._subagent_spans.pop(sub_id, None)
            if span is not None:
                span.end_time_ns = time.time_ns()
                self._finished_spans.append(span)
            return

        if ev == LifecycleEvent.STOP:
            self._finalize(payload)

    def _finish_llm_span(
        self,
        *,
        payload: EventPayload | None = None,
        status_code: int = STATUS_CODE_OK,
        status_message: str | None = None,
    ) -> None:
        span = self._llm_span
        tok = self._llm_token
        self._llm_span = None
        self._llm_token = None
        self._safe_reset_token(tok)
        if span is None:
            return
        now_ns = time.time_ns()
        span.end_time_ns = now_ns
        span.status_code = status_code
        span.status_message = status_message
        if payload is not None:
            usage_counts = _extract_usage_counts(payload.usage)
            in_tok = usage_counts.get("input")
            out_tok = usage_counts.get("output")
            if in_tok is not None:
                span.attributes["gen_ai.usage.input_tokens"] = in_tok
            if out_tok is not None:
                span.attributes["gen_ai.usage.output_tokens"] = out_tok
            if "cache_read" in usage_counts:
                span.attributes["gen_ai.usage.cache_read.input_tokens"] = usage_counts["cache_read"]
            if "cache_write" in usage_counts:
                span.attributes["gen_ai.usage.cache_creation.input_tokens"] = usage_counts[
                    "cache_write"
                ]
            if self._capture_responses and payload.raw_response is not None:
                span.attributes["gen_ai.response.preview"] = self._safe_text(payload.raw_response)
            if self._emit_metrics:
                metric_attrs = {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.request.model": span.attributes.get("gen_ai.request.model", "unknown"),
                }
                if self._provider_name:
                    metric_attrs["gen_ai.provider.name"] = self._provider_name
                if in_tok is not None:
                    self._pending_metrics.append(
                        _make_sum_metric(
                            "gen_ai.client.token.usage",
                            unit="{token}",
                            value=in_tok,
                            start_time_ns=span.start_time_ns,
                            time_ns=now_ns,
                            attributes={**metric_attrs, "gen_ai.token.type": "input"},
                        )
                    )
                if out_tok is not None:
                    self._pending_metrics.append(
                        _make_sum_metric(
                            "gen_ai.client.token.usage",
                            unit="{token}",
                            value=out_tok,
                            start_time_ns=span.start_time_ns,
                            time_ns=now_ns,
                            attributes={**metric_attrs, "gen_ai.token.type": "output"},
                        )
                    )
                dur_s = max(0.0, (now_ns - span.start_time_ns) / 1_000_000_000.0)
                self._pending_metrics.append(
                    _make_sum_metric(
                        "gen_ai.client.operation.duration",
                        unit="s",
                        value=dur_s,
                        start_time_ns=span.start_time_ns,
                        time_ns=now_ns,
                        attributes=metric_attrs,
                    )
                )
        self._finished_spans.append(span)

    def _finish_tool_span(self, payload: EventPayload, *, is_failure: bool) -> None:
        tc = payload.tool_call
        tr = payload.tool_result
        call_id = str(getattr(tc, "call_id", None) or "")
        entry: tuple[OTLPSpan, Token[TraceContext | None] | None] | None = None
        if call_id and call_id in self._tool_spans:
            entry = self._tool_spans.pop(call_id)
        elif self._tool_stack:
            entry = self._tool_stack.pop()
        if entry is None:
            return
        span, _tok = entry
        if self._trace_id is not None:
            if self._tool_spans:
                next_span = next(reversed(self._tool_spans.values()))[0]
                set_trace_context(
                    TraceContext(
                        trace_id=self._trace_id,
                        span_id=next_span.span_id,
                        tracestate=self._tracestate,
                    )
                )
            elif self._tool_stack:
                next_span = self._tool_stack[-1][0]
                set_trace_context(
                    TraceContext(
                        trace_id=self._trace_id,
                        span_id=next_span.span_id,
                        tracestate=self._tracestate,
                    )
                )
            elif self._root_span is not None:
                set_trace_context(
                    TraceContext(
                        trace_id=self._trace_id,
                        span_id=self._root_span.span_id,
                        tracestate=self._tracestate,
                    )
                )
        now_ns = time.time_ns()
        span.end_time_ns = now_ns
        err_text = getattr(tr, "error", None) if tr is not None else None
        failed = is_failure or bool(err_text)
        if failed:
            span.status_code = STATUS_CODE_ERROR
            err_kind = getattr(tr, "error_kind", None) if tr is not None else None
            err_raw = getattr(err_kind, "value", err_kind)
            err_label = str(err_raw) if err_raw else "tool_error"
            span.status_message = err_label
            span.attributes["error.type"] = err_label
        duration_ms = getattr(tr, "duration_ms", None) if tr is not None else None
        if isinstance(duration_ms, (int, float)) and math.isfinite(duration_ms):
            span.attributes["looplet.tool.duration_ms"] = round(float(duration_ms), 3)
        if self._max_tool_result_bytes > 0 and tr is not None:
            data = getattr(tr, "data", None)
            if data is not None:
                span.attributes["gen_ai.tool.call.result"] = self._safe_text(
                    data, max_bytes=self._max_tool_result_bytes
                )
        if self._emit_metrics:
            tool_name = str(span.attributes.get("gen_ai.tool.name", "unknown"))
            self._pending_metrics.append(
                _make_sum_metric(
                    "looplet.tool.calls",
                    unit="{call}",
                    value=1,
                    start_time_ns=span.start_time_ns,
                    time_ns=now_ns,
                    attributes={"gen_ai.tool.name": tool_name, "looplet.tool.error": failed},
                )
            )
        self._finished_spans.append(span)

    def _finalize(self, payload: EventPayload | None = None) -> None:
        now_ns = time.time_ns()
        if self._llm_span is not None:
            self._finish_llm_span(status_code=STATUS_CODE_ERROR, status_message="unclosed")
        for _cid, (span, tok) in list(self._tool_spans.items()):
            self._safe_reset_token(tok)
            span.end_time_ns = now_ns
            span.status_code = STATUS_CODE_ERROR
            span.status_message = "interrupted"
            self._finished_spans.append(span)
        self._tool_spans.clear()
        while self._tool_stack:
            span, tok = self._tool_stack.pop()
            self._safe_reset_token(tok)
            span.end_time_ns = now_ns
            span.status_code = STATUS_CODE_ERROR
            span.status_message = "interrupted"
            self._finished_spans.append(span)
        if self._compact_span is not None:
            self._compact_span.end_time_ns = now_ns
            self._finished_spans.append(self._compact_span)
            self._compact_span = None
        for _sid, span in list(self._subagent_spans.items()):
            span.end_time_ns = now_ns
            self._finished_spans.append(span)
        self._subagent_spans.clear()

        if self._root_span is not None:
            root = self._root_span
            root.end_time_ns = now_ns
            if payload is not None:
                if payload.termination_reason:
                    root.attributes["looplet.termination_reason"] = str(payload.termination_reason)
                if payload.run_status:
                    status_str = str(getattr(payload.run_status, "value", payload.run_status))
                    root.attributes["looplet.run_status"] = status_str
                    if status_str in {"failed", "error"}:
                        root.status_code = STATUS_CODE_ERROR
                        root.status_message = str(payload.termination_reason or status_str)
                steps = getattr(payload.state, "steps", None)
                if isinstance(steps, list):
                    root.attributes["looplet.step_count"] = len(steps)
            self._finished_spans.append(root)
            self._root_span = None
        if not self._in_loop:
            self._reset_root_trace_context()
        self.flush()

    def _reset_root_trace_context(self) -> None:
        if self._root_token is not None:
            try:
                reset_trace_context(self._root_token)
            except ValueError:
                set_trace_context(None)
            self._root_token = None

    def on_loop_end(self, state: Any, session_log: Any, context: Any, llm: Any) -> int:
        """Safety-net flush and root trace context cleanup after all STOP hooks finish."""
        del state, session_log, context, llm
        try:
            with self._lock:
                self._in_loop = False
                if self._root_span is not None or self._finished_spans or self._pending_metrics:
                    self._finalize(None)
                self._reset_root_trace_context()
        except Exception as exc:  # noqa: BLE001
            logger.warning("OTelGenAIHook on_loop_end error: %s", type(exc).__name__)
        return 0

    def flush(self) -> None:
        """Export buffered finished spans and metrics to the configured exporter."""
        with self._lock:
            spans = list(self._finished_spans)
            metrics = list(self._pending_metrics)
            self._finished_spans.clear()
            self._pending_metrics.clear()
        if spans:
            export_spans = getattr(self._exporter, "export_spans", None)
            if callable(export_spans):
                export_spans(spans, resource_attributes=self._resource_attributes)
        if metrics and self._emit_metrics:
            export_metrics = getattr(self._exporter, "export_metrics", None)
            if callable(export_metrics):
                export_metrics(metrics, resource_attributes=self._resource_attributes)
