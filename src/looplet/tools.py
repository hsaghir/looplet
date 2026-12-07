"""Tool registry - domain-agnostic tool specification and dispatch.

Provides ToolSpec (tool definition) and BaseToolRegistry (registration,
dispatch, catalog rendering). Domain-specific agents subclass
BaseToolRegistry and register their own tools.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import time
import types
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from dataclasses import replace as _dc_replace
from functools import partial
from typing import (
    Annotated,
    Any,
    Callable,
    Literal,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

from looplet.backend_contract import fast_clone, json_snapshot
from looplet.hook_decision import HookDecision, Stop
from looplet.types import (
    CancelToken,
    ErrorKind,
    ToolCall,
    ToolCancelledError,
    ToolContext,
    ToolError,
    ToolResult,
    ToolValidationError,
)

__all__ = [
    "ToolSpec",
    "ToolView",
    "StopOnUnknownEffectHook",
    "BaseToolRegistry",
    "register_think_tool",
    "register_done_tool",
    "tool",
    "tools_from",
    "suggest_similar",
    "excerpt_around_match",
]


class StopOnUnknownEffectHook:
    """Stop after a tool reports effects that need reconciliation.

    Attach explicitly before hooks that rewrite tool results.
    This policy stops new dispatch, not workers already running.
    Use sequential dispatch to stop the next tool in a model batch.
    Concurrent batches may finish before this hook observes their results.
    The host owns reconciliation and any later run.
    """

    def post_dispatch(
        self,
        state: Any,
        session_log: Any,
        tool_call: ToolCall,
        tool_result: ToolResult,
        step_num: int,
    ) -> HookDecision | None:
        error = tool_result.error_detail
        if error is not None and error.context.get("effect_unknown") is True:
            return Stop("effect_unknown")
        return None


def suggest_similar(
    name: str, choices: list[str] | tuple[str, ...], *, cutoff: float = 0.6
) -> str | None:
    """Return the closest match for ``name`` in ``choices``, or ``None``.

    Thin, cached wrapper around :func:`difflib.get_close_matches`.
    Intended for building "did you mean '<x>'?" messages in tool error
    text - both inside tool implementations (via
    :class:`~looplet.types.ToolValidationError`) and inside the
    dispatcher's own unknown-tool / unknown-argument diagnostics.

    Returns ``None`` when no choice scores above ``cutoff`` so callers
    can format the hint conditionally.
    """
    if not name or not choices:
        return None
    import difflib  # noqa: PLC0415

    matches = difflib.get_close_matches(name, list(choices), n=1, cutoff=cutoff)
    return matches[0] if matches else None


def excerpt_around_match(
    text: str | None,
    pattern: str,
    *,
    context: int = 40,
    case_insensitive: bool = True,
    collapse_newlines: bool = True,
) -> str:
    """Return a short excerpt of ``text`` centered on the first match of
    ``pattern``, with ellipses added when the excerpt is a strict
    substring.

    Intended for building **witness snippets** in search / grep / retrieval
    tools: when a tool reports an aggregate like ``"35275 matches in
    column=message"``, the agent has no way to act without seeing *what*
    was matched. Returning a ``context``-wide window around the first
    match lets the caller (agent or human) immediately judge relevance.

    Behavior:
      - Empty / ``None`` ``text`` → empty string.
      - Pattern not found literally → plain head truncation (still a
        useful preview, so tool results degrade gracefully).
      - ``collapse_newlines`` (default ``True``) replaces ``\\n`` with
        ``" \u21b5 "`` so multi-line blobs (syslog, stack traces, log
        messages) stay readable on one line.
      - Pure text helper: no regex, no tokenization, no domain
        assumptions. Deterministic and dependency-free.
    """
    if not text:
        return ""
    if not pattern:
        s = text[: 2 * context]
        if collapse_newlines:
            s = s.replace("\n", " \u21b5 ")
        return s + ("…" if len(text) > len(s) else "")

    haystack = text.lower() if case_insensitive else text
    needle = pattern.lower() if case_insensitive else pattern
    idx = haystack.find(needle)
    if idx < 0:
        s = text[: 2 * context + len(pattern)]
        if collapse_newlines:
            s = s.replace("\n", " \u21b5 ")
        return s + ("…" if len(text) > len(s) else "")

    start = max(0, idx - context)
    end = min(len(text), idx + len(pattern) + context)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    body = text[start:end]
    if collapse_newlines:
        body = body.replace("\n", " \u21b5 ")
    return f"{prefix}{body}{suffix}"


def _classify_exception(e: BaseException) -> ToolError:
    """Map a Python exception to a :class:`ToolError`.

    Covers the common stdlib cases. Provider-specific exceptions
    (rate limits, context-overflow errors, API cancellations) are
    matched by class name as a best-effort since importing every
    provider SDK here would create a dependency mess - producers
    should attach a richer :class:`ToolError` directly when a more
    specific classification is needed.
    """
    msg = f"{type(e).__name__}: {e}"
    # Cooperative cancellation - asyncio.CancelledError inherits from
    # BaseException, so check it before the stdlib Exception branches.
    import asyncio as _asyncio  # noqa: PLC0415

    if isinstance(e, (_asyncio.CancelledError, ToolCancelledError)):
        return ToolError(kind=ErrorKind.CANCELLED, message=msg, retriable=False)
    # Tool authors signalling a caller-fixable input mistake - treat
    # the message as the full, LLM-facing explanation (skip the type
    # prefix) so "did you mean …?" hints render cleanly.
    if isinstance(e, ToolValidationError):
        return ToolError(kind=ErrorKind.VALIDATION, message=str(e), retriable=False)
    if isinstance(e, TimeoutError):
        detail = f" {e}" if str(e) else ""
        return ToolError(
            kind=ErrorKind.TIMEOUT,
            message=(
                f"TimeoutError:{detail} The tool may still be running. "
                "Its effects are unknown. Stop the run and reconcile effects before retrying."
            ),
            retriable=False,
            context={"effect_unknown": True},
            recovery_hint={"action": "reconcile_tool_effect", "effect_unknown": True},
        )
    if getattr(e, "effect_unknown", False) is True:
        is_timeout = "timed out" in str(e).lower() or "deadline" in str(e).lower()
        return ToolError(
            kind=ErrorKind.TIMEOUT if is_timeout else ErrorKind.EXECUTION,
            message=(
                f"{msg} Remote or in-flight tool effects are unknown. "
                "Reconcile effects before retrying."
            ),
            retriable=False,
            context={"effect_unknown": True},
            recovery_hint={"action": "reconcile_tool_effect", "effect_unknown": True},
        )
    if isinstance(e, (ValueError, TypeError, KeyError)):
        return ToolError(kind=ErrorKind.VALIDATION, message=msg, retriable=False)
    if isinstance(e, PermissionError):
        return ToolError(kind=ErrorKind.PERMISSION_DENIED, message=msg, retriable=False)
    if isinstance(e, ConnectionError):
        return ToolError(kind=ErrorKind.NETWORK, message=msg, retriable=True)
    # Best-effort match on provider-specific exception class names.
    cls_name = type(e).__name__.lower()
    text = str(e).lower()
    if "ratelimit" in cls_name or "rate_limit" in cls_name or "429" in text:
        return ToolError(kind=ErrorKind.RATE_LIMIT, message=msg, retriable=True)
    if (
        "contextlengthexceeded" in cls_name
        or "context_length" in cls_name
        or "context window" in text
        or "too many tokens" in text
        or "input is too long" in text
    ):
        return ToolError(kind=ErrorKind.CONTEXT_OVERFLOW, message=msg, retriable=False)
    if "parseerror" in cls_name or "jsondecode" in cls_name:
        return ToolError(kind=ErrorKind.PARSE, message=msg, retriable=False)
    return ToolError(kind=ErrorKind.EXECUTION, message=msg, retriable=False)


def _format_param_hint(spec: "ToolSpec") -> str:
    """Render a ToolSpec's parameter schema as a short LLM-readable hint.

    For simple dicts this is ``{name: str, path: file path}``.
    For JSON Schema it is ``{name: string (required), age: integer}``.
    """
    params = spec.parameters
    if spec.is_json_schema:
        props = params.get("properties", {})
        required = set(params.get("required", []))
        parts = []
        for name, schema in props.items():
            typ = schema.get("type", "any") if isinstance(schema, dict) else "any"
            tag = f"{name}: {typ}" + (" (required)" if name in required else "")
            parts.append(tag)
        return "{" + ", ".join(parts) + "}"
    # Simple format - all params are required by convention.
    parts = [f"{name}: {desc}" for name, desc in params.items()]
    return "{" + ", ".join(parts) + "}"


def _accepts_ctx(fn: Callable[..., Any]) -> bool:
    """True if ``fn`` declares a ``ctx`` parameter (by name).

    Used to decide whether to thread ToolContext into a tool's execute
    callable. Cached per-ToolSpec to avoid repeated signature inspection.
    """
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "ctx" in sig.parameters


def _json_type_for_annotation(annotation: Any) -> dict[str, Any]:
    """Return a small JSON Schema fragment for a Python type annotation."""
    if annotation is inspect.Signature.empty:
        return {"type": "string"}
    if annotation is Any:
        return {}

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Annotated:
        return _json_type_for_annotation(args[0])

    if origin in (types.UnionType, Union):
        non_none = [arg for arg in args if arg is not type(None)]
        has_none = len(non_none) != len(args)
        if len(non_none) == 1:
            schema = _json_type_for_annotation(non_none[0])
            if has_none and "type" in schema:
                typ = schema["type"]
                schema = dict(schema)
                schema["type"] = [typ, "null"] if isinstance(typ, str) else [*typ, "null"]
                if "enum" in schema and None not in schema["enum"]:
                    schema["enum"] = [*schema["enum"], None]
            return schema
        schemas = [_json_type_for_annotation(arg) for arg in args]
        if any(not schema for schema in schemas):
            return {}
        if all(set(schema) == {"type"} and isinstance(schema["type"], str) for schema in schemas):
            return {"type": list(dict.fromkeys(schema["type"] for schema in schemas))}
        raise TypeError(
            f"Cannot infer a tool parameter schema for {annotation!r}. "
            "Use an explicit ToolSpec.parameters schema for this union."
        )

    if origin is Literal:
        literal_values = list(args)
        schema: dict[str, Any] = {"enum": literal_values}
        if literal_values:
            literal_types = list(
                dict.fromkeys(
                    _json_type_for_annotation(type(value))["type"] for value in literal_values
                )
            )
            schema["type"] = literal_types[0] if len(literal_types) == 1 else literal_types
        return schema

    if origin in (tuple, set, frozenset) or annotation in (tuple, set, frozenset):
        raise TypeError(
            f"Cannot infer a tool parameter schema for {annotation!r}. "
            "JSON arrays arrive as Python lists. "
            "Use a list parameter and convert it inside a wrapper."
        )
    if origin is list:
        schema = {"type": "array"}
        if args:
            schema["items"] = _json_type_for_annotation(args[0])
        return schema
    if origin is dict:
        return {"type": "object"}

    type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
        type(None): "null",
    }
    if annotation in type_map:
        return {"type": type_map[annotation]}
    raise TypeError(
        f"Cannot infer a tool parameter schema for {annotation!r}. "
        "Use supported annotations or an explicit ToolSpec.parameters schema."
    )


def _callable_target(function: Callable[..., Any]) -> Callable[..., Any]:
    while isinstance(function, partial):
        function = function.func
    return function


def _schema_from_callable(fn: Callable[..., Any]) -> dict[str, Any]:
    """Infer a JSON Schema parameter object from a callable signature."""
    sig = inspect.signature(fn)
    annotation_source = _callable_target(fn)
    if not inspect.isroutine(annotation_source) and not inspect.isclass(annotation_source):
        annotation_source = annotation_source.__call__
    annotation_source = inspect.unwrap(annotation_source)

    def parameter_hints():
        return None

    parameter_hints.__annotations__ = {
        name: param.annotation
        for name, param in sig.parameters.items()
        if name != "ctx" and param.annotation is not inspect.Signature.empty
    }
    try:
        type_hints = get_type_hints(
            parameter_hints,
            globalns=getattr(annotation_source, "__globals__", {}),
            include_extras=True,
        )
    except Exception:
        type_hints = {}
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError(
                f"Cannot infer a tool schema for variadic parameter {name!r}. "
                "Use an explicit list or dict parameter in a wrapper."
            )
        if name == "ctx":
            continue
        schema = _json_type_for_annotation(type_hints.get(name, param.annotation))
        if param.default is not inspect.Signature.empty:
            schema = dict(schema)
            schema["default"] = param.default
        else:
            required.append(name)
        properties[name] = schema
    return {"type": "object", "properties": properties, "required": required}


def _description_from_callable(fn: Callable[..., Any]) -> str:
    doc = inspect.getdoc(fn) or ""
    if not doc and not inspect.isroutine(fn) and not inspect.isclass(fn):
        call_doc = fn.__call__.__doc__
        doc = inspect.cleandoc(call_doc) if isinstance(call_doc, str) else ""
    if not doc:
        name = str(getattr(fn, "__name__", type(fn).__name__))
        return f"Call {name.replace('_', ' ')}."
    return doc.splitlines()[0]


@dataclass
class ToolSpec:
    """Specification of a tool available to the agent.

    Encapsulates everything the registry needs to invoke a tool:
    its name, human-readable description, parameter schema,
    the callable to execute, and scheduling hints.

    ``parameters`` accepts two formats:

     1. **Simple** (backward-compatible): ``{"name": "str", "path": "file path"}``.
         Keys are parameter names and values are type/description strings.

     2. **JSON Schema**: ``{"type": "object", "properties": {...}, "required": [...]}``.
         This is a full JSON Schema object, detected automatically when the dict
       contains **both** ``"type": "object"`` and a ``"properties"`` key.

    **Disambiguation:** detection requires both keys, so a simple-format
    dict that happens to contain ``"type"`` (e.g. ``{"type": "str"}``)
    is *not* misdetected - only a literal ``{"type": "object",
    "properties": {...}}`` shape triggers JSON-Schema mode.

    Example (simple)::

        ToolSpec(name="read", ..., parameters={"file_path": "str"})

    Example (JSON Schema)::

        ToolSpec(name="read", ..., parameters={
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Relative path"},
                "encoding": {"type": "string", "description": "File encoding", "default": "utf-8"},
            },
            "required": ["file_path"],
        })
    """

    name: str
    """Unique identifier used to reference this tool in ToolCall."""

    description: str
    """Human-readable description shown to the LLM in the tool catalog."""

    parameters: dict[str, Any]
    """Parameter schema - simple ``{name: desc}`` dict or full JSON Schema object."""

    execute: Callable[..., Any] = field(repr=False)
    """Callable invoked when the tool is dispatched. Receives kwargs matching parameters."""

    concurrent_safe: bool | Callable[[dict[str, Any]], bool] = False
    """True (or an input predicate) if the call can run concurrently with other safe tools."""

    read_only: bool | Callable[[dict[str, Any]], bool] = False
    """True (or an input predicate) if the call does not mutate external state."""

    destructive: bool | Callable[[dict[str, Any]], bool] = False
    """True (or an input predicate) if the call performs destructive or irreversible mutations."""

    free: bool = False
    """Preserve DefaultState budget after a successful nonterminal call.

    Failures, intercepted calls, and terminal attempts still consume steps.
    Custom states define their own budget accounting.
    """

    timeout_s: float | None = None
    """Caller-side wait limit in seconds for tool execution.

    When set, :meth:`BaseToolRegistry.dispatch` wraps the ``execute``
    call in a thread with a deadline. If the tool exceeds the timeout,
    dispatch returns a ``ToolResult`` with ``error_kind == TIMEOUT``
    and ``retriable == False``. The worker may continue and commit effects.
    The host must reconcile those effects before retrying.
    Async cancellation also does not prove that no effect occurred.
    ``None`` means no framework-level wait limit.
    """

    infer_optional_from_signature: bool = False
    """Infer optional simple-schema parameters from callable defaults.

    Simple schemas treat bare descriptions as required for backward
    compatibility. Set this explicitly when the callable signature is the
    source of truth for requiredness. JSON Schema always uses its ``required``
    list and ignores this flag.
    """

    idempotency: str = "unknown"
    """Retry safety classification: ``safe``, ``keyed``, ``unsafe``, or ``unknown``."""

    retryable: bool = False
    """Whether a host may retry transient failures for this tool."""

    requires: list[str] = field(default_factory=list)
    """Names of shared resources the tool needs at dispatch time.

    Cartridge mechanism for tool dependency injection: ``tool.yaml``
    can declare ``requires: [workspace_config, file_cache]`` and the
    cartridge loader populates this list. The
    :class:`BaseToolRegistry` dispatcher then resolves each name
    against the cartridge's resource registry and hands the live
    instances to the tool through ``ctx.resources``.

    Empty list (the default) preserves the existing dispatch behaviour
    for tools that don't need DI.
    """

    tags: list[str] = field(default_factory=list)
    """Free-form labels attached to an in-process tool.

    Tags are Python API metadata and do not affect dispatch. Cartridge
    schema v2 deliberately rejects per-tool ``tags:`` because the hook that
    consumes a category should own its tool list.
    """

    render: dict[str, Any] = field(default_factory=dict)
    """Host-side rendering hints for prompt assembly.

    Runtime configuration may set these through
    ``runtime.yaml: tool_render_hints:``. Cartridge schema v2 does not accept
    rendering policy in ``tool.yaml``.
    Recognised keys (all optional):

    * ``preview: int`` - for tools whose ``data`` is a list, render
      only the first N items plus a ``[+M more]`` tail.
    * ``max_chars: int`` - per-step cap for THIS tool's results,
      overriding the global ``CONTEXT_INLINE_PER_STEP_CHARS``.

    Hints are advisory: a conformant runtime MAY honor them or fall
    back to its global defaults. Tools with small outputs typically
    leave this empty.
    """

    capabilities: list[str] = field(default_factory=list)
    """Host authorities required before this tool may execute.

    Examples include ``workspace.write``, ``network``, ``shell``, and
    ``host.absolute_path``. An empty list preserves legacy behavior.
    """

    result_is_view: bool = False
    """Whether this tool returns a bounded view of existing evidence.

    Views are recorded in raw steps and traces, not retained as new source
    results. Model projections must preserve a view intact or refuse it.
    """

    origin: str | None = None
    """Optional provenance tag identifying the source of this tool.

    Examples include ``"cartridge"``, ``"builtin"``, ``"mcp:fs"``,
    ``"skill:python"``, and ``"overlay"``. ``origin`` is descriptive
    metadata for provenance, registry synchronization, and host policy
    selectors; it does not alter dispatch semantics on its own.
    """

    _accepts_ctx: bool | None = field(default=None, repr=False, compare=False)
    """Cached result of ``inspect.signature(execute)`` for ``ctx`` detection."""

    def __post_init__(self) -> None:
        if self.origin is not None and (
            not isinstance(self.origin, str) or not self.origin.strip()
        ):
            raise ValueError("ToolSpec.origin must be a non-empty string or None")

    def prepare_args(self, args: dict[str, Any]) -> dict[str, Any]:
        """Prepare arguments before hooks, authorization, and dispatch.

        Subclasses may perform pure, idempotent normalization here. The
        default preserves argument values exactly.
        """
        return args

    def is_concurrent_safe(self, args: dict[str, Any] | None = None) -> bool:
        """Evaluate whether a call with ``args`` is safe for concurrent dispatch.

        Callable predicates fail closed (return ``False`` on exception).
        """
        if callable(self.concurrent_safe):
            clean = {k: v for k, v in (args or {}).items() if not k.startswith("__")}
            try:
                return bool(self.concurrent_safe(clean))
            except Exception:
                return False
        return bool(self.concurrent_safe)

    def is_read_only(self, args: dict[str, Any] | None = None) -> bool:
        """Evaluate whether a call with ``args`` is read-only.

        Callable predicates fail closed (return ``False`` on exception).
        """
        if callable(self.read_only):
            clean = {k: v for k, v in (args or {}).items() if not k.startswith("__")}
            try:
                return bool(self.read_only(clean))
            except Exception:
                return False
        return bool(self.read_only)

    def is_destructive(self, args: dict[str, Any] | None = None) -> bool:
        """Evaluate whether a call with ``args`` is destructive.

        Callable predicates fail closed (return ``True`` on exception).
        """
        if callable(self.destructive):
            clean = {k: v for k, v in (args or {}).items() if not k.startswith("__")}
            try:
                return bool(self.destructive(clean))
            except Exception:
                return True
        return bool(self.destructive)

    @property
    def is_json_schema(self) -> bool:
        """True if parameters are in JSON Schema format (has ``type: object``)."""
        return (
            isinstance(self.parameters.get("type"), str)
            and self.parameters["type"] == "object"
            and "properties" in self.parameters
        )

    def parameter_names(self) -> list[str]:
        """Return the list of parameter names regardless of schema format."""
        return list(self.to_json_schema()["properties"])

    def required_parameters(self) -> list[str]:
        """Return required parameter names.

        For JSON Schema, reads the ``required`` field.
        For workspace-style ``{name: {type, description, default?}}``
        parameter dicts (the format ``tool.yaml`` files use), names
        whose descriptor either omits ``default`` or lacks one are
        required.
        For simple format ``{name: description_string}``, parameters
        whose description starts with ``(optional)`` are excluded;
        the rest are required.
        """
        return list(self.to_json_schema().get("required", []))

    def sync_required_parameters_from_callable(self) -> None:
        """Infer optional simple-schema parameters from callable defaults."""
        if self.is_json_schema or not self.infer_optional_from_signature:
            return
        try:
            signature = inspect.signature(self.execute)
        except (TypeError, ValueError):
            return
        for name, parameter in signature.parameters.items():
            if name not in self.parameters or name == "ctx":
                continue
            descriptor = self.parameters[name]
            if isinstance(descriptor, dict) or str(descriptor).lower().lstrip().startswith(
                "(optional)"
            ):
                continue
            if parameter.default is not inspect.Signature.empty:
                self.parameters[name] = f"(optional) {descriptor}"

    def contract_errors(self) -> list[str]:
        """Return mismatches between the schema and the execute signature.

        The audit is intentionally limited to the contract facts that affect
        dispatch: declared names, requiredness, and keyword compatibility.
        ``ctx`` is injected by the registry, and ``**kwargs`` permits
        declarative extension parameters.
        """
        try:
            signature = inspect.signature(self.execute)
        except (TypeError, ValueError):
            return []

        accepts_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        callable_parameters = {
            name: parameter
            for name, parameter in signature.parameters.items()
            if name != "ctx"
            and parameter.kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        }
        declared_names = set(self.parameter_names())
        errors = [
            f"callable parameter {name!r} is positional-only; use a keyword-compatible wrapper"
            for name, parameter in signature.parameters.items()
            if parameter.kind == inspect.Parameter.POSITIONAL_ONLY
        ]

        if not accepts_kwargs:
            undeclared = sorted(set(callable_parameters) - declared_names)
            errors.extend(f"callable parameter {name!r} is not declared" for name in undeclared)
            unaccepted = sorted(declared_names - set(callable_parameters))
            errors.extend(
                f"schema parameter {name!r} is not accepted by the callable" for name in unaccepted
            )

        unknown_required = sorted(set(self.required_parameters()) - declared_names)
        errors.extend(f"required parameter {name!r} is not declared" for name in unknown_required)

        explicit_requiredness = self.is_json_schema or any(
            str(desc).lower().lstrip().startswith("(optional)")
            or (isinstance(desc, dict) and "default" in desc)
            for desc in self.parameters.values()
        )
        if explicit_requiredness:
            declared_required = set(self.required_parameters())
            for name, parameter in callable_parameters.items():
                if name not in declared_names:
                    continue
                callable_required = parameter.default is inspect.Signature.empty
                schema_required = name in declared_required
                if callable_required and not schema_required:
                    errors.append(
                        f"callable parameter {name!r} is required but schema marks it optional"
                    )
                elif not callable_required and schema_required:
                    errors.append(
                        f"callable parameter {name!r} has a default but schema marks it required"
                    )
        return errors

    def spec_text(self) -> str:
        """Format for LLM prompt inclusion."""
        from looplet.conversation import _value_stamp

        stamp = (self.name, self.description, _value_stamp(self.parameters))
        cached = self.__dict__.get("_spec_text_cache")
        if cached is not None and cached[0] == stamp:
            return cached[1]
        if self.is_json_schema:
            props = self.parameters.get("properties", {})
            required = set(self.parameters.get("required", []))
            parts = []
            for k, v in props.items():
                ptype = v.get("type", "any") if isinstance(v, dict) else "any"
                opt = "" if k in required else "?"
                parts.append(f"{k}{opt}: {ptype}")
            params = ", ".join(parts)
        else:
            params = ", ".join(f"{k}: {v}" for k, v in self.parameters.items())
        rendered = f"  {self.name}({params})\n    {self.description}"
        self.__dict__["_spec_text_cache"] = (stamp, rendered)
        return rendered

    def _cached_api_schema(self) -> dict[str, Any]:
        from looplet.conversation import _value_stamp

        stamp = (self.name, self.description, _value_stamp(self.parameters))
        cached = self.__dict__.get("_api_schema_cache")
        if cached is not None and cached[0] == stamp:
            return cached[1]
        schema = {
            "name": self.name,
            "description": self.description,
            "input_schema": fast_clone(self.parameters)
            if self.is_json_schema
            else self.to_json_schema(),
        }
        self.__dict__["_api_schema_cache"] = (stamp, schema)
        return schema

    def to_api_schema(self) -> dict[str, Any]:
        """Generate API-compatible tool schema for native tool calling.

        When ``parameters`` is already JSON Schema, it is used directly
        as the ``input_schema``. Compatibility inputs use the same
        normalization as dispatch and introspection.
        """
        if self.is_json_schema:
            return {
                "name": self.name,
                "description": self.description,
                "input_schema": self.parameters,
            }
        return fast_clone(self._cached_api_schema())

    def to_json_schema(self) -> dict[str, Any]:
        """Return the parameter schema as a JSON Schema object.

        Preserves JSON Schema constraints and cartridge descriptors.
        Shorthand type aliases and optional markers are normalized here;
        unknown descriptions retain the legacy string type. The public
        ``parameters`` mapping remains editable, so this view is not cached.
        """
        if self.is_json_schema:
            return dict(self.parameters)
        properties: dict[str, Any] = {}
        required: list[str] = []
        aliases = {
            "str": "string",
            "string": "string",
            "int": "integer",
            "integer": "integer",
            "float": "number",
            "number": "number",
            "bool": "boolean",
            "boolean": "boolean",
            "list": "array",
            "array": "array",
            "dict": "object",
            "object": "object",
        }
        for name, descriptor in self.parameters.items():
            if isinstance(descriptor, dict):
                property_schema = fast_clone(descriptor)
                declared_type = property_schema.get("type")
                optional = False
                if isinstance(declared_type, str):
                    type_text = declared_type.strip()
                    optional = type_text.lower().startswith("(optional)")
                    if optional:
                        type_text = type_text[len("(optional)") :].strip()
                    property_schema["type"] = aliases.get(type_text.lower(), type_text)
                properties[name] = property_schema
                if "default" not in descriptor and not optional:
                    required.append(name)
            else:
                text = str(descriptor).strip()
                optional = text.lower().startswith("(optional)")
                type_text = text[len("(optional)") :].strip() if optional else text
                properties[name] = {
                    "type": aliases.get(type_text.lower(), "string"),
                    "description": str(descriptor),
                }
                if not optional:
                    required.append(name)
        return {
            "type": "object",
            "properties": properties,
            "required": required,
        }


@overload
def tool(
    fn: Callable[..., Any],
    *,
    name: str | None = None,
    description: str | None = None,
    concurrent_safe: bool | Callable[[dict[str, Any]], bool] = False,
    read_only: bool | Callable[[dict[str, Any]], bool] = False,
    destructive: bool | Callable[[dict[str, Any]], bool] = False,
    free: bool = False,
    timeout_s: float | None = None,
    result_is_view: bool = False,
    origin: str | None = None,
) -> ToolSpec: ...


@overload
def tool(
    fn: None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    concurrent_safe: bool | Callable[[dict[str, Any]], bool] = False,
    read_only: bool | Callable[[dict[str, Any]], bool] = False,
    destructive: bool | Callable[[dict[str, Any]], bool] = False,
    free: bool = False,
    timeout_s: float | None = None,
    result_is_view: bool = False,
    origin: str | None = None,
) -> Callable[[Callable[..., Any]], ToolSpec]: ...


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    concurrent_safe: bool | Callable[[dict[str, Any]], bool] = False,
    read_only: bool | Callable[[dict[str, Any]], bool] = False,
    destructive: bool | Callable[[dict[str, Any]], bool] = False,
    free: bool = False,
    timeout_s: float | None = None,
    result_is_view: bool = False,
    origin: str | None = None,
) -> ToolSpec | Callable[[Callable[..., Any]], ToolSpec]:
    """Create a :class:`ToolSpec` from a Python callable.

    The decorator is the beginner-friendly path for tool construction:
    parameter names and required/optional status come from the function
    signature, JSON Schema types come from type hints, and the first
    docstring line becomes the description when one is not provided.

    Partials use the underlying callable's name and effective signature.
    Callable instances use their class name and class or ``__call__`` docstring.
    Explicit ``name`` and ``description`` values override inferred metadata.

    Examples::

        @tool(description="Search the docs.")
        def search(query: str, limit: int = 5) -> dict:
            ...

        tools = tools_from([search])

    ``@tool`` without parentheses is also supported. The decorated name
    is a plain ``ToolSpec`` so advanced users can inspect or mutate it.
    """

    def _build(inner: Callable[..., Any]) -> ToolSpec:
        target = _callable_target(inner)
        return ToolSpec(
            name=name or getattr(target, "__name__", type(target).__name__),
            description=description or _description_from_callable(target),
            parameters=_schema_from_callable(inner),
            execute=inner,
            concurrent_safe=concurrent_safe,
            read_only=read_only,
            destructive=destructive,
            free=free,
            timeout_s=timeout_s,
            result_is_view=result_is_view,
            origin=origin,
        )

    if fn is None:
        return _build
    return _build(fn)


def tools_from(
    specs_or_callables: list[ToolSpec | Callable[..., Any]]
    | tuple[ToolSpec | Callable[..., Any], ...],
    *,
    include_think: bool = False,
    include_done: bool = False,
    include_result_tools: bool = False,
    include_artifact_tools: bool = False,
    done_name: str = "done",
    done_parameters: dict[str, Any] | None = None,
    validate: bool = False,
) -> BaseToolRegistry:
    """Build a ``BaseToolRegistry`` from ``ToolSpec`` objects or callables.

    Items produced by ``@tool`` are registered directly. Plain callables
    are converted with ``tool(callable)`` first, which makes quick
    prototypes terse without hiding the underlying ``ToolSpec`` model.

    ``include_think`` and ``include_done`` add looplet's standard helper
    tools after user tools; ``done_parameters`` customizes the completion
    payload while preserving the decorator-first construction path.
    ``include_result_tools`` grants read-only access to retained evidence.
    ``include_artifact_tools`` adds ``read_artifact_slice`` and
    ``search_artifact`` for spilled artifact retrieval.
    It adds bounded listing, paged reads, and literal search as native tools.
    Set ``validate=True`` to check top-level types, nullability, and enums
    before effects. Nested schemas and other constraints remain tool-owned.
    The default retains the base registry's argument-name checks.
    """
    if validate:
        from looplet.validation import ValidatingToolRegistry  # noqa: PLC0415

        registry: BaseToolRegistry = ValidatingToolRegistry()
        register = registry.register_typed
    else:
        registry = BaseToolRegistry()
        register = registry.register
    for item in specs_or_callables:
        spec = item if isinstance(item, ToolSpec) else cast(ToolSpec, tool(item))
        register(spec)
    if include_think:
        register_think_tool(registry)
    if include_done:
        register_done_tool(registry, name=done_name, parameters=done_parameters)
    if include_result_tools:
        from looplet.builtin_tools.tool_results import SPECS  # noqa: PLC0415

        for spec in SPECS:
            register(spec)
    if include_artifact_tools:
        from looplet.builtin_tools.tool_results import ARTIFACT_SPECS  # noqa: PLC0415

        for spec in ARTIFACT_SPECS:
            register(spec)
    return registry


@dataclass(frozen=True)
class ToolView:
    """Model-visible tools for one turn; registry dispatch remains unchanged."""

    names: tuple[str, ...]
    catalog_text: str
    schemas: tuple[dict[str, Any], ...]

    @property
    def version(self) -> str:
        """Stable fingerprint of the catalog and native schemas."""
        payload = json.dumps(
            {"catalog": self.catalog_text, "schemas": self.schemas},
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(slots=True)
class _PreparedToolCall:
    call: ToolCall
    spec: ToolSpec
    ctx: ToolContext | None
    exec_kwargs: dict[str, Any]
    started_at: float
    warning_start: int


class BaseToolRegistry:
    """Domain-agnostic tool registry with dispatch.

    Subclass this and call _register() in __init__ to add tools.
    dispatch() handles execution, timing, and error wrapping.
    dispatch_batch() partitions concurrent-safe vs serial calls for
    efficient execution.
    """

    def __init__(self, *, retain_results: bool = True) -> None:
        from looplet._storage import DiskBackedDict  # noqa: PLC0415

        self._tools: dict[str, ToolSpec] = {}
        self._resources: dict[str, Any] = {}
        self._retain_results = retain_results
        self._evidence_results: Any = DiskBackedDict(lambda v: v, lambda v: v)

    def set_resources(self, resources: dict[str, Any]) -> None:
        """Provide the shared-resource registry for tool DI.

        Tools whose ``ToolSpec.requires`` lists a resource name receive
        the resolved instance through ``ctx.resources[name]`` at
        dispatch time. Cartridge's ``cartridge_to_preset`` calls
        this with the loaded ``resources/<name>.py`` builders' output;
        in-process callers can call it directly to wire a registry.
        """
        self._resources = dict(resources or {})

    @property
    def resources(self) -> dict[str, Any]:
        """Return a snapshot of the shared resource registry.

        The mapping is copied so callers cannot replace registry entries,
        while values retain identity for hooks and tools that share a live
        cartridge resource.
        """
        return dict(self._resources)

    def _validate_spec_callable(self, spec: ToolSpec) -> None:
        try:
            signature = inspect.signature(spec.execute)
        except (TypeError, ValueError):
            signature = None
        if signature is not None:
            positional_only = [
                name
                for name, parameter in signature.parameters.items()
                if parameter.kind == inspect.Parameter.POSITIONAL_ONLY
            ]
            if positional_only:
                raise TypeError(
                    f"Tool {spec.name!r} has positional-only parameters: {positional_only}. "
                    "Use a keyword-compatible wrapper."
                )
        spec.sync_required_parameters_from_callable()
        if spec._accepts_ctx is None:
            spec._accepts_ctx = _accepts_ctx(spec.execute)

    def register(self, spec: ToolSpec) -> None:
        """Register a ToolSpec by name.

        Args:
            spec: The tool specification to register.

        Warns (via ``logging.getLogger(__name__).warning``) when a
        tool with the same name is already registered - silent
        overwrites are a common source of bugs when composing
        multiple ``Skill`` bundles that happen to share a tool name.
        """
        self._validate_spec_callable(spec)
        if spec.name in self._tools:
            existing = self._tools[spec.name]
            # Suppress the warning when the "new" registration is the
            # *same object* as the existing one. This is the common
            # case when a child cartridge inherits a built-in tool
            # via ``extends:`` and the same built-in is also listed in
            # its own ``builtin_tools:``. The two registrations point
            # at the same ToolSpec; warning would be noise.
            if existing is not spec:
                import logging  # noqa: PLC0415

                logging.getLogger(__name__).warning(
                    "Tool %r is already registered - overwriting. "
                    "This usually indicates a name collision between skills "
                    "or tool bundles; give one of them a unique name.",
                    spec.name,
                )
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        """Return the registered :class:`ToolSpec` for ``name``, or ``None``."""
        return self._tools.get(name)

    def replace(self, spec: ToolSpec) -> ToolSpec | None:
        """Explicitly register or overwrite ``spec`` without collision warnings."""
        self._validate_spec_callable(spec)
        previous = self._tools.get(spec.name)
        self._tools[spec.name] = spec
        return previous

    def unregister(self, name: str) -> ToolSpec:
        """Remove and return a registered tool. Unknown names raise ``KeyError``."""
        return self._tools.pop(name)

    def clear(self) -> None:
        """Remove all registered tools while preserving retained result stores."""
        self._tools.clear()

    def tools_for_origin(self, origin: str) -> list[ToolSpec]:
        """Return all registered tools tagged with ``origin`` in registration order."""
        return [spec for spec in self._tools.values() if spec.origin == origin]

    def sync_origin(
        self,
        origin: str,
        specs: Sequence[ToolSpec],
        *,
        protected: Collection[str] = (),
        allow_override_origins: Collection[str | None] = (),
        resources: Mapping[str, Any] | None = None,
    ) -> dict[str, tuple[str, ...]]:
        """Atomically synchronize all tools belonging to ``origin``.

        Validates every incoming tool before mutating registry state:
        - Rejects empty ``origin`` strings and duplicate names within ``specs``.
        - Rejects modifications or removals of any tool name in ``protected``.
        - Rejects overwriting a tool owned by another origin unless that
          origin appears in ``allow_override_origins``.

        Returns a summary dict with ``added``, ``updated``, and ``removed``
        tool-name tuples.
        """
        if not isinstance(origin, str) or not origin.strip():
            raise ValueError("origin must be a non-empty string")
        protected_set = set(protected)
        override_set = set(allow_override_origins)
        prepared: list[ToolSpec] = []
        seen_names: set[str] = set()
        for raw_spec in specs:
            if raw_spec.name in seen_names:
                raise ValueError(f"Duplicate tool {raw_spec.name!r} in sync_origin({origin!r})")
            seen_names.add(raw_spec.name)
            if raw_spec.name in protected_set:
                raise ValueError(
                    f"Tool {raw_spec.name!r} is protected and cannot be modified by origin {origin!r}"
                )
            existing = self._tools.get(raw_spec.name)
            if (
                existing is not None
                and existing.origin != origin
                and existing.origin not in override_set
            ):
                raise ValueError(
                    f"Tool {raw_spec.name!r} is owned by origin {existing.origin!r} "
                    f"and cannot be overwritten by origin {origin!r}"
                )
            stamped = (
                raw_spec if raw_spec.origin == origin else _dc_replace(raw_spec, origin=origin)
            )
            self._validate_spec_callable(stamped)
            prepared.append(stamped)

        removable = [
            name
            for name, existing in self._tools.items()
            if existing.origin == origin and name not in seen_names
        ]
        for name in removable:
            if name in protected_set:
                raise ValueError(
                    f"Tool {name!r} is protected and cannot be removed by origin {origin!r}"
                )

        added: list[str] = []
        updated: list[str] = []
        for name in removable:
            self.unregister(name)
        for spec in prepared:
            if spec.name in self._tools:
                updated.append(spec.name)
            else:
                added.append(spec.name)
            self.replace(spec)
        if resources is not None:
            self._resources.update(resources)
        return {
            "added": tuple(added),
            "updated": tuple(updated),
            "removed": tuple(removable),
        }

    # Backward-compat alias
    _register = register

    def tool(
        self,
        fn: Callable[..., Any] | None = None,
        **tool_kwargs: Any,
    ) -> Any:
        """Decorator: build a :class:`ToolSpec` from ``fn`` and register it.

        One-step alternative to ``@tool`` + ``registry.register(...)`` /
        ``tools_from([...])`` for inline agents::

            registry = BaseToolRegistry()

            @registry.tool
            def read_file(path: str) -> dict:
                ...

            @registry.tool(concurrent_safe=True)
            def http_get(url: str) -> dict:
                ...

        Accepts the same keyword arguments as the module-level
        :func:`tool` decorator. Returns the underlying :class:`ToolSpec`
        so it can still be inspected, mutated, or re-registered.
        """

        def _wrap(inner: Callable[..., Any]) -> ToolSpec:
            spec = tool(inner, **tool_kwargs) if tool_kwargs else cast(ToolSpec, tool(inner))
            self.register(spec)
            return spec

        if fn is None:
            return _wrap
        return _wrap(fn)

    @property
    def tool_names(self) -> list[str]:
        """Names of all registered tools."""
        return list(self._tools.keys())

    @property
    def tool_specs(self) -> dict[str, ToolSpec]:
        """Snapshot of registered tool specifications for contract validation."""
        return dict(self._tools)

    def _new_empty_clone(self) -> BaseToolRegistry:
        return BaseToolRegistry(retain_results=self._retain_results)

    def clone(
        self,
        *,
        include: Collection[str] | None = None,
        exclude: Collection[str] = (),
        resources: Mapping[str, Any] | None = None,
        deep_copy_parameters: bool = False,
    ) -> BaseToolRegistry:
        """Return an independent registry copy with optional filtering and resources."""
        excluded = set(exclude)
        included = set(include) if include is not None else None
        cloned_reg = self._new_empty_clone()
        cloned_reg.set_resources(
            dict(resources) if resources is not None else dict(self._resources)
        )
        for name, spec in self._tools.items():
            if name in excluded or (included is not None and name not in included):
                continue
            spec_copy = copy.copy(spec)
            spec_copy.requires = list(getattr(spec, "requires", ()))
            spec_copy.tags = list(getattr(spec, "tags", ()))
            spec_copy.render = dict(getattr(spec, "render", {}))
            spec_copy.capabilities = list(getattr(spec, "capabilities", ()))
            if deep_copy_parameters:
                spec_copy.parameters = copy.deepcopy(spec.parameters)
            cloned_reg.replace(spec_copy)
        return cloned_reg

    def tool_catalog_text(self) -> str:
        """Format all registered tools for LLM prompt inclusion."""
        lines = ["Available tools:"]
        for spec in self._tools.values():
            lines.append(spec.spec_text())
        return "\n".join(lines)

    def tool_view(self, names: Sequence[str] | None = None) -> ToolView:
        """Select model-visible tools without restricting registry dispatch."""
        from looplet.conversation import _value_stamp

        if names is None:
            specs = tuple(self._tools.values())
            names_key: tuple[str, ...] | None = None
        else:
            names_key = tuple(names)
            if len(set(names_key)) != len(names_key):
                raise ValueError("Duplicate tool names in tool view")
            unknown = set(names_key) - self._tools.keys()
            if unknown:
                raise ValueError(f"Unknown tools in tool view: {sorted(unknown)}")
            specs = tuple(self._tools[name] for name in names_key)
        view_cache: dict[Any, tuple[Any, ToolView]] = self.__dict__.setdefault("_view_cache", {})
        stamp = tuple((id(s), s.name, s.description, _value_stamp(s.parameters)) for s in specs)
        cached = view_cache.get(names_key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        view = ToolView(
            names=tuple(spec.name for spec in specs),
            catalog_text="\n".join(["Available tools:", *(spec.spec_text() for spec in specs)]),
            schemas=tuple(spec._cached_api_schema() for spec in specs),
        )
        if len(view_cache) >= 16:
            view_cache.clear()
        view_cache[names_key] = (stamp, view)
        return view

    def prepare_call(self, call: ToolCall) -> None:
        """Apply the selected tool's preparation before policy decisions."""
        spec = self._tools.get(call.tool)
        if spec is not None and type(spec).prepare_args is not ToolSpec.prepare_args:
            stamp = (call.tool, id(spec))
            if call.metadata.get("_looplet_prepared_args") == stamp:
                return
            call.args = spec.prepare_args(call.args)
            call.metadata["_looplet_prepared_args"] = stamp

    def _prepare_dispatch(
        self,
        call: ToolCall,
        *,
        ctx: ToolContext | None,
        _parameter_schema: dict[str, Any] | None = None,
    ) -> _PreparedToolCall | ToolResult:
        clean_args = {k: v for k, v in call.args.items() if not k.startswith("__")}

        if call.tool not in self._tools:
            hint = suggest_similar(call.tool, self.tool_names)
            did_you_mean = f" Did you mean {hint!r}?" if hint else ""
            error = ToolError(
                kind=ErrorKind.VALIDATION,
                message=(
                    f"Unknown tool: {call.tool!r}.{did_you_mean} Available: {self.tool_names}"
                ),
                retriable=False,
                recovery_hint=(
                    f"Did you mean '{hint}'?" if hint else f"Available tools: {self.tool_names}"
                ),
            )
            return ToolResult(
                tool=call.tool,
                args_summary=_summarize_args_dict(clean_args),
                data=None,
                error=error.message,
                error_detail=error,
                call_id=call.call_id,
            )

        spec = self._tools[call.tool]
        if ctx is not None and ctx.cancel_token is not None and ctx.cancel_token.is_cancelled:
            error = ToolError(
                kind=ErrorKind.CANCELLED,
                message="Tool execution cancelled before dispatch",
                retriable=False,
            )
            return ToolResult(
                tool=call.tool,
                args_summary=self._summarize_args(call),
                data=None,
                error=error.message,
                error_detail=error,
                call_id=call.call_id,
            )

        if spec.capabilities:
            policy = getattr(ctx, "execution_policy", None) if ctx is not None else None
            if policy is None or not policy.allows(spec.capabilities):
                missing = (
                    tuple(spec.capabilities)
                    if policy is None
                    else policy.missing(spec.capabilities)
                )
                error = ToolError(
                    kind=ErrorKind.PERMISSION_DENIED,
                    message=(
                        f"Tool '{spec.name}' requires unavailable capabilities: "
                        f"{', '.join(missing)}"
                    ),
                    retriable=False,
                    context={"missing_capabilities": list(missing)},
                )
                return ToolResult(
                    tool=call.tool,
                    args_summary=self._summarize_args(call),
                    data=None,
                    error=error.message,
                    error_detail=error,
                    call_id=call.call_id,
                )

        if spec._accepts_ctx is None:
            spec._accepts_ctx = _accepts_ctx(spec.execute)

        # Preserve argument bytes exactly. Whitespace normalization is a
        # tool-specific concern because strings may be source text, secrets,
        # fixed-width records, or shell commands.
        sanitized = dict(clean_args)
        exec_kwargs: dict[str, Any] = dict(sanitized)
        if spec._accepts_ctx:
            exec_kwargs["ctx"] = ctx

        if spec.requires:
            if not spec._accepts_ctx:
                import logging  # noqa: PLC0415

                logging.getLogger(__name__).warning(
                    "Tool %r declares requires=%s but its execute signature has no "
                    "``ctx`` parameter - the resources won't reach the tool.",
                    spec.name,
                    spec.requires,
                )
            else:
                live_ctx = exec_kwargs.get("ctx")
                if live_ctx is None:
                    live_ctx = ToolContext()
                    exec_kwargs["ctx"] = live_ctx
                for req_name in spec.requires:
                    if req_name in self._resources:
                        live_ctx.resources[req_name] = self._resources[req_name]
                    elif req_name == "tool_result_store":
                        live_ctx.resources[req_name] = self

        parameters = spec.to_json_schema() if _parameter_schema is None else _parameter_schema
        known_params = list(parameters.get("properties", {}))
        required = parameters.get("required", [])
        if "_raw_arg" in exec_kwargs and len(required) == 1:
            raw = exec_kwargs.pop("_raw_arg")
            target_param = required[0]
            if target_param not in exec_kwargs:
                exec_kwargs[target_param] = raw
                sanitized[target_param] = raw
                sanitized.pop("_raw_arg", None)

        for param in required:
            if param not in sanitized:
                continue
            value = sanitized[param]
            parameter_schema = parameters.get("properties", {}).get(param, {})
            parameter_type = parameter_schema.get("type")
            nullable = (
                parameter_type is None
                and ("enum" not in parameter_schema or None in parameter_schema["enum"])
            ) or (
                parameter_type == "null"
                or (isinstance(parameter_type, list) and "null" in parameter_type)
            )
            if (value is None and not nullable) or (
                not spec.is_json_schema and isinstance(value, str) and not value.strip()
            ):
                schema_hint = _format_param_hint(spec)
                error = ToolError(
                    kind=ErrorKind.VALIDATION,
                    message=(
                        f"Tool '{spec.name}' received empty value for required argument "
                        f"'{param}'. Provide a non-empty value. Expected: {schema_hint}"
                    ),
                    retriable=True,
                    recovery_hint={
                        "empty_param": param,
                        "expected": dict(spec.parameters or {}),
                    },
                )
                return ToolResult(
                    tool=call.tool,
                    args_summary=self._summarize_args(call),
                    data=None,
                    error=error.message,
                    error_detail=error,
                    call_id=call.call_id,
                )

        missing = [param for param in required if param not in sanitized]
        unknown = [arg for arg in sanitized if arg not in known_params]
        if unknown:
            first = unknown[0]
            hint = suggest_similar(first, known_params)
            did_you_mean = f" Did you mean {hint!r}?" if hint else ""
            schema_hint = _format_param_hint(spec)
            error = ToolError(
                kind=ErrorKind.VALIDATION,
                message=(
                    f"Tool {spec.name!r} got unexpected argument"
                    f"{'s' if len(unknown) > 1 else ''}: {unknown}."
                    f"{did_you_mean} Expected: {schema_hint}"
                ),
                retriable=False,
                recovery_hint={
                    "unexpected": unknown,
                    "did_you_mean": hint,
                    "expected": dict(spec.parameters or {}),
                },
            )
            return ToolResult(
                tool=call.tool,
                args_summary=self._summarize_args(call),
                data=None,
                error=error.message,
                error_detail=error,
                call_id=call.call_id,
            )
        if missing:
            schema_hint = _format_param_hint(spec)
            provided = sorted(sanitized.keys()) if sanitized else []
            error = ToolError(
                kind=ErrorKind.VALIDATION,
                message=(
                    f"Tool '{spec.name}' missing required argument"
                    f"{'s' if len(missing) > 1 else ''}: {missing}. "
                    f"You provided: {provided}. Expected: {schema_hint}"
                ),
                retriable=False,
                recovery_hint={
                    "missing": missing,
                    "provided": provided,
                    "expected": dict(spec.parameters or {}),
                },
            )
            return ToolResult(
                tool=call.tool,
                args_summary=self._summarize_args(call),
                data=None,
                error=error.message,
                error_detail=error,
                call_id=call.call_id,
            )

        return _PreparedToolCall(
            call=call,
            spec=spec,
            ctx=ctx,
            exec_kwargs=exec_kwargs,
            started_at=time.time(),
            warning_start=len(ctx.warnings) if ctx is not None else 0,
        )

    def dispatch(self, call: ToolCall, *, ctx: ToolContext | None = None) -> ToolResult:
        """Execute a tool call and return the result with provenance.

        Strips dunder args (``__*``), wraps exceptions into error fields,
        and records wall-clock timing in duration_ms.

        When ``ctx`` is supplied and the tool's ``execute`` callable declares
        a ``ctx`` parameter, it is threaded through. If ``ctx.cancel_token``
        has been cancelled, the tool is skipped and a cancellation error is
        returned without invoking ``execute``.
        """
        self.prepare_call(call)
        prepared = self._prepare_dispatch(call, ctx=ctx)
        if isinstance(prepared, ToolResult):
            return prepared
        spec = prepared.spec
        exec_kwargs = prepared.exec_kwargs
        t0 = prepared.started_at
        # Snapshot the warnings list length on the shared ctx (if any)
        # so we can slice out only those added during this call. This
        # keeps per-call ToolResult.warnings scoped to the invocation
        # that produced them, while the caller's long-lived ctx still
        # accumulates the full history for its own observability.
        warn_start = prepared.warning_start

        try:
            # Enforce framework-level timeout when ToolSpec.timeout_s is set.
            if spec.timeout_s is not None and spec.timeout_s > 0:
                result_data = self._execute_with_timeout(spec, exec_kwargs, spec.timeout_s)
            else:
                result_data = spec.execute(**exec_kwargs)
            # If the tool returned a coroutine (async def tool), run it
            # synchronously so async tools work in the sync loop without
            # requiring the caller to manage the bridge.  The timeout
            # (if set) is threaded through to the asyncio runner.
            if inspect.isawaitable(result_data):
                import asyncio  # noqa: PLC0415

                _async_timeout = spec.timeout_s

                async def _run_with_timeout(coro: Any, timeout: float | None) -> Any:
                    if timeout is not None and timeout > 0:
                        return await asyncio.wait_for(coro, timeout=timeout)
                    return await coro

                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None
                if loop is not None and loop.is_running():
                    # Inside an async context - run in a thread to avoid
                    # blocking the event loop.
                    import concurrent.futures  # noqa: PLC0415

                    _effective_timeout = _async_timeout or 120
                    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                    future = pool.submit(
                        asyncio.run, _run_with_timeout(result_data, _async_timeout)
                    )  # pyright: ignore[reportArgumentType]
                    try:
                        result_data = future.result(timeout=_effective_timeout)
                    finally:
                        pool.shutdown(wait=False, cancel_futures=True)
                else:
                    result_data = asyncio.run(_run_with_timeout(result_data, _async_timeout))  # pyright: ignore[reportArgumentType]
        except Exception as e:
            _te = _classify_exception(e)
            # Even on failure, surface any warnings the tool had
            # already emitted before it raised - they often diagnose
            # the root cause (e.g. "heuristic X fell back to …").
            warns = (
                list(ctx.warnings[warn_start:])
                if ctx is not None and len(ctx.warnings) > warn_start
                else []
            )
            return ToolResult(
                tool=call.tool,
                args_summary=self._summarize_args(call),
                data=None,
                error=_te.message,
                error_detail=_te,
                duration_ms=(time.time() - t0) * 1000,
                call_id=call.call_id,
                warnings=warns,
                metadata=(
                    {"execution_status": "effect_unknown"}
                    if _te.context.get("effect_unknown") is True
                    else {}
                ),
            )

        elapsed = (time.time() - t0) * 1000
        result_key, retention_metadata = self._retain_result(call, result_data)
        warns = (
            list(ctx.warnings[warn_start:])
            if ctx is not None and len(ctx.warnings) > warn_start
            else []
        )
        if retention_metadata:
            warns.append("Result retention unavailable; original output remains in run evidence.")

        return ToolResult(
            tool=call.tool,
            args_summary=self._summarize_args(call),
            data=result_data,
            duration_ms=elapsed,
            result_key=result_key,
            call_id=call.call_id,
            warnings=warns,
            metadata={
                **retention_metadata,
                **({"result_is_view": True} if spec.result_is_view else {}),
                **({"render": dict(spec.render)} if spec.render else {}),
            },
        )

    async def async_dispatch(
        self,
        call: ToolCall,
        *,
        ctx: ToolContext | None = None,
    ) -> ToolResult:
        """Execute one tool without blocking the caller's event loop.

        Coroutine tools run directly; synchronous tools run in a worker
        thread. Validation, dependency injection, cancellation, and result
        shaping use the same preparation contract as synchronous dispatch.
        External result stores must be thread-safe and run in workers.
        Cancellation drains started retention writes before returning.
        """
        import asyncio  # noqa: PLC0415

        self.prepare_call(call)
        prepared = self._prepare_dispatch(call, ctx=ctx)
        if isinstance(prepared, ToolResult):
            return prepared
        spec = prepared.spec

        async def _execute() -> Any:
            if inspect.iscoroutinefunction(spec.execute):
                result = spec.execute(**prepared.exec_kwargs)
            else:
                result = await asyncio.to_thread(spec.execute, **prepared.exec_kwargs)
            if inspect.isawaitable(result):
                result = await result
            return result

        try:
            if spec.timeout_s is not None and spec.timeout_s > 0:
                result_data = await asyncio.wait_for(_execute(), timeout=spec.timeout_s)
            else:
                result_data = await _execute()
        except Exception as exc:
            error = _classify_exception(exc)
            warnings = (
                list(ctx.warnings[prepared.warning_start :])
                if ctx is not None and len(ctx.warnings) > prepared.warning_start
                else []
            )
            return ToolResult(
                tool=call.tool,
                args_summary=self._summarize_args(call),
                data=None,
                error=error.message,
                error_detail=error,
                duration_ms=(time.time() - prepared.started_at) * 1000,
                call_id=call.call_id,
                warnings=warnings,
                metadata=(
                    {"execution_status": "effect_unknown"}
                    if error.context.get("effect_unknown") is True
                    else {}
                ),
            )

        if self._external_result_store() is None:
            result_key, retention_metadata = self._retain_result(call, result_data)
        else:
            from looplet.checkpoint import _run_persistence

            result_key, retention_metadata = await _run_persistence(
                self._retain_result, call, result_data
            )
        warnings = (
            list(ctx.warnings[prepared.warning_start :])
            if ctx is not None and len(ctx.warnings) > prepared.warning_start
            else []
        )
        if retention_metadata:
            warnings.append(
                "Result retention unavailable; original output remains in run evidence."
            )
        return ToolResult(
            tool=call.tool,
            args_summary=self._summarize_args(call),
            data=result_data,
            duration_ms=(time.time() - prepared.started_at) * 1000,
            result_key=result_key,
            call_id=call.call_id,
            warnings=warnings,
            metadata={
                **retention_metadata,
                **({"result_is_view": True} if spec.result_is_view else {}),
                **({"render": dict(spec.render)} if spec.render else {}),
            },
        )

    async def async_dispatch_batch(
        self,
        calls: list[ToolCall],
        *,
        ctx: ToolContext | Sequence[ToolContext | None] | None = None,
        max_concurrent: int | None = None,
        cancel_on_sibling_error: bool = False,
        settled_out: dict[int, ToolResult] | None = None,
    ) -> list[ToolResult]:
        """Dispatch calls asynchronously while preserving input order.

        Refill free slots within consecutive concurrent-safe groups.
        ``max_concurrent`` bounds dispatch tasks; ``None`` allows the whole group.
        Cancelled concurrent groups drain their started dispatches and populate
        ``settled_out`` (when provided) with completed sibling results by call index.
        """
        import asyncio  # noqa: PLC0415
        from dataclasses import replace  # noqa: PLC0415

        if not calls:
            return []
        if max_concurrent is not None and (
            isinstance(max_concurrent, bool)
            or not isinstance(max_concurrent, int)
            or max_concurrent <= 0
        ):
            raise ValueError("max_concurrent must be a positive integer")
        ctxs: list[ToolContext | None] | None = list(ctx) if isinstance(ctx, Sequence) else None
        shared_ctx: ToolContext | None = None if ctxs is not None else cast(ToolContext | None, ctx)
        if ctxs is not None and len(ctxs) != len(calls):
            raise ValueError("ctx sequence length must match calls length")

        sibling_token = CancelToken() if cancel_on_sibling_error else None

        def _wrap_ctx(call_ctx: ToolContext | None) -> ToolContext | None:
            if sibling_token is None:
                return call_ctx
            if call_ctx is None:
                return ToolContext(cancel_token=sibling_token)
            if call_ctx.cancel_token is None:
                return replace(call_ctx, cancel_token=sibling_token)
            return replace(call_ctx, cancel_token=call_ctx.cancel_token.create_child(sibling_token))

        async def _dispatch(call: ToolCall, call_ctx: ToolContext | None) -> ToolResult:
            res = await self.async_dispatch(call, ctx=_wrap_ctx(call_ctx))
            if sibling_token is not None and res.error is not None:
                sibling_token.cancel()
            return res

        results: list[ToolResult] = []
        offset = 0
        for batch in self._partition_calls(calls):
            batch_calls = batch["calls"]
            batch_ctxs = ctxs[offset : offset + len(batch_calls)] if ctxs is not None else None
            if batch["concurrent"] and len(batch_calls) > 1:
                worker_limit = min(max_concurrent or len(batch_calls), len(batch_calls))
                batch_results: list[ToolResult | None] = [None] * len(batch_calls)
                remaining = iter(enumerate(batch_calls))
                pending: dict[asyncio.Task[ToolResult], int] = {}
                cancelled: asyncio.CancelledError | None = None
                try:
                    while True:
                        while len(pending) < worker_limit:
                            entry = next(remaining, None)
                            if entry is None:
                                break
                            index, call = entry
                            call_ctx = batch_ctxs[index] if batch_ctxs is not None else shared_ctx
                            future = asyncio.create_task(_dispatch(call, call_ctx))
                            pending[future] = index
                        if not pending:
                            break
                        completed, _ = await asyncio.wait(
                            pending, return_when=asyncio.FIRST_COMPLETED
                        )
                        for future in completed:
                            done_idx = pending.pop(future)
                            done_res = future.result()
                            batch_results[done_idx] = done_res
                            if settled_out is not None:
                                settled_out[offset + done_idx] = done_res
                except asyncio.CancelledError as error:
                    cancelled = error
                finally:
                    pending_items = list(pending.items())
                    for future, _ in pending_items:
                        future.cancel()
                    drained = asyncio.gather(
                        *(future for future, _ in pending_items), return_exceptions=True
                    )
                    while not drained.done():
                        try:
                            await asyncio.shield(drained)
                        except asyncio.CancelledError as error:
                            cancelled = cancelled or error
                    if settled_out is not None:
                        for (_, done_idx), outcome in zip(
                            pending_items, drained.result(), strict=True
                        ):
                            if isinstance(outcome, ToolResult):
                                settled_out[offset + done_idx] = outcome
                    if cancelled is not None:
                        raise cancelled
                results.extend(cast(list[ToolResult], batch_results))
            elif batch_ctxs is not None:
                for sub_idx, (call, call_ctx) in enumerate(zip(batch_calls, batch_ctxs)):
                    sub_res = await _dispatch(call, call_ctx)
                    results.append(sub_res)
                    if settled_out is not None:
                        settled_out[offset + sub_idx] = sub_res
            else:
                for sub_idx, call in enumerate(batch_calls):
                    sub_res = await _dispatch(call, shared_ctx)
                    results.append(sub_res)
                    if settled_out is not None:
                        settled_out[offset + sub_idx] = sub_res
            offset += len(batch_calls)
        return results

    def _external_result_store(self) -> Any:
        store = self._resources.get("tool_result_store")
        return store if callable(getattr(store, "store_result", None)) else None

    def _retain_result(self, call: ToolCall, data: Any) -> tuple[str | None, dict[str, Any]]:
        try:
            return self._store_result(call, data), {}
        except OSError as error:
            return None, {"retention_error": {"type": type(error).__name__, "message": str(error)}}

    def _store_result(self, call: ToolCall, result_data: Any) -> str | None:
        """Retain a detached result independently of its conversation preview."""
        spec = self._tools.get(call.tool)
        if not self._retain_results or (spec is not None and spec.result_is_view):
            return None
        store = self._external_result_store()
        if store is not None:
            return store.store_result(result_data)
        snapshot = json_snapshot(result_data)
        payload = json.dumps(snapshot, sort_keys=True).encode("utf-8")
        key = "sha256:" + hashlib.sha256(payload).hexdigest()
        if key not in self._evidence_results:
            self._evidence_results[key] = snapshot
        return key

    def get_result(self, key: str) -> Any:
        """Return a detached original result by its recorded recall key."""
        store = self._external_result_store()
        if store is not None:
            return store.get_result(key)
        return fast_clone(self._evidence_results[key])

    def list_results(
        self, *, offset: int = 0, limit: int = 10, end_offset: int | None = None
    ) -> dict[str, Any]:
        """List retained result references without returning their payloads."""
        store = self._external_result_store()
        if store is not None:
            if end_offset is not None:
                return store.list_results(offset=offset, limit=limit, end_offset=end_offset)
            return store.list_results(offset=offset, limit=limit)
        from looplet.builtin_tools.tool_results import list_results  # noqa: PLC0415

        return list_results(
            self._evidence_results, offset=offset, limit=limit, end_offset=end_offset
        )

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
        """Read a bounded character page or line range from a retained result or JSON field."""
        store = self._external_result_store()
        if store is not None:
            if start_line is not None or end_line is not None:
                return store.read_result(
                    key,
                    json_pointer=json_pointer,
                    offset=offset,
                    limit=limit,
                    start_line=start_line,
                    end_line=end_line,
                )
            return store.read_result(key, json_pointer=json_pointer, offset=offset, limit=limit)
        from looplet.builtin_tools.tool_results import read_result  # noqa: PLC0415

        return read_result(
            self._evidence_results[key],
            result_key=key,
            json_pointer=json_pointer,
            offset=offset,
            limit=limit,
            start_line=start_line,
            end_line=end_line,
        )

    recall_result = read_result

    def search_result(
        self,
        key: str,
        query: str,
        *,
        json_pointer: str = "",
        offset: int = 0,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Search retained evidence literally and return bounded match excerpts."""
        store = self._external_result_store()
        if store is not None:
            return store.search_result(
                key, query, json_pointer=json_pointer, offset=offset, limit=limit
            )
        from looplet.builtin_tools.tool_results import search_result  # noqa: PLC0415

        return search_result(
            self._evidence_results[key],
            result_key=key,
            query=query,
            json_pointer=json_pointer,
            offset=offset,
            limit=limit,
        )

    def snapshot_results(self) -> dict[str, Any]:
        """Return JSON-safe stored results for checkpoint persistence.

        Subclasses with their own result store can override this method
        together with :meth:`restore_results`.
        """
        store = self._external_result_store()
        if store is not None:
            return store.snapshot_results()
        return {k: fast_clone(self._evidence_results[k]) for k in self._evidence_results}

    def checkpoint_results(self) -> dict[str, Any]:
        """Use a store's durable reference when supported; preserve explicit snapshots."""
        if (
            getattr(self.snapshot_results, "__func__", None)
            is not BaseToolRegistry.snapshot_results
        ):
            return self.snapshot_results()
        store = self._external_result_store()
        capture = getattr(store, "checkpoint_results", None)
        if not callable(capture):
            return self.snapshot_results()
        snapshot = capture()
        if not isinstance(snapshot, dict):
            raise TypeError("Checkpoint result store must return a dictionary")
        return snapshot

    def restore_results(self, snapshot: dict[str, Any]) -> None:
        """Restore detached original outputs from a checkpoint."""
        store = self._external_result_store()
        if store is not None:
            store.restore_results(snapshot)
            return
        if "__looplet_file_result_store_v1__" in snapshot:
            from looplet.result_store import FileToolResultStore

            snapshot = dict(FileToolResultStore.checkpoint_values(snapshot))
        from looplet._storage import DiskBackedDict  # noqa: PLC0415

        spool_dict: DiskBackedDict[Any] = DiskBackedDict(lambda v: v, lambda v: v)
        for k, v in json_snapshot(snapshot).items():
            spool_dict[k] = v
        self._evidence_results = spool_dict

    @staticmethod
    def _execute_with_timeout(spec: ToolSpec, kwargs: dict[str, Any], timeout_s: float) -> Any:
        """Run ``spec.execute(**kwargs)`` in a thread with a deadline.

        Raises :class:`TimeoutError` (caught by dispatch's exception
        handler and classified as ``ErrorKind.TIMEOUT``) if the
        callable does not complete within ``timeout_s`` seconds.

        Uses ``shutdown(wait=False)`` so the caller returns immediately
        on timeout - the orphaned thread finishes on its own.  Avoids
        the ``with ThreadPoolExecutor`` pattern which calls
        ``shutdown(wait=True)`` on exit and blocks until the thread
        completes, defeating the entire purpose of the timeout.
        """
        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(spec.execute, **kwargs)
        try:
            return future.result(timeout=timeout_s)
        except Exception:
            future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            # On success the thread is already done - clean shutdown
            # is instantaneous.  On timeout the thread may still be
            # running; wait=False lets us return immediately.
            pool.shutdown(wait=False)

    def dispatch_batch(
        self,
        calls: list[ToolCall],
        *,
        ctx: ToolContext | Sequence[ToolContext | None] | None = None,
        max_workers: int | None = None,
        cancel_on_sibling_error: bool = False,
    ) -> list[ToolResult]:
        """Dispatch multiple tool calls, preserving original order.

        Partitions consecutive concurrent-safe calls into parallel batches;
        serial (non-concurrent-safe) tools run one at a time. ``ctx`` may be
        a single context forwarded to every call, or a per-call sequence of
        contexts aligned with ``calls``.
        """
        from dataclasses import replace  # noqa: PLC0415

        if not calls:
            return []
        if max_workers is not None and max_workers <= 0:
            raise ValueError("max_workers must be positive")

        ctxs: list[ToolContext | None] | None = list(ctx) if isinstance(ctx, Sequence) else None
        shared_ctx: ToolContext | None = None if ctxs is not None else cast(ToolContext | None, ctx)
        if ctxs is not None and len(ctxs) != len(calls):
            raise ValueError("ctx sequence length must match calls length")

        sibling_token = CancelToken() if cancel_on_sibling_error else None

        def _wrap_ctx(call_ctx: ToolContext | None) -> ToolContext | None:
            if sibling_token is None:
                return call_ctx
            if call_ctx is None:
                return ToolContext(cancel_token=sibling_token)
            if call_ctx.cancel_token is None:
                return replace(call_ctx, cancel_token=sibling_token)
            return replace(call_ctx, cancel_token=call_ctx.cancel_token.create_child(sibling_token))

        if sibling_token is not None:
            if ctxs is not None:
                ctxs = [_wrap_ctx(c) for c in ctxs]
            else:
                shared_ctx = _wrap_ctx(shared_ctx)

        def _dispatch_one(c: ToolCall, call_ctx: ToolContext | None) -> ToolResult:
            res = self.dispatch(c, ctx=call_ctx)
            if sibling_token is not None and res.error is not None:
                sibling_token.cancel()
            return res

        results: list[ToolResult] = []
        offset = 0
        for batch in self._partition_calls(calls):
            batch_calls = batch["calls"]
            batch_ctxs = ctxs[offset : offset + len(batch_calls)] if ctxs is not None else None
            if batch["concurrent"] and len(batch["calls"]) > 1:
                batch_res = self._dispatch_concurrent_batch(
                    batch_calls,
                    ctx=batch_ctxs if batch_ctxs is not None else shared_ctx,
                    max_workers=max_workers,
                    _sibling_token=sibling_token,
                )
                results.extend(batch_res)
            else:
                if batch_ctxs is not None:
                    results.extend(
                        _dispatch_one(c, call_ctx) for c, call_ctx in zip(batch_calls, batch_ctxs)
                    )
                else:
                    results.extend(_dispatch_one(c, shared_ctx) for c in batch_calls)
            offset += len(batch_calls)
        return results

    def _dispatch_concurrent_batch(
        self,
        calls: list[ToolCall],
        *,
        ctx: ToolContext | Sequence[ToolContext | None] | None = None,
        max_workers: int | None = None,
        _sibling_token: CancelToken | None = None,
    ) -> list[ToolResult]:
        """Dispatch a batch of concurrent-safe tools in parallel via ThreadPoolExecutor."""
        ctxs: list[ToolContext | None] | None = list(ctx) if isinstance(ctx, Sequence) else None
        shared_ctx: ToolContext | None = None if ctxs is not None else cast(ToolContext | None, ctx)
        if ctxs is not None and len(ctxs) != len(calls):
            raise ValueError("ctx sequence length must match calls length")

        def _run(c: ToolCall, call_ctx: ToolContext | None) -> ToolResult:
            res = self.dispatch(c, ctx=call_ctx)
            if _sibling_token is not None and res.error is not None:
                _sibling_token.cancel()
            return res

        if len(calls) <= 1:
            call_ctx = ctxs[0] if ctxs else shared_ctx
            return [_run(c, call_ctx) for c in calls]
        worker_count = min(max_workers or 10, len(calls))
        from contextvars import copy_context  # noqa: PLC0415

        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            if ctxs is not None:
                futures = [
                    pool.submit(copy_context().run, _run, c, call_ctx)
                    for c, call_ctx in zip(calls, ctxs)
                ]
            else:
                futures = [pool.submit(copy_context().run, _run, c, shared_ctx) for c in calls]
            return [f.result() for f in futures]

    def _partition_calls(self, calls: list[ToolCall]) -> list[dict[str, Any]]:
        """Partition tool calls into consecutive concurrent/serial batches.

        Consecutive concurrent-safe tools are merged into one batch.
        Non-concurrent tools each get their own single-item batch.
        """
        tools_snapshot = dict(self._tools)
        batches: list[dict[str, Any]] = []
        for call in calls:
            spec = tools_snapshot.get(call.tool)
            is_safe = spec.is_concurrent_safe(call.args) if spec else False
            if batches and batches[-1]["concurrent"] == is_safe and is_safe:
                batches[-1]["calls"].append(call)
            else:
                batches.append({"concurrent": is_safe, "calls": [call]})
        return batches

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Export all tool schemas for native API tool calling."""
        return [spec.to_api_schema() for spec in self._tools.values()]

    def introspect(self) -> dict[str, Any]:
        """Return a machine-readable description of all registered tools.

        Useful for coding agents to discover available tools, their
        parameters, and capabilities at runtime.

        Returns a dict with:
          - ``tool_count``: number of registered tools
          - ``tools``: list of tool metadata dicts with name, description,
            parameters (JSON Schema), concurrent_safe, free
        """
        tools_info = []
        for spec in self._tools.values():
            tools_info.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.to_json_schema(),
                    "concurrent_safe": (
                        spec.concurrent_safe if isinstance(spec.concurrent_safe, bool) else False
                    ),
                    "free": spec.free,
                }
            )
        return {
            "tool_count": len(self._tools),
            "tools": tools_info,
        }

    def _summarize_args(self, call: ToolCall) -> str:
        """Compact arg summary for logging and context."""
        return _summarize_args_dict(call.args)


def _summarize_args_dict(args: dict[str, Any]) -> str:
    """Format tool args as ``k=v, k=v`` for consistent step rendering.

    Module-level helper so loop.py, validation.py, and permission
    denial paths can all render args the same way as successful
    dispatch. Without this, the same call looks like
    ``bash(cmd=ls)`` when allowed and ``bash({'cmd': 'ls'})`` when
    denied or intercepted - visually jarring in logs.
    """
    parts: list[str] = []
    for k, v in args.items():
        s = str(v)
        if len(s) > 50:
            s = s[:50] + "..."
        parts.append(f"{k}={s}")
    return ", ".join(parts)


def _think_tool_execute(analysis: str = "") -> dict[str, Any]:
    return {"acknowledged": True, "analysis": analysis}


def _done_tool_execute(**kwargs: Any) -> dict[str, Any]:
    return {"status": "completed", **kwargs}


def register_think_tool(registry: BaseToolRegistry, *, origin: str | None = None) -> None:
    """Register the think() reasoning tool on a tool registry.

    think() lets the agent reason explicitly without taking an action
    or spending budget. The analysis is preserved in the tool result
    (and thus in the step log) but has no side effects.

    Use cases:
      - Analyze competing hypotheses before choosing the next action
      - Weigh pros and cons of different approaches
      - Plan the next 2-3 steps before executing them
      - Reflect on what prior steps have established so far
    """
    registry.register(
        ToolSpec(
            name="think",
            description=(
                "Pause to reason without taking an action. Use this to analyze "
                "competing hypotheses, weigh pros and cons, plan your next steps, "
                "or reflect on what you've found so far. Does NOT count against "
                "your budget. The analysis is preserved in your step log.\n"
                "Example: think(analysis='I have two plausible paths. "
                "To decide, I should first gather more data on option A, "
                "then compare against option B before committing.')"
            ),
            parameters={
                "analysis": "Your reasoning, analysis, or plan (free text)",
            },
            execute=_think_tool_execute,
            concurrent_safe=True,
            free=True,
            origin=origin,
        )
    )


def register_done_tool(
    registry: BaseToolRegistry,
    *,
    name: str = "done",
    parameters: dict[str, Any] | None = None,
    origin: str | None = None,
) -> None:
    """Register the done() completion-signal tool on a tool registry.

    The composable loop expects a tool matching ``LoopConfig.done_tool``
    (default ``"done"``) to be registered. When absent, the LLM's
    ``done()`` call lands on "Unknown tool" - a common first-use
    footgun since there is no error at setup time.

    Call this alongside ``register_think_tool`` when building a
    registry manually (presets call it automatically)::

        tools = BaseToolRegistry()
        register_done_tool(tools)
        register_think_tool(tools)
        tools.register(ToolSpec(name="search", ...))

    Args:
        registry: The tool registry to add the done tool to.
        name: Tool name - must match ``LoopConfig.done_tool``.
        parameters: Custom parameter schema. Defaults to
            ``{"summary": "Brief summary of what was accomplished"}``.
        origin: Optional provenance origin tag for the terminal tool.
    """
    params = parameters or {"summary": "Brief summary of what was accomplished"}
    registry.register(
        ToolSpec(
            name=name,
            description=(
                "Signal that the task is complete. Call this when you have "
                "finished the task and have no more actions to take. Provide "
                "a brief summary of what was accomplished."
            ),
            parameters=params,
            execute=_done_tool_execute,
            origin=origin,
        )
    )
