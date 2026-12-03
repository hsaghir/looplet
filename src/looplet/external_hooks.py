"""Portable external lifecycle hooks: shell command, HTTP webhook, and hooks.json loader.

Brings ecosystem-standard hook portability (Claude Code, GitHub Copilot, Codex,
Antigravity) into ``looplet`` as ordinary zero-dependency ``LoopHook`` objects
without coupling the core loop to any external runner or DSL.

- :class:`CommandHook`: spawns a subprocess per matching lifecycle event
  (stdin JSON -> stdout JSON or exit code 2 to deny), with process-group
  timeout cleanup and bounded stdout/stderr caps.
- :class:`HttpHook`: POSTs event JSON to an HTTPS (or localhost HTTP) webhook
  and parses the returned decision JSON.
- :func:`load_external_hooks`: loads declarative hook definitions from either
  a flat looplet ``hooks.json`` or a Claude Code / Copilot ``settings.json``
  ``{"hooks": {"PreToolUse": [...]}}`` file.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import shlex
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from looplet.events import EventPayload, LifecycleEvent
from looplet.hook_decision import Deny, HookDecision
from looplet.subprocess_tool import terminate_process_tree
from looplet.types import ToolResult

__all__ = [
    "HOOK_EVENT_ALIASES",
    "CommandHook",
    "HttpHook",
    "normalize_hook_event",
    "parse_external_hook_decision",
    "load_external_hooks",
]

logger = logging.getLogger(__name__)

_LOCALHOST_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_SHELL_META_RE = re.compile(r"[|;&$`><\n\r]")
_ENV_VAR_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_header_env_refs(value: str) -> str:
    return _ENV_VAR_REF_RE.sub(lambda m: os.environ.get(m.group(1), ""), value)


HOOK_EVENT_ALIASES: dict[str, LifecycleEvent] = {
    # Native looplet snake_case names
    "session_start": LifecycleEvent.SESSION_START,
    "pre_llm_call": LifecycleEvent.PRE_LLM_CALL,
    "post_llm_response": LifecycleEvent.POST_LLM_RESPONSE,
    "assistant_turn_decision": LifecycleEvent.ASSISTANT_TURN_DECISION,
    "pre_tool_use": LifecycleEvent.PRE_TOOL_USE,
    "tool_progress": LifecycleEvent.TOOL_PROGRESS,
    "post_tool_use": LifecycleEvent.POST_TOOL_USE,
    "post_tool_failure": LifecycleEvent.POST_TOOL_FAILURE,
    "pre_compact": LifecycleEvent.PRE_COMPACT,
    "post_compact": LifecycleEvent.POST_COMPACT,
    "hook_decision": LifecycleEvent.HOOK_DECISION,
    "done_accepted": LifecycleEvent.DONE_ACCEPTED,
    "stop": LifecycleEvent.STOP,
    "subagent_start": LifecycleEvent.SUBAGENT_START,
    "subagent_stop": LifecycleEvent.SUBAGENT_STOP,
    # Claude Code / GitHub Copilot / Codex / Antigravity PascalCase aliases
    "SessionStart": LifecycleEvent.SESSION_START,
    "PreModelRequest": LifecycleEvent.PRE_LLM_CALL,
    "PreInvocation": LifecycleEvent.PRE_LLM_CALL,
    "PostModelRequest": LifecycleEvent.POST_LLM_RESPONSE,
    "PostInvocation": LifecycleEvent.POST_LLM_RESPONSE,
    "PreToolUse": LifecycleEvent.PRE_TOOL_USE,
    "PermissionRequest": LifecycleEvent.PRE_TOOL_USE,
    "PostToolUse": LifecycleEvent.POST_TOOL_USE,
    "PostToolUseFailure": LifecycleEvent.POST_TOOL_FAILURE,
    "PreCompact": LifecycleEvent.PRE_COMPACT,
    "PostCompact": LifecycleEvent.POST_COMPACT,
    "SubagentStart": LifecycleEvent.SUBAGENT_START,
    "SubagentStop": LifecycleEvent.SUBAGENT_STOP,
    "Stop": LifecycleEvent.STOP,
    "SessionEnd": LifecycleEvent.STOP,
    "DoneAccepted": LifecycleEvent.DONE_ACCEPTED,
}

_STANDARD_EVENT_NAMES: dict[LifecycleEvent, str] = {
    LifecycleEvent.SESSION_START: "SessionStart",
    LifecycleEvent.PRE_LLM_CALL: "PreModelRequest",
    LifecycleEvent.POST_LLM_RESPONSE: "PostModelRequest",
    LifecycleEvent.ASSISTANT_TURN_DECISION: "AssistantTurnDecision",
    LifecycleEvent.PRE_TOOL_USE: "PreToolUse",
    LifecycleEvent.TOOL_PROGRESS: "ToolProgress",
    LifecycleEvent.POST_TOOL_USE: "PostToolUse",
    LifecycleEvent.POST_TOOL_FAILURE: "PostToolUseFailure",
    LifecycleEvent.PRE_COMPACT: "PreCompact",
    LifecycleEvent.POST_COMPACT: "PostCompact",
    LifecycleEvent.HOOK_DECISION: "HookDecision",
    LifecycleEvent.DONE_ACCEPTED: "DoneAccepted",
    LifecycleEvent.STOP: "Stop",
    LifecycleEvent.SUBAGENT_START: "SubagentStart",
    LifecycleEvent.SUBAGENT_STOP: "SubagentStop",
}

_CONTROL_EVENTS = frozenset(
    {
        LifecycleEvent.PRE_TOOL_USE,
        LifecycleEvent.POST_TOOL_USE,
        LifecycleEvent.POST_TOOL_FAILURE,
        LifecycleEvent.PRE_LLM_CALL,
        LifecycleEvent.POST_LLM_RESPONSE,
        LifecycleEvent.PRE_COMPACT,
    }
)

_TOOL_EVENTS = frozenset(
    {
        LifecycleEvent.PRE_TOOL_USE,
        LifecycleEvent.POST_TOOL_USE,
        LifecycleEvent.POST_TOOL_FAILURE,
        LifecycleEvent.TOOL_PROGRESS,
        LifecycleEvent.DONE_ACCEPTED,
    }
)


def normalize_hook_event(name: str | LifecycleEvent) -> LifecycleEvent:
    """Resolve a looplet snake_case or standard PascalCase event name."""
    if isinstance(name, LifecycleEvent):
        return name
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Hook event name must be a non-empty string, got {name!r}")
    key = name.strip()
    if key in HOOK_EVENT_ALIASES:
        return HOOK_EVENT_ALIASES[key]
    lower = key.lower()
    if lower in HOOK_EVENT_ALIASES:
        return HOOK_EVENT_ALIASES[lower]
    raise ValueError(f"Unknown lifecycle hook event: {name!r}")


def _normalize_events(events: Iterable[str | LifecycleEvent] | None) -> frozenset[LifecycleEvent]:
    if events is None:
        return frozenset({LifecycleEvent.PRE_TOOL_USE})
    resolved = frozenset(normalize_hook_event(ev) for ev in events)
    if not resolved:
        raise ValueError("External hook requires at least one lifecycle event")
    return resolved


def _compile_matcher(matcher: str | None) -> re.Pattern[str] | None:
    if matcher is None or matcher == "" or matcher == "*":
        return None
    if not isinstance(matcher, str):
        raise TypeError("matcher must be a regex string or None")
    try:
        return re.compile(matcher)
    except re.error as exc:
        raise ValueError(f"Invalid hook matcher regex {matcher!r}: {exc}") from exc


def _active_trace_headers() -> dict[str, str]:
    try:
        from looplet.otel import trace_context_env

        return dict(trace_context_env())
    except Exception:  # noqa: BLE001
        return {}


def _truncate_json_value(value: Any, max_bytes: int) -> Any:
    if value is None:
        return None
    try:
        encoded = json.dumps(value, default=str, ensure_ascii=False).encode("utf-8")
    except Exception:  # noqa: BLE001
        return None
    if len(encoded) <= max_bytes:
        try:
            return json.loads(encoded.decode("utf-8"))
        except ValueError:
            return encoded.decode("utf-8", errors="ignore")
    cut = encoded[: max(0, max_bytes - 16)].decode("utf-8", errors="ignore")
    return {"_truncated": True, "preview": cut}


def _build_wire_payload(
    payload: EventPayload,
    *,
    max_payload_bytes: int,
    include_prompt: bool,
    session_id: str | None = None,
    agent_name: str | None = None,
    cwd: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "event": payload.event.value,
        "hook_event_name": _STANDARD_EVENT_NAMES.get(payload.event, payload.event.value),
        "step_num": payload.step_num,
    }
    resolved_session = session_id
    if not resolved_session and isinstance(payload.run_envelope, Mapping):
        raw_sid = payload.run_envelope.get("session_id") or payload.run_envelope.get("run_id")
        if raw_sid:
            resolved_session = str(raw_sid)
    if resolved_session:
        out["session_id"] = resolved_session
    if agent_name:
        out["agent_name"] = agent_name
    if cwd:
        out["cwd"] = cwd
    if payload.model_turn_id:
        out["model_turn_id"] = payload.model_turn_id
    tc = payload.tool_call
    if tc is not None:
        out["tool_name"] = getattr(tc, "tool", "")
        out["tool_call_id"] = getattr(tc, "call_id", None)
        out["tool_input"] = _truncate_json_value(getattr(tc, "args", {}), max_payload_bytes // 2)
    tr = payload.tool_result
    if tr is not None:
        err = getattr(tr, "error", None)
        if err is not None:
            out["tool_error"] = _truncate_json_value(str(err), 2048)
        data = getattr(tr, "data", None)
        if data is not None:
            out["tool_response"] = _truncate_json_value(data, max_payload_bytes // 2)
    if include_prompt and payload.prompt is not None:
        out["prompt"] = _truncate_json_value(payload.prompt, max_payload_bytes // 2)
    if payload.termination_reason:
        out["termination_reason"] = payload.termination_reason
    if payload.run_status:
        out["run_status"] = str(getattr(payload.run_status, "value", payload.run_status))
    if payload.subagent_id:
        out["subagent_id"] = payload.subagent_id
    if payload.messages_before is not None:
        out["messages_before"] = payload.messages_before
    if payload.messages_after is not None:
        out["messages_after"] = payload.messages_after
    trace_env = _active_trace_headers()
    if "TRACEPARENT" in trace_env:
        out["traceparent"] = trace_env["TRACEPARENT"]
    if "TRACESTATE" in trace_env:
        out["tracestate"] = trace_env["TRACESTATE"]
    return out


def _bounded_reason(text: str, *, fallback: str) -> str:
    clean = " ".join(text.split())
    if not clean:
        return fallback
    return clean[:512]


def parse_external_hook_decision(
    event: LifecycleEvent,
    raw_body: str,
    *,
    exit_code: int = 0,
    stderr_text: str = "",
    tool_name: str = "",
) -> HookDecision | None:
    """Translate standard external hook output into a :class:`HookDecision`.

    Supports both native looplet JSON fields and Claude Code / GitHub Copilot /
    Antigravity conventions (exit code 2 blocking, ``decision``, ``reason``,
    ``updatedInput``, ``additionalContext``, ``continue: false``, and nested
    ``hookSpecificOutput``).
    """
    if exit_code == 2:
        reason = _bounded_reason(stderr_text or raw_body, fallback="Blocked by external hook")
        if event == LifecycleEvent.PRE_TOOL_USE:
            return Deny(reason)
        if event in _CONTROL_EVENTS:
            return HookDecision(stop=reason)
        return None

    stripped = raw_body.strip()
    if not stripped:
        return None

    try:
        parsed = json.loads(stripped)
    except ValueError as exc:
        raise ValueError(f"Malformed JSON from external hook: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(
            f"External hook JSON response must be an object, got {type(parsed).__name__}"
        )

    specific = parsed.get("hookSpecificOutput")
    if specific is not None and not isinstance(specific, dict):
        raise ValueError("hookSpecificOutput must be a JSON object")
    specific_map: dict[str, Any] = specific if isinstance(specific, dict) else {}

    permission: str | None = None
    block: str | None = None
    updated_args: dict[str, Any] | None = None
    updated_result: ToolResult | None = None
    additional_context: str | None = None
    stop: str | None = None

    raw_decision = specific_map.get("permissionDecision", parsed.get("decision"))
    raw_reason = (
        specific_map.get("permissionDecisionReason") or parsed.get("reason") or parsed.get("block")
    )
    if isinstance(raw_decision, str):
        dec_lower = raw_decision.strip().lower()
        if dec_lower in {"deny", "block"}:
            permission = "deny"
            block = _bounded_reason(str(raw_reason or ""), fallback="Blocked by external hook")
        elif dec_lower == "allow":
            permission = "allow"
        elif dec_lower == "ask":
            permission = "ask"
        elif dec_lower not in {"", "approve"}:
            raise ValueError(f"Unsupported external hook decision value: {raw_decision!r}")
    elif isinstance(parsed.get("block"), str) and parsed["block"].strip():
        permission = "deny"
        block = _bounded_reason(parsed["block"], fallback="Blocked by external hook")

    raw_perm = parsed.get("permission")
    if permission is None and isinstance(raw_perm, str) and raw_perm.strip():
        p_low = raw_perm.strip().lower()
        if p_low not in {"allow", "deny", "ask"}:
            raise ValueError(f"Unsupported permission value: {raw_perm!r}")
        permission = p_low
        if p_low == "deny" and block is None:
            block = _bounded_reason(str(raw_reason or ""), fallback="Denied by external hook")

    raw_updated_args = specific_map.get("updatedInput")
    if raw_updated_args is None:
        raw_updated_args = parsed.get("updatedInput")
    if raw_updated_args is None:
        raw_updated_args = parsed.get("updated_args")
    if raw_updated_args is not None:
        if not isinstance(raw_updated_args, dict):
            raise ValueError("updatedInput / updated_args must be a JSON object")
        updated_args = dict(raw_updated_args)

    raw_updated_result = parsed.get("updated_result")
    if raw_updated_result is not None:
        if isinstance(raw_updated_result, dict):
            updated_result = ToolResult(
                tool=str(raw_updated_result.get("tool") or tool_name or "external"),
                args_summary=str(raw_updated_result.get("args_summary") or "external_hook"),
                data=raw_updated_result.get("data", raw_updated_result),
                error=raw_updated_result.get("error"),
            )
        else:
            updated_result = ToolResult(
                tool=tool_name or "external",
                args_summary="external_hook",
                data=raw_updated_result,
            )

    raw_ctx = (
        specific_map.get("additionalContext")
        or parsed.get("additionalContext")
        or parsed.get("additional_context")
        or parsed.get("systemMessage")
    )
    if raw_ctx is not None:
        if not isinstance(raw_ctx, str):
            raise ValueError("additionalContext must be a string")
        if raw_ctx.strip():
            additional_context = raw_ctx

    if parsed.get("continue") is False:
        stop = _bounded_reason(
            str(parsed.get("stopReason") or raw_reason or ""),
            fallback="Stopped by external hook",
        )
    elif isinstance(parsed.get("stop"), str) and parsed["stop"].strip():
        stop = _bounded_reason(parsed["stop"], fallback="Stopped by external hook")

    if (
        permission is None
        and block is None
        and updated_args is None
        and updated_result is None
        and additional_context is None
        and stop is None
    ):
        return None

    return HookDecision(
        permission=permission,
        block=block,
        updated_args=updated_args,
        updated_result=updated_result,
        additional_context=additional_context,
        stop=stop,
    )


def _error_decision(
    event: LifecycleEvent,
    *,
    fail_closed: bool,
    category: str,
) -> HookDecision | None:
    if fail_closed and event == LifecycleEvent.PRE_TOOL_USE:
        return Deny(f"External hook failed ({category})")
    return None


class _BaseExternalHook:
    def __init__(
        self,
        *,
        events: Iterable[str | LifecycleEvent] | None = None,
        matcher: str | None = None,
        timeout: float = 10.0,
        fail_closed: bool = True,
        max_payload_bytes: int = 65_536,
        max_response_bytes: int = 262_144,
        include_prompt: bool = False,
        session_id: str | None = None,
        agent_name: str | None = None,
    ) -> None:
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a positive finite number")
        if (
            isinstance(max_payload_bytes, bool)
            or not isinstance(max_payload_bytes, int)
            or isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_payload_bytes <= 0
            or max_response_bytes <= 0
        ):
            raise ValueError("payload and response byte limits must be positive integers")
        self.events = _normalize_events(events)
        self.matcher = matcher
        self._matcher_re = _compile_matcher(matcher)
        self.timeout = float(timeout)
        self.fail_closed = bool(fail_closed)
        self.max_payload_bytes = int(max_payload_bytes)
        self.max_response_bytes = int(max_response_bytes)
        self.include_prompt = bool(include_prompt)
        self.session_id = str(session_id) if session_id else None
        self.agent_name = str(agent_name) if agent_name else None

    def _matches(self, payload: EventPayload) -> bool:
        if payload.event not in self.events:
            return False
        if self._matcher_re is None or payload.event not in _TOOL_EVENTS:
            return True
        tc = payload.tool_call
        tool_name = str(getattr(tc, "tool", "") or "") if tc is not None else ""
        if not tool_name:
            return False
        return self._matcher_re.search(tool_name) is not None

    async def _invoke_hook_return_async(self, slot: str, *args: Any, **kwargs: Any) -> Any:
        method = getattr(self, slot)
        return await asyncio.to_thread(method, *args, **kwargs)


class CommandHook(_BaseExternalHook):
    """Run an external command on matching lifecycle events (stdin JSON -> stdout JSON).

    Uses ``shell=False`` (argv list) by default for safety. Pass ``shell=True``
    explicitly only for trusted shell command strings. Timed-out processes are
    terminated along with their process group.
    """

    def __init__(
        self,
        command: Sequence[str] | str,
        *,
        events: Iterable[str | LifecycleEvent] | None = None,
        matcher: str | None = None,
        timeout: float = 10.0,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        inherit_env: bool = True,
        shell: bool = False,
        fail_closed: bool = True,
        max_payload_bytes: int = 65_536,
        max_response_bytes: int = 262_144,
        include_prompt: bool = False,
        session_id: str | None = None,
        agent_name: str | None = None,
    ) -> None:
        super().__init__(
            events=events,
            matcher=matcher,
            timeout=timeout,
            fail_closed=fail_closed,
            max_payload_bytes=max_payload_bytes,
            max_response_bytes=max_response_bytes,
            include_prompt=include_prompt,
            session_id=session_id,
            agent_name=agent_name,
        )
        if isinstance(command, str):
            if not shell:
                raise ValueError(
                    "CommandHook requires an argv sequence when shell=False; "
                    "pass a list of strings or set shell=True explicitly"
                )
            if not command.strip():
                raise ValueError("command must not be empty")
            self.command: str | tuple[str, ...] = command
        elif isinstance(command, Sequence) and not isinstance(command, bytes):
            if not command or any(not isinstance(part, str) or not part for part in command):
                raise ValueError("command must be a non-empty sequence of non-empty strings")
            self.command = tuple(command)
        else:
            raise TypeError("command must be a sequence of strings or a shell string")
        self.shell = bool(shell)
        self.cwd = str(cwd) if cwd is not None else None
        self.env = dict(env) if env is not None else None
        self.inherit_env = bool(inherit_env)

    def _build_env(self) -> dict[str, str] | None:
        if not self.inherit_env:
            return dict(self.env or {})
        trace_env = _active_trace_headers()
        if self.env is None and not trace_env:
            return None
        merged = dict(os.environ)
        if trace_env:
            merged.update(trace_env)
        if self.env is not None:
            merged.update(self.env)
        return merged

    def on_event(self, payload: EventPayload) -> HookDecision | None:
        if not self._matches(payload):
            return None
        wire = _build_wire_payload(
            payload,
            max_payload_bytes=self.max_payload_bytes,
            include_prompt=self.include_prompt,
            session_id=self.session_id,
            agent_name=self.agent_name,
            cwd=self.cwd,
        )
        stdin_bytes = (json.dumps(wire, ensure_ascii=False) + "\n").encode("utf-8")
        tool_name = str(wire.get("tool_name") or "")

        process_options: dict[str, Any] = {}
        if os.name == "posix":
            process_options["start_new_session"] = True
        elif os.name == "nt":
            process_options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        def _read_bounded(stream: Any, limit: int, out: list[bytes]) -> None:
            buf = bytearray()
            try:
                while True:
                    chunk = stream.read(8192)
                    if not chunk:
                        break
                    if len(buf) <= limit:
                        remaining = limit + 1 - len(buf)
                        buf.extend(chunk[:remaining])
            except Exception:  # noqa: BLE001
                pass
            finally:
                out.append(bytes(buf))

        proc: subprocess.Popen[Any] | None = None
        stdout_box: list[bytes] = []
        stderr_box: list[bytes] = []
        try:
            spawned = subprocess.Popen(
                self.command,
                shell=self.shell,
                cwd=self.cwd,
                env=self._build_env(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **process_options,
            )
            proc = spawned
            t_out = threading.Thread(
                target=_read_bounded,
                args=(spawned.stdout, self.max_response_bytes, stdout_box),
                daemon=True,
            )
            t_err = threading.Thread(
                target=_read_bounded,
                args=(spawned.stderr, 4096, stderr_box),
                daemon=True,
            )
            t_out.start()
            t_err.start()
            if spawned.stdin is not None:
                try:
                    spawned.stdin.write(stdin_bytes)
                    spawned.stdin.close()
                except OSError:
                    pass
            spawned.wait(timeout=self.timeout)
            t_out.join(timeout=1.0)
            t_err.join(timeout=1.0)
            rc = spawned.returncode if spawned.returncode is not None else 0
        except subprocess.TimeoutExpired:
            if proc is not None:
                terminate_process_tree(proc)
            logger.warning("CommandHook timed out after %.2fs on %s", self.timeout, payload.event)
            return _error_decision(payload.event, fail_closed=self.fail_closed, category="timeout")
        except OSError as exc:
            logger.warning("CommandHook failed to start (%s)", type(exc).__name__)
            return _error_decision(
                payload.event, fail_closed=self.fail_closed, category=type(exc).__name__
            )

        stdout_b = stdout_box[0] if stdout_box else b""
        stderr_b = stderr_box[0] if stderr_box else b""
        if len(stdout_b) > self.max_response_bytes:
            logger.warning("CommandHook stdout exceeded %d bytes", self.max_response_bytes)
            return _error_decision(
                payload.event, fail_closed=self.fail_closed, category="response_too_large"
            )

        stdout_text = stdout_b.decode("utf-8", errors="replace")
        stderr_text = stderr_b[:4096].decode("utf-8", errors="replace")

        if rc not in (0, 2):
            logger.warning("CommandHook exited with status %d on %s", rc, payload.event)
            return _error_decision(
                payload.event, fail_closed=self.fail_closed, category=f"exit_{rc}"
            )

        try:
            return parse_external_hook_decision(
                payload.event,
                stdout_text,
                exit_code=rc,
                stderr_text=stderr_text,
                tool_name=tool_name,
            )
        except ValueError as exc:
            logger.warning("CommandHook invalid decision payload (%s)", type(exc).__name__)
            return _error_decision(
                payload.event, fail_closed=self.fail_closed, category="invalid_response"
            )


def _validate_webhook_url(url: str, *, allow_insecure_http: bool) -> str:
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme not in {"http", "https"} or not host:
        raise ValueError(f"HttpHook url must be an http(s) URL with a host, got {url!r}")
    if scheme == "http" and not allow_insecure_http and host not in _LOCALHOST_HOSTS:
        raise ValueError(
            "HttpHook refuses cleartext http:// to non-localhost hosts; "
            "use https:// or pass allow_insecure_http=True explicitly"
        )
    return url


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


class HttpHook(_BaseExternalHook):
    """POST lifecycle event JSON to an HTTP(S) webhook and apply returned decisions."""

    def __init__(
        self,
        url: str,
        *,
        events: Iterable[str | LifecycleEvent] | None = None,
        matcher: str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 5.0,
        allow_insecure_http: bool = False,
        fail_closed: bool = True,
        max_payload_bytes: int = 65_536,
        max_response_bytes: int = 262_144,
        include_prompt: bool = False,
        session_id: str | None = None,
        agent_name: str | None = None,
        cwd: str | Path | None = None,
    ) -> None:
        super().__init__(
            events=events,
            matcher=matcher,
            timeout=timeout,
            fail_closed=fail_closed,
            max_payload_bytes=max_payload_bytes,
            max_response_bytes=max_response_bytes,
            include_prompt=include_prompt,
            session_id=session_id,
            agent_name=agent_name,
        )
        self.url = _validate_webhook_url(url, allow_insecure_http=allow_insecure_http)
        self._headers = {str(k): str(v) for k, v in (headers or {}).items()}
        self.cwd = str(cwd) if cwd is not None else None

    def on_event(self, payload: EventPayload) -> HookDecision | None:
        if not self._matches(payload):
            return None
        wire = _build_wire_payload(
            payload,
            max_payload_bytes=self.max_payload_bytes,
            include_prompt=self.include_prompt,
            session_id=self.session_id,
            agent_name=self.agent_name,
            cwd=self.cwd,
        )
        body = json.dumps(wire, ensure_ascii=False).encode("utf-8")
        req_headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **self._headers,
        }
        trace_env = _active_trace_headers()
        if "TRACEPARENT" in trace_env and "traceparent" not in {k.lower() for k in req_headers}:
            req_headers["traceparent"] = trace_env["TRACEPARENT"]
        if "TRACESTATE" in trace_env and "tracestate" not in {k.lower() for k in req_headers}:
            req_headers["tracestate"] = trace_env["TRACESTATE"]

        req = urllib.request.Request(self.url, data=body, headers=req_headers, method="POST")
        try:
            with _NO_REDIRECT_OPENER.open(req, timeout=self.timeout) as resp:
                status = getattr(resp, "status", 200)
                if status == 204:
                    return None
                if status >= 400:
                    return _error_decision(
                        payload.event, fail_closed=self.fail_closed, category=f"http_{status}"
                    )
                raw = resp.read(self.max_response_bytes + 1)
                if len(raw) > self.max_response_bytes:
                    return _error_decision(
                        payload.event,
                        fail_closed=self.fail_closed,
                        category="response_too_large",
                    )
        except urllib.error.HTTPError as exc:
            logger.warning("HttpHook HTTP error (%d) on %s", exc.code, payload.event)
            return _error_decision(
                payload.event, fail_closed=self.fail_closed, category=f"http_{exc.code}"
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("HttpHook request error (%s) on %s", type(exc).__name__, payload.event)
            return _error_decision(
                payload.event, fail_closed=self.fail_closed, category=type(exc).__name__
            )

        try:
            return parse_external_hook_decision(
                payload.event,
                raw.decode("utf-8", errors="replace"),
                exit_code=0,
                tool_name=str(wire.get("tool_name") or ""),
            )
        except ValueError as exc:
            logger.warning("HttpHook invalid response (%s)", type(exc).__name__)
            return _error_decision(
                payload.event, fail_closed=self.fail_closed, category="invalid_response"
            )


# ── Declarative hooks.json / .claude/settings.json Loader ────────


def _build_hook_from_spec(
    spec: Mapping[str, Any],
    *,
    events: list[LifecycleEvent],
    matcher: str | None,
    allow_shell: bool,
    allow_insecure_http: bool,
    base_dir: Path | None,
) -> CommandHook | HttpHook:
    hook_type = str(spec.get("type", "")).strip().lower()
    raw_timeout = spec.get("timeout", 10.0)
    if (
        isinstance(raw_timeout, bool)
        or not isinstance(raw_timeout, (int, float))
        or not math.isfinite(raw_timeout)
        or raw_timeout <= 0
    ):
        raise ValueError("hook 'timeout' must be a positive finite number")
    timeout = float(raw_timeout)
    fail_closed = bool(spec.get("fail_closed", True))
    include_prompt = bool(spec.get("include_prompt", False))
    raw_session_id = spec.get("session_id")
    session_id = (
        str(raw_session_id) if isinstance(raw_session_id, str) and raw_session_id.strip() else None
    )
    raw_agent_name = spec.get("agent_name")
    agent_name = (
        str(raw_agent_name) if isinstance(raw_agent_name, str) and raw_agent_name.strip() else None
    )

    if hook_type == "command":
        raw_cmd = spec.get("command")
        use_shell = bool(spec.get("shell", False))
        cmd: Sequence[str] | str
        if isinstance(raw_cmd, str):
            if not raw_cmd.strip():
                raise ValueError("command hook entry has empty command")
            if use_shell or _SHELL_META_RE.search(raw_cmd):
                if not allow_shell:
                    raise ValueError(
                        "Shell command hooks require allow_shell=True; "
                        "use an argv list or pass allow_shell=True explicitly"
                    )
                cmd = raw_cmd
                use_shell = True
            else:
                cmd = shlex.split(raw_cmd)
                use_shell = False
        elif isinstance(raw_cmd, list):
            if use_shell:
                raise ValueError("argv command list cannot combine with shell=True")
            cmd = raw_cmd
        else:
            raise ValueError("command hook requires 'command' string or argv list")
        cwd = spec.get("cwd")
        resolved_cwd = (
            str(base_dir / cwd)
            if isinstance(cwd, str) and base_dir is not None and not Path(cwd).is_absolute()
            else (
                str(cwd) if cwd is not None else (str(base_dir) if base_dir is not None else None)
            )
        )
        raw_env = spec.get("env")
        if raw_env is not None and not isinstance(raw_env, Mapping):
            raise ValueError("command hook 'env' must be an object")
        return CommandHook(
            cmd,
            events=events,
            matcher=matcher,
            timeout=timeout,
            cwd=resolved_cwd,
            env={str(k): str(v) for k, v in raw_env.items()} if raw_env is not None else None,
            inherit_env=bool(spec.get("inherit_env", True)),
            shell=use_shell,
            fail_closed=fail_closed,
            include_prompt=include_prompt,
            session_id=session_id,
            agent_name=agent_name,
        )

    if hook_type == "http":
        url = spec.get("url")
        if not isinstance(url, str) or not url.strip():
            raise ValueError("http hook requires a non-empty 'url' string")
        raw_headers = spec.get("headers")
        if raw_headers is not None and not isinstance(raw_headers, Mapping):
            raise ValueError("http hook 'headers' must be an object")
        http_cwd = spec.get("cwd")
        resolved_http_cwd = (
            str(base_dir / http_cwd)
            if isinstance(http_cwd, str)
            and base_dir is not None
            and not Path(http_cwd).is_absolute()
            else (str(http_cwd) if isinstance(http_cwd, str) and http_cwd.strip() else None)
        )
        return HttpHook(
            url,
            events=events,
            matcher=matcher,
            headers=(
                {str(k): _expand_header_env_refs(str(v)) for k, v in raw_headers.items()}
                if raw_headers is not None
                else None
            ),
            timeout=timeout,
            allow_insecure_http=allow_insecure_http,
            fail_closed=fail_closed,
            include_prompt=include_prompt,
            session_id=session_id,
            agent_name=agent_name,
            cwd=resolved_http_cwd,
        )

    raise ValueError(
        f"Unsupported external hook type: {hook_type!r} (expected 'command' or 'http')"
    )


def load_external_hooks(
    source: str | Path | Mapping[str, Any],
    *,
    allow_shell: bool = False,
    allow_insecure_http: bool = False,
    base_dir: str | Path | None = None,
) -> list[CommandHook | HttpHook]:
    """Load declarative external hooks from a ``hooks.json`` or ``.claude/settings.json`` file.

    Supports both:
    - Claude Code / Copilot grouped shape:
      ``{"hooks": {"PreToolUse": [{"matcher": "...", "hooks": [{"type": "command", ...}]}]}}``
    - Flat looplet list shape:
      ``{"hooks": [{"type": "command", "events": ["pre_tool_use"], "command": [...]}]}``
    """
    resolved_base = Path(base_dir) if base_dir is not None else None
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Hook config file not found: {path}")
        if resolved_base is None:
            resolved_base = path.parent
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid JSON in hook config {path}: {exc}") from exc
    elif isinstance(source, Mapping):
        data = dict(source)
    else:
        raise TypeError("source must be a file path or JSON mapping")

    if not isinstance(data, Mapping):
        raise ValueError("Hook config root must be a JSON object")

    raw_hooks = data.get("hooks")
    if raw_hooks is None:
        return []

    loaded: list[CommandHook | HttpHook] = []

    if isinstance(raw_hooks, list):
        for index, item in enumerate(raw_hooks):
            if not isinstance(item, Mapping):
                raise ValueError(f"Hook entry {index} must be an object")
            raw_events = item.get("events")
            if raw_events is None and "event" in item:
                raw_events = [item["event"]]
            if not isinstance(raw_events, list) or not raw_events:
                raise ValueError(f"Hook entry {index} must declare a non-empty 'events' list")
            events = [normalize_hook_event(ev) for ev in raw_events]
            matcher = item.get("matcher")
            if matcher is not None and not isinstance(matcher, str):
                raise ValueError(f"Hook entry {index} matcher must be a string")
            loaded.append(
                _build_hook_from_spec(
                    item,
                    events=events,
                    matcher=matcher,
                    allow_shell=allow_shell,
                    allow_insecure_http=allow_insecure_http,
                    base_dir=resolved_base,
                )
            )
        return loaded

    if isinstance(raw_hooks, Mapping):
        for event_name, groups in raw_hooks.items():
            event = normalize_hook_event(str(event_name))
            if not isinstance(groups, list):
                raise ValueError(f"Hook entries for {event_name!r} must be a list")
            for group in groups:
                if not isinstance(group, Mapping):
                    raise ValueError(f"Hook group under {event_name!r} must be an object")
                matcher = group.get("matcher")
                if matcher is not None and not isinstance(matcher, str):
                    raise ValueError(f"matcher under {event_name!r} must be a string")
                nested = group.get("hooks")
                if nested is None and "type" in group:
                    nested = [group]
                if not isinstance(nested, list):
                    raise ValueError(f"Hook group under {event_name!r} must contain a 'hooks' list")
                for spec in nested:
                    if not isinstance(spec, Mapping):
                        raise ValueError(f"Hook spec under {event_name!r} must be an object")
                    loaded.append(
                        _build_hook_from_spec(
                            spec,
                            events=[event],
                            matcher=matcher,
                            allow_shell=allow_shell,
                            allow_insecure_http=allow_insecure_http,
                            base_dir=resolved_base,
                        )
                    )
        return loaded

    raise ValueError("'hooks' must be a list or an event-keyed mapping")
