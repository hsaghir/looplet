"""MCP (Model Context Protocol) tool adapter.

Wraps tools from an MCP server as looplet :class:`ToolSpec` instances
so they can be registered in a :class:`BaseToolRegistry` and used in
``composable_loop`` like any other tool.

MCP servers expose tools via JSON-RPC over stdio. This adapter:

1. Starts the server as a subprocess.
2. Sends ``initialize`` + ``tools/list`` to discover available tools.
3. Creates a :class:`ToolSpec` for each tool with the server's name,
   description, and JSON-schema parameters.
4. Tool execution sends ``tools/call`` and returns the result.

Usage::

    from looplet.mcp import MCPToolAdapter

    # Start an MCP server and load its tools
    adapter = MCPToolAdapter("npx @modelcontextprotocol/server-filesystem /tmp")
    adapter.register_all(my_registry)

    # Or selectively
    for spec in adapter.tools():
        if spec.name in ("read_file", "write_file"):
            my_registry.register(spec)

    # Clean up when done
    adapter.close()

Works with any MCP-compliant server (filesystem, GitHub, Slack, etc.).
No MCP SDK dependency - communicates via raw JSON-RPC over stdio.
"""

from __future__ import annotations

import json
import logging
import math
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from contextvars import ContextVar
from copy import deepcopy
from typing import Any
from weakref import WeakKeyDictionary

from looplet.protocol_context import remaining_deadline
from looplet.tools import BaseToolRegistry, ToolSpec
from looplet.types import RunEnvelope, ToolCancelledError

__all__ = ["MCPProtocolError", "MCPToolError", "MCPToolAdapter"]

logger = logging.getLogger(__name__)
_ACTIVE_CANCEL_TOKEN: ContextVar[Any | None] = ContextVar("looplet_mcp_cancel_token", default=None)


def _register_mcp_tools(
    registry: BaseToolRegistry,
    specs: list[ToolSpec],
    *,
    previous: Sequence[ToolSpec] = (),
) -> int:
    current = registry.tool_specs
    owned = {spec.name for spec in previous if current.get(spec.name) is spec}
    names = set(current) - owned
    for spec in specs:
        if spec.name in names:
            raise ValueError(f"MCP tool name collision: {spec.name!r}")
        names.add(spec.name)
    for name in owned:
        registry.unregister(name)
    for spec in specs:
        registry.register(spec)
    return len(specs)


class MCPProtocolError(RuntimeError):
    """The MCP server emitted an invalid JSON-RPC response envelope."""


class MCPToolError(RuntimeError):
    """An MCP server reported failure while executing a tool."""


class _MCPToolSpec(ToolSpec):
    def prepare_args(self, args: dict[str, Any]) -> dict[str, Any]:
        return MCPToolAdapter._coerce_structured_args(
            args,
            MCPToolAdapter._extract_params({"inputSchema": self.to_json_schema()}),
        )


class MCPToolAdapter:
    """Adapt an MCP server's tools into looplet ToolSpecs.

    Args:
        command: Shell command or argument sequence to start the MCP server.
            Argument sequences execute without a shell.
        env: Optional environment variables for the subprocess.
        inherit_env: Merge ``env`` into the host environment by default.
            Set false to pass only ``env``, or an empty environment.
        timeout: Seconds to wait for server responses (default 30).
        max_message_bytes: Maximum encoded size of one protocol message.
        max_pending_messages: Maximum queued responses with other request IDs.
        max_skipped_messages: Maximum notifications or invalid lines per response.

    The adapter starts the server on first use and keeps it running
    until :meth:`close` is called. Use as a context manager::

        with MCPToolAdapter("npx @mcp/server-fs /tmp") as mcp:
            mcp.register_all(registry)
            ...
    """

    def __init__(
        self,
        command: str | Sequence[str],
        *,
        env: dict[str, str] | None = None,
        inherit_env: bool = True,
        timeout: float = 30.0,
        run_envelope: RunEnvelope | None = None,
        capabilities: Iterable[str] | None = None,
        max_message_bytes: int = 8 * 1024 * 1024,
        max_pending_messages: int = 64,
        max_skipped_messages: int = 256,
    ) -> None:
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and greater than zero")
        for name, limit in (
            ("max_message_bytes", max_message_bytes),
            ("max_pending_messages", max_pending_messages),
            ("max_skipped_messages", max_skipped_messages),
        ):
            if type(limit) is not int or limit <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(command, str):
            if not command.strip():
                raise ValueError("command must not be empty")
            self._command: str | tuple[str, ...] = command
        elif isinstance(command, Sequence) and not isinstance(command, bytes):
            if not command or any(not isinstance(part, str) or not part for part in command):
                raise ValueError("command must be a nonempty sequence of strings")
            self._command = tuple(command)
        else:
            raise TypeError("command must be a string or argument sequence")
        if not isinstance(inherit_env, bool):
            raise TypeError("inherit_env must be a boolean")
        if env is not None and (
            not isinstance(env, dict)
            or any(
                not isinstance(key, str) or not isinstance(value, str) for key, value in env.items()
            )
        ):
            raise TypeError("env must be a string mapping")
        self._env = dict(env) if env is not None else None
        self._inherit_env = inherit_env
        self._timeout = timeout
        self._max_message_bytes = max_message_bytes
        self._max_pending_messages = max_pending_messages
        self._max_skipped_messages = max_skipped_messages
        self._run_envelope = run_envelope
        self._capabilities = list(dict.fromkeys(capabilities or ()))
        self._proc: subprocess.Popen | None = None
        self._request_id = 0
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._reader_lock = threading.Lock()
        self._reader_threads: set[threading.Thread] = set()
        self._stderr_chunks: list[bytes] = []
        self._stderr_bytes = 0
        self._stderr_lock = threading.Lock()
        self._stdout_cond = threading.Condition()
        self._stdout_lines: list[bytes] = []
        self._stdout_eof = False
        self._stdout_error: BaseException | None = None
        self._stdout_reader_active = False
        self._pending_messages: list[dict[str, Any]] = []
        self._tool_schemas: list[dict[str, Any]] = []
        self._registrations: WeakKeyDictionary[BaseToolRegistry, tuple[ToolSpec, ...]] = (
            WeakKeyDictionary()
        )
        self._tools_dirty = False
        self._started = False

    def __enter__(self) -> "MCPToolAdapter":
        self._ensure_started()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ── Public API ───────────────────────────────────────────────

    def refresh_tools(self, registry: BaseToolRegistry | None = None) -> list[ToolSpec]:
        """Refresh the catalog and optionally synchronize a registry.

        Only tools installed by this adapter are replaced or removed.
        Local replacements are retained. Name collisions reject the update
        before any registry mutation. Call between model turns.
        """
        self._ensure_started()
        if self._proc is not None:
            self._tool_schemas = self._fetch_all_tools()
            self._tools_dirty = False
        specs = self.tools()
        if registry is not None:
            _register_mcp_tools(registry, specs, previous=self._registrations.get(registry, ()))
            self._registrations[registry] = tuple(specs)
        return specs

    def tools(self) -> list[ToolSpec]:
        """Return a ToolSpec for each tool the MCP server exposes."""
        self._ensure_started()
        if self._tools_dirty and self._proc is not None:
            self._tool_schemas = self._fetch_all_tools()
            self._tools_dirty = False
        specs = []
        for schema in self._tool_schemas:
            name = schema["name"]
            desc = schema.get("description", "")
            params = deepcopy(schema.get("inputSchema", {}))
            params.setdefault("type", "object")
            params.setdefault("properties", {})
            for name_key, descriptor in params["properties"].items():
                type_name = descriptor.get("type") if isinstance(descriptor, dict) else None
                if isinstance(type_name, str) and type_name.startswith("(optional)"):
                    descriptor["type"] = type_name[len("(optional)") :].strip()
                    params["required"] = [
                        key for key in params.get("required", []) if key != name_key
                    ]
            specs.append(
                _MCPToolSpec(
                    name=name,
                    description=desc,
                    parameters=params,
                    execute=self._make_executor(name, self._extract_params(schema)),
                    capabilities=list(self._capabilities),
                    origin="mcp",
                )
            )
        return specs

    def register_all(self, registry: BaseToolRegistry) -> int:
        """Register all MCP tools into the given registry.

        Reject name collisions before registering any discovered tool.
        Returns the number of tools registered.
        """
        specs = self.tools()
        count = _register_mcp_tools(registry, specs)
        self._registrations[registry] = tuple(specs)
        return count

    def set_run_envelope(self, envelope: RunEnvelope | None) -> None:
        """Bind host correlation context for subsequent protocol requests."""
        self._run_envelope = envelope

    def close(self) -> None:
        """Shut down the MCP server subprocess."""
        with self._lifecycle_lock:
            proc = self._proc
            self._proc = None
            self._started = False
            self._tools_dirty = False
            self._stdout_reader_active = False
            with self._stdout_cond:
                self._stdout_lines.clear()
                self._stdout_eof = True
                self._stdout_error = None
                self._stdout_cond.notify_all()
            self._pending_messages.clear()
            self._tool_schemas.clear()
        if proc is not None:
            wait_timeout = min(5.0, max(0.1, self._timeout))
            self._stop_process_tree(proc, wait_timeout=wait_timeout)
            with self._reader_lock:
                readers = list(self._reader_threads)
            for reader in readers:
                reader.join(timeout=wait_timeout)
            readers_alive = any(reader.is_alive() for reader in readers)

            for stream in (
                proc.stdin,
                None if readers_alive else proc.stdout,
                None if readers_alive else proc.stderr,
            ):
                if stream is not None:
                    try:
                        stream.close()
                    except (BrokenPipeError, OSError):
                        pass

    # ── Internals ────────────────────────────────────────────────

    def _ensure_started(self) -> None:
        with self._lifecycle_lock:
            if self._started:
                return
            self._ensure_started_locked()

    def _ensure_started_locked(self) -> None:
        process_options: dict[str, Any] = {}
        if os.name == "posix":
            process_options["start_new_session"] = True
        elif os.name == "nt":
            process_options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        from looplet.otel import trace_context_env  # noqa: PLC0415

        child_env = None
        if not self._inherit_env:
            child_env = dict(self._env or {})
        else:
            trace_env = trace_context_env()
            if self._env is not None or trace_env:
                child_env = dict(os.environ)
                if trace_env:
                    child_env.update(trace_env)
                if self._env is not None:
                    child_env.update(self._env)

        with self._stderr_lock:
            self._stderr_chunks.clear()
            self._stderr_bytes = 0
        self._proc = subprocess.Popen(
            self._command,
            shell=isinstance(self._command, str),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=child_env,
            **process_options,
        )
        if self._proc.stderr is not None and callable(getattr(self._proc.stderr, "read", None)):
            stderr_pipe = self._proc.stderr
            read1_fn = getattr(stderr_pipe, "read1", None)

            def _drain_stderr() -> None:
                try:
                    while True:
                        raw_chunk = read1_fn(4096) if callable(read1_fn) else stderr_pipe.read(4096)
                        if not isinstance(raw_chunk, bytes) or not raw_chunk:
                            break
                        with self._stderr_lock:
                            self._stderr_chunks.append(raw_chunk)
                            self._stderr_bytes += len(raw_chunk)
                            while self._stderr_bytes > 8192 and len(self._stderr_chunks) > 1:
                                dropped = self._stderr_chunks.pop(0)
                                self._stderr_bytes -= len(dropped)
                except (OSError, ValueError):
                    pass
                finally:
                    with self._reader_lock:
                        self._reader_threads.discard(threading.current_thread())

            stderr_thread = threading.Thread(
                target=_drain_stderr, daemon=True, name="looplet-mcp-stderr"
            )
            with self._reader_lock:
                self._reader_threads.add(stderr_thread)
            stderr_thread.start()
        if self._proc.stdout is not None and callable(getattr(self._proc.stdout, "readline", None)):
            stdout_pipe = self._proc.stdout
            max_bytes = self._max_message_bytes
            max_queued_lines = max(64, self._max_pending_messages * 2)
            with self._stdout_cond:
                self._stdout_lines.clear()
                self._stdout_eof = False
                self._stdout_error = None
            self._stdout_reader_active = True

            def _drain_stdout() -> None:
                try:
                    while True:
                        raw_line = stdout_pipe.readline(max_bytes + 1)
                        with self._stdout_cond:
                            if not raw_line:
                                self._stdout_eof = True
                                self._stdout_cond.notify_all()
                                break
                            while (
                                len(self._stdout_lines) >= max_queued_lines
                                and self._stdout_reader_active
                            ):
                                self._stdout_cond.wait()
                            if not self._stdout_reader_active:
                                self._stdout_eof = True
                                self._stdout_cond.notify_all()
                                break
                            self._stdout_lines.append(raw_line)
                            self._stdout_cond.notify_all()
                except BaseException as exc:  # noqa: BLE001
                    with self._stdout_cond:
                        self._stdout_error = exc
                        self._stdout_eof = True
                        self._stdout_cond.notify_all()
                finally:
                    with self._reader_lock:
                        self._reader_threads.discard(threading.current_thread())

            stdout_thread = threading.Thread(
                target=_drain_stdout, daemon=True, name="looplet-mcp-stdout"
            )
            with self._reader_lock:
                self._reader_threads.add(stdout_thread)
            stdout_thread.start()
        try:
            # Initialize the MCP session
            init_resp = self._send_request(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "looplet", "version": "0.1"},
                },
            )
            if init_resp is None:
                proc = self._proc
                rc = proc.poll() if proc is not None else None
                stderr_tail = self._stderr_tail_if_exited(proc)
                raise RuntimeError(
                    f"MCP server failed to initialize: {self._command!r} "
                    f"(exit_code={rc}); stderr: {stderr_tail!r}"
                )
            # Send initialized notification
            self._send_notification("notifications/initialized", {})
            # List tools across all pagination pages
            self._tool_schemas = self._fetch_all_tools()
            self._tools_dirty = False
            if self._tool_schemas:
                logger.info("MCP: loaded %d tools from %s", len(self._tool_schemas), self._command)
            self._started = True
        except BaseException as exc:
            # Any failure during init leaves a live subprocess -
            # clean it up so callers don't leak a server per retry.
            proc = self._proc
            rc = proc.poll() if proc is not None else None
            stderr_tail = self._stderr_tail_if_exited(proc)
            self.close()
            if isinstance(exc, (BrokenPipeError, OSError, TimeoutError)):
                raise RuntimeError(
                    f"MCP server failed to initialize: {self._command!r} "
                    f"(exit_code={rc}); stderr: {stderr_tail!r}"
                ) from exc
            raise

    def _fetch_all_tools(self) -> list[dict[str, Any]]:
        """Fetch all ``tools/list`` pages following ``nextCursor``."""
        schemas: list[dict[str, Any]] = []
        seen_cursors: set[str] = set()
        cursor: str | None = None
        for _ in range(100):
            params: dict[str, Any] = {"cursor": cursor} if cursor is not None else {}
            tools_resp = self._send_request("tools/list", params)
            if not isinstance(tools_resp, dict):
                break
            page_tools = tools_resp.get("tools")
            if isinstance(page_tools, list):
                schemas.extend(page_tools)
            next_cursor = tools_resp.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor:
                break
            if next_cursor in seen_cursors:
                raise MCPProtocolError(
                    f"MCP tools/list pagination cycle detected on cursor {next_cursor!r}"
                )
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        else:
            raise MCPProtocolError("MCP tools/list pagination exceeded 100 pages")
        return schemas

    def _send_request(self, method: str, params: dict) -> dict | None:
        """Send a JSON-RPC request and wait for the response."""
        with self._lock:
            self._request_id += 1
            msg = {
                "jsonrpc": "2.0",
                "id": self._request_id,
                "method": method,
                "params": self._wire_params(params),
            }
            return self._send_and_receive(msg)

    def _send_notification(self, method: str, params: dict) -> None:
        """Send a JSON-RPC notification (no response expected)."""
        with self._lock:
            msg = {
                "jsonrpc": "2.0",
                "method": method,
                "params": self._wire_params(params),
            }
            self._write_message(msg)

    def _wire_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Attach optional host correlation context to protocol params."""
        if self._run_envelope is None:
            return params
        merged = dict(params)
        merged.setdefault("run_envelope", self._run_envelope.to_dict())
        return merged

    def _send_and_receive(self, msg: dict) -> dict | None:
        """Write a message and read the response."""
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            return None
        deadline = time.monotonic() + self._timeout
        try:
            self._write_message(msg, deadline=deadline)
            return self._read_message(expected_id=msg.get("id"), deadline=deadline)
        except (OSError, TimeoutError, MCPProtocolError, ToolCancelledError):
            self.close()
            raise

    def _write_message(self, msg: dict, *, deadline: float | None = None) -> None:
        """Write a JSON-RPC message as a single newline-delimited line.

        MCP stdio transport uses newline-delimited JSON (NDJSON), per the
        spec: "Messages are delimited by newlines, and MUST NOT contain
        embedded newlines." The line MUST be UTF-8.
        """
        if self._proc is None or self._proc.stdin is None:
            return
        line = (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")
        if len(line) > self._max_message_bytes:
            raise MCPProtocolError("MCP request exceeded max_message_bytes")
        stdin = self._proc.stdin
        if self._stdout_reader_active and len(line) <= 65536:
            cancel_token = _ACTIVE_CANCEL_TOKEN.get()
            limit = self._timeout if deadline is None else deadline - time.monotonic()
            rem_dl = remaining_deadline(self._run_envelope)
            if rem_dl is not None:
                limit = min(limit, rem_dl)
            if limit <= 0:
                raise TimeoutError("MCP server request exceeded run deadline")
            if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                raise ToolCancelledError("Tool execution cancelled")
            stdin.write(line)
            stdin.flush()
            return

        def write() -> bytes:
            stdin.write(line)
            stdin.flush()
            return b""

        self._run_io_with_timeout(
            write,
            operation="request",
            timeout=None if deadline is None else deadline - time.monotonic(),
        )

    def _next_stdout_line(self, *, timeout: float) -> bytes:
        cancel_token = _ACTIVE_CANCEL_TOKEN.get()
        limit = timeout
        rem_dl = remaining_deadline(self._run_envelope)
        if rem_dl is not None:
            limit = min(limit, rem_dl)
        if limit <= 0:
            raise TimeoutError("MCP server response exceeded run deadline")
        if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
            raise ToolCancelledError("Tool execution cancelled")
        end_ts = time.monotonic() + limit
        with self._stdout_cond:
            while not self._stdout_lines and not self._stdout_eof and self._stdout_error is None:
                if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                    if self._proc is not None:
                        self._stop_process_tree(self._proc, wait_timeout=0.2)
                    raise ToolCancelledError("Tool execution cancelled")
                rem = end_ts - time.monotonic()
                if rem <= 0:
                    if self._proc is not None:
                        self._stop_process_tree(self._proc, wait_timeout=min(5.0, max(0.1, limit)))
                    raise TimeoutError(f"MCP server response timed out after {limit:g}s")
                self._stdout_cond.wait(min(0.02, rem) if cancel_token is not None else rem)
            if self._stdout_lines:
                popped = self._stdout_lines.pop(0)
                self._stdout_cond.notify_all()
                return popped
            if self._stdout_error is not None:
                err = self._stdout_error
                self._stdout_error = None
                raise err
            return b""

    def _read_message(
        self, expected_id: int | None = None, *, deadline: float | None = None
    ) -> dict | None:
        """Read one newline-delimited JSON-RPC message from the server.

        Returns the parsed ``result`` payload, or ``None`` on EOF. JSON-RPC
        errors are raised so the dispatcher records a real failure.
        """
        if self._proc is None or self._proc.stdout is None:
            return None
        if deadline is None:
            deadline = time.monotonic() + self._timeout
        stdout = self._proc.stdout
        for _ in range(self._max_skipped_messages + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("MCP response exceeded request deadline")
            data = self._pop_pending_message(expected_id)
            if data is None:
                if self._stdout_reader_active:
                    line = self._next_stdout_line(timeout=remaining)
                else:
                    line = self._run_io_with_timeout(
                        lambda: stdout.readline(self._max_message_bytes + 1),
                        operation="response",
                        timeout=remaining,
                    )
                if not line:
                    return None
                if len(line) > self._max_message_bytes:
                    raise MCPProtocolError("MCP response exceeded max_message_bytes")
                try:
                    data = json.loads(line.decode("utf-8"))
                except json.JSONDecodeError as exc:
                    logger.warning("MCP non-JSON line on stdout (%s): %r", exc, line[:200])
                    continue
                except (UnicodeError, ValueError, RecursionError) as exc:
                    raise MCPProtocolError("MCP response must be bounded UTF-8 JSON") from exc
                if not isinstance(data, dict):
                    logger.warning("MCP response must be a JSON object: %r", data)
                    continue

            if expected_id is not None and data.get("id") is None:
                if data.get("method") == "notifications/tools/list_changed":
                    self._tools_dirty = True
                logger.debug(
                    "MCP notification received while awaiting response: %s", data.get("method")
                )
                continue
            if expected_id is not None and data.get("id") != expected_id:
                if len(self._pending_messages) >= self._max_pending_messages:
                    raise MCPProtocolError("MCP response exceeded max_pending_messages")
                self._pending_messages.append(data)
                logger.debug(
                    "Queued MCP response id %s while awaiting %s", data.get("id"), expected_id
                )
                continue
            if "error" in data:
                error = data["error"]
                logger.warning("MCP error: %s", error)
                raise MCPToolError(f"MCP request failed: {error}")
            if "result" not in data:
                raise MCPProtocolError("MCP response must contain either result or error")
            return data["result"]
        raise MCPProtocolError("MCP response exceeded max_skipped_messages")

    def _pop_pending_message(self, expected_id: int | None) -> dict[str, Any] | None:
        """Remove a queued response matching ``expected_id``, if available."""
        if expected_id is None:
            return self._pending_messages.pop(0) if self._pending_messages else None
        for index, message in enumerate(self._pending_messages):
            if message.get("id") == expected_id:
                return self._pending_messages.pop(index)
        return None

    def _stderr_tail_if_exited(self, proc: subprocess.Popen | None) -> str:
        """Read bounded stderr output only after a child has exited."""
        if proc is None or proc.poll() is None:
            return ""
        with self._stderr_lock:
            raw = b"".join(self._stderr_chunks)[-4096:]
        if raw:
            return raw.decode("utf-8", errors="replace").strip()
        stderr = proc.stderr
        if stderr is None or not callable(getattr(stderr, "read", None)):
            return ""
        try:
            line = self._run_io_with_timeout(
                lambda: stderr.read(4096),
                operation="stderr",
                timeout=min(self._timeout, 0.1),
            )
        except (OSError, TimeoutError):
            return ""
        return line.decode("utf-8", errors="replace").strip()

    def _run_io_with_timeout(
        self,
        operation_fn: Callable[[], bytes],
        *,
        operation: str,
        timeout: float | None = None,
        cancel_token: Any | None = None,
    ) -> bytes:
        """Run one blocking pipe read with a portable wall-clock bound."""
        if cancel_token is None:
            cancel_token = _ACTIVE_CANCEL_TOKEN.get()
        limit = self._timeout if timeout is None else timeout
        remaining = remaining_deadline(self._run_envelope)
        if remaining is not None:
            limit = min(limit, remaining)
        if limit <= 0:
            raise TimeoutError(f"MCP server {operation} exceeded run deadline")
        if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
            raise ToolCancelledError("Tool execution cancelled")
        done = threading.Event()
        values: list[bytes] = []
        errors: list[BaseException] = []

        def read() -> None:
            try:
                values.append(operation_fn())
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                with self._reader_lock:
                    self._reader_threads.discard(threading.current_thread())
                done.set()

        reader = threading.Thread(target=read, daemon=True, name=f"looplet-mcp-{operation}")
        with self._reader_lock:
            self._reader_threads.add(reader)
        reader.start()
        if cancel_token is None:
            completed = done.wait(limit)
        else:
            end_ts = time.monotonic() + limit
            completed = False
            while True:
                if getattr(cancel_token, "is_cancelled", False):
                    if operation in {"request", "response"} and self._proc is not None:
                        self._stop_process_tree(self._proc, wait_timeout=0.2)
                        done.wait(0.2)
                    raise ToolCancelledError("Tool execution cancelled")
                rem = end_ts - time.monotonic()
                if rem <= 0:
                    break
                if done.wait(min(0.02, rem)):
                    completed = True
                    break
        if not completed:
            if operation in {"request", "response"} and self._proc is not None:
                self._stop_process_tree(self._proc, wait_timeout=min(5.0, max(0.1, limit)))
                done.wait(min(5.0, max(0.1, limit)))
            raise TimeoutError(f"MCP server {operation} timed out after {limit:g}s")
        if errors:
            raise errors[0]
        return values[0] if values else b""

    @staticmethod
    def _stop_process_tree(proc: subprocess.Popen, *, wait_timeout: float) -> None:
        """Terminate a shell command and any child retaining its stdio pipes."""
        if proc.poll() is not None:
            return

        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGTERM)
            elif os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                proc.terminate()
            proc.wait(timeout=wait_timeout)
            return
        except (OSError, subprocess.SubprocessError):
            pass

        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
            proc.wait(timeout=wait_timeout)
        except (OSError, subprocess.SubprocessError):
            pass

    def _make_executor(self, tool_name: str, param_types: dict[str, str] | None = None) -> Any:
        """Create an execute function that sends already-prepared arguments."""
        param_types = param_types or {}

        def _invoke(kwargs: dict[str, Any], *, cancel_token: Any | None = None) -> dict:
            if self._coerce_structured_args(kwargs, param_types) != kwargs:
                raise MCPToolError("MCP structured arguments must be prepared before dispatch")
            tok = _ACTIVE_CANCEL_TOKEN.set(cancel_token)
            try:
                from looplet.otel import current_trace_context  # noqa: PLC0415

                call_params: dict[str, Any] = {
                    "name": tool_name,
                    "arguments": kwargs,
                }
                trace_ctx = current_trace_context()
                if trace_ctx is not None:
                    meta: dict[str, str] = {"traceparent": trace_ctx.traceparent}
                    if trace_ctx.tracestate:
                        meta["tracestate"] = trace_ctx.tracestate
                    call_params["_meta"] = meta
                resp = self._send_request("tools/call", call_params)
            finally:
                _ACTIVE_CANCEL_TOKEN.reset(tok)
            if resp is None:
                raise MCPToolError(f"MCP tool '{tool_name}' returned no response")
            if not isinstance(resp, dict):
                raise MCPProtocolError(
                    f"MCP tool '{tool_name}' result must be an object, got {type(resp).__name__}"
                )
            if resp.get("isError") is True:
                content = resp.get("content", [])
                messages = (
                    [
                        str(block.get("text", ""))
                        for block in content
                        if isinstance(block, dict) and block.get("text")
                    ]
                    if isinstance(content, list)
                    else []
                )
                detail = "; ".join(messages) or "server returned isError=true"
                raise MCPToolError(f"MCP tool '{tool_name}' failed: {detail}")
            # MCP returns content as list of content blocks
            content = resp.get("content", [])
            if isinstance(content, list) and len(content) == 1:
                block = content[0]
                if isinstance(block, dict) and block.get("type") == "text":
                    # Try to parse as JSON for structured data
                    text = block.get("text", "")
                    try:
                        return json.loads(text)
                    except (json.JSONDecodeError, ValueError):
                        return {"text": text}
            return {"content": content}

        if "ctx" in param_types:

            def execute_with_ctx_param(**kwargs: Any) -> dict:
                return _invoke(kwargs)

            return execute_with_ctx_param

        def execute(ctx: Any = None, **kwargs: Any) -> dict:
            return _invoke(kwargs, cancel_token=getattr(ctx, "cancel_token", None))

        return execute

    @staticmethod
    def _coerce_structured_args(
        kwargs: dict[str, Any], param_types: dict[str, str]
    ) -> dict[str, Any]:
        """Parse JSON-string args for params declared as array/object.

        A model driving the loop via JSON-text tool calls sometimes
        double-encodes a structured argument - e.g. it emits
        ``"edits": "[{\\"old_string\\": ...}]"`` (a JSON string) instead
        of a real list. In-process dispatch tolerates this loosely, but
        an MCP server validating against its inputSchema rejects the
        stringified value. When a parameter's declared type is
        ``array``/``object`` and its value arrived as a ``str`` that
        parses to the matching Python type, substitute the parsed value.
        Anything that doesn't cleanly match is passed through untouched.
        """
        coerced = dict(kwargs)
        for key, value in kwargs.items():
            if not isinstance(value, str):
                continue
            type_str = param_types.get(key, "")
            wants_array = "array" in type_str
            wants_object = "object" in type_str
            if not (wants_array or wants_object):
                continue
            stripped = value.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except (ValueError, RecursionError):
                continue
            if wants_array and isinstance(parsed, list):
                coerced[key] = parsed
            elif wants_object and isinstance(parsed, dict):
                coerced[key] = parsed
        return coerced

    @staticmethod
    def _extract_params(schema: dict) -> dict[str, str]:
        """Extract type hints only for JSON-text structured-argument repair."""
        input_schema = schema.get("inputSchema", {})
        props = input_schema.get("properties", {})
        required = set(input_schema.get("required", []))
        params: dict[str, str] = {}
        for name, prop in props.items():
            type_name = prop.get("type", "str") if isinstance(prop, dict) else "str"
            if isinstance(type_name, list):
                type_name = " ".join(type_name)
            params[name] = type_name if name in required else f"(optional) {type_name}"
        return params
