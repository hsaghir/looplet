"""Model Gateway Protocol (MGP) - the portable host-LLM access primitive.

``mcp_servers:`` makes *tools* portable (a tool body runs out-of-process
over MCP). ``kind: lep`` makes *hooks* portable (a hook's policy runs
out-of-process over LEP). ``state_services:`` (SSP) makes *shared mutable
state* portable (a 1:N socket server both tools and hooks connect to).

All three move a component out of the host's Python address space - and
in doing so they sever the one ambient capability an in-process tool took
for granted: **``ctx.llm``, the host's LLM backend.** An in-process tool
that wants to summarise/classify/extract just calls
``ctx.llm.generate(...)``; an out-of-process MCP tool has no such handle,
so it silently degrades (``dep_doctor``'s ``find_alternatives`` returns an
empty list, ``threat_intel``'s ``extract_iocs`` drops its severity field,
etc.). That degradation is exactly the gap this primitive closes.

A model gateway is the missing sibling: a **1:N server that owns the live
LLM backend in the *host* process** and exposes ``generate`` over a Unix
domain socket. Out-of-process tool servers (MCP) and hook servers (LEP)
both *connect* to the same socket, so the LLM they share lives behind a
protocol rather than in one Python address space. A portable tool can
therefore call back into the *same* model the loop is driving - restoring
functional and qualitative parity with the in-process original, with no
Python pinned on the tool side (a Rust/Go/TS MCP server would speak only
the wire).

Unlike SSP/LEP/MCP servers - which the loader *spawns* as subprocesses -
the gateway server runs **in the host process** (a daemon thread): the
LLM backend is a host object that cannot be serialised across a fork. The
loader allocates the socket path and exports it as ``LOOPLET_LLM_SOCKET``
*before* spawning any out-of-process server, so every child inherits it
and can connect lazily on its first ``generate`` call. The backend is
bound at *run* time (``AgentPreset.run(llm)``), so until a run is active -
or in a headless/test dispatch - the gateway reports "no backend" and the
tool falls back to its documented ``ctx.llm is None`` branch.

Three pieces, mirroring :mod:`looplet.state_service`:

* :class:`ModelGatewayServer` - owns the backend, serves clients. Holds a
  settable ``backend`` slot; nothing else from looplet is required to
  re-implement it in another language (the wire is the contract).
* :class:`ModelGatewayClient` - an in-process proxy. ``client.generate(
  prompt, max_tokens=...)`` forwards over the socket. Portable MCP/LEP
  servers that want to stay stdlib-only can inline an equivalent ~30-line
  client instead of importing looplet.
* :class:`ModelGatewayHandle` - allocates the socket, starts the host
  daemon thread, exports ``LOOPLET_LLM_SOCKET``, and owns teardown.

Wire format (line-delimited JSON over ``AF_UNIX`` ``SOCK_STREAM``):

    → {"id": 1, "method": "llm/initialize"}
    ← {"id": 1, "result": {"mgp_version": "0.1", "ready": true}}
    → {"id": 2, "method": "llm/generate",
       "params": {"prompt": "Classify ...", "kwargs": {"max_tokens": 20}}}
    ← {"id": 2, "result": {"text": "HIGH"}}
       (or {"id": 2, "error": {"message": "no LLM backend is bound"}})
    → {"id": 3, "method": "llm/shutdown"}
    ← {"id": 3, "result": {"ok": true}}

The gateway exposes ``generate`` and ``generate_with_tools``.
Native requests use ``llm/generate_with_tools`` and return content blocks
under ``result.content`` without converting them to text.
Unsupported generation modes fail without a text fallback.
Preset runs bind the admitted loop backend, so portable helpers share
request accounting and explicit host ceilings with in-process helpers.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import socket
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from looplet._jsonl_ipc import JsonlLineReader, is_socket_alive, is_unix_socket_listening
from looplet._jsonl_ipc import send_jsonl_line as _send_line
from looplet.protocol_context import remaining_deadline
from looplet.types import RunEnvelope

logger = logging.getLogger(__name__)

__all__ = [
    "MGP_VERSION",
    "LLM_SOCKET_ENV_VAR",
    "ModelGatewayError",
    "ModelGatewayServer",
    "ModelGatewayClient",
    "ModelGatewayHandle",
]

MGP_VERSION = "0.1"

#: Env var the loader sets so out-of-process MCP tool / LEP hook servers
#: know where to connect to reach the host's LLM backend.
LLM_SOCKET_ENV_VAR = "LOOPLET_LLM_SOCKET"


class ModelGatewayError(RuntimeError):
    """Raised when the model-gateway transport breaks or a call fails."""

    def __init__(self, message: str, *, effect_unknown: bool = False) -> None:
        super().__init__(message)
        self.effect_unknown = effect_unknown


class _LineReader(JsonlLineReader):
    """Buffered line reader over a stream socket (one per connection)."""

    def __init__(self, sock: socket.socket, *, max_message_bytes: int = 32 * 1024 * 1024) -> None:
        super().__init__(
            sock,
            max_message_bytes=max_message_bytes,
            error_type=ModelGatewayError,
            frame_label="model gateway frame",
            monotonic=lambda: time.monotonic(),
        )


# ── server ────────────────────────────────────────────────────


class ModelGatewayServer:
    """Host-resident server exposing a (settable) LLM backend over a socket.

    Unlike :class:`looplet.state_service.StateServiceBase`, this server is
    not spawned as a subprocess - it runs in the *host* process (via
    :class:`ModelGatewayHandle`), because the LLM backend is a live host
    object. The :attr:`backend` slot is bound at run time; until then
    ``llm/generate`` returns an error and out-of-process callers degrade
    to their ``ctx.llm is None`` branch.

    Every call is serialised under a single lock so concurrent clients
    (multiple out-of-process tools) cannot interleave on a backend that
    may not be re-entrant.
    """

    def __init__(self, backend: Any = None, *, budget: Any = None) -> None:
        self._backend = backend
        self._budget = budget
        self._backend_loop: asyncio.AbstractEventLoop | None = None
        self.set_backend(backend)
        self._loop_context: Any = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._srv: socket.socket | None = None
        self._run_envelope: RunEnvelope | None = None
        self._connections: set[socket.socket] = set()
        self._connections_lock = threading.Lock()

    def set_budget(self, budget: Any) -> None:
        """Bind a shared resource or model budget enforced on gateway calls."""
        self._budget = budget

    @property
    def backend(self) -> Any:
        return self._backend

    @backend.setter
    def backend(self, value: Any) -> None:
        self.set_backend(value)

    def set_backend(self, backend: Any) -> None:
        """Bind (or replace) the live LLM backend the gateway exposes."""
        self._backend = backend
        try:
            self._backend_loop = asyncio.get_running_loop()
        except RuntimeError:
            self._backend_loop = None

    def set_run_envelope(self, envelope: RunEnvelope | None) -> None:
        """Bind host deadline/correlation context for gateway requests."""
        self._run_envelope = envelope

    # -- serving -------------------------------------------------------
    def serve(self, socket_path: str) -> int:
        """Bind a Unix domain socket and serve clients until shutdown."""
        if not hasattr(socket, "AF_UNIX"):  # pragma: no cover - non-POSIX
            raise ModelGatewayError("model gateway requires AF_UNIX sockets")
        if os.path.exists(socket_path):
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(socket_path)
            except (ConnectionRefusedError, FileNotFoundError):
                os.unlink(socket_path)
            except OSError as exc:
                raise ModelGatewayError(
                    f"model gateway socket is already in use: {socket_path}"
                ) from exc
            else:
                raise ModelGatewayError(f"model gateway socket is already in use: {socket_path}")
            finally:
                probe.close()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        with ThreadPoolExecutor(max_workers=16, thread_name_prefix="looplet-mgp") as pool:
            try:
                srv.bind(socket_path)
                srv.settimeout(0.5)
                self._srv = srv
                if self._stop.is_set():
                    return 0
                srv.listen(16)
                while not self._stop.is_set():
                    try:
                        conn, _ = srv.accept()
                    except socket.timeout:
                        continue
                    except OSError:  # pragma: no cover - socket closed on stop
                        break
                    if self._stop.is_set():
                        conn.close()
                        break
                    with self._connections_lock:
                        self._connections.add(conn)
                    try:
                        pool.submit(self._serve_conn, conn)
                    except RuntimeError:
                        with self._connections_lock:
                            self._connections.discard(conn)
                        try:
                            conn.close()
                        except OSError:
                            pass
                        break
            finally:
                srv.close()
                self._srv = None
                with self._connections_lock:
                    connections = list(self._connections)
                    self._connections.clear()
                for conn in connections:
                    try:
                        conn.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        conn.close()
                    except OSError:
                        pass
                if os.path.exists(socket_path):
                    try:
                        os.unlink(socket_path)
                    except OSError:  # pragma: no cover - best effort
                        pass
        return 0

    def stop(self) -> None:
        self._stop.set()
        listener = self._srv
        if listener is not None:
            try:
                listener.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                listener.close()
            except OSError:
                pass
        with self._connections_lock:
            connections = list(self._connections)
        for conn in connections:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass

    def _serve_conn(self, conn: socket.socket) -> None:
        reader = _LineReader(conn)
        try:
            while not self._stop.is_set():
                line = reader.readline()
                if line is None:
                    return
                line = line.strip()
                if not line:
                    continue
                self._handle_line(conn, line)
        except (OSError, ValueError):  # pragma: no cover - client gone
            return
        finally:
            with self._connections_lock:
                self._connections.discard(conn)
            try:
                conn.close()
            except OSError:  # pragma: no cover - best effort
                pass

    def _handle_line(self, conn: socket.socket, line: str) -> None:
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            _send_line(conn, {"id": None, "error": {"message": "invalid JSON"}})
            return
        if not isinstance(req, dict):
            _send_line(conn, {"id": None, "error": {"message": "request must be a JSON object"}})
            return
        rid = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}
        try:
            if method == "llm/initialize":
                result: dict[str, Any] = {
                    "mgp_version": MGP_VERSION,
                    "ready": self._backend is not None,
                }
            elif method in {"llm/generate", "llm/generate_with_tools"}:
                native_tools = method == "llm/generate_with_tools"
                generated = self._generate(
                    str(params.get("prompt", "")),
                    dict(params.get("kwargs") or {}),
                    native_tools=native_tools,
                )
                result = {"content": generated} if native_tools else {"text": generated}
            elif method == "llm/shutdown":
                self._stop.set()
                result = {"ok": True}
            else:
                _send_line(
                    conn,
                    {"id": rid, "error": {"message": f"unknown method {method!r}"}},
                )
                return
        except Exception as exc:  # noqa: BLE001 - report, never crash the server
            _send_line(conn, {"id": rid, "error": {"message": str(exc)}})
            return
        _send_line(conn, {"id": rid, "result": result})

    def _generate(self, prompt: str, kwargs: dict[str, Any], *, native_tools: bool = False) -> Any:
        with self._lock:
            remaining = remaining_deadline(self._run_envelope)
            if remaining is not None and remaining <= 0:
                raise ModelGatewayError("model gateway call exceeded run deadline")
            backend = self._loop_context.llm if self._loop_context is not None else self._backend
            if backend is None:
                raise ModelGatewayError("no LLM backend is bound")
            if self._budget is not None:
                backend = self._budget.wrap(backend)
            method = getattr(backend, "generate_with_tools" if native_tools else "generate", None)
            if not callable(method):
                raise ModelGatewayError(
                    "bound backend does not support the requested generation mode"
                )
            try:
                out = method(prompt, **kwargs)
                if inspect.isawaitable(out):

                    async def resolve(value: Any) -> Any:
                        return await value

                    if self._backend_loop is not None and self._backend_loop.is_running():
                        future = asyncio.run_coroutine_threadsafe(resolve(out), self._backend_loop)
                        try:
                            out = future.result(timeout=remaining)
                        except TimeoutError as exc:
                            future.cancel()
                            raise ModelGatewayError(
                                "model gateway call exceeded run deadline"
                            ) from exc
                    else:
                        out = asyncio.run(resolve(out))
            except ModelGatewayError:
                raise
            except Exception as exc:
                if type(exc).__name__ == "ChildRunLimitExceeded":
                    raise ModelGatewayError(str(exc)) from exc
                raise
        if native_tools:
            if not isinstance(out, list) or not all(isinstance(block, dict) for block in out):
                raise ModelGatewayError("native tool generation did not return content blocks")
            return out
        return out if isinstance(out, str) else str(out)


# ── client ────────────────────────────────────────────────────


class ModelGatewayClient:
    """In-process proxy to a :class:`ModelGatewayServer` over a socket.

    ``client.generate(prompt, max_tokens=20)`` forwards to the host
    backend. Calls are serialised with an internal lock so a single
    client can be shared across threads. Construct from an explicit path
    or from the ``LOOPLET_LLM_SOCKET`` env var via :meth:`from_env`.
    """

    _rpc_timeout: float | None = None

    def __init__(
        self,
        socket_path: str,
        *,
        connect_timeout: float = 10.0,
        rpc_timeout: float | None = 120.0,
        max_message_bytes: int = 32 * 1024 * 1024,
        run_envelope: RunEnvelope | None = None,
    ) -> None:
        self._path = socket_path
        self._lock = threading.Lock()
        self._next_id = 0
        self._run_envelope = run_envelope
        self._connect_timeout = connect_timeout
        self._rpc_timeout = rpc_timeout
        self._max_message_bytes = max_message_bytes
        self._closed = False
        self._retired = False
        self._sock = self._connect(socket_path, connect_timeout)
        self._reader = _LineReader(self._sock, max_message_bytes=max_message_bytes)
        self.ready = False
        try:
            init = self._rpc("llm/initialize", {})
            self.ready = bool(init.get("ready"))
        except ModelGatewayError:  # pragma: no cover - tolerated
            self.ready = False

    @classmethod
    def from_env(cls, *, connect_timeout: float = 10.0) -> "ModelGatewayClient | None":
        """Build a client from ``$LOOPLET_LLM_SOCKET``; ``None`` if unset/down."""
        path = os.environ.get(LLM_SOCKET_ENV_VAR)
        if not path:
            return None
        try:
            return cls(path, connect_timeout=connect_timeout)
        except ModelGatewayError:
            return None

    @staticmethod
    def _connect(path: str, timeout: float) -> socket.socket:
        if not hasattr(socket, "AF_UNIX"):  # pragma: no cover - non-POSIX
            raise ModelGatewayError("model gateway requires AF_UNIX sockets")
        deadline = time.monotonic() + timeout
        last_exc: Exception | None = None
        while time.monotonic() < deadline:
            try:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.connect(path)
                return sock
            except OSError as exc:
                try:
                    sock.close()
                except UnboundLocalError:
                    pass
                last_exc = exc
                time.sleep(0.02)
        raise ModelGatewayError(f"could not connect to model gateway at {path!r}: {last_exc}")

    @property
    def socket_path(self) -> str:
        return self._path

    def _retire_socket_locked(self) -> None:
        self._retired = True
        sock = getattr(self, "_sock", None)
        sock_close = getattr(sock, "close", None)
        if callable(sock_close):
            try:
                sock_close()
            except OSError:  # pragma: no cover - best effort
                pass

    def _ensure_connected_locked(self, timeout_budget: float | None) -> tuple[Any, Any]:
        if getattr(self, "_closed", False):
            raise ModelGatewayError("model gateway client is closed")
        sock = getattr(self, "_sock", None)
        if getattr(self, "_path", None) is None:
            return sock, self._reader
        needs_reconnect = getattr(self, "_retired", False) or sock is None
        if not needs_reconnect and isinstance(sock, socket.socket):
            if not is_socket_alive(sock):
                self._retire_socket_locked()
                needs_reconnect = True
        if needs_reconnect:
            conn_timeout = getattr(self, "_connect_timeout", 10.0)
            if timeout_budget is not None:
                conn_timeout = min(conn_timeout, timeout_budget)
            new_sock = self._connect(self._path, max(0.05, conn_timeout))
            self._sock = new_sock
            self._reader = _LineReader(
                new_sock,
                max_message_bytes=getattr(self, "_max_message_bytes", 32 * 1024 * 1024),
            )
            self._retired = False
        return self._sock, self._reader

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            remaining = remaining_deadline(self._run_envelope)
            if remaining is not None and remaining <= 0:
                raise ModelGatewayError("model gateway call exceeded run deadline")
            rpc_timeout = getattr(self, "_rpc_timeout", None)
            if rpc_timeout is not None and remaining is not None:
                effective_timeout: float | None = min(rpc_timeout, remaining)
            else:
                effective_timeout = remaining if remaining is not None else rpc_timeout
            sock, reader = self._ensure_connected_locked(effective_timeout)
            self._next_id += 1
            rid = self._next_id
            now = time.monotonic() if effective_timeout is not None else 0.0
            deadline = now + effective_timeout if effective_timeout is not None else None
            run_deadline = now + remaining if remaining is not None else None
            old_timeout = sock.gettimeout() if effective_timeout is not None else None
            if effective_timeout is not None:
                sock.settimeout(
                    min(old_timeout, effective_timeout)
                    if old_timeout is not None
                    else effective_timeout
                )
            timed_out = False
            sent = False
            try:
                _send_line(sock, {"id": rid, "method": method, "params": params})
                sent = True
                line = (
                    reader.readline(deadline=deadline)
                    if deadline is not None
                    else reader.readline()
                )
            except socket.timeout as exc:
                timed_out = True
                if run_deadline is not None and time.monotonic() >= run_deadline:
                    raise ModelGatewayError(
                        "model gateway call exceeded run deadline", effect_unknown=sent
                    ) from exc
                raise ModelGatewayError(
                    f"gateway transport failed: {exc}", effect_unknown=sent
                ) from exc
            except OSError as exc:
                self._retire_socket_locked()
                raise ModelGatewayError(
                    f"gateway transport failed: {exc}", effect_unknown=sent
                ) from exc
            finally:
                if timed_out:
                    self._retire_socket_locked()
                elif effective_timeout is not None and getattr(self, "_sock", None) is sock:
                    try:
                        sock.settimeout(old_timeout)
                    except OSError:
                        pass
            if line is None:
                self._retire_socket_locked()
                raise ModelGatewayError("model gateway closed the connection", effect_unknown=sent)
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:  # pragma: no cover - defensive
                self._retire_socket_locked()
                raise ModelGatewayError(
                    f"model gateway emitted non-JSON: {line!r}", effect_unknown=sent
                ) from exc
            if not isinstance(parsed, dict):  # pragma: no cover - defensive
                self._retire_socket_locked()
                raise ModelGatewayError("malformed model-gateway response", effect_unknown=sent)
            if parsed.get("id") != rid:
                self._retire_socket_locked()
                raise ModelGatewayError(
                    f"model gateway response id mismatch: expected {rid}, got {parsed.get('id')}",
                    effect_unknown=sent,
                )
            if parsed.get("error"):
                raise ModelGatewayError(str(parsed["error"].get("message", "error")))
            return parsed.get("result") or {}

    def generate(self, prompt: str, **kwargs: Any) -> str:
        """Forward a single-call generation to the host backend."""
        params = {"prompt": prompt, "kwargs": kwargs}
        if self._run_envelope is not None:
            params["run_envelope"] = self._run_envelope.to_dict()
        result = self._rpc("llm/generate", params)
        return str(result.get("text", ""))

    def generate_with_tools(
        self, prompt: str, *, tools: list[dict[str, Any]], **kwargs: Any
    ) -> list[dict[str, Any]]:
        """Forward native generation without converting content blocks to text."""
        params = {"prompt": prompt, "kwargs": {"tools": tools, **kwargs}}
        if self._run_envelope is not None:
            params["run_envelope"] = self._run_envelope.to_dict()
        result = self._rpc("llm/generate_with_tools", params)
        content = result.get("content")
        if not isinstance(content, list) or not all(isinstance(block, dict) for block in content):
            raise ModelGatewayError("native tool generation did not return content blocks")
        return content

    def set_run_envelope(self, envelope: RunEnvelope | None) -> None:
        """Bind host correlation context for subsequent model requests."""
        self._run_envelope = envelope

    def close(self) -> None:
        self._closed = True
        self._retire_socket_locked()


# ── launcher / handle ─────────────────────────────────────────


class ModelGatewayHandle:
    """Owns a host-resident gateway server thread plus its socket.

    The loader creates one of these (via :meth:`start`) when a cartridge
    declares out-of-process tool servers, *before* spawning them, so the
    socket path is exported as ``LOOPLET_LLM_SOCKET`` and inherited by
    every child. The backend is bound later - at run time - via
    :meth:`set_backend`.
    """

    def __init__(
        self,
        server: ModelGatewayServer | None,
        socket_path: str,
        socket_dir: str | None,
        thread: threading.Thread | None,
        env_restore: tuple[bool, str | None] | None = None,
        external: bool = False,
    ) -> None:
        self.server = server
        self.socket_path = socket_path
        self._socket_dir = socket_dir
        self._thread = thread
        self._env_restore = env_restore
        self._external = external

    @classmethod
    def start(
        cls,
        *,
        backend: Any = None,
        export_env: bool = True,
        budget: Any = None,
    ) -> "ModelGatewayHandle":
        """Allocate a socket, start the host server thread, export the env var.

        When ``LOOPLET_REUSE_EXTERNAL_LLM_SOCKET=1`` is set and
        ``LOOPLET_LLM_SOCKET`` points to a live Unix domain socket (e.g. owned
        by ``loop-proxy``), attach to it without spawning a duplicate server or
        overwriting the env var.
        """
        if os.environ.get("LOOPLET_REUSE_EXTERNAL_LLM_SOCKET", "").lower() in (
            "1",
            "true",
            "yes",
        ):
            ext_sock = os.environ.get(LLM_SOCKET_ENV_VAR, "").strip()
            if ext_sock and is_unix_socket_listening(ext_sock):
                return cls(None, ext_sock, None, None, None, external=True)
        if not hasattr(socket, "AF_UNIX"):  # pragma: no cover - non-POSIX
            raise ModelGatewayError("model gateway requires AF_UNIX sockets")
        socket_dir = tempfile.mkdtemp(prefix="looplet-llm-")
        socket_path = os.path.join(socket_dir, "gateway.sock")
        server = ModelGatewayServer(backend=backend, budget=budget)
        thread = threading.Thread(target=server.serve, args=(socket_path,), daemon=True)
        thread.start()
        # Wait briefly for the socket to appear so children that spawn
        # immediately can connect on first use.  A filesystem socket path
        # may exist briefly before listen() is ready, so probe an actual
        # connection instead of treating path creation as readiness.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not os.path.exists(socket_path):
            time.sleep(0.01)
        if not os.path.exists(socket_path):
            server.stop()
            thread.join(timeout=2.0)
            try:
                os.rmdir(socket_dir)
            except OSError:  # pragma: no cover - best effort
                pass
            raise ModelGatewayError("model gateway failed to create its socket")
        ready = False
        while time.monotonic() < deadline and os.path.exists(socket_path):
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.settimeout(0.2)
                probe.connect(socket_path)
                ready = True
                break
            except OSError:
                time.sleep(0.01)
            finally:
                probe.close()
        if not ready:
            server.stop()
            thread.join(timeout=2.0)
            try:
                os.rmdir(socket_dir)
            except OSError:  # pragma: no cover - best effort
                pass
            raise ModelGatewayError("model gateway failed to create its socket")
        env_restore: tuple[bool, str | None] | None = None
        if export_env:
            env_restore = (
                LLM_SOCKET_ENV_VAR in os.environ,
                os.environ.get(LLM_SOCKET_ENV_VAR),
            )
            os.environ[LLM_SOCKET_ENV_VAR] = socket_path
        return cls(server, socket_path, socket_dir, thread, env_restore)

    def set_backend(self, backend: Any) -> None:
        """Bind the live LLM backend the gateway exposes to its clients."""
        if self.server is not None:
            self.server.set_backend(backend)

    def set_budget(self, budget: Any) -> None:
        """Bind a shared resource or model budget enforced on gateway calls."""
        if self.server is not None:
            self.server.set_budget(budget)

    def bind(self, loop_context: Any) -> None:
        """Use the loop's admitted backend for tool-internal requests."""
        if self.server is not None:
            self.server._loop_context = loop_context

    def set_run_envelope(self, envelope: RunEnvelope | None) -> None:
        """Bind host correlation context to the gateway's future clients."""
        # The gateway server is shared by child clients; environment-based
        # propagation carries the envelope to newly spawned clients.
        self._run_envelope = envelope
        if self.server is not None:
            self.server.set_run_envelope(envelope)

    def close(self) -> None:
        if self._external:
            return
        if self.server is not None:
            self.server._loop_context = None
            self.server.stop()
        if self._thread is not None:
            try:
                self._thread.join(timeout=2.0)
            except Exception:  # pragma: no cover - best effort
                pass
        # Restore the caller's env only while this handle still owns the slot.
        if self._env_restore is not None and os.environ.get(LLM_SOCKET_ENV_VAR) == self.socket_path:
            existed, previous = self._env_restore
            if existed:
                assert previous is not None
                os.environ[LLM_SOCKET_ENV_VAR] = previous
            else:
                os.environ.pop(LLM_SOCKET_ENV_VAR, None)
        self._env_restore = None
        for p in (self.socket_path, self._socket_dir):
            if not p:
                continue
            try:
                if os.path.isdir(p):
                    os.rmdir(p)
                elif os.path.exists(p):
                    os.unlink(p)
            except OSError:  # pragma: no cover - best effort
                pass

    def __enter__(self) -> "ModelGatewayHandle":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def _pkg_parent() -> str:  # pragma: no cover - parity helper with SSP
    """Return the directory to add to PYTHONPATH for a source checkout."""
    return str(Path(__file__).resolve().parent.parent)
