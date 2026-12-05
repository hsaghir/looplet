"""State Service Protocol (SSP) - the portable shared-mutable-state primitive.

``mcp_servers:`` makes *tools* portable (a tool body runs out-of-process
over MCP). ``kind: lep`` makes *hooks* portable (a hook's policy runs
out-of-process over LEP). Both are **1:1** stdio bridges: one parent, one
child. Neither can express the last in-process coupling the portability
report flags - **shared mutable state** that two *different* components
read and write (e.g. ``hello``'s greeting log, which the ``greet`` tool
appends to and the ``PolitenessGate`` hook reads to gate ``done()``).

A state service is the missing sibling: a **1:N** server that owns a piece
of mutable state in its own process and exposes named methods over a Unix
domain socket. The (now out-of-process) tool server and hook server both
*connect* to the same socket, so the state they share lives behind a
protocol rather than in one Python address space. That is exactly what
flips a ``@ref`` shared object from the ``inprocess`` tier (Python-pinned)
to the ``protocol`` tier (any conforming loader can spawn the server and
point its own tools/hooks at the socket).

Three pieces, mirroring :mod:`looplet.lep`:

* :class:`StateServiceBase` - subclass, define public methods, call
  :meth:`StateServiceBase.serve`. Holds the state; nothing else from
  looplet is required (a Rust/Go server would speak only the wire).
* :class:`StateServiceClient` - an in-process proxy. ``client.record(...)``
  forwards to the server over the socket; the loader injects one into the
  resource registry under the service's name, so existing ``@ref`` /
  ``requires:`` wiring resolves to it unchanged.
* :class:`StateServiceHandle` - spawns a server, waits for its socket,
  and owns the client + teardown.

Wire format (line-delimited JSON over ``AF_UNIX`` ``SOCK_STREAM``):

    → {"id": 1, "method": "state/initialize"}
    ← {"id": 1, "result": {"methods": ["record", "names", "entries"]}}
    → {"id": 2, "method": "state/call",
       "params": {"name": "record", "args": ["Ada"], "kwargs": {"text": "Hi"}}}
    ← {"id": 2, "result": {"value": null}}
    → {"id": 3, "method": "state/shutdown"}
    ← {"id": 3, "result": {"ok": true}}

The server reads its socket path from the ``LOOPLET_STATE_SOCKET`` env var
(set by the launcher) so the same ``command:`` works regardless of where
the loader places the socket.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from looplet._jsonl_ipc import JsonlLineReader, is_socket_alive
from looplet._jsonl_ipc import send_jsonl_line as _send_line
from looplet.protocol_context import remaining_deadline
from looplet.types import RunEnvelope

logger = logging.getLogger(__name__)

__all__ = [
    "SSP_VERSION",
    "StateServiceBase",
    "StateServiceClient",
    "StateServiceError",
    "StateServiceHandle",
    "SOCKET_ENV_VAR",
]

SSP_VERSION = "0.1"

#: Env var the launcher sets so a spawned server knows where to bind and
#: so out-of-process tool/hook servers know where to connect.
SOCKET_ENV_VAR = "LOOPLET_STATE_SOCKET"

#: Per-service env var prefix: ``LOOPLET_STATE_<NAME>`` carries the socket
#: path for service ``<name>`` to clients that share several services.
PER_SERVICE_ENV_PREFIX = "LOOPLET_STATE_"
_ENV_LOCK = threading.Lock()
_EXPORTED_ENV_OWNERS: dict[str, list["StateServiceHandle"]] = {}
_EXPORTED_ENV_BASE: dict[str, tuple[bool, str | None]] = {}


class StateServiceError(RuntimeError):
    """Raised when the state-service transport breaks or a call fails."""

    def __init__(self, message: str, *, effect_unknown: bool = False) -> None:
        super().__init__(message)
        self.effect_unknown = effect_unknown


def _send_error(
    sock: socket.socket, rid: Any, message: str, *, effect_unknown: bool = False
) -> None:
    try:
        err: dict[str, Any] = {"message": message}
        if effect_unknown:
            err["effect_unknown"] = True
        _send_line(sock, {"id": rid, "error": err})
    except (OSError, TypeError, ValueError):
        pass


class _LineReader(JsonlLineReader):
    """Buffered line reader over a stream socket (one per connection)."""

    def __init__(self, sock: socket.socket, *, max_message_bytes: int = 16 * 1024 * 1024) -> None:
        super().__init__(
            sock,
            max_message_bytes=max_message_bytes,
            error_type=StateServiceError,
            frame_label="state service frame",
        )


# ── server ────────────────────────────────────────────────────


class StateServiceBase:
    """Base class for a shared-mutable-state server.

    Subclass it, define public methods (any callable not starting with
    ``_`` and not one of the framework methods), and call :meth:`serve`
    from ``__main__``. Every method call is serialized under a single
    lock, so subclasses may keep ordinary (non-thread-safe) Python state
    while the lock makes concurrent client access safe by construction.
    """

    #: Method names that belong to the framework and are never exposed
    #: as callable state operations.
    _RESERVED = frozenset({"serve", "shutdown_requested"})

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._connections_lock = threading.Lock()
        self._connections: set[socket.socket] = set()

    # -- introspection -------------------------------------------------
    def _public_methods(self) -> list[str]:
        out = []
        for name in dir(self):
            if name.startswith("_") or name in self._RESERVED:
                continue
            if callable(getattr(self, name, None)):
                out.append(name)
        return sorted(out)

    def _dispatch(self, name: str, args: list[Any], kwargs: dict[str, Any]) -> Any:
        if name.startswith("_") or name in self._RESERVED:
            raise StateServiceError(f"method {name!r} is not callable")
        fn: Callable[..., Any] | None = getattr(self, name, None)
        if not callable(fn):
            raise StateServiceError(f"unknown state method {name!r}")
        with self._lock:
            return fn(*args, **kwargs)

    # -- serving -------------------------------------------------------
    def serve(self, socket_path: str | None = None) -> int:
        """Bind a Unix domain socket and serve clients until shutdown.

        Args:
            socket_path: Where to bind. Defaults to ``$LOOPLET_STATE_SOCKET``.
        """
        if not hasattr(socket, "AF_UNIX"):  # pragma: no cover - non-POSIX
            raise StateServiceError("state services require AF_UNIX sockets")
        path = socket_path or os.environ.get(SOCKET_ENV_VAR)
        if not path:
            raise StateServiceError(f"no socket path given and {SOCKET_ENV_VAR} is unset")
        self._stop.clear()
        if os.path.exists(path):
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(path)
            except (ConnectionRefusedError, FileNotFoundError):
                os.unlink(path)
            except OSError as exc:
                raise StateServiceError(f"state service socket is already in use: {path}") from exc
            else:
                raise StateServiceError(f"state service socket is already in use: {path}")
            finally:
                probe.close()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(path)
        srv.listen(16)
        srv.settimeout(0.5)
        with ThreadPoolExecutor(max_workers=16, thread_name_prefix="looplet-ssp") as pool:
            try:
                while not self._stop.is_set():
                    try:
                        conn, _ = srv.accept()
                    except socket.timeout:
                        continue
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
                if os.path.exists(path):
                    try:
                        os.unlink(path)
                    except OSError:  # pragma: no cover - best effort
                        pass
        return 0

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
            _send_error(conn, None, "invalid JSON")
            return
        if not isinstance(req, dict):
            _send_error(conn, None, "request must be a JSON object")
            return
        rid = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}
        try:
            if method == "state/initialize":
                result: dict[str, Any] = {
                    "ssp_version": SSP_VERSION,
                    "methods": self._public_methods(),
                }
            elif method == "state/call":
                value = self._dispatch(
                    str(params.get("name", "")),
                    list(params.get("args") or []),
                    dict(params.get("kwargs") or {}),
                )
                result = {"value": value}
            elif method == "state/shutdown":
                self._stop.set()
                result = {"ok": True}
            else:
                _send_line(
                    conn,
                    {"id": rid, "error": {"message": f"unknown method {method!r}"}},
                )
                return
        except StateServiceError as exc:
            _send_error(conn, rid, str(exc), effect_unknown=exc.effect_unknown)
            return
        except Exception as exc:  # noqa: BLE001 - report, never crash the server
            _send_error(conn, rid, str(exc), effect_unknown=(method == "state/call"))
            return
        try:
            _send_line(conn, {"id": rid, "result": result})
        except (TypeError, ValueError) as exc:
            _send_error(
                conn,
                rid,
                f"result is not JSON-serializable: {exc}",
                effect_unknown=(method == "state/call"),
            )


# ── client ────────────────────────────────────────────────────


class StateServiceClient:
    """In-process proxy to a :class:`StateServiceBase` over a socket.

    ``client.record("Ada", text="Hi")`` forwards to the server's
    ``record`` method. Calls are serialized with an internal lock so a
    single client instance can be shared across loop threads (e.g. under
    ``concurrent_dispatch``).
    """

    def __init__(
        self,
        socket_path: str,
        *,
        connect_timeout: float = 10.0,
        rpc_timeout: float = 30.0,
        max_message_bytes: int = 16 * 1024 * 1024,
        run_envelope: RunEnvelope | None = None,
    ) -> None:
        self._path = socket_path
        self._lock = threading.Lock()
        self._run_envelope = run_envelope
        self._connect_timeout = connect_timeout
        self._rpc_timeout = rpc_timeout
        self._max_message_bytes = max_message_bytes
        self._next_id = 0
        self._closed = False
        self._retired = False
        self._sock: socket.socket = self._connect(socket_path, connect_timeout)
        self._reader: _LineReader = _LineReader(self._sock, max_message_bytes=max_message_bytes)
        self.methods: list[str] = []
        try:
            init = self._rpc("state/initialize", {})
            self.methods = list(init.get("methods") or [])
        except StateServiceError:  # pragma: no cover - tolerated
            self.methods = []

    @staticmethod
    def _connect(path: str, timeout: float) -> socket.socket:
        if not hasattr(socket, "AF_UNIX"):  # pragma: no cover - non-POSIX
            raise StateServiceError("state services require AF_UNIX sockets")
        deadline = time.monotonic() + timeout
        last_exc: Exception | None = None
        while time.monotonic() < deadline:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.connect(path)
                return sock
            except OSError as exc:
                sock.close()
                last_exc = exc
                time.sleep(0.02)
        raise StateServiceError(f"could not connect to state service at {path!r}: {last_exc}")

    def _retire_socket_locked(self) -> None:
        self._retired = True
        try:
            self._sock.close()
        except OSError:  # pragma: no cover - best effort
            pass

    def _ensure_connected_locked(
        self, timeout_budget: float | None
    ) -> tuple[socket.socket, _LineReader]:
        if self._closed:
            raise StateServiceError("state service client is closed")
        needs_reconnect = (
            self._retired or self._sock.fileno() == -1 or not is_socket_alive(self._sock)
        )
        if needs_reconnect:
            if not self._retired:
                self._retire_socket_locked()
            conn_timeout = (
                min(self._connect_timeout, timeout_budget)
                if timeout_budget is not None
                else self._connect_timeout
            )
            sock = self._connect(self._path, max(0.05, conn_timeout))
            self._sock = sock
            self._reader = _LineReader(sock, max_message_bytes=self._max_message_bytes)
            self._retired = False
        return self._sock, self._reader

    @property
    def socket_path(self) -> str:
        return self._path

    def _rpc(
        self, method: str, params: dict[str, Any], *, timeout_override: float | None = None
    ) -> dict[str, Any]:
        with self._lock:
            remaining = remaining_deadline(self._run_envelope)
            if remaining is not None and remaining <= 0:
                raise StateServiceError("state service call exceeded run deadline")
            base_timeout = self._rpc_timeout if timeout_override is None else timeout_override
            effective_timeout = (
                min(base_timeout, remaining) if remaining is not None else base_timeout
            )
            sock, reader = self._ensure_connected_locked(effective_timeout)
            self._next_id += 1
            rid = self._next_id
            old_timeout = sock.gettimeout()
            if effective_timeout is not None:
                sock.settimeout(effective_timeout)
            sent = False
            try:
                _send_line(sock, {"id": rid, "method": method, "params": params})
                sent = True
                line = reader.readline()
            except socket.timeout as exc:
                self._retire_socket_locked()
                if remaining is not None and effective_timeout == remaining:
                    raise StateServiceError(
                        "state service call exceeded run deadline", effect_unknown=sent
                    ) from exc
                raise StateServiceError(
                    "state service call timed out", effect_unknown=sent
                ) from exc
            except OSError as exc:
                self._retire_socket_locked()
                raise StateServiceError(
                    f"state transport failed: {exc}", effect_unknown=sent
                ) from exc
            finally:
                if effective_timeout is not None and self._sock is sock:
                    try:
                        sock.settimeout(old_timeout)
                    except OSError:
                        pass
            if line is None:
                self._retire_socket_locked()
                raise StateServiceError("state service closed the connection", effect_unknown=True)
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:  # pragma: no cover - defensive
                self._retire_socket_locked()
                raise StateServiceError(
                    f"state service emitted non-JSON: {line!r}", effect_unknown=True
                ) from exc
            if not isinstance(parsed, dict):  # pragma: no cover - defensive
                self._retire_socket_locked()
                raise StateServiceError("malformed state-service response", effect_unknown=True)
            if parsed.get("id") != rid:
                self._retire_socket_locked()
                raise StateServiceError(
                    f"state service response id mismatch: expected {rid}, got {parsed.get('id')}",
                    effect_unknown=True,
                )
            if parsed.get("error"):
                err = parsed["error"]
                if isinstance(err, dict):
                    raise StateServiceError(
                        str(err.get("message", "error")),
                        effect_unknown=bool(err.get("effect_unknown", False)),
                    )
                raise StateServiceError(str(err))
            return parsed.get("result") or {}

    def call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Invoke a server method by name; return its value."""
        params = {"name": name, "args": list(args), "kwargs": kwargs}
        if self._run_envelope is not None:
            params["run_envelope"] = self._run_envelope.to_dict()
        result = self._rpc("state/call", params)
        return result.get("value")

    def set_run_envelope(self, envelope: RunEnvelope | None) -> None:
        """Bind host correlation context for subsequent state requests."""
        self._run_envelope = envelope

    def __getattr__(self, name: str) -> Callable[..., Any]:
        # Only reached for attributes not found normally; expose every
        # server method as ``client.<method>(...)``.
        if name.startswith("_"):
            raise AttributeError(name)

        def _method(*args: Any, **kwargs: Any) -> Any:
            return self.call(name, *args, **kwargs)

        return _method

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._retire_socket_locked()


# ── launcher / handle ─────────────────────────────────────────


def _terminate_and_reap(proc: subprocess.Popen[bytes]) -> None:
    if os.name == "posix" and getattr(proc, "pid", None):
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:  # pragma: no cover - best effort
            try:
                proc.terminate()
            except Exception:  # pragma: no cover - best effort
                pass
    else:
        try:
            proc.terminate()
        except Exception:  # pragma: no cover - best effort
            pass
    try:
        proc.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass
    except Exception:  # pragma: no cover - best effort
        pass
    if os.name == "posix" and getattr(proc, "pid", None):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:  # pragma: no cover - best effort
            try:
                proc.kill()
            except Exception:  # pragma: no cover - best effort
                pass
    else:
        try:
            proc.kill()
        except Exception:  # pragma: no cover - best effort
            pass
    try:
        proc.wait(timeout=1)
    except Exception:  # pragma: no cover - best effort
        pass


class StateServiceHandle:
    """Owns a spawned state-service process plus a connected client."""

    def __init__(
        self,
        name: str,
        proc: subprocess.Popen[bytes],
        client: StateServiceClient,
        socket_path: str,
        socket_dir: str,
    ) -> None:
        self.name = name
        self.proc = proc
        self.client = client
        self.socket_path = socket_path
        self._socket_dir = socket_dir
        self._exported_env: tuple[str, bool, str | None] | None = None

    def export_env(self) -> None:
        """Expose this service to child processes until :meth:`close`."""
        env_name = f"{PER_SERVICE_ENV_PREFIX}{self.name.upper()}"
        with _ENV_LOCK:
            if self._exported_env is None:
                owners = _EXPORTED_ENV_OWNERS.setdefault(env_name, [])
                if not owners:
                    _EXPORTED_ENV_BASE[env_name] = (
                        env_name in os.environ,
                        os.environ.get(env_name),
                    )
                owners.append(self)
                self._exported_env = (env_name, *_EXPORTED_ENV_BASE[env_name])
            os.environ[env_name] = self.socket_path

    def set_run_envelope(self, envelope: RunEnvelope | None) -> None:
        """Bind host correlation context to the owned client."""
        self.client.set_run_envelope(envelope)

    @staticmethod
    def _server_env(socket_path: str, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = dict(os.environ)
        # Guarantee a Python SSP server can ``import looplet`` from a
        # source checkout (mirrors LEPHookAdapter._server_env).
        pkg_parent = str(Path(__file__).resolve().parent.parent)
        existing = env.get("PYTHONPATH", "")
        parts = [pkg_parent] + ([existing] if existing else [])
        env["PYTHONPATH"] = os.pathsep.join(parts)
        env[SOCKET_ENV_VAR] = socket_path
        if extra:
            env.update(extra)
        return env

    @classmethod
    def spawn(
        cls,
        command: str | list[str],
        *,
        name: str,
        timeout_s: float = 10.0,
        env: dict[str, str] | None = None,
    ) -> "StateServiceHandle":
        """Spawn a state-service server and connect a client to it.

        Args:
            command: argv (list) or a shell-style string to launch the
                server. The server binds ``$LOOPLET_STATE_SOCKET``.
            name: The service name (used for the socket filename + the
                per-service env var passed to other servers).
            timeout_s: How long to wait for the socket to come up.
            env: Extra environment for the server process.
        """
        argv = shlex.split(command) if isinstance(command, str) else list(command)
        if not argv:
            raise StateServiceError(f"state service {name!r} has an empty command")
        if timeout_s <= 0:
            raise StateServiceError("timeout_s must be greater than zero")
        socket_dir = tempfile.mkdtemp(prefix=f"looplet-state-{name}-")
        socket_path = os.path.join(socket_dir, f"{name}.sock")
        try:
            proc = subprocess.Popen(  # noqa: S603 - argv is operator-supplied
                argv,
                stdin=subprocess.DEVNULL,
                env=cls._server_env(socket_path, env),
                start_new_session=os.name == "posix",
            )
        except BaseException:
            try:
                os.rmdir(socket_dir)
            except OSError:  # pragma: no cover - best effort
                pass
            raise
        try:
            client = StateServiceClient(socket_path, connect_timeout=timeout_s)
        except StateServiceError:
            _terminate_and_reap(proc)
            for path in (socket_path, socket_dir):
                try:
                    if os.path.isdir(path):
                        os.rmdir(path)
                    elif os.path.exists(path):
                        os.unlink(path)
                except OSError:  # pragma: no cover - best effort
                    pass
            raise
        return cls(name, proc, client, socket_path, socket_dir)

    def close(self) -> None:
        try:
            self.client._rpc("state/shutdown", {}, timeout_override=1.0)  # noqa: SLF001
        except Exception:  # pragma: no cover - best effort
            pass
        try:
            self.client.close()
        except Exception:  # pragma: no cover - best effort
            pass
        proc = self.proc
        _terminate_and_reap(proc)
        with _ENV_LOCK:
            if self._exported_env is not None:
                env_name, existed, previous = self._exported_env
                owners = _EXPORTED_ENV_OWNERS.get(env_name, [])
                if self in owners:
                    owners.remove(self)
                if owners:
                    os.environ[env_name] = owners[-1].socket_path
                elif os.environ.get(env_name) == self.socket_path:
                    if existed:
                        assert previous is not None
                        os.environ[env_name] = previous
                    else:
                        os.environ.pop(env_name, None)
                if not owners:
                    _EXPORTED_ENV_OWNERS.pop(env_name, None)
                    _EXPORTED_ENV_BASE.pop(env_name, None)
                self._exported_env = None
        for p in (self.socket_path, self._socket_dir):
            try:
                if os.path.isdir(p):
                    os.rmdir(p)
                elif os.path.exists(p):
                    os.unlink(p)
            except OSError:  # pragma: no cover - best effort
                pass


def state_server_argv(server_path: str, *args: str) -> list[str]:
    """Build argv to launch a Python SSP server with this interpreter."""
    return [sys.executable, server_path, *args]
