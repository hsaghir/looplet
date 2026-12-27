"""Shared JSON-lines framing over stream sockets."""

from __future__ import annotations

import json
import select
import socket
import time
from typing import Any, Callable


def send_jsonl_line(sock: socket.socket, obj: dict[str, Any]) -> None:
    """Serialize ``obj`` as a single JSON line and send it over ``sock``."""
    sock.sendall((json.dumps(obj) + "\n").encode("utf-8"))


def is_unix_socket_listening(path: str, timeout: float = 0.5) -> bool:
    """Return ``True`` only if ``path`` accepts an AF_UNIX stream connection."""
    if not path or not hasattr(socket, "AF_UNIX"):
        return False
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(timeout)
    try:
        probe.connect(path)
        return True
    except OSError:
        return False
    finally:
        try:
            probe.close()
        except OSError:
            pass


def is_socket_alive(sock: Any) -> bool:
    """Zero-wait liveness probe before writing to a reused socket.

    Returns ``False`` when a real socket reports EOF/error/hangup or stray
    unexpected unread data; returns ``True`` for non-socket test doubles or
    live idle sockets.
    """
    if not isinstance(sock, socket.socket):
        return True
    try:
        fd = sock.fileno()
        if fd == -1:
            return False
        poll_fn: Any = getattr(select, "poll", None)
        if callable(poll_fn):
            poller: Any = poll_fn()
            poller.register(
                fd,
                select.POLLIN | getattr(select, "POLLERR", 0) | getattr(select, "POLLHUP", 0),
            )
            events = poller.poll(0)
            if not events:
                return True
            _fd, revents = events[0]
            if revents & (
                getattr(select, "POLLERR", 0)
                | getattr(select, "POLLHUP", 0)
                | getattr(select, "POLLNVAL", 0)
            ):
                return False
        else:
            readable, _, errored = select.select([sock], [], [sock], 0)
            if errored:
                return False
            if not readable:
                return True
        old_timeout = sock.gettimeout()
        try:
            sock.settimeout(0.0)
            peek = getattr(socket, "MSG_PEEK", 0)
            data = sock.recv(1, peek) if peek else sock.recv(1)
            return len(data) > 0
        finally:
            try:
                sock.settimeout(old_timeout)
            except OSError:
                pass
    except BlockingIOError:
        return True
    except OSError:
        return False


class JsonlLineReader:
    """Buffered line reader over a stream socket (one per connection)."""

    def __init__(
        self,
        sock: socket.socket,
        *,
        max_message_bytes: int,
        error_type: type[Exception] = RuntimeError,
        frame_label: str = "frame",
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self._sock = sock
        self._buf = bytearray()
        self._max_message_bytes = max_message_bytes
        self._error_type = error_type
        self._frame_label = frame_label
        self._monotonic = monotonic or time.monotonic

    def readline(self, *, deadline: float | None = None) -> str | None:
        while True:
            nl_idx = self._buf.find(b"\n")
            if nl_idx != -1:
                if nl_idx > self._max_message_bytes:
                    raise self._error_type(f"{self._frame_label} exceeded max_message_bytes")
                line = bytes(self._buf[:nl_idx])
                del self._buf[: nl_idx + 1]
                return line.decode("utf-8")
            if len(self._buf) > self._max_message_bytes:
                raise self._error_type(f"{self._frame_label} exceeded max_message_bytes")
            if deadline is not None:
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    raise socket.timeout("response deadline exceeded")
                timeout = self._sock.gettimeout()
                self._sock.settimeout(min(timeout, remaining) if timeout is not None else remaining)
            chunk = self._sock.recv(65536)
            if not chunk:
                if self._buf:
                    if len(self._buf) > self._max_message_bytes:
                        raise self._error_type(f"{self._frame_label} exceeded max_message_bytes")
                    line = bytes(self._buf)
                    self._buf.clear()
                    return line.decode("utf-8")
                return None
            self._buf.extend(chunk)
