"""Shared JSON-lines framing over stream sockets."""

from __future__ import annotations

import json
import socket
import time
from typing import Any, Callable


def send_jsonl_line(sock: socket.socket, obj: dict[str, Any]) -> None:
    """Serialize ``obj`` as a single JSON line and send it over ``sock``."""
    sock.sendall((json.dumps(obj) + "\n").encode("utf-8"))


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
        self._buf = b""
        self._max_message_bytes = max_message_bytes
        self._error_type = error_type
        self._frame_label = frame_label
        self._monotonic = monotonic or time.monotonic

    def readline(self, *, deadline: float | None = None) -> str | None:
        while b"\n" not in self._buf:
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
                    line, self._buf = self._buf, b""
                    return line.decode("utf-8")
                return None
            self._buf += chunk
        line, _, self._buf = self._buf.partition(b"\n")
        if len(line) > self._max_message_bytes:
            raise self._error_type(f"{self._frame_label} exceeded max_message_bytes")
        return line.decode("utf-8")
