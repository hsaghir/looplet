"""Tests for buffered JSONL framing and persistent socket RPC invariants."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import pytest

from looplet._jsonl_ipc import JsonlLineReader, is_socket_alive
from looplet.model_gateway import (
    ModelGatewayClient,
    ModelGatewayError,
    ModelGatewayHandle,
)
from looplet.state_service import StateServiceClient, StateServiceHandle, state_server_argv

pytestmark = pytest.mark.skipif(
    not hasattr(socket, "AF_UNIX"), reason="Unix domain sockets required"
)


class _ScriptedLLM:
    def __init__(self, reply: str = "ok") -> None:
        self.reply = reply
        self.calls: list[str] = []

    def generate(self, prompt: str, **kwargs: object) -> str:
        self.calls.append(prompt)
        return f"{self.reply}:{len(self.calls)}"


def test_jsonl_line_reader_handles_multi_chunk_and_large_frames() -> None:
    local, peer = socket.socketpair()
    try:
        big_payload = "x" * 200_000
        wire = (
            json.dumps({"n": 1, "s": big_payload}) + "\n" + json.dumps({"n": 2, "s": "ok"}) + "\n"
        ).encode("utf-8")

        def sender() -> None:
            for i in range(0, len(wire), 4096):
                peer.sendall(wire[i : i + 4096])

        t = threading.Thread(target=sender, daemon=True)
        t.start()
        reader = JsonlLineReader(local, max_message_bytes=512_000)
        first = json.loads(reader.readline() or "")
        second = json.loads(reader.readline() or "")
        t.join(timeout=2.0)
        assert first["n"] == 1 and len(first["s"]) == 200_000
        assert second == {"n": 2, "s": "ok"}
    finally:
        local.close()
        peer.close()


def test_model_gateway_client_reconnects_after_idle_peer_close() -> None:
    backend = _ScriptedLLM("hi")
    handle = ModelGatewayHandle.start(backend=backend, export_env=False)
    try:
        client = ModelGatewayClient(handle.socket_path)
        try:
            assert client.generate("one") == "hi:1"
            # Simulate server/idle connection drop between requests without crashing backend
            with handle.server._connections_lock:
                conns = list(handle.server._connections)
            for conn in conns:
                try:
                    conn.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                conn.close()
            # Wait briefly so kernel delivers FIN before pre-send liveness probe
            deadline = time.monotonic() + 1.0
            while is_socket_alive(client._sock) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert client.generate("two") == "hi:2"
            assert backend.calls == ["one", "two"]
        finally:
            client.close()
    finally:
        handle.close()


def test_model_gateway_client_midflight_break_flags_effect_unknown_and_retires() -> None:
    entered = threading.Event()
    release = threading.Event()

    class BlockingLLM:
        def generate(self, prompt: str, **kwargs: object) -> str:
            entered.set()
            release.wait(timeout=2.0)
            return "late"

    handle = ModelGatewayHandle.start(backend=BlockingLLM(), export_env=False)
    try:
        client = ModelGatewayClient(handle.socket_path, rpc_timeout=0.08)
        try:
            with pytest.raises(ModelGatewayError) as exc_info:
                client.generate("slow")
            assert exc_info.value.effect_unknown is True
            assert client._retired is True
        finally:
            release.set()
            entered.wait(timeout=1.0)
            client.close()
    finally:
        handle.close()


def test_state_service_client_reconnects_on_closed_idle_socket(tmp_path: Path) -> None:
    import looplet

    src = str(Path(looplet.__file__).resolve().parent.parent)
    server = tmp_path / "svc.py"
    server.write_text(
        f"import sys\nsys.path.insert(0, {src!r})\n"
        "from looplet.state_service import StateServiceBase\n"
        "class S(StateServiceBase):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self._n = 0\n"
        "    def inc(self):\n"
        "        self._n += 1\n"
        "        return self._n\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(S().serve())\n",
        encoding="utf-8",
    )
    handle = StateServiceHandle.spawn(state_server_argv(str(server)), name="reconn")
    try:
        c = StateServiceClient(handle.socket_path)
        try:
            assert c.inc() == 1
            # Force-close client's underlying peer FD from outside? Simpler: shutdown peer via raw dup?
            # Close client's socket cleanly and mark unretired to verify is_socket_alive catches closed FD/EOF:
            local, peer = socket.socketpair()
            peer.close()
            c._sock.close()
            c._sock = local
            c._retired = False
            assert c.inc() == 2
        finally:
            c.close()
    finally:
        handle.close()
