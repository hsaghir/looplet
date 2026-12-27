"""Tests for LOOPLET_DISABLE_PERSISTENCE opt-out, keyless Anthropic proxy, and external socket reuse."""

from __future__ import annotations

import socket
import threading
from pathlib import Path

from looplet._anthropic_backend import AnthropicBackend
from looplet.backends import make_backend
from looplet.harness import is_persistence_disabled, prepare_harness_run, resolve_harness
from looplet.loop import LoopConfig
from looplet.model_gateway import ModelGatewayHandle
from looplet.provenance import ProvenanceSink


class _DummyRegistry:
    def __init__(self) -> None:
        self.resources: dict[str, object] = {}

    def set_resources(self, resources: dict[str, object]) -> None:
        self.resources = dict(resources)


class _DummyLLM:
    def generate(self, prompt: str, **kwargs: object) -> str:
        return f"echo:{prompt}"


def test_persistence_default_enabled(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("LOOPLET_DISABLE_PERSISTENCE", raising=False)
    assert is_persistence_disabled() is False
    resolved = resolve_harness(LoopConfig())
    assert resolved.describe()["persistence"]["enabled"] is True

    out_dir = tmp_path / "on"
    sink = ProvenanceSink(dir=out_dir, metadata={"mode": "default"})
    llm = _DummyLLM()
    wrapped = sink.wrap_llm(llm)
    assert wrapped is not llm
    sink.trajectory_hook().trajectory.metadata["ok"] = True
    sink.flush()
    assert (out_dir / "trajectory.json").is_file()


def test_persistence_disabled_env_suppresses_disk_writes(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LOOPLET_DISABLE_PERSISTENCE", "1")
    monkeypatch.chdir(tmp_path)
    assert is_persistence_disabled() is True

    cfg = LoopConfig()
    resolved = resolve_harness(cfg)
    assert resolved.describe()["persistence"]["enabled"] is False
    assert "persistence" not in cfg.disabled_defaults

    reg = _DummyRegistry()
    prepared = prepare_harness_run(cfg, [], _DummyLLM(), reg, None, None, None)
    try:
        assert prepared.run_dir is None
        assert not (tmp_path / ".looplet").exists()
    finally:
        prepared.release()

    off_dir = tmp_path / "off"
    sink = ProvenanceSink(dir=off_dir, metadata={"mode": "off"})
    llm = _DummyLLM()
    assert sink.wrap_llm(llm) is llm
    hook = sink.trajectory_hook()
    hook.trajectory.metadata["tool_protocol"] = {"native": True}
    assert sink.flush() == off_dir
    assert not off_dir.exists()
    sink.reset()


def test_provenance_sink_explicit_enabled_overrides_env(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LOOPLET_DISABLE_PERSISTENCE", "1")
    out_dir = tmp_path / "explicit"
    sink = ProvenanceSink(dir=out_dir, enabled=True)
    llm = _DummyLLM()
    assert sink.wrap_llm(llm) is not llm
    sink.trajectory_hook()
    sink.flush()
    assert (out_dir / "trajectory.json").is_file()


def test_anthropic_base_url_keyless(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9999/anthropic")
    backend = make_backend(provider="anthropic", model="claude-test")
    assert isinstance(backend, AnthropicBackend)
    assert backend._model == "claude-test"


def test_model_gateway_reuses_external_live_socket(monkeypatch, tmp_path: Path) -> None:
    sock_path = tmp_path / "ext.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(1)
    stop = threading.Event()

    def _accept() -> None:
        srv.settimeout(0.2)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
                conn.close()
            except OSError:
                continue

    t = threading.Thread(target=_accept, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("LOOPLET_LLM_SOCKET", str(sock_path))
        monkeypatch.setenv("LOOPLET_REUSE_EXTERNAL_LLM_SOCKET", "1")
        handle = ModelGatewayHandle.start(backend=_DummyLLM())
        try:
            assert handle.socket_path == str(sock_path)
            assert handle.server is None
            assert handle._external is True
        finally:
            handle.close()
        assert sock_path.exists()
    finally:
        stop.set()
        t.join(timeout=1.0)
        srv.close()


def test_model_gateway_ignores_missing_or_dead_external_socket(monkeypatch, tmp_path: Path) -> None:
    missing_sock = tmp_path / "missing.sock"
    monkeypatch.setenv("LOOPLET_LLM_SOCKET", str(missing_sock))
    monkeypatch.setenv("LOOPLET_REUSE_EXTERNAL_LLM_SOCKET", "1")
    handle = ModelGatewayHandle.start(backend=_DummyLLM(), export_env=False)
    try:
        assert handle._external is False
        assert handle.socket_path != str(missing_sock)
        assert handle.server is not None
    finally:
        handle.close()

    # Stale socket file with no listener must also not be treated as live.
    stale_sock = tmp_path / "stale.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(stale_sock))
    srv.close()
    assert stale_sock.exists()
    monkeypatch.setenv("LOOPLET_LLM_SOCKET", str(stale_sock))
    handle2 = ModelGatewayHandle.start(backend=_DummyLLM(), export_env=False)
    try:
        assert handle2._external is False
        assert handle2.socket_path != str(stale_sock)
        assert handle2.server is not None
    finally:
        handle2.close()


def test_save_eval_run_respects_persistence_toggle(monkeypatch, tmp_path: Path) -> None:
    from looplet._eval.io import save_eval_run
    from looplet.evals import EvalContext

    ctx = EvalContext(
        steps=[],
        task={"prompt": "sum orders"},
        final_output={"answer": "35"},
    )

    # Default: writes normally
    monkeypatch.delenv("LOOPLET_DISABLE_PERSISTENCE", raising=False)
    default_dir = tmp_path / "eval_default"
    save_eval_run(default_dir, context=ctx)
    assert (default_dir / "trajectory.json").is_file()

    # Disabled via env: no disk writes
    monkeypatch.setenv("LOOPLET_DISABLE_PERSISTENCE", "1")
    disabled_dir = tmp_path / "eval_disabled"
    ret = save_eval_run(disabled_dir, context=ctx)
    assert ret == disabled_dir
    assert not disabled_dir.exists()

    # Explicit enabled=True overrides env
    explicit_dir = tmp_path / "eval_explicit"
    save_eval_run(explicit_dir, context=ctx, enabled=True)
    assert (explicit_dir / "trajectory.json").is_file()


def test_public_contract_exports_and_disable_persistence_checkpoint_dir(
    monkeypatch, tmp_path: Path
) -> None:
    from looplet.cartridge import cartridge_hash, dump_yaml, load_yaml
    from looplet.harness import _configure_harness_run, _HarnessRun, resolve_harness
    from looplet.lep import LEPHookAdapter
    from looplet.loop import LoopConfig

    assert callable(cartridge_hash)
    assert callable(load_yaml)
    assert callable(dump_yaml)
    assert callable(getattr(LEPHookAdapter, "evaluate_slot", None))
    assert (
        resolve_harness(LoopConfig(turn_checkpoint=lambda *_: None), []).describe()[
            "turn_checkpoint"
        ]
        is True
    )
    assert resolve_harness(LoopConfig(), []).describe()["turn_checkpoint"] is False

    monkeypatch.setenv("LOOPLET_DISABLE_PERSISTENCE", "1")
    cfg = LoopConfig(checkpoint_dir=str(tmp_path / "ckpts"))
    prepared = _configure_harness_run(_HarnessRun(cfg, [], _DummyLLM(), {}, None), None)
    assert prepared.checkpoint_factory is None
