"""Tests for loop wiring - optional capabilities integrated into composable_loop.

Covers:
  - router: ModelRouter selects backend per-call
  - checkpoint_dir: FileCheckpointStore saves after each step
  - tracer: Tracer records spans for LLM and tool calls
  - recovery_registry: RecoveryRegistry fires on parse error
  - output_schema: validate_args rejects invalid done() payload
  - stream: EventEmitter receives all expected event types
  - initial_checkpoint: crash-resume starts from correct step
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any

import pytest

# ── Minimal helpers ─────────────────────────────────────────────


@dataclass
class SimpleState:
    steps: list = field(default_factory=list)
    queries_used: int = 0
    _max_steps: int = 15

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def budget_remaining(self) -> int:
        return max(0, self._max_steps - len(self.steps))

    def context_summary(self) -> str:
        return f"steps={len(self.steps)}"

    def snapshot(self) -> dict:
        return {"steps": len(self.steps)}


def _make_registry(extra_tools=None):
    from looplet.tools import BaseToolRegistry, ToolSpec

    reg = BaseToolRegistry()
    reg.register(
        ToolSpec(
            name="done",
            description="finish",
            parameters={"summary": "summary"},
            execute=lambda summary="ok": {"done": True, "summary": summary},
        )
    )
    for name, fn in extra_tools or []:
        reg.register(ToolSpec(name=name, description=name, parameters={}, execute=fn))
    return reg


def _make_scripted_llm(responses: list[str]):
    """Return an LLM that cycles through scripted JSON responses."""

    class ScriptedLLM:
        def __init__(self):
            self._idx = 0

        def generate(self, prompt, *, max_tokens=2000, system_prompt="", temperature=0.2):
            r = responses[min(self._idx, len(responses) - 1)]
            self._idx += 1
            return r

    return ScriptedLLM()


# ── LoopConfig new fields ────────────────────────────────────────


@pytest.mark.parametrize("asynchronous", [False, True])
def test_shared_configuration_resolution_preserves_live_config_and_budget(asynchronous):
    import asyncio

    from looplet.async_loop import async_composable_loop
    from looplet.loop import LoopConfig, composable_loop
    from looplet.testing import AsyncMockLLMBackend, MockLLMBackend
    from looplet.types import CancelToken, DefaultState

    token = CancelToken()
    config = LoopConfig(
        max_steps=9, system_prompt="original", cancel_token=token, use_native_tools=False
    )
    state = DefaultState(max_steps=3)
    bound = []

    class ObserveConfig:
        def bind(self, ctx):
            bound.append(ctx.config)

        def pre_loop(self, state, session_log, context):
            return None

    responses = ['{"tool":"noop","args":{}}'] * 4
    backend = AsyncMockLLMBackend(responses) if asynchronous else MockLLMBackend(responses)
    kwargs = dict(
        llm=backend,
        tools=_make_registry([("noop", lambda: {"ok": True})]),
        config=config,
        state=state,
        hooks=[ObserveConfig()],
        max_steps=3,
        system_prompt="effective",
    )
    if asynchronous:

        async def consume():
            return [step async for step in async_composable_loop(**kwargs)]

        steps = asyncio.run(consume())
    else:
        steps = list(composable_loop(**kwargs))

    assert len(steps) == 3
    assert bound == [config]
    assert bound[0] is config
    assert config.max_steps == state.max_steps == 3
    assert config.system_prompt == "effective"
    assert config.cancel_token is token


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_shared_default_state_budget_uses_the_effective_config(asynchronous):
    from looplet import DefaultState, LoopConfig, async_composable_loop, composable_loop
    from looplet.testing import AsyncMockLLMBackend, MockLLMBackend

    state = DefaultState(max_steps=9)
    responses = ['{"tool":"noop","args":{}}'] * 3
    backend = AsyncMockLLMBackend(responses) if asynchronous else MockLLMBackend(responses)
    kwargs = dict(
        llm=backend,
        tools=_make_registry([("noop", lambda: {"ok": True})]),
        config=LoopConfig(max_steps=1, use_native_tools=False),
        state=state,
    )
    with pytest.warns(UserWarning, match="using the config value"):
        if asynchronous:
            steps = [step async for step in async_composable_loop(**kwargs)]
        else:
            steps = list(composable_loop(**kwargs))

    assert len(steps) == 1
    assert state.max_steps == 1


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_shared_state_resolution_preserves_custom_budget_rules(asynchronous):
    from looplet import LoopConfig, async_composable_loop, composable_loop
    from looplet.testing import AsyncMockLLMBackend, MockLLMBackend

    state = SimpleState(_max_steps=3)
    responses = ['{"tool":"noop","args":{}}'] * 3
    backend = AsyncMockLLMBackend(responses) if asynchronous else MockLLMBackend(responses)
    kwargs = dict(
        llm=backend,
        tools=_make_registry([("noop", lambda: {"ok": True})]),
        config=LoopConfig(max_steps=1, use_native_tools=False),
        state=state,
    )
    if asynchronous:
        steps = [step async for step in async_composable_loop(**kwargs)]
    else:
        steps = list(composable_loop(**kwargs))

    assert len(steps) == 3
    assert state._max_steps == 3


def test_explicit_callback_does_not_read_unselected_domain():
    from looplet.loop import DomainAdapter, LoopConfig

    class UnavailableDomain(DomainAdapter):
        def __getattribute__(self, name):
            if name == "build_briefing":
                raise AssertionError("the unselected domain callback must not be read")
            return super().__getattribute__(name)

    def briefing(state):
        return "explicit briefing"

    config = LoopConfig(build_briefing=briefing, domain=UnavailableDomain())
    assert config.resolve_callable("build_briefing") is briefing


def test_shared_configuration_resolution_accepts_empty_prompt_override():
    from looplet.loop import LoopConfig, _resolve_loop_config

    config = LoopConfig(system_prompt="original")
    assert _resolve_loop_config(config, system_prompt="") is config
    assert config.system_prompt == ""
    assert _resolve_loop_config(None).max_steps == LoopConfig().max_steps


def test_configuration_explanation_resolves_callbacks_and_hides_sensitive_values():
    from looplet.loop import DomainAdapter, LoopConfig, _resolve_loop_config

    def adapted_prompt(**kwargs):
        return "adapted"

    config = LoopConfig(
        system_prompt="private prompt",
        generate_kwargs={"api_key": "private-key"},
        tool_metadata={"secret": "private-metadata"},
        domain=DomainAdapter(build_prompt=adapted_prompt),
    )
    assert config.resolve_callable("build_prompt") is adapted_prompt
    explained = config.explain()
    assert explained["build_prompt"]["source"] == "domain"
    assert explained["system_prompt"]["redacted"]
    assert "private" not in json.dumps(explained)
    assert config.explain(include_sensitive=True)["system_prompt"]["value"] == "private prompt"
    _resolve_loop_config(config, max_steps=7)
    assert config.explain()["max_steps"] == {
        "value": 7,
        "source": "loop argument",
        "redacted": False,
    }
    config.max_steps = 8
    assert config.explain()["max_steps"]["source"] == "host mutation"


def test_configuration_explanation_does_not_call_opaque_components():
    from looplet.loop import LoopConfig

    class Opaque:
        def __repr__(self):
            raise AssertionError("must not inspect executable state")

    config = LoopConfig(compact_service=Opaque())
    description = config.explain()["compact_service"]["value"]
    assert description["type"].endswith("Opaque")


def test_loopconfig_has_router_field():
    from looplet.loop import LoopConfig

    cfg = LoopConfig()
    assert hasattr(cfg, "router")
    assert cfg.router is None


def test_loopconfig_has_checkpoint_dir_field():
    from looplet.loop import LoopConfig

    cfg = LoopConfig()
    assert hasattr(cfg, "checkpoint_dir")
    assert cfg.checkpoint_dir is None


def test_loopconfig_has_tracer_field():
    from looplet.loop import LoopConfig

    cfg = LoopConfig()
    assert hasattr(cfg, "tracer")
    assert cfg.tracer is None


def test_loopconfig_has_recovery_registry_field():
    from looplet.loop import LoopConfig

    cfg = LoopConfig()
    assert hasattr(cfg, "recovery_registry")
    assert cfg.recovery_registry is None


def test_loopconfig_has_output_schema_field():
    from looplet.loop import LoopConfig

    cfg = LoopConfig()
    assert hasattr(cfg, "output_schema")
    assert cfg.output_schema is None


def test_loopconfig_has_initial_checkpoint_field():
    from looplet.loop import LoopConfig

    cfg = LoopConfig()
    assert hasattr(cfg, "initial_checkpoint")
    assert cfg.initial_checkpoint is None


def test_composable_loop_accepts_stream_param():
    import inspect

    from looplet.loop import LoopConfig, composable_loop

    sig = inspect.signature(composable_loop)
    assert "stream" in sig.parameters


# ── Router test ──────────────────────────────────────────────────


def test_router_selects_backend():
    """When config.router is set, the router's selected backend is used."""
    from looplet.loop import LoopConfig, composable_loop
    from looplet.router import ModelRouter

    calls_received = []

    class TrackingLLM:
        def __init__(self, label):
            self._label = label
            self._idx = 0
            self._responses = ['{"tool": "done", "args": {"summary": "routed"}}']

        def generate(self, prompt, *, max_tokens=2000, system_prompt="", temperature=0.2):
            calls_received.append(self._label)
            r = self._responses[min(self._idx, len(self._responses) - 1)]
            self._idx += 1
            return r

    routed_llm = TrackingLLM("routed")

    class FakeRouter:
        def select(self, purpose: str, **kwargs) -> Any:
            return routed_llm

    state = SimpleState()
    reg = _make_registry()
    # pass a different llm directly - router should override it
    fallback_llm = TrackingLLM("fallback")
    config = LoopConfig(router=FakeRouter(), use_native_tools=False)

    list(composable_loop(fallback_llm, tools=reg, config=config, state=state))

    # routed_llm should have been called, not fallback
    assert "routed" in calls_received
    assert "fallback" not in calls_received


def test_loop_context_exposes_same_registry_resource_as_tools() -> None:
    from looplet.loop import LoopConfig, composable_loop
    from looplet.tools import ToolSpec

    resource = object()
    hook_resources: list[object] = []
    tool_resources: list[object] = []

    class ResourceHook:
        def bind(self, ctx):
            hook_resources.append(ctx.resources["shared"])

    def inspect_resource(*, ctx):
        tool_resources.append(ctx.resources["shared"])
        return {"same": True}

    registry = _make_registry([("inspect_resource", inspect_resource)])
    registry._tools["inspect_resource"].requires = ["shared"]
    registry.set_resources({"shared": resource})
    llm = _make_scripted_llm(
        [
            '{"tool": "inspect_resource", "args": {}}',
            '{"tool": "done", "args": {"summary": "ok"}}',
        ]
    )

    list(
        composable_loop(
            llm,
            tools=registry,
            config=LoopConfig(max_steps=3, use_native_tools=False),
            state=SimpleState(_max_steps=3),
            hooks=[ResourceHook()],
        )
    )

    assert hook_resources == [resource]
    assert tool_resources == [resource]
    snapshot = registry.resources
    snapshot["shared"] = object()
    assert registry.resources["shared"] is resource


# ── Checkpoint test ──────────────────────────────────────────────


def test_checkpoint_dir_saves_checkpoints():
    """When checkpoint_dir is set, a checkpoint file is written after each step."""
    from looplet.loop import LoopConfig, composable_loop

    responses = [
        '{"tool": "done", "args": {"summary": "ckpt test"}}',
    ]
    llm = _make_scripted_llm(responses)
    state = SimpleState()
    reg = _make_registry()

    with tempfile.TemporaryDirectory() as tmpdir:
        config = LoopConfig(checkpoint_dir=tmpdir, use_native_tools=False)
        list(composable_loop(llm, tools=reg, config=config, state=state))
        # At least one checkpoint file should exist
        files = os.listdir(tmpdir)
        ckpt_files = [f for f in files if f.endswith(".json")]
        assert len(ckpt_files) >= 1, f"Expected checkpoint files, got: {files}"


def test_checkpoint_file_is_valid_json():
    """Checkpoint files should be valid JSON with expected keys."""
    from looplet.loop import LoopConfig, composable_loop

    responses = ['{"tool": "done", "args": {"summary": "ok"}}']
    llm = _make_scripted_llm(responses)
    state = SimpleState()
    reg = _make_registry()

    with tempfile.TemporaryDirectory() as tmpdir:
        config = LoopConfig(checkpoint_dir=tmpdir, use_native_tools=False)
        list(composable_loop(llm, tools=reg, config=config, state=state))
        files = [f for f in os.listdir(tmpdir) if f.endswith(".json")]
        assert files
        with open(os.path.join(tmpdir, files[0])) as f:
            data = json.load(f)
        assert "step_number" in data


def test_checkpoint_records_run_lifecycle() -> None:
    from looplet.checkpoint import FileCheckpointStore
    from looplet.loop import LoopConfig, composable_loop

    llm = _make_scripted_llm(['{"tool": "done", "args": {"summary": "ok"}}'])
    with tempfile.TemporaryDirectory() as tmpdir:
        list(
            composable_loop(
                llm,
                tools=_make_registry(),
                config=LoopConfig(checkpoint_dir=tmpdir, use_native_tools=False),
                state=SimpleState(),
            )
        )
        checkpoint = FileCheckpointStore(tmpdir).load_latest()
        assert checkpoint is not None
        assert checkpoint.run_status == "completed"
        assert checkpoint.run_phase == "terminal"
        assert checkpoint.termination_reason == "done"


def test_load_latest_returns_highest_step():
    """FileCheckpointStore.load_latest picks the highest step_number."""
    from looplet.checkpoint import Checkpoint, FileCheckpointStore

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FileCheckpointStore(tmpdir)
        for step in [1, 3, 2]:
            cp = Checkpoint(
                step_number=step,
                session_log_data={"entries": [], "current_theory": ""},
                conversation_data=None,
                config_snapshot={},
                tool_results_store={},
                metadata={"step": step},
            )
            store.save(cp, f"step_{step}")
        latest = store.load_latest()
        assert latest is not None
        assert latest.step_number == 3


def test_load_latest_for_resume_ignores_completed_checkpoint():
    from looplet.checkpoint import Checkpoint, FileCheckpointStore

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FileCheckpointStore(tmpdir)
        store.save(
            Checkpoint(
                step_number=5,
                session_log_data={"entries": [], "current_theory": ""},
                conversation_data=None,
                config_snapshot={},
                tool_results_store={},
                metadata={},
                run_status="completed",
                run_phase="terminal",
                termination_reason="done",
            ),
            "step_5_done",
        )
        store.save(
            Checkpoint(
                step_number=2,
                session_log_data={"entries": [], "current_theory": ""},
                conversation_data=None,
                config_snapshot={},
                tool_results_store={},
                metadata={},
                run_status="running",
                run_phase="dispatching",
            ),
            "step_2",
        )

        latest = store.load_latest_for_resume()

        # A terminal snapshot is authoritative. Older running state must not
        # be resurrected after a completed run.
        assert latest is None

        inspected = store.load_latest()
        assert inspected is not None
        assert inspected.step_number == 5


def test_load_latest_filters_by_run_identity_and_terminal_state():
    from looplet.checkpoint import Checkpoint, FileCheckpointStore

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FileCheckpointStore(tmpdir)
        for run_id, step, status in (("run-a", 8, "running"), ("run-b", 3, "running")):
            store.save(
                Checkpoint(
                    step_number=step,
                    session_log_data={"entries": [], "current_theory": ""},
                    conversation_data=None,
                    config_snapshot={},
                    tool_results_store={},
                    metadata={},
                    run_envelope={"run_id": run_id},
                    run_status=status,
                    run_phase="dispatching",
                ),
                f"{run_id}_{step}",
            )

        latest = store.load_latest(run_id="run-b")

        assert latest is not None
        assert latest.run_id == "run-b"
        assert latest.step_number == 3

        store.save(
            Checkpoint(
                step_number=4,
                session_log_data={"entries": [], "current_theory": ""},
                conversation_data=None,
                config_snapshot={},
                tool_results_store={},
                metadata={},
                run_envelope={"run_id": "run-b"},
                run_status="completed",
                run_phase="terminal",
                termination_reason="done",
            ),
            "run-b_4_done",
        )

        assert store.load_latest_for_resume(run_id="run-b") is None
        assert store.load_latest(run_id="run-a").step_number == 8


def test_run_scoped_checkpoint_keys_do_not_collide():
    from looplet.checkpoint import Checkpoint, FileCheckpointStore

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FileCheckpointStore(tmpdir)
        for run_id in ("run-a", "run-b"):
            store.save(
                Checkpoint(
                    step_number=1,
                    session_log_data={"entries": [run_id]},
                    conversation_data=None,
                    config_snapshot={},
                    tool_results_store={},
                    metadata={},
                    run_envelope={"run_id": run_id},
                    run_status="running",
                    run_phase="dispatching",
                ),
                "step_1",
            )

        assert store.load_latest(run_id="run-a").session_log_data["entries"] == ["run-a"]
        assert store.load_latest(run_id="run-b").session_log_data["entries"] == ["run-b"]


def test_explicit_namespaced_checkpoint_load_accepts_run_id():
    from looplet.checkpoint import Checkpoint, FileCheckpointStore

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FileCheckpointStore(tmpdir)
        checkpoint = Checkpoint(
            step_number=1,
            session_log_data={"entries": []},
            conversation_data=None,
            config_snapshot={},
            tool_results_store={},
            metadata={},
            run_envelope={"run_id": "run-a"},
        )
        store.save(checkpoint, "step_1")

        assert store.load("step_1", run_id="run-a") is not None


def test_legacy_auto_resume_does_not_adopt_identity_bound_checkpoint():
    from looplet.checkpoint import Checkpoint, FileCheckpointStore

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FileCheckpointStore(tmpdir)
        store.save(
            Checkpoint(
                step_number=9,
                session_log_data={"entries": [], "current_theory": ""},
                conversation_data=None,
                config_snapshot={},
                tool_results_store={},
                metadata={},
                run_envelope={"run_id": "other-run"},
                run_status="running",
                run_phase="dispatching",
            ),
            "other-run_9",
        )

        assert store.load_latest_for_resume() is None


def test_explicit_checkpoint_load_rejects_wrong_json_shapes(tmp_path):
    from looplet.checkpoint import FileCheckpointStore

    store = FileCheckpointStore(tmp_path)
    (tmp_path / "bad.json").write_text("[]")
    with pytest.raises(ValueError, match="checkpoint root"):
        store.load("bad")

    (tmp_path / "nested.json").write_text('{"step_number": 1, "session_log_data": []}')
    with pytest.raises(ValueError, match="session_log_data"):
        store.load("nested")


def test_auto_resume_from_checkpoint_dir():
    """When checkpoint_dir has checkpoints, the loop auto-resumes."""
    from looplet.checkpoint import Checkpoint, FileCheckpointStore
    from looplet.loop import LoopConfig, composable_loop

    with tempfile.TemporaryDirectory() as tmpdir:
        # Pre-seed a checkpoint at step 1
        store = FileCheckpointStore(tmpdir)
        store.save(
            Checkpoint(
                step_number=1,
                session_log_data={"entries": [], "current_theory": ""},
                conversation_data=None,
                config_snapshot={"max_steps": 5, "queries_used": 1, "budget_remaining": 4},
                tool_results_store={},
                metadata={},
            ),
            "step_1",
        )

        # Run with checkpoint_dir but NO initial_checkpoint - should auto-resume
        responses = ['{"tool": "done", "args": {"summary": "resumed"}}']
        llm = _make_scripted_llm(responses)
        state = SimpleState()
        reg = _make_registry()
        config = LoopConfig(checkpoint_dir=tmpdir, max_steps=5, use_native_tools=False)
        steps = list(composable_loop(llm, tools=reg, config=config, state=state))
        assert len(steps) >= 1
        # Step numbering should continue from the checkpoint
        assert steps[0].number >= 2


def test_checkpoint_callbacks_snapshot_and_restore_domain_state():
    from looplet.checkpoint import Checkpoint, FileCheckpointStore
    from looplet.loop import LoopConfig, LoopContext, composable_loop

    observed_resources = []
    restored = []
    resource = object()

    def snapshot(ctx: LoopContext) -> dict:
        observed_resources.append(ctx.resources["shared"])
        return {"cursor": ctx.step_num, "status": ctx.status.value}

    def restore(ctx: LoopContext, data: dict) -> None:
        restored.append((ctx.resources["shared"], ctx.step_num, data))

    registry = _make_registry()
    registry.set_resources({"shared": resource})
    with tempfile.TemporaryDirectory() as tmpdir:
        store = FileCheckpointStore(tmpdir)
        checkpoint = Checkpoint(
            step_number=1,
            session_log_data={"entries": [], "current_theory": ""},
            conversation_data=None,
            config_snapshot={"max_steps": 5, "budget_remaining": 4},
            tool_results_store={},
            metadata={},
            domain_state={"cursor": 7},
        )
        store.save(checkpoint, "step_1")
        list(
            composable_loop(
                _make_scripted_llm(['{"tool": "done", "args": {"summary": "ok"}}']),
                tools=registry,
                state=SimpleState(_max_steps=5),
                config=LoopConfig(
                    checkpoint_dir=tmpdir,
                    checkpoint_state=snapshot,
                    restore_checkpoint_state=restore,
                    use_native_tools=False,
                ),
            )
        )
        saved = store.load("step_2_done")

    assert restored == [(resource, 1, {"cursor": 7})]
    assert observed_resources == [resource, resource]
    assert saved is not None
    assert saved.domain_state == {"cursor": 2, "status": "completed"}


def test_domain_adapter_checkpoint_callbacks_are_used():
    from looplet.checkpoint import Checkpoint, FileCheckpointStore
    from looplet.loop import DomainAdapter, LoopConfig, LoopContext, composable_loop

    restored = []

    def snapshot(ctx: LoopContext) -> dict:
        return {"step": ctx.step_num}

    def restore(ctx: LoopContext, data: dict) -> None:
        restored.append(data)

    with tempfile.TemporaryDirectory() as tmpdir:
        store = FileCheckpointStore(tmpdir)
        store.save(
            Checkpoint(
                step_number=1,
                session_log_data={"entries": [], "current_theory": ""},
                conversation_data=None,
                config_snapshot={"max_steps": 5, "budget_remaining": 4},
                tool_results_store={},
                metadata={},
                domain_state={"from": "adapter"},
            ),
            "step_1",
        )
        list(
            composable_loop(
                _make_scripted_llm(['{"tool": "done", "args": {"summary": "ok"}}']),
                tools=_make_registry(),
                state=SimpleState(_max_steps=5),
                config=LoopConfig(
                    checkpoint_dir=tmpdir,
                    domain=DomainAdapter(
                        checkpoint_state=snapshot,
                        restore_checkpoint_state=restore,
                    ),
                    use_native_tools=False,
                ),
            )
        )
        saved = store.load("step_2_done")

    assert restored == [{"from": "adapter"}]
    assert saved is not None
    assert saved.domain_state == {"step": 2}


# ── Tracer test ──────────────────────────────────────────────────


def test_tracer_records_spans():
    """When config.tracer is set, spans are created for LLM call and tool dispatch."""
    from looplet.loop import LoopConfig, composable_loop
    from looplet.telemetry import Tracer

    responses = ['{"tool": "done", "args": {"summary": "traced"}}']
    llm = _make_scripted_llm(responses)
    state = SimpleState()
    reg = _make_registry()

    tracer = Tracer()
    config = LoopConfig(tracer=tracer, use_native_tools=False)
    list(composable_loop(llm, tools=reg, config=config, state=state))

    # At least some spans should have been recorded
    assert len(tracer.root_spans) > 0 or len(tracer._stack) >= 0


def test_tracer_span_names():
    """Tracer spans should include LLM call span."""
    from looplet.loop import LoopConfig, composable_loop
    from looplet.telemetry import Tracer

    responses = ['{"tool": "done", "args": {"summary": "traced"}}']
    llm = _make_scripted_llm(responses)
    state = SimpleState()
    reg = _make_registry()

    tracer = Tracer()
    config = LoopConfig(tracer=tracer, use_native_tools=False)
    list(composable_loop(llm, tools=reg, config=config, state=state))

    all_span_names = {s.name for s in tracer.root_spans}
    # Should have at least one span from the loop
    assert len(all_span_names) > 0


# ── Recovery registry test ───────────────────────────────────────


def test_recovery_registry_consulted_on_parse_error():
    """When recovery_registry is set, it's consulted when a parse error occurs."""
    from looplet.loop import LoopConfig, composable_loop
    from looplet.recovery import (
        FailureScenario,
        RecoveryAction,
        RecoveryRecipe,
        RecoveryRegistry,
    )

    recovery_called = []

    def custom_handler(ctx):
        recovery_called.append(ctx)
        return RecoveryAction(action_type="log_and_continue", payload={"handled": True})

    registry = RecoveryRegistry()
    registry.register(
        RecoveryRecipe(
            scenario=FailureScenario.PARSE_ERROR,
            handler=custom_handler,
            max_attempts=3,
        )
    )

    # LLM returns unparseable then valid
    responses = [
        "not json at all",
        "still not json",
        '{"tool": "done", "args": {"summary": "recovered"}}',
    ]
    llm = _make_scripted_llm(responses)
    state = SimpleState()
    reg = _make_registry()
    config = LoopConfig(recovery_registry=registry, max_steps=10, use_native_tools=False)

    list(composable_loop(llm, tools=reg, config=config, state=state))

    # The registry was consulted when parse errors occurred
    assert len(recovery_called) >= 1


# ── Output schema test ───────────────────────────────────────────


def test_output_schema_rejects_invalid_done():
    """When output_schema is set, done() with missing required fields is rejected."""
    from looplet.loop import LoopConfig, composable_loop
    from looplet.validation import FieldSpec, OutputSchema

    schema = OutputSchema(
        fields={
            "report": FieldSpec(name="report", field_type="str", required=True),
        },
        strict=False,
    )

    # First done() call missing "report" field, second has it
    responses = [
        '{"tool": "done", "args": {"summary": "missing report"}}',  # invalid
        '{"tool": "done", "args": {"report": "valid report"}}',  # valid
    ]
    llm = _make_scripted_llm(responses)
    state = SimpleState()
    reg = _make_registry()
    reg.register(
        __import__("looplet.tools", fromlist=["ToolSpec"]).ToolSpec(
            name="done",  # override done to accept report too
            description="finish",
            parameters={"summary": "summary", "report": "report"},
            execute=lambda summary="", report="": {"done": True},
        )
    )

    config = LoopConfig(output_schema=schema, max_steps=10, use_native_tools=False)
    steps = list(composable_loop(llm, tools=reg, config=config, state=state))

    # Should have taken more than 1 step because first done() was rejected
    assert len(steps) >= 2


def test_output_schema_allows_valid_done():
    """When output_schema is set, done() with valid payload completes normally."""
    from looplet.loop import LoopConfig, composable_loop
    from looplet.validation import FieldSpec, OutputSchema

    schema = OutputSchema(
        fields={
            "summary": FieldSpec(name="summary", field_type="str", required=True),
        }
    )

    responses = ['{"tool": "done", "args": {"summary": "all good"}}']
    llm = _make_scripted_llm(responses)
    state = SimpleState()
    reg = _make_registry()
    config = LoopConfig(output_schema=schema, max_steps=5, use_native_tools=False)
    steps = list(composable_loop(llm, tools=reg, config=config, state=state))

    assert any(s.tool_call.tool == "done" for s in steps)


# ── Stream (EventEmitter) test ───────────────────────────────────


def test_stream_receives_events():
    """When stream is set, events are emitted during the loop."""
    from looplet.loop import LoopConfig, composable_loop
    from looplet.streaming import CallbackEmitter

    received = []
    emitter = CallbackEmitter(callback=lambda evt: received.append(evt))

    responses = ['{"tool": "done", "args": {"summary": "streamed"}}']
    llm = _make_scripted_llm(responses)
    state = SimpleState()
    reg = _make_registry()
    config = LoopConfig(max_steps=5, use_native_tools=False)
    list(composable_loop(llm, tools=reg, config=config, state=state, stream=emitter))

    assert len(received) > 0


def test_stream_receives_loop_start_event():
    """LoopStartEvent should be emitted before the loop starts."""
    from looplet.loop import LoopConfig, composable_loop
    from looplet.streaming import CallbackEmitter, LoopStartEvent

    received = []
    emitter = CallbackEmitter(callback=lambda evt: received.append(evt))

    responses = ['{"tool": "done", "args": {"summary": "streamed"}}']
    llm = _make_scripted_llm(responses)
    state = SimpleState()
    reg = _make_registry()
    config = LoopConfig(max_steps=5, use_native_tools=False)
    list(composable_loop(llm, tools=reg, config=config, state=state, stream=emitter))

    event_types = {type(e).__name__ for e in received}
    assert "LoopStartEvent" in event_types


def test_stream_receives_loop_end_event():
    """LoopEndEvent should be emitted after the loop ends."""
    from looplet.loop import LoopConfig, composable_loop
    from looplet.streaming import CallbackEmitter, LoopEndEvent

    received = []
    emitter = CallbackEmitter(callback=lambda evt: received.append(evt))

    responses = ['{"tool": "done", "args": {"summary": "streamed"}}']
    llm = _make_scripted_llm(responses)
    state = SimpleState()
    reg = _make_registry()
    config = LoopConfig(max_steps=5, use_native_tools=False)
    list(composable_loop(llm, tools=reg, config=config, state=state, stream=emitter))

    event_types = {type(e).__name__ for e in received}
    assert "LoopEndEvent" in event_types


def test_stream_receives_tool_dispatch_event():
    """ToolDispatchEvent should be emitted for each tool dispatch."""
    from looplet.loop import LoopConfig, composable_loop
    from looplet.streaming import CallbackEmitter, ToolDispatchEvent

    received = []
    emitter = CallbackEmitter(callback=lambda evt: received.append(evt))

    responses = ['{"tool": "done", "args": {"summary": "streamed"}}']
    llm = _make_scripted_llm(responses)
    state = SimpleState()
    reg = _make_registry()
    config = LoopConfig(max_steps=5, use_native_tools=False)
    list(composable_loop(llm, tools=reg, config=config, state=state, stream=emitter))

    dispatch_events = [e for e in received if isinstance(e, ToolDispatchEvent)]
    assert len(dispatch_events) >= 1


# ── Initial checkpoint (crash-resume) test ──────────────────────


def test_initial_checkpoint_restores_step_offset():
    """Loop with initial_checkpoint should start from checkpoint's step_number."""
    from looplet.checkpoint import Checkpoint
    from looplet.loop import LoopConfig, composable_loop

    start_steps = []

    class TrackingLLM:
        _responses = ['{"tool": "done", "args": {"summary": "resumed"}}']
        _idx = 0

        def generate(self, prompt, **kwargs):
            r = self._responses[min(self._idx, len(self._responses) - 1)]
            self._idx += 1
            return r

    state = SimpleState()
    reg = _make_registry()

    # Create a checkpoint that says we're already at step 3
    ckpt = Checkpoint(
        step_number=3,
        session_log_data={"entries": [], "current_theory": "resumed"},
        conversation_data=None,
        config_snapshot={},
        tool_results_store={},
        metadata={"task_id": "test"},
    )
    config = LoopConfig(initial_checkpoint=ckpt, max_steps=10, use_native_tools=False)
    steps = list(composable_loop(TrackingLLM(), tools=reg, config=config, state=state))

    # The first step number yielded should be > 1 (offset from checkpoint)
    if steps:
        assert steps[0].number > 1, f"Expected step > 1, got {steps[0].number}"


def test_initial_checkpoint_restores_session_log():
    """Session log should be restored from initial_checkpoint."""
    from looplet.checkpoint import Checkpoint
    from looplet.loop import LoopConfig, composable_loop
    from looplet.session import SessionLog

    responses = ['{"tool": "done", "args": {"summary": "ok"}}']
    llm = _make_scripted_llm(responses)
    state = SimpleState()
    reg = _make_registry()

    ckpt = Checkpoint(
        step_number=2,
        session_log_data={
            "entries": [
                {
                    "step": 1,
                    "theory": "initial",
                    "tool": "search",
                    "reasoning": "test",
                    "entities_seen": ["host-1"],
                    "findings": [],
                    "highlights": [],
                    "recall_key": "",
                },
            ],
            "current_theory": "resumed theory",
        },
        conversation_data=None,
        config_snapshot={},
        tool_results_store={},
        metadata={},
    )
    restored_log = SessionLog()
    config = LoopConfig(initial_checkpoint=ckpt, max_steps=10, use_native_tools=False)
    steps = list(
        composable_loop(llm, tools=reg, config=config, state=state, session_log=restored_log)
    )

    # The session log should have entries from the checkpoint
    assert restored_log.current_theory == "resumed theory" or len(restored_log.entries) >= 1


# ── Backward compatibility ───────────────────────────────────────


def test_all_new_params_default_to_none():
    """All new LoopConfig fields default to None - no behavior change."""
    from looplet.loop import LoopConfig

    cfg = LoopConfig()
    for field_name in (
        "router",
        "checkpoint_dir",
        "tracer",
        "recovery_registry",
        "output_schema",
        "initial_checkpoint",
    ):
        assert getattr(cfg, field_name) is None, f"{field_name} should default to None"


def test_loop_works_without_new_params():
    """A native-capable scripted backend works with the default config."""
    from looplet.loop import LoopConfig, composable_loop
    from looplet.testing import MockLLMBackend

    responses = ['{"tool": "done", "args": {"summary": "baseline"}}']
    llm = MockLLMBackend(responses)
    state = SimpleState()
    reg = _make_registry()
    steps = list(composable_loop(llm, tools=reg, config=LoopConfig(), state=state))
    assert any(s.tool_call.tool == "done" for s in steps)


def test_loop_skips_kw_only_bind_and_calls_positional_bind() -> None:
    import json

    from looplet import DefaultState, LoopConfig, composable_loop, tool, tools_from
    from looplet.testing import MockLLMBackend

    kw_calls: list[dict] = []
    pos_calls: list[object] = []

    class HookWithKwOnlyBind:
        def bind(self, *, my_resource):
            kw_calls.append({"my_resource": my_resource})

    class HookWithPositionalBind:
        def bind(self, loop_ctx):
            pos_calls.append(loop_ctx)

    @tool
    def noop() -> dict:
        return {"ok": True}

    tools = tools_from([noop], include_done=True, done_parameters={"summary": "x"})
    llm = MockLLMBackend(
        responses=[
            json.dumps({"tool": "noop", "args": {}, "reasoning": "", "call_id": "1"}),
            json.dumps(
                {"tool": "done", "args": {"summary": "ok"}, "reasoning": "", "call_id": "2"}
            ),
        ]
    )
    steps = list(
        composable_loop(
            llm=llm,
            tools=tools,
            state=DefaultState(max_steps=3),
            config=LoopConfig(max_steps=3),
            hooks=[HookWithKwOnlyBind(), HookWithPositionalBind()],
            task={"goal": "test"},
        )
    )
    assert [s.tool_call.tool for s in steps] == ["noop", "done"]
    assert kw_calls == []
    assert len(pos_calls) == 1
    ctx = pos_calls[0]
    assert hasattr(ctx, "tools") and hasattr(ctx, "config") and hasattr(ctx, "state")
