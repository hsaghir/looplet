"""Tests for cartridge runtime substitution, resource refs, and tool DI."""

from __future__ import annotations

import json
import textwrap
from functools import partial
from pathlib import Path

import pytest

from looplet import (
    BaseToolRegistry,
    Cartridge,
    CartridgeLayout,
    CartridgeSerializationError,
    DefaultState,
    LoopConfig,
    ToolCall,
    cartridge_to_preset,
    composable_loop,
    preset_to_cartridge,
    tools_from,
)
from looplet.memory import StaticMemorySource
from looplet.presets import AgentPreset
from looplet.testing import MockLLMBackend
from looplet.tools import ToolSpec
from tests.test_cartridge import _build_demo_preset, _done_execute, _trivial_evaluator


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_runtime_substitution_in_config_yaml(tmp_path):
    """${runtime.<key>} placeholders in config.yaml get replaced with
    the host-supplied runtime value before LoopConfig is constructed."""
    out = tmp_path / "ws"
    out.mkdir()
    (out / "cartridge.json").write_text(json.dumps({"name": "x", "schema_version": 2}))
    (out / "config.yaml").write_text("max_steps: 5\n")
    (out / "runtime.yaml").write_text("checkpoint_dir: ${runtime.cp_dir}\n")

    preset = cartridge_to_preset(out, strict=True, runtime={"cp_dir": "/tmp/my-cp"})
    assert preset.config.max_steps == 5
    assert preset.config.checkpoint_dir == "/tmp/my-cp"


def test_runtime_substitution_unknown_key_raises(tmp_path):
    """Typos in ${runtime.<key>} fail loudly at load time, not silently."""
    out = tmp_path / "ws"
    out.mkdir()
    (out / "cartridge.json").write_text(json.dumps({"name": "x", "schema_version": 2}))
    (out / "config.yaml").write_text("max_steps: ${runtime.nonexistent}\n")

    with pytest.raises(CartridgeSerializationError, match="unresolved"):
        cartridge_to_preset(out, strict=True, runtime={"actual_key": 5})


def test_resource_builder_receives_runtime(tmp_path):
    """resources/<name>.py builders that declare def build(runtime)
    get the host-supplied runtime dict; legacy zero-arg build()
    keeps working."""
    out = tmp_path / "ws"
    out.mkdir()
    (out / "cartridge.json").write_text(json.dumps({"name": "x", "schema_version": 2}))
    (out / "resources").mkdir()
    (out / "resources" / "tagged.py").write_text(
        "def build(runtime=None):\n"
        "    runtime = runtime or {}\n"
        "    return {'tag': runtime.get('tag', 'default')}\n"
    )

    hook_dir = out / "hooks" / "00_TagReader"
    hook_dir.mkdir(parents=True)
    (hook_dir / "hook.py").write_text(
        "class TagReader:\n    def __init__(self, *, source):\n        self.source = source\n"
    )
    (hook_dir / "config.yaml").write_text('class_name: TagReader\nkwargs:\n  source: "@tagged"\n')

    preset = cartridge_to_preset(out, strict=True, runtime={"tag": "from-runtime"})
    assert preset.hooks[0].source == {"tag": "from-runtime"}


def test_coder_workspace_runtime_kwarg_routes_files(tmp_path):
    """End-to-end regression for the runtime= kwarg in coder.cartridge:
    write_file via composable_loop must land in the runtime-supplied
    workspace, NOT in the test cwd. The previous code wrote to cwd
    because there was no way to point a workspace at a runtime path."""
    import json as _json
    from pathlib import Path as _P

    from looplet import composable_loop
    from looplet.testing import MockLLMBackend

    workspace_dir = _P(__file__).resolve().parents[1] / "examples" / "coder.cartridge"
    target = tmp_path / "target-repo"
    target.mkdir()

    preset = cartridge_to_preset(workspace_dir, strict=True, runtime={"workspace": str(target)})
    llm = MockLLMBackend(
        responses=[
            _json.dumps(
                {
                    "thought": "write",
                    "tool": "write_file",
                    "args": {"file_path": "hello.py", "content": "print('hi')\n"},
                }
            ),
            _json.dumps({"thought": "finish", "tool": "done", "args": {"summary": "ok"}}),
        ]
    )
    list(
        composable_loop(
            llm=llm,
            tools=preset.tools,
            state=preset.state,
            config=preset.config,
            hooks=preset.hooks,
            task={"q": "write hello.py"},
        )
    )
    assert (target / "hello.py").read_text().strip() == "print('hi')"


# ── Bidirectional + v1↔v2 parity ──────────────────────────────


def test_coder_workspace_bidirectional_round_trip(tmp_path) -> None:
    """Policy hooks survive round-trip; evaluation stays host-owned."""
    from pathlib import Path as _P

    from looplet import EvalHook

    workspace_dir = _P(__file__).resolve().parents[1] / "examples" / "coder.cartridge"
    target = tmp_path / "target"
    target.mkdir()
    snap_dir = tmp_path / "snapshot"

    preset = cartridge_to_preset(workspace_dir, strict=True, runtime={"workspace": str(target)})
    assert not any(isinstance(hook, EvalHook) for hook in preset.hooks)
    preset_to_cartridge(preset, snap_dir, name="coder-snap")

    # The coder workspace ships co-located ``lib_*.py`` helper modules
    # that hosts and tools subclass / call into. Round-tripping a
    # preset doesn't auto-copy these - the snapshot is otherwise
    # self-contained but its hook.py / execute.py shims still
    # ``from lib_tools import ...``. Copy them alongside so the
    # reload finds the same helpers.
    import shutil as _shutil

    for _lib in ("coder_lib_tools.py", "coder_lib_hooks.py", "coder_lib_wiring.py"):
        _src = workspace_dir / _lib
        if _src.is_file():
            _shutil.copy(_src, snap_dir / _lib)

    # The auto-emitted resources/file_cache.py builder reads
    # runtime['workspace']; pass it on reload.
    reloaded = cartridge_to_preset(snap_dir, runtime={"workspace": str(target)})

    # The 3 generic guards (Stagnation, ThresholdCompact, PerToolLimit)
    # are wired via ``builtin_hooks:`` and land at the end of the list.
    reloaded_names = [type(h).__name__ for h in reloaded.hooks]
    assert reloaded_names == [
        "TestGuardHook",
        "FileCacheHook",
        "StaleFileHook",
        "LinterHook",
        "LEPHookAdapter",
        "StagnationHook",
        "ThresholdCompactHook",
        "PerToolLimitHook",
        "PermissionHook",
    ]
    assert sorted(reloaded.tools._tools.keys()) == [
        "bash",
        "done",
        "edit_file",
        "git_inspect",
        "glob",
        "grep",
        "list_dir",
        "multi_edit",
        "notebook_edit",
        "read_file",
        "subagent",
        "think",
        "todo",
        "web_fetch",
        "web_search",
        "worktree",
        "write_file",
    ]


def test_threat_intel_workspace_attaches_compact_service(tmp_path) -> None:
    """setup.py wires LoopConfig.compact_service so the workspace
    matches the looplet.examples coder reference feature-for-feature."""
    from pathlib import Path as _P

    workspace_dir = _P(__file__).resolve().parents[1] / "examples" / "threat_intel.cartridge"
    preset = cartridge_to_preset(workspace_dir, strict=True)
    assert preset.config.compact_service is not None


def test_dep_doctor_workspace_attaches_compact_and_memory(tmp_path) -> None:
    """compact_service + memory/00_static.md both reach the preset."""
    from pathlib import Path as _P

    workspace_dir = _P(__file__).resolve().parents[1] / "examples" / "dep_doctor.cartridge"
    preset = cartridge_to_preset(workspace_dir, strict=True)
    assert preset.config.compact_service is not None
    sources = preset.config.memory_sources or []
    assert any("Audit Standards" in getattr(s, "text", "") for s in sources), (
        "memory/00_static.md should land in config.memory_sources"
    )


def test_git_detective_workspace_attaches_compact_and_memory(tmp_path) -> None:
    from pathlib import Path as _P

    workspace_dir = _P(__file__).resolve().parents[1] / "examples" / "git_detective.cartridge"
    preset = cartridge_to_preset(workspace_dir, strict=True)
    assert preset.config.compact_service is not None
    sources = preset.config.memory_sources or []
    assert any("Report Standards" in getattr(s, "text", "") for s in sources)


def test_runtime_substitution_in_hook_config(tmp_path) -> None:
    """${runtime.<key>} placeholders in hook config.yaml are substituted
    just like they are in the top-level config.yaml. Used by coder's
    LinterHook to receive the runtime workspace path declaratively."""
    out = tmp_path / "ws"
    out.mkdir()
    (out / "cartridge.json").write_text(json.dumps({"name": "x", "schema_version": 2}))
    hook_dir = out / "hooks" / "00_PathReader"
    hook_dir.mkdir(parents=True)
    (hook_dir / "hook.py").write_text(
        "class PathReader:\n    def __init__(self, *, path):\n        self.path = path\n"
    )
    (hook_dir / "config.yaml").write_text(
        "class_name: PathReader\nkwargs:\n  path: ${runtime.workspace}\n"
    )

    preset = cartridge_to_preset(out, strict=True, runtime={"workspace": "/tmp/some-path"})
    assert preset.hooks[0].path == "/tmp/some-path"


# ── Harness-shape stress tests (PR #31) ───────────────────────


def test_permission_engine_via_at_ref(tmp_path) -> None:
    """PermissionEngine + PermissionHook compose via @ref. Lets users
    declare permission policy in resources/perm_engine.py and reference
    it from hooks/00_PermissionHook/config.yaml."""
    import json as _json
    from pathlib import Path as _P

    ws = tmp_path
    (ws / "cartridge.json").write_text(_json.dumps({"name": "x", "schema_version": 2}))
    (ws / "config.yaml").write_text("max_steps: 5\n")
    (ws / "tools/echo").mkdir(parents=True)
    (ws / "tools/echo/tool.yaml").write_text("name: echo\nparameters:\n  msg:\n    type: string\n")
    (ws / "tools/echo/execute.py").write_text("def execute(*, msg): return {'echoed': msg}\n")
    (ws / "tools/done").mkdir(parents=True)
    (ws / "tools/done/tool.yaml").write_text("name: done\nparameters:\n  s:\n    type: string\n")
    (ws / "tools/done/execute.py").write_text(
        "def execute(*, s): return {'status': 'completed', 's': s}\n"
    )
    (ws / "resources").mkdir()
    (ws / "resources/perm_engine.py").write_text(
        "from looplet import PermissionEngine, PermissionDecision\n"
        "def build(runtime=None):\n"
        "    eng = PermissionEngine(default=PermissionDecision.ALLOW)\n"
        "    eng.deny('echo', arg_matcher=lambda a: a.get('msg', '').startswith('SECRET'))\n"
        "    return eng\n"
    )
    (ws / "hooks/00_PermissionHook").mkdir(parents=True)
    (ws / "hooks/00_PermissionHook/hook.py").write_text(
        "from looplet import PermissionHook as _PH\n"
        "class PermissionHook(_PH):\n"
        "    def to_config(self): return {'engine': '@perm_engine'}\n"
    )
    (ws / "hooks/00_PermissionHook/config.yaml").write_text(
        'class_name: PermissionHook\nkwargs:\n  engine: "@perm_engine"\n'
    )

    from looplet import composable_loop
    from looplet.testing import MockLLMBackend

    preset = cartridge_to_preset(ws, strict=True)
    llm = MockLLMBackend(
        responses=[
            _json.dumps({"thought": "ok", "tool": "echo", "args": {"msg": "hello"}}),
            _json.dumps({"thought": "block", "tool": "echo", "args": {"msg": "SECRET-leak"}}),
            _json.dumps({"thought": "f", "tool": "done", "args": {"s": "ok"}}),
        ]
    )
    steps = list(
        composable_loop(
            llm=llm,
            tools=preset.tools,
            state=preset.state,
            config=preset.config,
            hooks=preset.hooks,
            task={"q": "x"},
        )
    )
    assert steps[0].tool_result.error is None
    assert steps[1].tool_result.error and "permission" in steps[1].tool_result.error.lower()


def test_eval_hook_declarative_via_at_ref(tmp_path) -> None:
    """EvalHook with declarative evaluators + collectors via @ref.
    Confirms callable-graph hooks are NOT a permanent setup.py
    requirement - when callables are exposed as resource builders
    that return them, the @ref registry resolves them just like any
    other shared resource."""
    import json as _json

    ws = tmp_path
    (ws / "cartridge.json").write_text(_json.dumps({"name": "x", "schema_version": 2}))
    (ws / "config.yaml").write_text("max_steps: 3\n")
    (ws / "tools/done").mkdir(parents=True)
    (ws / "tools/done/tool.yaml").write_text("name: done\nparameters:\n  s:\n    type: string\n")
    (ws / "tools/done/execute.py").write_text(
        "def execute(*, s): return {'status': 'completed', 's': s}\n"
    )
    (ws / "resources").mkdir()
    (ws / "resources/evaluators.py").write_text(
        "def eval_completed(ctx): return ctx.completed\n"
        "def build(runtime=None): return [eval_completed]\n"
    )
    (ws / "hooks/00_EvalHook").mkdir(parents=True)
    (ws / "hooks/00_EvalHook/hook.py").write_text(
        "from looplet import EvalHook as _EH\n"
        "class EvalHook(_EH):\n"
        "    def to_config(self): return {'evaluators': '@evaluators'}\n"
    )
    (ws / "hooks/00_EvalHook/config.yaml").write_text(
        'class_name: EvalHook\nkwargs:\n  evaluators: "@evaluators"\n'
    )

    preset = cartridge_to_preset(ws, strict=True)
    eh = preset.hooks[0]
    evals = getattr(eh, "evaluators", None) or getattr(eh, "_evaluators", None)
    assert evals and len(evals) == 1


def test_streaming_hook_declarative_via_at_ref(tmp_path) -> None:
    """StreamingHook with declarative emitter via @ref."""
    import json as _json

    ws = tmp_path
    (ws / "cartridge.json").write_text(_json.dumps({"name": "x", "schema_version": 2}))
    (ws / "config.yaml").write_text("max_steps: 3\n")
    (ws / "tools/done").mkdir(parents=True)
    (ws / "tools/done/tool.yaml").write_text("name: done\nparameters:\n  s:\n    type: string\n")
    (ws / "tools/done/execute.py").write_text(
        "def execute(*, s): return {'status': 'completed', 's': s}\n"
    )
    (ws / "resources").mkdir()
    (ws / "resources/emitter.py").write_text(
        "from looplet.streaming import CallbackEmitter\n"
        "EVENTS = []\n"
        "def build(runtime=None): return CallbackEmitter(EVENTS.append)\n"
    )
    (ws / "hooks/00_StreamingHook").mkdir(parents=True)
    (ws / "hooks/00_StreamingHook/hook.py").write_text(
        "from looplet import StreamingHook as _SH\n"
        "class StreamingHook(_SH):\n"
        "    def to_config(self): return {'emitter': '@emitter'}\n"
    )
    (ws / "hooks/00_StreamingHook/config.yaml").write_text(
        'class_name: StreamingHook\nkwargs:\n  emitter: "@emitter"\n'
    )

    preset = cartridge_to_preset(ws, strict=True)
    hook = preset.hooks[0]
    emitter = getattr(hook, "emitter", None) or getattr(hook, "_emitter", None)
    assert emitter is not None


# ── @ref resolution in config.yaml (declarative LoopConfig services) ──


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_compact_service_via_at_ref_in_config(tmp_path) -> None:
    """A workspace can wire ``LoopConfig.compact_service`` declaratively
    via ``compact_service: "@compact_service"`` in config.yaml plus a
    ``resources/compact_service.py`` builder - no setup.py needed."""
    import json as _json

    ws = tmp_path
    (ws / "cartridge.json").write_text(_json.dumps({"name": "x", "schema_version": 2}))
    (ws / "config.yaml").write_text("max_steps: 3\n")
    (ws / "runtime.yaml").write_text('compact_service: "@compact_service"\n')
    (ws / "resources").mkdir()
    (ws / "resources/compact_service.py").write_text(
        "from looplet.compact import PruneToolResults, TruncateCompact, compact_chain\n"
        "def build(runtime=None):\n"
        "    return compact_chain(PruneToolResults(keep_recent=4), TruncateCompact(keep_recent=2))\n"
    )

    preset = cartridge_to_preset(ws, strict=True)
    assert preset.config.compact_service is not None
    # _CompactChain from looplet.compact wires through.
    assert type(preset.config.compact_service).__module__ == "looplet.compact"


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_tracer_via_at_ref_in_config(tmp_path) -> None:
    """``tracer`` callable wired declaratively via @ref."""
    import json as _json

    ws = tmp_path
    (ws / "cartridge.json").write_text(_json.dumps({"name": "x", "schema_version": 2}))
    (ws / "config.yaml").write_text("max_steps: 3\n")
    (ws / "runtime.yaml").write_text('tracer: "@tracer"\n')
    (ws / "resources").mkdir()
    (ws / "resources/tracer.py").write_text(
        "EVENTS = []\n"
        "def _trace(event, payload=None):\n"
        "    EVENTS.append((event, payload))\n"
        "def build(runtime=None):\n"
        "    return _trace\n"
    )

    preset = cartridge_to_preset(ws, strict=True)
    assert preset.config.tracer is not None
    assert callable(preset.config.tracer)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_unresolved_at_ref_in_config_raises_in_strict(tmp_path) -> None:
    """A typo'd @ref in config.yaml fails loud at load time, same as
    hook kwargs - no silent string-into-LoopConfig leakage."""
    import json as _json

    import pytest

    ws = tmp_path
    (ws / "cartridge.json").write_text(_json.dumps({"name": "x", "schema_version": 2}))
    (ws / "config.yaml").write_text("max_steps: 3\n")
    (ws / "runtime.yaml").write_text('tracer: "@nonexistent_resource"\n')

    with pytest.raises(CartridgeSerializationError, match="unresolved resource reference"):
        cartridge_to_preset(ws, strict=True)


def test_callable_loop_config_field_auto_emits_resource(tmp_path: Path) -> None:
    """Setting a callable LoopConfig field (compact_service) auto-emits
    ``compact_service: "@compact_service"`` into config.yaml and a
    matching ``resources/compact_service.py`` builder so the snapshot
    round-trips without a setup.py detour."""
    from looplet.compact import PruneToolResults, TruncateCompact, compact_chain

    preset = _build_demo_preset()
    preset.config.compact_service = compact_chain(
        PruneToolResults(keep_recent=4), TruncateCompact(keep_recent=2)
    )
    ws = preset_to_cartridge(preset, tmp_path / "ws")

    # ``compact_service`` is a runtime-tier field (cartridge spec v2),
    # so the writer emits it into ``runtime.yaml`` rather than
    # ``config.yaml``. Either filename satisfies the round-trip; the
    # important invariant is that the @ref + the builder file both
    # exist somewhere the loader will find them.
    rt_text = (tmp_path / "ws" / "runtime.yaml").read_text()
    assert '"@compact_service"' in rt_text or "@compact_service" in rt_text
    assert (tmp_path / "ws" / "resources" / "compact_service.py").is_file()

    # Reload - compact_service should come back via the @ref machinery.
    reloaded = cartridge_to_preset(tmp_path / "ws", strict=True)
    assert reloaded.config.compact_service is not None
    # Loose preset round-trip records no warnings for this field.
    assert not any("compact_service" in w for w in ws.serialization_warnings)


def test_builtin_hooks_round_trip_without_subclassing(tmp_path: Path) -> None:
    """MetricsHook, PermissionHook, StreamingHook, and EvalHook now ship
    with default ``to_config()`` so they round-trip without forcing
    users to subclass + override. Previously these silently dropped on
    reload because the loader couldn't supply the required ctor args.
    """
    from looplet import (
        EvalHook,
        EvalResult,
        MetricsCollector,
        MetricsHook,
        PermissionDecision,
        PermissionEngine,
        PermissionHook,
        PermissionRule,
        StreamingHook,
        ToolSpec,
    )
    from looplet.streaming import CallbackEmitter
    from looplet.tools import BaseToolRegistry
    from looplet.types import DefaultState

    tools = BaseToolRegistry()
    tools.register(
        ToolSpec(
            name="done",
            description="done",
            parameters={"s": "summary"},
            execute=_done_execute,
        )
    )
    events: list = []
    hooks = [
        MetricsHook(collector=MetricsCollector()),
        PermissionHook(
            engine=PermissionEngine(
                rules=[PermissionRule(tool="*", decision=PermissionDecision.ALLOW)]
            )
        ),
        StreamingHook(emitter=CallbackEmitter(events.append)),
        EvalHook(evaluators=[_trivial_evaluator]),
    ]
    cfg = LoopConfig(max_steps=3, done_tool="done")
    preset = AgentPreset(config=cfg, hooks=hooks, tools=tools, state=DefaultState(max_steps=3))

    ws = preset_to_cartridge(preset, tmp_path / "ws")
    # Resource stubs were emitted for the four hook ctor args.
    resources = sorted(p.name for p in (tmp_path / "ws" / "resources").iterdir())
    assert "collector.py" in resources
    assert "engine.py" in resources
    assert "emitter.py" in resources
    assert "evaluators.py" in resources

    reloaded = cartridge_to_preset(tmp_path / "ws")
    # All four hooks survive - no silent drops.
    cls_names = sorted(type(h).__name__ for h in reloaded.hooks)
    assert cls_names == ["EvalHook", "MetricsHook", "PermissionHook", "StreamingHook"]


# ── Auto-emit improvements: list-of-callables + live-instance kwarg derivation ──


def _scripted_done(*, summary: str = "") -> dict:
    return {"status": "completed", "summary": summary}


def _eval_passed(ctx) -> "EvalResult":  # noqa: F821
    from looplet import EvalResult  # noqa: PLC0415

    return EvalResult(name="passed", passed=True)


def _eval_smoke(ctx) -> "EvalResult":  # noqa: F821
    from looplet import EvalResult  # noqa: PLC0415

    return EvalResult(name="smoke", passed=True)


def _emit_callback(event) -> None:
    pass


def test_list_of_top_level_callables_auto_emits_real_imports(tmp_path: Path) -> None:
    """When a hook kwarg holds a list of importable callables (e.g.
    ``EvalHook(evaluators=[a, b])``), the auto-emit machinery should
    write a builder that re-imports each callable by name - not fall
    back to a None-stub for ``builtins.list``."""
    from looplet import (
        AgentPreset,
        EvalHook,
        LoopConfig,
        ToolSpec,
    )
    from looplet.tools import BaseToolRegistry
    from looplet.types import DefaultState

    tools = BaseToolRegistry()
    tools.register(
        ToolSpec(name="done", description="d", parameters={"summary": "s"}, execute=_scripted_done)
    )
    hooks = [EvalHook(evaluators=[_eval_passed, _eval_smoke])]
    cfg = LoopConfig(max_steps=3, done_tool="done")
    preset = AgentPreset(config=cfg, hooks=hooks, tools=tools, state=DefaultState(max_steps=3))

    preset_to_cartridge(preset, tmp_path / "ws", strict=True)
    builder = (tmp_path / "ws" / "resources" / "evaluators.py").read_text()
    # Real ``from M import F`` lines for each evaluator, not a None-stub.
    assert "from tests.test_cartridge_resources import _eval_passed" in builder
    assert "from tests.test_cartridge_resources import _eval_smoke" in builder
    assert "return [_eval_passed, _eval_smoke]" in builder

    # Reload + check the evaluators came back identical.
    reloaded = cartridge_to_preset(tmp_path / "ws", strict=True)
    eh = reloaded.hooks[0]
    assert [fn.__name__ for fn in eh.evaluators] == ["_eval_passed", "_eval_smoke"]


def test_live_instance_kwarg_derivation_for_emitter(tmp_path: Path) -> None:
    """When a hook holds an instance whose required ctor kwarg is a
    top-level callable (e.g. ``StreamingHook(emitter=CallbackEmitter(fn))``
    with a module-level ``fn``), the auto-emit builder must re-import
    the callable rather than falling through to ``runtime.get(...)``
    (which would yield None and crash the loop at run time)."""
    from looplet import (
        AgentPreset,
        LoopConfig,
        StreamingHook,
        ToolSpec,
    )
    from looplet.streaming import CallbackEmitter
    from looplet.tools import BaseToolRegistry
    from looplet.types import DefaultState

    tools = BaseToolRegistry()
    tools.register(
        ToolSpec(name="done", description="d", parameters={"summary": "s"}, execute=_scripted_done)
    )
    hooks = [StreamingHook(emitter=CallbackEmitter(_emit_callback))]
    cfg = LoopConfig(max_steps=3, done_tool="done")
    preset = AgentPreset(config=cfg, hooks=hooks, tools=tools, state=DefaultState(max_steps=3))

    preset_to_cartridge(preset, tmp_path / "ws", strict=True)
    builder = (tmp_path / "ws" / "resources" / "emitter.py").read_text()
    assert "from looplet.streaming import CallbackEmitter" in builder
    assert "from tests.test_cartridge_resources import _emit_callback" in builder
    assert "callback=_emit_callback" in builder
    # Specifically must NOT regress to the old ``runtime.get('callback')``
    # template, which silently produced a None callback and crashed at
    # ``self._callback(event)``.
    assert "runtime.get('callback')" not in builder

    # Reload - the callback should be the same module-level function.
    reloaded = cartridge_to_preset(tmp_path / "ws", strict=True)
    emitter = reloaded.hooks[0]._emitter
    cb = getattr(emitter, "_callback", None) or getattr(emitter, "callback", None)
    assert cb is _emit_callback


def test_triple_round_trip_is_byte_idempotent(tmp_path: Path) -> None:
    """preset -> ws1 -> preset' -> ws2: every file in ws1 and ws2 must
    be byte-identical. Catches non-deterministic ordering and
    auto-emit drift."""
    from looplet import (
        AgentPreset,
        EvalHook,
        LoopConfig,
        StreamingHook,
        ToolSpec,
    )
    from looplet.streaming import CallbackEmitter
    from looplet.tools import BaseToolRegistry
    from looplet.types import DefaultState

    tools = BaseToolRegistry()
    tools.register(
        ToolSpec(name="done", description="d", parameters={"summary": "s"}, execute=_scripted_done)
    )
    hooks = [
        EvalHook(evaluators=[_eval_passed, _eval_smoke]),
        StreamingHook(emitter=CallbackEmitter(_emit_callback)),
    ]
    cfg = LoopConfig(max_steps=3, done_tool="done")
    preset = AgentPreset(config=cfg, hooks=hooks, tools=tools, state=DefaultState(max_steps=3))

    ws1 = tmp_path / "ws1"
    preset_to_cartridge(preset, ws1, name="rt", strict=True)
    preset2 = cartridge_to_preset(ws1, strict=True)
    ws2 = tmp_path / "ws2"
    preset_to_cartridge(preset2, ws2, name="rt", strict=True)

    files1 = sorted(
        p.relative_to(ws1) for p in ws1.rglob("*") if p.is_file() and "__pycache__" not in p.parts
    )
    files2 = sorted(
        p.relative_to(ws2) for p in ws2.rglob("*") if p.is_file() and "__pycache__" not in p.parts
    )
    assert files1 == files2, f"file-set drift: {set(files1) ^ set(files2)}"

    drifts = []
    for rel in files1:
        a = (ws1 / rel).read_text(encoding="utf-8")
        b = (ws2 / rel).read_text(encoding="utf-8")
        if a != b:
            drifts.append(str(rel))
    assert not drifts, f"byte drift in: {drifts}"


# ── CallableMemorySource round-trip + dataclass auto-emit ─────────────


def _live_state_load(state) -> str:
    """Top-level memory loader so workspace round-trip can re-import it."""
    step = getattr(state, "step_count", 0) or len(getattr(state, "steps", []) or [])
    return f"[live] step={step}"


def test_callable_memory_source_round_trips(tmp_path: Path) -> None:
    """``CallableMemorySource(fn=top_level_fn)`` round-trips losslessly:
    writer emits ``memory/<idx>_callable.py`` with a re-import; loader
    wraps the exported ``load`` symbol back into a CallableMemorySource."""
    from looplet import (
        AgentPreset,
        CallableMemorySource,
        LoopConfig,
        StaticMemorySource,
        ToolSpec,
    )
    from looplet.tools import BaseToolRegistry
    from looplet.types import DefaultState

    tools = BaseToolRegistry()
    tools.register(
        ToolSpec(name="done", description="d", parameters={"summary": "s"}, execute=_scripted_done)
    )
    cfg = LoopConfig(
        max_steps=3,
        done_tool="done",
        memory_sources=[
            StaticMemorySource(text="A"),
            CallableMemorySource(fn=_live_state_load),
            StaticMemorySource(text="B"),
        ],
    )
    preset = AgentPreset(config=cfg, hooks=[], tools=tools, state=DefaultState(max_steps=3))
    ws = preset_to_cartridge(preset, tmp_path / "ws", strict=True)
    assert ws.serialization_warnings == []
    assert (tmp_path / "ws" / "memory" / "01_callable.py").is_file()

    reloaded = cartridge_to_preset(tmp_path / "ws", strict=True)
    types = [type(s).__name__ for s in (reloaded.config.memory_sources or [])]
    assert types == ["StaticMemorySource", "CallableMemorySource", "StaticMemorySource"]

    # The reloaded callable behaves identically.
    cm = reloaded.config.memory_sources[1]
    assert cm.fn(DefaultState(max_steps=3)) == "[live] step=0"


def test_callable_memory_source_lambda_warns_in_loose_mode(tmp_path: Path) -> None:
    """Lambdas / closures cannot be re-imported; writer falls back to a
    warning instead of dropping silently or crashing."""
    from looplet import (
        AgentPreset,
        CallableMemorySource,
        LoopConfig,
        ToolSpec,
    )
    from looplet.tools import BaseToolRegistry
    from looplet.types import DefaultState

    tools = BaseToolRegistry()
    tools.register(
        ToolSpec(name="done", description="d", parameters={"summary": "s"}, execute=_scripted_done)
    )
    cfg = LoopConfig(
        max_steps=3,
        done_tool="done",
        memory_sources=[CallableMemorySource(fn=lambda state: "x")],
    )
    preset = AgentPreset(config=cfg, hooks=[], tools=tools, state=DefaultState(max_steps=3))
    ws = preset_to_cartridge(preset, tmp_path / "ws", strict=False)
    assert any("CallableMemorySource" in w for w in ws.serialization_warnings)


def test_dataclass_auto_emit_reproduces_field_state(tmp_path: Path) -> None:
    """When a hook holds a dataclass instance with non-default field
    values (e.g. ``PermissionEngine(rules=[PermissionRule(...), ...])``),
    the auto-emit builder must reproduce every field - not just the
    required ctor args. Previously ``PermissionEngine`` round-tripped
    with empty rules because ``rules`` has a default_factory and the
    generic builder skipped non-required kwargs."""
    from looplet import (
        AgentPreset,
        LoopConfig,
        PermissionDecision,
        PermissionEngine,
        PermissionHook,
        PermissionRule,
        ToolSpec,
    )
    from looplet.tools import BaseToolRegistry
    from looplet.types import DefaultState

    tools = BaseToolRegistry()
    tools.register(
        ToolSpec(name="done", description="d", parameters={"summary": "s"}, execute=_scripted_done)
    )
    engine = PermissionEngine(
        rules=[
            PermissionRule(tool="dangerous", decision=PermissionDecision.DENY, reason="audit-only"),
            PermissionRule(tool="*", decision=PermissionDecision.ALLOW),
        ]
    )
    hooks = [PermissionHook(engine=engine)]
    cfg = LoopConfig(max_steps=3, done_tool="done")
    preset = AgentPreset(config=cfg, hooks=hooks, tools=tools, state=DefaultState(max_steps=3))

    preset_to_cartridge(preset, tmp_path / "ws", strict=True)
    builder = (tmp_path / "ws" / "resources" / "engine.py").read_text()
    # Real reproduction - not an empty-rules shell.
    assert "PermissionEngine(rules=[" in builder
    assert "tool='dangerous'" in builder
    assert "PermissionDecision.DENY" in builder

    reloaded = cartridge_to_preset(tmp_path / "ws", strict=True)
    eng = reloaded.hooks[0].engine
    assert [r.tool for r in eng.rules] == ["dangerous", "*"]
    assert [r.decision for r in eng.rules] == [
        PermissionDecision.DENY,
        PermissionDecision.ALLOW,
    ]


# ── v2 tool.yaml optional-default + _chw_* dynamic-module round-trip ──


def test_v2_tool_yaml_default_marks_param_optional(tmp_path: Path) -> None:
    """``tool.yaml`` parameters declared as
    ``{name: {type, description, default}}`` (the format every shipped
    workspace uses) must treat ``default``-bearing entries as optional.
    Previously the loader fell into the simple-format branch which
    only recognised the ``"(optional) ..."`` description prefix, so
    every dict-shaped param was reported missing on dispatch."""
    from looplet import ToolSpec

    spec = ToolSpec(
        name="lst",
        description="d",
        parameters={
            "path": {"type": "string", "description": "p"},
            "depth": {"type": "integer", "description": "d", "default": 2},
        },
        execute=lambda **k: k,
    )
    assert spec.required_parameters() == ["path"]


def test_chw_resource_round_trip_copies_original_source(tmp_path: Path) -> None:
    """When a hook holds a live instance whose class came from the
    workspace's own ``_chw_resource_<name>`` dynamic module, the
    snapshot writer must copy the original ``resources/<name>.py`` file
    verbatim instead of dropping a None-stub. Catches the case where
    a workspace defines a custom resource class inline (e.g.
    ``GreetingLog`` in the hello example)."""
    src = tmp_path / "src_ws"
    src.mkdir()
    (src / "cartridge.json").write_text('{"name": "src_ws", "schema_version": 2}')
    (src / "config.yaml").write_text("max_steps: 3\ndone_tool: done\n")
    (src / "tools" / "done").mkdir(parents=True)
    (src / "tools/done/tool.yaml").write_text(
        "name: done\nparameters:\n  s: {type: string, description: s}\n"
    )
    (src / "tools/done/execute.py").write_text(
        "def execute(*, s='ok'): return {'status': 'completed', 's': s}\n"
    )
    (src / "resources").mkdir()
    custom_src = (
        '"""Custom inline resource - exists only inside this workspace."""\n'
        "class CustomLog:\n"
        "    def __init__(self):\n"
        "        self.entries = []\n"
        "def build():\n"
        "    return CustomLog()\n"
    )
    (src / "resources/custom_log.py").write_text(custom_src)
    (src / "hooks" / "00_LogHook").mkdir(parents=True)
    (src / "hooks/00_LogHook/hook.py").write_text(
        "class LogHook:\n"
        "    def __init__(self, *, log): self.log = log\n"
        "    def to_config(self): return {'log': '@custom_log'}\n"
    )
    (src / "hooks/00_LogHook/config.yaml").write_text(
        'class_name: LogHook\nkwargs:\n  log: "@custom_log"\n'
    )

    preset = cartridge_to_preset(src, strict=True)
    snap = tmp_path / "snap"
    ws = preset_to_cartridge(preset, snap, name="snap", strict=False)
    # Resource source must come back verbatim - no None-stub warnings.
    assert not any("custom_log" in w for w in ws.serialization_warnings), (
        f"unexpected warnings: {ws.serialization_warnings}"
    )
    snap_resource = (snap / "resources" / "custom_log.py").read_text()
    assert snap_resource == custom_src

    # Reload the snapshot - the LogHook's log attribute must be a fresh
    # CustomLog instance (not None).
    reloaded = cartridge_to_preset(snap, strict=True)
    assert type(reloaded.hooks[0].log).__name__ == "CustomLog"


def test_chw_hook_inline_class_round_trips(tmp_path: Path) -> None:
    """When a hook's class is defined inline in the workspace's own
    ``hooks/<name>/hook.py`` (not subclassing an installed class), the
    re-snapshot writer must copy the on-disk source instead of falling
    back to ``class X: pass``."""
    src = tmp_path / "src_ws"
    src.mkdir()
    (src / "cartridge.json").write_text('{"name": "src_ws", "schema_version": 2}')
    (src / "config.yaml").write_text("max_steps: 3\ndone_tool: done\n")
    (src / "tools" / "done").mkdir(parents=True)
    (src / "tools/done/tool.yaml").write_text(
        "name: done\nparameters:\n  s: {type: string, description: s}\n"
    )
    (src / "tools/done/execute.py").write_text(
        "def execute(*, s='ok'): return {'status': 'completed', 's': s}\n"
    )
    (src / "hooks" / "00_GateHook").mkdir(parents=True)
    hook_src = (
        '"""Inline gate hook with a meaningful body."""\n'
        "class GateHook:\n"
        "    SENTINEL = 'inline-marker-XYZ'\n"
        "    def to_config(self): return {}\n"
    )
    (src / "hooks/00_GateHook/hook.py").write_text(hook_src)

    preset = cartridge_to_preset(src, strict=True)
    snap = tmp_path / "snap"
    preset_to_cartridge(preset, snap, name="snap", strict=True)
    snap_hook = (snap / "hooks" / "00_GateHook" / "hook.py").read_text()
    # Must contain the inline marker - proves source was preserved.
    assert "inline-marker-XYZ" in snap_hook


# ── Declarative @ref memory + workspace-helper copy + byte-identity ──


def _project_memory_loader(state) -> str:
    """Top-level loader returning a per-step memory line."""
    return f"step={getattr(state, 'step_count', 0)}"


def test_memory_sources_yaml_ref_resolves_via_resource_registry(tmp_path: Path) -> None:
    """``memory_sources: ['@ref']`` in config.yaml round-trips through
    the same resource-builder mechanism the hook kwargs use."""
    src = tmp_path / "ws"
    src.mkdir()
    (src / "cartridge.json").write_text('{"name": "w", "schema_version": 2}')
    (src / "config.yaml").write_text(
        'max_steps: 3\ndone_tool: done\nmemory_sources:\n  - "@dyn_memory"\n'
    )
    (src / "tools" / "done").mkdir(parents=True)
    (src / "tools/done/tool.yaml").write_text(
        "name: done\nparameters:\n  s: {type: string, description: s}\n"
    )
    (src / "tools/done/execute.py").write_text(
        "def execute(*, s='ok'): return {'status': 'completed', 's': s}\n"
    )
    (src / "resources").mkdir()
    (src / "resources/dyn_memory.py").write_text(
        "from looplet import CallableMemorySource\n"
        "def build(runtime=None):\n"
        "    return CallableMemorySource(lambda state: 'dyn-memory-content')\n"
    )

    preset = cartridge_to_preset(src, strict=True)
    sources = preset.config.memory_sources or []
    assert len(sources) == 1
    assert type(sources[0]).__name__ == "CallableMemorySource"
    assert sources[0].load(None) == "dyn-memory-content"


def test_callable_memory_via_chw_resource_round_trips_losslessly(tmp_path: Path) -> None:
    """A ``CallableMemorySource`` whose lambda was built inside a
    ``resources/<name>.py`` builder must snapshot back to a
    ``memory_sources: ['@<name>']`` entry + verbatim resource copy,
    not warn about a non-importable lambda."""
    src = tmp_path / "ws"
    src.mkdir()
    (src / "cartridge.json").write_text('{"name": "w", "schema_version": 2}')
    (src / "config.yaml").write_text(
        'max_steps: 3\ndone_tool: done\nmemory_sources:\n  - "@dyn_memory"\n'
    )
    (src / "tools" / "done").mkdir(parents=True)
    (src / "tools/done/tool.yaml").write_text(
        "name: done\nparameters:\n  s: {type: string, description: s}\n"
    )
    (src / "tools/done/execute.py").write_text(
        "def execute(*, s='ok'): return {'status': 'completed', 's': s}\n"
    )
    (src / "resources").mkdir()
    builder_src = (
        "from looplet import CallableMemorySource\n"
        "def build(runtime=None):\n"
        "    runtime = runtime or {}\n"
        "    label = str(runtime.get('label', 'X'))\n"
        "    return CallableMemorySource(lambda state: f'lab={label}')\n"
    )
    (src / "resources/dyn_memory.py").write_text(builder_src)

    preset = cartridge_to_preset(src, runtime={"label": "Z"}, strict=True)
    snap = tmp_path / "snap"
    ws = preset_to_cartridge(preset, snap, name="snap")
    assert ws.serialization_warnings == [], f"unexpected warnings: {ws.serialization_warnings}"
    # Snapshot config.yaml carries the @ref entry, not a None-stub class:
    snap_cfg = (snap / "config.yaml").read_text()
    assert '"@dyn_memory"' in snap_cfg or "@dyn_memory" in snap_cfg
    # And the resource file was copied verbatim:
    assert (snap / "resources" / "dyn_memory.py").read_text() == builder_src


def test_workspace_helpers_are_copied_into_snapshot(tmp_path: Path) -> None:
    """Top-level ``*.py`` helper modules at the source workspace root
    (e.g. ``coder_lib_tools.py``) must be vendored into the snapshot
    so cross-process reload doesn't crash with ModuleNotFoundError."""
    src = tmp_path / "ws"
    src.mkdir()
    (src / "cartridge.json").write_text('{"name": "w", "schema_version": 2}')
    (src / "config.yaml").write_text("max_steps: 3\ndone_tool: done\n")
    (src / "tools" / "done").mkdir(parents=True)
    (src / "tools/done/tool.yaml").write_text(
        "name: done\nparameters:\n  s: {type: string, description: s}\n"
    )
    (src / "tools/done/execute.py").write_text(
        "from helper_lib import HELLO\n"
        "def execute(*, s='ok'): return {'status': 'completed', 'msg': HELLO + s}\n"
    )
    helper_src = "HELLO = 'hi-from-helper-'\n"
    (src / "helper_lib.py").write_text(helper_src)

    preset = cartridge_to_preset(src, strict=True)
    snap = tmp_path / "snap"
    preset_to_cartridge(preset, snap, name="snap")
    # The helper module was copied into the snapshot.
    assert (snap / "helper_lib.py").read_text() == helper_src


def test_two_pass_round_trip_is_byte_identical(tmp_path: Path) -> None:
    """preset → ws1 → preset' → ws2: ws1 and ws2 must be byte-identical
    for a non-trivial preset. Catches header-stacking, MRO-walk drift,
    and other normalization gaps."""
    src = tmp_path / "ws"
    src.mkdir()
    (src / "cartridge.json").write_text('{"name": "w", "schema_version": 2}')
    (src / "config.yaml").write_text("max_steps: 3\ndone_tool: done\n")
    (src / "tools" / "done").mkdir(parents=True)
    (src / "tools/done/tool.yaml").write_text(
        "name: done\nparameters:\n  s: {type: string, description: s}\n"
    )
    (src / "tools/done/execute.py").write_text(
        "def execute(*, s='ok'): return {'status': 'completed', 's': s}\n"
    )
    (src / "hooks" / "00_StagnationHook").mkdir(parents=True)
    (src / "hooks/00_StagnationHook/hook.py").write_text(
        "from looplet.stagnation import StagnationHook as StagnationHook\n"
    )
    (src / "hooks/00_StagnationHook/config.yaml").write_text(
        "class_name: StagnationHook\nkwargs: {}\n"
    )

    preset_a = cartridge_to_preset(src, strict=True)
    ws1 = tmp_path / "ws1"
    preset_to_cartridge(preset_a, ws1, name="rt")
    preset_b = cartridge_to_preset(ws1, strict=True)
    ws2 = tmp_path / "ws2"
    preset_to_cartridge(preset_b, ws2, name="rt")

    files1 = sorted(
        p.relative_to(ws1) for p in ws1.rglob("*") if p.is_file() and "__pycache__" not in p.parts
    )
    files2 = sorted(
        p.relative_to(ws2) for p in ws2.rglob("*") if p.is_file() and "__pycache__" not in p.parts
    )
    assert files1 == files2

    diffs = []
    for rel in files1:
        a = (ws1 / rel).read_text(encoding="utf-8")
        b = (ws2 / rel).read_text(encoding="utf-8")
        if a != b:
            diffs.append((str(rel), len(a), len(b)))
    assert not diffs, f"byte drift: {diffs}"


# ── Tool DI via requires + ctx.resources ──


def _di_tool_execute(ctx, *, x: int) -> dict:
    """Top-level tool that reads its dependency from ctx.resources."""
    cfg = ctx.resources.get("workspace_config")
    return {"x": x, "label": getattr(cfg, "label", "no-cfg")}


def test_tool_requires_round_trips_via_yaml(tmp_path: Path) -> None:
    """``tool.yaml`` ``requires:`` field round-trips through
    ``ToolSpec.requires`` and the dispatcher passes the resolved
    instances via ``ctx.resources[name]``."""
    src = tmp_path / "ws"
    src.mkdir()
    (src / "cartridge.json").write_text('{"name": "w", "schema_version": 2}')
    (src / "config.yaml").write_text("max_steps: 3\ndone_tool: done\n")
    (src / "tools" / "done").mkdir(parents=True)
    (src / "tools/done/tool.yaml").write_text(
        "name: done\nparameters:\n  s: {type: string, description: s}\n"
    )
    (src / "tools/done/execute.py").write_text(
        "def execute(*, s='ok'): return {'status': 'completed', 's': s}\n"
    )
    (src / "tools" / "demo").mkdir(parents=True)
    (src / "tools/demo/tool.yaml").write_text(
        "name: demo\n"
        "parameters:\n  x: {type: integer, description: x}\n"
        "requires:\n  - workspace_config\n"
    )
    (src / "tools/demo/execute.py").write_text(
        "from tests.test_cartridge_resources import _di_tool_execute as execute\n"
    )
    (src / "resources").mkdir()
    (src / "resources/workspace_config.py").write_text(
        "class _Cfg:\n    label = 'configured'\ndef build(runtime=None):\n    return _Cfg()\n"
    )

    preset = cartridge_to_preset(src, strict=True)
    spec = preset.tools._tools["demo"]
    assert spec.requires == ["workspace_config"]
    # Dispatch through the registry → ctx.resources receives the live cfg.
    from looplet.types import ToolCall

    result = preset.tools.dispatch(ToolCall(tool="demo", args={"x": 7}))
    assert result.error is None
    assert result.data == {"x": 7, "label": "configured"}

    # Snapshot round-trip preserves requires.
    snap = tmp_path / "snap"
    preset_to_cartridge(preset, snap, name="snap")
    snap_yaml = (snap / "tools" / "demo" / "tool.yaml").read_text()
    assert "requires:" in snap_yaml
    assert "workspace_config" in snap_yaml


def test_tool_without_ctx_logs_warning_when_requires_set(tmp_path: Path, caplog) -> None:
    """A ``requires:`` declaration on a tool that doesn't accept ``ctx``
    is a configuration mistake - the dispatcher logs a warning so
    users notice instead of silently dropping the dependency."""
    import logging

    from looplet import ToolSpec
    from looplet.tools import BaseToolRegistry
    from looplet.types import ToolCall

    def _no_ctx_execute(*, x: int) -> dict:
        return {"x": x}

    reg = BaseToolRegistry()
    reg.set_resources({"workspace_config": object()})
    reg.register(
        ToolSpec(
            name="demo",
            description="d",
            parameters={"x": {"type": "integer", "description": "x"}},
            execute=_no_ctx_execute,
            requires=["workspace_config"],
        )
    )

    with caplog.at_level(logging.WARNING, logger="looplet.tools"):
        result = reg.dispatch(ToolCall(tool="demo", args={"x": 1}))
    assert result.error is None
    assert any("ctx" in rec.message for rec in caplog.records)


# ── resource_ref_for + identity-keyed origin tracking ──


def test_resource_ref_for_preserves_original_ref_name(tmp_path: Path) -> None:
    """When a hook holds an instance built by ``resources/<name>.py``,
    ``to_config()`` round-trips with the *original* ``"@<name>"`` ref
    even when the instance's class lives in a third-party module.
    Catches the friction where ``PermissionHook.to_config()`` always
    returned ``"@engine"`` instead of ``"@sql_permissions"``."""
    src = tmp_path / "ws"
    src.mkdir()
    (src / "cartridge.json").write_text('{"name": "w", "schema_version": 2}')
    (src / "config.yaml").write_text("max_steps: 3\ndone_tool: done\n")
    (src / "tools" / "done").mkdir(parents=True)
    (src / "tools/done/tool.yaml").write_text(
        "name: done\nparameters:\n  s: {type: string, description: s}\n"
    )
    (src / "tools/done/execute.py").write_text(
        "def execute(*, s='ok'): return {'status': 'completed', 's': s}\n"
    )
    (src / "resources").mkdir()
    (src / "resources/sql_permissions.py").write_text(
        "from looplet import PermissionDecision, PermissionEngine, PermissionRule\n"
        "def build(runtime=None):\n"
        "    return PermissionEngine(rules=[\n"
        "        PermissionRule(tool='*', decision=PermissionDecision.ALLOW),\n"
        "    ])\n"
    )
    (src / "hooks" / "00_PermissionHook").mkdir(parents=True)
    (src / "hooks/00_PermissionHook/hook.py").write_text(
        "from looplet.permissions import PermissionHook as PermissionHook\n"
    )
    (src / "hooks/00_PermissionHook/config.yaml").write_text(
        'class_name: PermissionHook\nkwargs:\n  engine: "@sql_permissions"\n'
    )

    preset = cartridge_to_preset(src, strict=True)
    snap1 = tmp_path / "snap1"
    preset_to_cartridge(preset, snap1, name="snap")

    # Snapshot config.yaml carries the ORIGINAL ref name, not "@engine":
    snap_yaml = (snap1 / "hooks" / "00_PermissionHook" / "config.yaml").read_text()
    assert "@sql_permissions" in snap_yaml, f"got: {snap_yaml}"

    # Snapshot resources/sql_permissions.py is the verbatim source,
    # not an auto-generated stub:
    snap_resource = (snap1 / "resources" / "sql_permissions.py").read_text()
    original = (src / "resources" / "sql_permissions.py").read_text()
    assert snap_resource == original

    # Two-pass byte-identical round-trip - the rules survive intact.
    preset2 = cartridge_to_preset(snap1, strict=True)
    snap2 = tmp_path / "snap2"
    preset_to_cartridge(preset2, snap2, name="snap")
    assert (snap1 / "resources" / "sql_permissions.py").read_text() == (
        snap2 / "resources" / "sql_permissions.py"
    ).read_text()


def test_workspace_root_resources_dir_is_on_sys_path(tmp_path: Path) -> None:
    """Tools and other workspace modules must be able to ``from
    <resource_name> import helper`` - the loader pushes both the
    workspace root AND its ``resources/`` subdir onto ``sys.path``
    for the duration of the load."""
    src = tmp_path / "ws"
    src.mkdir()
    (src / "cartridge.json").write_text('{"name": "w", "schema_version": 2}')
    (src / "config.yaml").write_text("max_steps: 3\ndone_tool: done\n")
    (src / "tools" / "done").mkdir(parents=True)
    (src / "tools/done/tool.yaml").write_text(
        "name: done\nparameters:\n  s: {type: string, description: s}\n"
    )
    (src / "tools/done/execute.py").write_text(
        "def execute(*, s='ok'): return {'status': 'completed', 's': s}\n"
    )
    (src / "tools" / "ping").mkdir(parents=True)
    (src / "tools/ping/tool.yaml").write_text("name: ping\nparameters: {}\n")
    # Imports from a resources/-defined helper module - this would
    # fail with ModuleNotFoundError if resources/ wasn't on sys.path.
    (src / "tools/ping/execute.py").write_text(
        "from helper_resource import greet\ndef execute(): return {'msg': greet()}\n"
    )
    (src / "resources").mkdir()
    (src / "resources/helper_resource.py").write_text(
        "def greet():\n    return 'hello-from-resource'\n"
        "def build(runtime=None):\n    return greet\n"
    )

    preset = cartridge_to_preset(src, strict=True)
    from looplet.types import ToolCall

    result = preset.tools.dispatch(ToolCall(tool="ping", args={}))
    assert result.error is None
    assert result.data == {"msg": "hello-from-resource"}


# ── tool requires: validation at load time ──


def test_tool_requires_unknown_resource_warns_in_loose_mode(tmp_path: Path, caplog) -> None:
    """A typo in tool.yaml ``requires:`` must be surfaced at load time
    (loose mode → warning) rather than silently set to None and crashing
    deep inside the tool body at dispatch time."""
    import logging

    src = tmp_path / "ws"
    src.mkdir()
    (src / "cartridge.json").write_text('{"name": "w", "schema_version": 2}')
    (src / "config.yaml").write_text("max_steps: 3\ndone_tool: done\n")
    (src / "tools" / "done").mkdir(parents=True)
    (src / "tools/done/tool.yaml").write_text(
        "name: done\nparameters:\n  s: {type: string, description: s}\n"
    )
    (src / "tools/done/execute.py").write_text(
        "def execute(*, s='ok'): return {'status': 'completed', 's': s}\n"
    )
    (src / "tools" / "demo").mkdir(parents=True)
    # Typo - workspace_confgi instead of workspace_config.
    (src / "tools/demo/tool.yaml").write_text(
        "name: demo\nparameters: {}\nrequires:\n  - workspace_confgi\n"
    )
    (src / "tools/demo/execute.py").write_text("def execute(ctx): return {}\n")

    with caplog.at_level(logging.WARNING, logger="looplet.workspace"):
        cartridge_to_preset(src)
    assert any("workspace_confgi" in rec.message for rec in caplog.records), (
        f"expected warning about missing resource; got: {[r.message for r in caplog.records]}"
    )


def test_tool_requires_unknown_resource_raises_in_strict_mode(tmp_path: Path) -> None:
    """Same typo, strict=True → CartridgeSerializationError before the
    loop ever runs."""
    src = tmp_path / "ws"
    src.mkdir()
    (src / "cartridge.json").write_text('{"name": "w", "schema_version": 2}')
    (src / "config.yaml").write_text("max_steps: 3\ndone_tool: done\n")
    (src / "tools" / "done").mkdir(parents=True)
    (src / "tools/done/tool.yaml").write_text(
        "name: done\nparameters:\n  s: {type: string, description: s}\n"
    )
    (src / "tools/done/execute.py").write_text(
        "def execute(*, s='ok'): return {'status': 'completed', 's': s}\n"
    )
    (src / "tools" / "demo").mkdir(parents=True)
    (src / "tools/demo/tool.yaml").write_text(
        "name: demo\nparameters: {}\nrequires:\n  - missing_resource\n"
    )
    (src / "tools/demo/execute.py").write_text("def execute(ctx): return {}\n")

    with pytest.raises(CartridgeSerializationError, match="missing_resource"):
        cartridge_to_preset(src, strict=True)


# ── _resource_origin must not leak across tests ──


def test_resource_origin_drops_unhashable_to_prevent_id_reuse_collision(
    tmp_path: Path,
) -> None:
    """Regression test for a CI-only flake on master after PR #39:
    when ``_load_resources`` registered an ``EvalHook.evaluators``
    list (built by a workspace ``resources/eval_evaluators.py``) into
    the identity-keyed ``_resource_origin``, the entry pinned forever
    because ``weakref.finalize(list, ...)`` raises TypeError. Python's
    ``id()`` is reused after GC, so a *different* test's brand-new
    evaluators list could land at the same id and inherit the
    previous workspace's ref name - making the writer try to copy a
    no-longer-existent ``resources/<name>.py`` file.

    Fix: instances that don't support weak references are NOT
    registered in ``_resource_origin``; the ``__module__``-based
    fallback in ``resource_ref_for`` handles them via the
    synthetic ``_chw_resource_<name>`` module name on closures
    defined inside the resource builder.
    """
    from looplet import refs as _ws

    src = tmp_path / "ws"
    src.mkdir()
    (src / "cartridge.json").write_text('{"name": "w", "schema_version": 2}')
    (src / "config.yaml").write_text("max_steps: 3\ndone_tool: done\n")
    (src / "tools" / "done").mkdir(parents=True)
    (src / "tools/done/tool.yaml").write_text(
        "name: done\nparameters:\n  s: {type: string, description: s}\n"
    )
    (src / "tools/done/execute.py").write_text(
        "def execute(*, s='ok'): return {'status': 'completed', 's': s}\n"
    )
    (src / "resources").mkdir()
    (src / "resources/my_list.py").write_text(
        "def build(runtime=None):\n"
        "    # A bare list - built-in containers don't support weakref.\n"
        "    return [lambda x: x]\n"
    )

    import gc

    gc.collect()
    before_keys = set(_ws._resource_origin)  # noqa: SLF001
    preset = cartridge_to_preset(src)
    after_keys = set(_ws._resource_origin)  # noqa: SLF001
    # The list returned by build() must NOT have been registered (would
    # leak a stale id -> name mapping across loads / tests).
    assert id(preset.resources["my_list"]) not in after_keys
    assert after_keys <= before_keys, (
        "unhashable resource instance was registered in _resource_origin; "
        "this would leak a stale id reservation that a later same-typed "
        f"object could collide with (new keys: {after_keys - before_keys})"
    )
