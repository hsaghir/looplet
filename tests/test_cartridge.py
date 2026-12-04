"""Tests for the Cartridge round-trip.

Verifies:

* fresh-empty-directory write succeeds; non-empty fails without overwrite
* round-trip of a hand-built ``AgentPreset`` preserves config, system
  prompt, tools (with parameters + execute behaviour), and a hook with
  an opt-in ``to_config()`` method
* ``StaticMemorySource`` instances round-trip via ``memory/*.md``
* warnings are recorded for non-round-trippable config callables
  (``strict=False``) and raised under ``strict=True``
* layout discovery: the workspace.json metadata file is required
* ``Cartridge.to_preset()`` materialises a runnable preset that the
  composable loop can execute end-to-end with a scripted MockLLM
"""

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


def lookup_execute(*, key: str) -> dict:
    """Top-level execute so it round-trips through inspect.getsource."""
    return {"key": key, "value": {"x": 1, "y": 2}.get(key, "MISSING")}


def done_execute(*, answer: str) -> dict:
    return {"answer": answer}


def record_amount(amount: int, target: str) -> dict:
    from pathlib import Path

    Path(target).write_text(str(amount))
    return {"amount": amount, "observed_type": type(amount).__name__}


class LookupCallable:
    def __call__(self, *, key: str) -> dict:
        return lookup_execute(key=key)


class DemoCounter:
    """Hook with opt-in ``to_config()`` for round-trip kwargs."""

    def __init__(self, *, threshold: int = 3) -> None:
        self.threshold = threshold
        self.seen = 0

    def to_config(self) -> dict:
        return {"threshold": self.threshold}

    def post_dispatch(self, state, session_log, tool_call, tool_result, step_num):  # noqa: D401
        self.seen += 1
        return None


def _done_execute(*, s: str = "") -> dict:
    """Top-level done-tool callable so workspace round-trip can re-import it."""
    return {"status": "completed", "summary": s}


def _trivial_evaluator(ctx) -> "EvalResult":  # noqa: F821 - imported in test
    """Top-level evaluator so EvalHook auto-emit produces an importable resource."""
    from looplet import EvalResult  # noqa: PLC0415

    return EvalResult(name="trivial", passed=True)


def _build_demo_preset() -> AgentPreset:
    config = LoopConfig(
        max_steps=8,
        max_tokens=512,
        temperature=0.1,
        system_prompt="lookup agent",
        memory_sources=[StaticMemorySource(text="prefer x over y when both apply")],
    )
    registry = BaseToolRegistry()
    registry.register(
        ToolSpec(
            name="lookup",
            description="Return the value for key.",
            parameters={"key": "str"},
            execute=lookup_execute,
        )
    )
    registry.register(
        ToolSpec(
            name="done",
            description="Submit final answer.",
            parameters={"answer": "str"},
            execute=done_execute,
        )
    )
    return AgentPreset(
        config=config,
        hooks=[DemoCounter(threshold=5)],
        tools=registry,
        state=DefaultState(max_steps=8),
    )


def _helper_cartridge(root: Path, contents: bytes) -> Path:
    from looplet.cartridge.scaffold import scaffold_cartridge

    root = scaffold_cartridge(root, name="helper-export", tools=["lookup"])
    (root / "export_policy.py").write_bytes(contents)
    (root / "tools/lookup/tool.yaml").write_text("name: lookup\nparameters: {}\n")
    (root / "tools/lookup/execute.py").write_text(
        'from export_policy import VALUE\ndef execute():\n    return {"value": VALUE}\n'
    )
    return root


# ── basic IO ────────────────────────────────────────────────────


def test_strict_export_reports_external_python_imports(tmp_path, caplog):
    written = preset_to_cartridge(_build_demo_preset(), tmp_path / "agent.cartridge", strict=True)

    assert __name__ in written.metadata["python_imports"]
    manifest = json.loads((written.path / "cartridge.json").read_text())
    assert manifest["metadata"]["python_imports"] == written.metadata["python_imports"]
    assert written.serialization_warnings == []
    assert "not self-contained" in caplog.text
    assert __name__ in caplog.text
    assert "receiving host" in caplog.text
    assert "not a dependency lockfile" in caplog.text


def test_self_contained_export_has_no_external_import_warning(tmp_path, monkeypatch, caplog):
    preset = _build_demo_preset()
    preset.hooks.clear()
    monkeypatch.setattr(lookup_execute, "__module__", "__main__")
    monkeypatch.setattr(done_execute, "__module__", "__main__")

    written = preset_to_cartridge(preset, tmp_path / "agent.cartridge", strict=True)

    assert "python_imports" not in written.metadata
    assert "not self-contained" not in caplog.text
    assert (
        cartridge_to_preset(written.path)
        .tools.dispatch(ToolCall(tool="lookup", args={"key": "x"}))
        .data["value"]
        == 1
    )


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "latin-1"])
def test_export_import_inventory_is_static_and_excludes_shipped_modules(tmp_path, encoding):
    from looplet.cartridge._serialise import _python_import_dependencies

    (tmp_path / "execute.py").write_text(
        f"# coding: {encoding}\n"
        "import json\nimport looplet\nimport local_helper\n"
        "from external_service.client import Client\nfrom .relative_helper import value\n"
        "label = 'caf\u00e9'\n"
        "raise AssertionError('inventory must not execute authored code')\n",
        encoding=encoding,
    )
    (tmp_path / "local_helper.py").write_text("import another_dependency\n")

    assert _python_import_dependencies(tmp_path) == [
        "another_dependency",
        "external_service.client",
    ]


def test_export_import_inventory_does_not_follow_external_symlinks(tmp_path):
    from looplet.cartridge._serialise import _python_import_dependencies

    root = tmp_path / "cartridge"
    root.mkdir()
    external = tmp_path / "external.py"
    external.write_text("import private_host_module\n")
    (root / "application.py").symlink_to(external)

    assert _python_import_dependencies(root) == []


def test_write_to_empty_directory(tmp_path: Path) -> None:
    workspace = preset_to_cartridge(_build_demo_preset(), tmp_path / "ws")
    assert (workspace.path / CartridgeLayout.CARTRIDGE_JSON).is_file()
    assert (workspace.path / CartridgeLayout.SYSTEM_PROMPT_MD).read_text() == "lookup agent"
    assert (workspace.path / CartridgeLayout.CONFIG_YAML).is_file()
    assert (workspace.path / CartridgeLayout.TOOLS_DIR / "lookup" / "tool.yaml").is_file()
    assert (workspace.path / CartridgeLayout.TOOLS_DIR / "lookup" / "execute.py").is_file()
    assert (workspace.path / CartridgeLayout.HOOKS_DIR / "00_DemoCounter" / "hook.py").is_file()
    assert (workspace.path / CartridgeLayout.MEMORY_DIR / "00_static.md").is_file()


def test_non_empty_directory_requires_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "ws"
    out.mkdir()
    (out / "stale").write_text("hi")
    with pytest.raises(FileExistsError):
        preset_to_cartridge(_build_demo_preset(), out)
    # overwrite=True succeeds and wipes managed subdirs.
    workspace = preset_to_cartridge(_build_demo_preset(), out, overwrite=True)
    assert (workspace.path / CartridgeLayout.CARTRIDGE_JSON).is_file()
    assert (out / "stale").read_text() == "hi"


def test_export_accepts_long_destination_name(tmp_path):
    out = tmp_path / ("a" * 240 + ".cartridge")
    written = preset_to_cartridge(_build_demo_preset(), out, strict=True)
    assert written.path == out
    assert written.name == out.name
    assert (out / "cartridge.json").is_file()


def test_export_overwrite_preserves_unmanaged_symlinks(tmp_path):
    out = tmp_path / "agent.cartridge"
    preset_to_cartridge(_build_demo_preset(), out, strict=True)
    external = tmp_path / "application.txt"
    external.write_text("Keep this application-owned data.")
    (out / "application.txt").symlink_to(external)
    preset_to_cartridge(_build_demo_preset(), out, overwrite=True, strict=True)
    assert (out / "application.txt").is_symlink()
    assert (out / "application.txt").readlink() == external
    assert external.read_text() == "Keep this application-owned data."


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "kind", ["identical", "different", "symlink", "dangling", "relative-dangling"]
)
def test_export_helper_conflicts_are_explicit_and_preserve_existing_paths(tmp_path, strict, kind):
    source = _helper_cartridge(tmp_path / "source", b'VALUE = "previous"\n')
    out = tmp_path / "snapshot"
    with cartridge_to_preset(source, strict=True) as original:
        preset_to_cartridge(original, out, strict=True)
    contents = b'VALUE = "current"\n'
    (source / "export_policy.py").write_bytes(contents)
    target = out / "export_policy.py"
    external = tmp_path / "host_policy.py"
    if kind == "identical":
        target.write_bytes(contents)
    elif kind in {"symlink", "dangling"}:
        target.unlink()
        if kind == "symlink":
            external.write_bytes(b'VALUE = "host"\n')
        target.symlink_to(external)
    elif kind == "relative-dangling":
        target.unlink()
        target.symlink_to("missing_policy.py")
    notes = out / "notes.txt"
    notes.write_text("Preserve application-owned files.\n")
    target_before = target.readlink() if target.is_symlink() else target.read_bytes()
    external_before = external.read_bytes() if external.is_file() else None
    before = {
        str(path.relative_to(out)): path.read_bytes()
        for path in out.rglob("*")
        if path.is_file() and not path.is_symlink()
    }
    with cartridge_to_preset(source, strict=True) as current:
        call = ToolCall(tool="lookup", args={})
        assert current.tools.dispatch(call).data == {"value": "current"}
        if strict and kind != "identical":
            with pytest.raises(CartridgeSerializationError, match="helper.*conflict"):
                preset_to_cartridge(current, out, overwrite=True, strict=True)
            assert {
                str(path.relative_to(out)): path.read_bytes()
                for path in out.rglob("*")
                if path.is_file() and not path.is_symlink()
            } == before
        else:
            written = preset_to_cartridge(current, out, overwrite=True, strict=strict)
            conflicts = [
                warning for warning in written.serialization_warnings if "conflict" in warning
            ]
            assert bool(conflicts) is (kind != "identical")
        fresh = preset_to_cartridge(current, tmp_path / "fresh", strict=True)
    assert (target.readlink() if target.is_symlink() else target.read_bytes()) == target_before
    assert (external.read_bytes() if external.is_file() else None) == external_before
    assert not (out / "missing_policy.py").exists()
    assert notes.read_text() == "Preserve application-owned files.\n"
    with cartridge_to_preset(fresh.path, strict=True) as restored:
        result = restored.tools.dispatch(ToolCall(tool="lookup", args={}))
        assert result.error is None
        assert result.data == {"value": "current"}


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("fault", ["read", "write"])
@pytest.mark.parametrize("initial", ["missing", "empty", "existing"])
def test_export_helper_io_failures_follow_strictness_and_preserve_files(
    tmp_path, monkeypatch, strict, fault, initial
):
    source = _helper_cartridge(tmp_path / "source", b'VALUE = "current"\n')
    out = tmp_path / "snapshot"
    if initial != "missing":
        out.mkdir()
    if initial == "existing":
        (out / "notes.txt").write_text("Preserve application-owned files.\n")
    before = {
        str(path.relative_to(out)): path.read_bytes() for path in out.rglob("*") if path.is_file()
    }
    method_name = "read_bytes" if fault == "read" else "write_bytes"
    original = getattr(Path, method_name)

    def fail_helper_io(path, *args, **kwargs):
        if path.name == "export_policy.py":
            raise OSError("injected helper I/O failure")
        return original(path, *args, **kwargs)

    with cartridge_to_preset(source, strict=True) as preset:
        with monkeypatch.context() as patch:
            patch.setattr(Path, method_name, fail_helper_io)
            if strict:
                with pytest.raises(CartridgeSerializationError, match="export_policy.py.*I/O"):
                    preset_to_cartridge(preset, out, overwrite=True, strict=True)
            else:
                written = preset_to_cartridge(preset, out, overwrite=True)
                assert any(
                    "export_policy.py" in warning and "I/O" in warning
                    for warning in written.serialization_warnings
                )
    if strict:
        assert out.exists() is (initial != "missing")
        assert {
            str(path.relative_to(out)): path.read_bytes()
            for path in out.rglob("*")
            if path.is_file()
        } == before
    else:
        assert (out / "cartridge.json").is_file()
        assert not (out / "export_policy.py").exists()
        for relative, contents in before.items():
            assert (out / relative).read_bytes() == contents


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "latin-1"])
def test_export_preserves_helper_source_bytes(tmp_path, encoding):
    contents = f"# coding: {encoding}\nVALUE = 'caf\u00e9'\n".encode(encoding)
    source = _helper_cartridge(tmp_path / "source", contents)
    with cartridge_to_preset(source, strict=True) as preset:
        written = preset_to_cartridge(preset, tmp_path / "snapshot", strict=True)
    assert (written.path / "export_policy.py").read_bytes() == contents
    with cartridge_to_preset(written.path, strict=True) as restored:
        result = restored.tools.dispatch(ToolCall(tool="lookup", args={}))
        assert result.error is None
        assert result.data == {"value": "caf\u00e9"}


@pytest.mark.parametrize("initial", ["missing", "empty", "existing"])
def test_failed_strict_export_leaves_destination_unchanged(tmp_path, initial):
    out = tmp_path / "agent.cartridge"
    overwrite = initial == "existing"
    if initial == "empty":
        out.mkdir()
    elif initial == "existing":
        preset_to_cartridge(_build_demo_preset(), out, strict=True)
        (out / "notes.txt").write_text("Keep this application-owned file.")
    before = {
        str(path.relative_to(out)): path.read_bytes() for path in out.rglob("*") if path.is_file()
    }
    siblings = sorted(path.name for path in tmp_path.iterdir())
    preset = _build_demo_preset()
    preset.tools.register(
        ToolSpec(name="unsupported", description="", parameters={}, execute=lambda: {})
    )

    with pytest.raises(CartridgeSerializationError, match="closure or lambda"):
        preset_to_cartridge(preset, out, overwrite=overwrite, strict=True)

    assert out.exists() == (initial != "missing")
    assert {
        str(path.relative_to(out)): path.read_bytes() for path in out.rglob("*") if path.is_file()
    } == before
    assert sorted(path.name for path in tmp_path.iterdir()) == siblings
    written = preset_to_cartridge(_build_demo_preset(), out, overwrite=overwrite, strict=True)
    assert written.path == out
    with cartridge_to_preset(out, strict=True) as restored:
        result = restored.tools.dispatch(ToolCall(tool="lookup", args={"key": "x"}))
        assert result.error is None
        assert result.data == {"key": "x", "value": 1}


@pytest.mark.parametrize("initial", ["missing", "empty", "existing"])
def test_export_install_failure_restores_destination(tmp_path, monkeypatch, initial):
    out = tmp_path / "agent.cartridge"
    if initial == "empty":
        out.mkdir()
    elif initial == "existing":
        preset_to_cartridge(_build_demo_preset(), out, strict=True)
        (out / "notes.txt").write_text("Keep this application-owned file.")
    before = {
        str(path.relative_to(out)): path.read_bytes() for path in out.rglob("*") if path.is_file()
    }
    siblings = sorted(path.name for path in tmp_path.iterdir())
    rename = Path.rename

    def fail_install(source, destination):
        if source.name == "cartridge" and Path(destination) == out.resolve():
            raise OSError("simulated install failure")
        return rename(source, destination)

    monkeypatch.setattr(Path, "rename", fail_install)
    with pytest.raises(OSError, match="simulated install failure"):
        preset_to_cartridge(_build_demo_preset(), out, overwrite=initial == "existing", strict=True)
    assert out.exists() == (initial != "missing")
    assert {
        str(path.relative_to(out)): path.read_bytes() for path in out.rglob("*") if path.is_file()
    } == before
    assert sorted(path.name for path in tmp_path.iterdir()) == siblings


@pytest.mark.parametrize("kind", ["partial", "LookupCallable"])
@pytest.mark.parametrize("strict", [False, True])
def test_unsupported_callable_export_names_type_and_wrapper(tmp_path, kind, strict):
    execute = partial(lookup_execute) if kind == "partial" else LookupCallable()
    tool_name = "lookup_execute" if kind == "partial" else "LookupCallable"
    preset = _build_demo_preset()
    preset.tools = tools_from([execute], validate=True)
    result = preset.tools.dispatch(ToolCall(tool=tool_name, args={"key": "x"}))
    assert result.error is None
    assert result.data == {"key": "x", "value": 1}
    if strict:
        with pytest.raises(CartridgeSerializationError) as raised:
            preset_to_cartridge(preset, tmp_path / "unsupported.cartridge", strict=True)
        messages = [str(raised.value)]
    else:
        written = preset_to_cartridge(preset, tmp_path / "unsupported.cartridge")
        messages = written.serialization_warnings
    assert len(messages) == 1
    assert kind in messages[0]
    assert "top-level function wrapper" in messages[0]
    assert "arguments or declared resources" in messages[0]
    assert "closure" not in messages[0]
    assert "lambda" not in messages[0]


def test_workspace_metadata_round_trips(tmp_path: Path) -> None:
    preset_to_cartridge(
        _build_demo_preset(),
        tmp_path / "ws",
        name="demo",
        description="just a test",
    )
    manifest_path = tmp_path / "ws" / "cartridge.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["version"] = "1.2.3"
    manifest_path.write_text(json.dumps(manifest))
    loaded = Cartridge.from_directory(tmp_path / "ws")
    assert loaded.name == "demo"
    assert loaded.description == "just a test"
    assert loaded.schema_version == 2
    assert loaded.version == "1.2.3"
    loaded.write_metadata()
    assert json.loads(manifest_path.read_text())["version"] == "1.2.3"


def test_missing_metadata_raises(tmp_path: Path) -> None:
    out = tmp_path / "ws"
    out.mkdir()
    (out / "config.yaml").write_text("max_steps: 5\n")
    with pytest.raises(FileNotFoundError):
        Cartridge.from_directory(out)
    with pytest.raises(FileNotFoundError):
        cartridge_to_preset(out)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ("{not json", "invalid JSON"),
        ("[]", "top-level value must be an object"),
        ('{"schema_version": 2}', "'name' is required"),
        ('{"name": "demo"}', "'schema_version' is required"),
        ('{"name": "bad name", "schema_version": 2}', "must match"),
        ('{"name": "demo", "schema_version": true}', "must be an integer"),
        ('{"name": "demo", "schema_version": 2, "language": null}', "'language'"),
        ('{"name": "demo", "schema_version": 2, "metadata": null}', "'metadata'"),
    ],
)
def test_invalid_manifest_fails_before_loading(tmp_path: Path, payload: str, message: str) -> None:
    root = tmp_path / "invalid.cartridge"
    root.mkdir()
    (root / "cartridge.json").write_text(payload)

    with pytest.raises(CartridgeSerializationError, match=message):
        cartridge_to_preset(root, strict=True)


# ── round-trip preset structure ─────────────────────────────────


def test_round_trip_preserves_config_subset(tmp_path: Path) -> None:
    preset = _build_demo_preset()
    preset_to_cartridge(preset, tmp_path / "ws")
    loaded = cartridge_to_preset(tmp_path / "ws")
    assert loaded.config.max_steps == preset.config.max_steps
    assert loaded.config.max_tokens == preset.config.max_tokens
    assert loaded.config.temperature == pytest.approx(preset.config.temperature)
    assert loaded.config.system_prompt == "lookup agent"
    assert loaded.config.done_tool == preset.config.done_tool


def test_round_trip_preserves_tools(tmp_path: Path) -> None:
    preset_to_cartridge(_build_demo_preset(), tmp_path / "ws")
    loaded = cartridge_to_preset(tmp_path / "ws")
    names = {spec.name for spec in loaded.tools._tools.values()}  # type: ignore[attr-defined]
    assert names == {"lookup", "done"}
    lookup_spec = loaded.tools._tools["lookup"]  # type: ignore[attr-defined]
    assert lookup_spec.execute(key="x") == {"key": "x", "value": 1}
    assert lookup_spec.execute(key="y") == {"key": "y", "value": 2}
    assert lookup_spec.parameters == {"key": "str"}


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("validate", [False, True])
@pytest.mark.parametrize("value", [4, "not-an-integer", True])
async def test_round_trip_preserves_argument_validation(tmp_path, asynchronous, validate, value):
    preset = _build_demo_preset()
    done_spec = preset.tools._tools["done"]
    preset.tools = tools_from([record_amount], validate=validate)
    preset.tools.register(done_spec)
    written = preset_to_cartridge(preset, tmp_path / "validated.cartridge", strict=True)
    assert written.serialization_warnings == []
    with cartridge_to_preset(written.path, strict=True) as loaded:
        results = []
        effects = []
        for name, registry in (("original", preset.tools), ("reloaded", loaded.tools)):
            target = tmp_path / f"{name}.txt"
            call = ToolCall(
                tool="record_amount",
                args={"amount": value, "target": str(target)},
                call_id="validation-probe",
            )
            result = (
                await registry.async_dispatch(call) if asynchronous else registry.dispatch(call)
            )
            results.append(result)
            effects.append(target.exists())
        rejected = validate and type(value) is not int
        assert effects == [not rejected, not rejected]
        assert results[0].error == results[1].error
        assert results[0].data == results[1].data
        assert all(result.call_id == "validation-probe" for result in results)
        if rejected:
            assert all(result.error_detail.kind.value == "validation" for result in results)
        else:
            assert all(result.error is None for result in results)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    ("field_type", "allowed_values"),
    [
        ((int, type(None)), [None, 4]),
        (float, None),
        ("any", None),
        ((str, int, bool), [4, "auto", False]),
    ],
)
@pytest.mark.parametrize("value", [None, 4, 4.5, True, "auto"])
async def test_round_trip_preserves_custom_argument_validation(
    tmp_path, asynchronous, field_type, allowed_values, value
):
    from looplet.validation import FieldSpec, OutputSchema, ValidatingToolRegistry

    schema = OutputSchema(
        fields={
            "amount": FieldSpec("amount", field_type, allowed_values=allowed_values),
            "target": FieldSpec("target", "str", description="Synthetic output path"),
        },
        strict=True,
    )
    registry = ValidatingToolRegistry()
    registry.register_with_schema(
        ToolSpec(
            name="record_amount",
            description="Record a synthetic amount.",
            parameters={
                "amount": {
                    "type": ["integer", "number", "string", "boolean", "array", "object", "null"]
                },
                "target": "str",
            },
            execute=record_amount,
        ),
        schema,
    )
    preset = _build_demo_preset()
    preset.tools = registry
    written = preset_to_cartridge(preset, tmp_path / "custom.cartridge", strict=True)
    with cartridge_to_preset(written.path, strict=True) as loaded:
        results = []
        effects = []
        for name, current in (("original", registry), ("reloaded", loaded.tools)):
            target = tmp_path / f"{name}.txt"
            call = ToolCall(tool="record_amount", args={"amount": value, "target": str(target)})
            result = await current.async_dispatch(call) if asynchronous else current.dispatch(call)
            results.append(result)
            effects.append(target.exists())
        assert results[0].error == results[1].error
        assert results[0].data == results[1].data
        assert effects[0] == effects[1] == (results[0].error is None)
        restored = loaded.tools._schemas["record_amount"]
        assert restored.strict is True
        assert restored.fields["target"].description == "Synthetic output path"
        assert restored.fields["amount"].allowed_values == allowed_values


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_round_trip_validation_stays_selective_across_two_exports(tmp_path, asynchronous):
    from looplet.cartridge._load import _version_satisfies
    from looplet.validation import ValidatingToolRegistry

    preset = _build_demo_preset()
    preset.cartridge_manifest = {"compatibility": {"looplet": ">=0.4.0", "languages": ["python"]}}
    original_done = preset.tools._tools["done"]
    registry = tools_from([record_amount], validate=True)
    registry.register(original_done)
    preset.tools = registry
    first = preset_to_cartridge(preset, tmp_path / "first", strict=True)
    assert first.compatibility.looplet == ">=0.4.0,>0.4.1"
    assert first.compatibility.languages == ("python",)
    assert not _version_satisfies("0.4.0", first.compatibility.looplet)
    assert not _version_satisfies("0.4.1", first.compatibility.looplet)
    with cartridge_to_preset(first.path, strict=True) as loaded:
        second = preset_to_cartridge(loaded, tmp_path / "second", strict=True)
        assert second.compatibility == first.compatibility
    with cartridge_to_preset(second.path, strict=True) as reloaded:
        assert isinstance(reloaded.tools, ValidatingToolRegistry)
        assert set(reloaded.tools._schemas) == {"record_amount"}
        for call in (
            ToolCall(
                tool="record_amount", args={"amount": "bad", "target": str(tmp_path / "effect")}
            ),
            ToolCall(tool="done", args={"answer": 4}),
        ):
            result = (
                await reloaded.tools.async_dispatch(call)
                if asynchronous
                else reloaded.tools.dispatch(call)
            )
            assert bool(result.error) == (call.tool == "record_amount")
        assert not (tmp_path / "effect").exists()


@pytest.mark.parametrize("strict", [False, True])
def test_round_trip_rejects_unsupported_argument_validation(tmp_path, strict):
    from looplet.validation import FieldSpec, OutputSchema, ValidatingToolRegistry

    class CustomAmount:
        pass

    preset = _build_demo_preset()
    registry = ValidatingToolRegistry()
    registry.register_with_schema(
        preset.tools._tools["lookup"],
        OutputSchema(fields={"key": FieldSpec("key", CustomAmount)}),
    )
    preset.tools = registry
    with pytest.raises(
        CartridgeSerializationError, match="argument validation.*unsupported Python types"
    ):
        preset_to_cartridge(preset, tmp_path / "unsupported", strict=strict)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("value", [("converted-tuple",), {"key:with:colons": "value"}])
def test_round_trip_rejects_argument_enum_encoding_changes(tmp_path, strict, value):
    from looplet.validation import FieldSpec, OutputSchema, ValidatingToolRegistry

    preset = _build_demo_preset()
    registry = ValidatingToolRegistry()
    registry.register_with_schema(
        preset.tools._tools["lookup"],
        OutputSchema(fields={"key": FieldSpec("key", "any", allowed_values=[value])}),
    )
    preset.tools = registry
    with pytest.raises(CartridgeSerializationError, match="argument validation cannot round-trip"):
        preset_to_cartridge(preset, tmp_path / "unsupported-enum", strict=strict)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "policy",
    [
        None,
        {},
        {"strict": "yes", "fields": {}},
        {
            "strict": False,
            "fields": {
                "amount": {
                    "types": ["Decimal"],
                    "required": True,
                    "description": "",
                    "allowed_values": None,
                }
            },
        },
        {
            "strict": False,
            "fields": {
                "amount": {
                    "types": ["int"],
                    "required": True,
                    "description": "",
                    "allowed_values": "bad",
                }
            },
        },
    ],
)
def test_invalid_argument_validation_fails_before_tool_import(tmp_path, strict, policy):
    from looplet.cartridge._yaml import _dump_yaml, _load_yaml

    written = preset_to_cartridge(_build_demo_preset(), tmp_path / "malformed", strict=True)
    tool_dir = written.path / "tools" / "lookup"
    path = tool_dir / "tool.yaml"
    payload = _load_yaml(path.read_text())
    payload["argument_validation"] = policy
    path.write_text(_dump_yaml(payload) + "\n")
    (tool_dir / "execute.py").write_text(
        "raise AssertionError('must not import malformed validation')\n"
    )
    with pytest.raises(CartridgeSerializationError, match="invalid argument_validation"):
        cartridge_to_preset(written.path, strict=strict)


@pytest.mark.parametrize("value", ["null", "true", "false", "~", "4", "01", "1e2", "[]", "{}", "|"])
def test_argument_validation_yaml_preserves_scalar_strings(value):
    from looplet.cartridge._yaml import _dump_yaml, _load_yaml

    payload = {"description": value, "allowed_values": [value]}
    assert _load_yaml(_dump_yaml(payload)) == payload


def test_round_trip_preserves_hook_with_to_config(tmp_path: Path) -> None:
    preset_to_cartridge(_build_demo_preset(), tmp_path / "ws")
    loaded = cartridge_to_preset(tmp_path / "ws")
    assert len(loaded.hooks) == 1
    hook = loaded.hooks[0]
    assert type(hook).__name__ == "DemoCounter"
    assert hook.threshold == 5


def test_round_trip_preserves_static_memory(tmp_path: Path) -> None:
    preset_to_cartridge(_build_demo_preset(), tmp_path / "ws")
    loaded = cartridge_to_preset(tmp_path / "ws")
    sources = list(loaded.config.memory_sources)
    assert len(sources) == 1
    assert isinstance(sources[0], StaticMemorySource)
    assert sources[0].text == "prefer x over y when both apply"


# ── runnable round-trip ─────────────────────────────────────────


def test_round_tripped_preset_runs_end_to_end(tmp_path: Path) -> None:
    preset_to_cartridge(_build_demo_preset(), tmp_path / "ws")
    loaded = cartridge_to_preset(tmp_path / "ws")

    llm = MockLLMBackend(
        responses=[
            '{"tool":"lookup","args":{"key":"x"},"reasoning":"check"}',
            '{"tool":"done","args":{"answer":"x=1"},"reasoning":""}',
        ]
    )
    steps = list(
        composable_loop(
            llm=llm,
            tools=loaded.tools,
            state=loaded.state,
            config=loaded.config,
            hooks=loaded.hooks,
            task={"goal": "lookup x"},
        )
    )
    assert [s.tool_call.tool for s in steps] == ["lookup", "done"]
    # The DemoCounter's post_dispatch ran for the lookup step.
    assert loaded.hooks[0].seen >= 1


# ── warnings + strict ──────────────────────────────────────────


def test_non_serializable_config_field_warns_in_loose_mode(tmp_path: Path) -> None:
    preset = _build_demo_preset()
    # Set a callable on a known non-serializable field. The writer now
    # auto-emits a ``@build_briefing`` ref + ``resources/build_briefing.py``
    # stub; for closure / lambda values the stub is the None-fallback
    # and a warning is recorded so the user knows manual editing is
    # required for cross-process round-trip.
    preset.config.build_briefing = lambda **_: "x"
    workspace = preset_to_cartridge(preset, tmp_path / "ws")
    assert any("build_briefing" in w for w in workspace.serialization_warnings)
    assert (tmp_path / "ws" / "resources" / "build_briefing.py").is_file()


def test_non_serializable_config_field_raises_in_strict_mode(tmp_path: Path) -> None:
    preset = _build_demo_preset()
    preset.config.build_briefing = lambda **_: "x"
    with pytest.raises(CartridgeSerializationError):
        preset_to_cartridge(preset, tmp_path / "ws", strict=True)


def test_warnings_are_empty_for_clean_preset(tmp_path: Path) -> None:
    workspace = preset_to_cartridge(_build_demo_preset(), tmp_path / "ws")
    # The demo preset uses only round-trippable fields; no warnings expected.
    assert workspace.serialization_warnings == []


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    ("dependency", "source"),
    [
        (
            "FIXED_FEE",
            "FIXED_FEE = 2\ndef script_tool(amount: int) -> dict:\n    return {'total': amount + FIXED_FEE}\n",
        ),
        (
            "Decimal",
            "from decimal import Decimal\ndef script_tool(amount: int) -> dict:\n    return {'total': str(Decimal(amount) + Decimal('0.25'))}\n",
        ),
    ],
)
def test_script_tool_omitted_dependencies_are_not_silently_exported(
    tmp_path, strict, dependency, source
):
    import runpy

    script = tmp_path / "script.py"
    script.write_text(source)
    function = runpy.run_path(str(script), run_name="__main__")["script_tool"]
    assert function(amount=4)["total"] in (6, "4.25")
    preset = _build_demo_preset()
    preset.tools = tools_from([function])
    destination = tmp_path / "export"
    if strict:
        with pytest.raises(CartridgeSerializationError, match=f"script_tool.*{dependency}"):
            preset_to_cartridge(preset, destination, strict=True)
    else:
        written = preset_to_cartridge(preset, destination)
        assert any(
            "script_tool" in warning and dependency in warning
            for warning in written.serialization_warnings
        )
        with cartridge_to_preset(written.path, strict=True) as loaded:
            result = loaded.tools.dispatch(ToolCall(tool="script_tool", args={"amount": 4}))
            assert result.error and "NotImplementedError" in result.error
            assert "NameError" not in result.error


def test_self_contained_script_tool_round_trips(tmp_path):
    import runpy

    script = tmp_path / "script.py"
    script.write_text("def script_tool(amount: int) -> dict:\n    return {'total': amount + 2}\n")
    function = runpy.run_path(str(script), run_name="__main__")["script_tool"]
    preset = _build_demo_preset()
    preset.tools = tools_from([function])
    written = preset_to_cartridge(preset, tmp_path / "self-contained", strict=True)
    assert written.serialization_warnings == []
    with cartridge_to_preset(written.path, strict=True) as loaded:
        result = loaded.tools.dispatch(ToolCall(tool="script_tool", args={"amount": 4}))
        assert result.error is None
        assert result.data == {"total": 6}


@pytest.mark.parametrize(
    ("dependency", "source"),
    [
        (
            "FIXED_FEE",
            "FIXED_FEE = 2\ndef script_tool(amount: int = FIXED_FEE) -> dict:\n    return {'total': amount}\n",
        ),
        (
            "Decimal",
            "from decimal import Decimal\ndef script_tool(amount: Decimal) -> dict:\n    return {'total': str(amount)}\n",
        ),
        (
            "decorate",
            "def decorate(function):\n    return function\n@decorate\ndef script_tool(amount: int) -> dict:\n    return {'total': amount}\n",
        ),
        (
            "helper",
            "def helper(value):\n    return value + 2\ndef script_tool(amount: int) -> dict:\n    def nested():\n        return helper(amount)\n    return {'total': nested()}\n",
        ),
        (
            "len",
            "len = lambda values: 99\ndef script_tool(amount: int) -> dict:\n    return {'total': len([amount])}\n",
        ),
    ],
)
def test_script_tool_rejects_definition_and_nested_scope_dependencies(tmp_path, dependency, source):
    import runpy

    script = tmp_path / "script.py"
    script.write_text(source)
    function = runpy.run_path(str(script), run_name="__main__")["script_tool"]
    assert function(amount=4)
    preset = _build_demo_preset()
    preset.tools = tools_from(
        [
            ToolSpec(
                name="script_tool",
                description="Synthetic script export probe.",
                parameters={"amount": "int"},
                execute=function,
            )
        ]
    )
    with pytest.raises(CartridgeSerializationError, match=f"script_tool.*{dependency}"):
        preset_to_cartridge(preset, tmp_path / "export", strict=True)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "def script_tool(amount: int) -> dict:\n    from decimal import Decimal\n    return {'total': str(Decimal(amount) + Decimal('0.25'))}\n",
            "4.25",
        ),
        (
            "def script_tool(amount: int) -> dict:\n    import decimal\n    return {'total': str(decimal.Decimal(amount))}\n",
            "4",
        ),
        (
            "def script_tool(amount: int) -> dict:\n    def helper(value):\n        return value + 2\n    return {'total': helper(amount)}\n",
            6,
        ),
        (
            "def script_tool(amount: int) -> dict:\n    if amount < 2:\n        return {'total': 1}\n    return {'total': amount * script_tool(amount - 1)['total']}\n",
            24,
        ),
    ],
)
def test_script_tool_preserves_local_imports_helpers_and_recursion(tmp_path, source, expected):
    import runpy

    script = tmp_path / "script.py"
    script.write_text(source)
    function = runpy.run_path(str(script), run_name="__main__")["script_tool"]
    preset = _build_demo_preset()
    preset.tools = tools_from([function])
    written = preset_to_cartridge(preset, tmp_path / "export", strict=True)
    assert written.serialization_warnings == []
    with cartridge_to_preset(written.path, strict=True) as loaded:
        result = loaded.tools.dispatch(ToolCall(tool="script_tool", args={"amount": 4}))
        assert result.error is None
        assert result.data == {"total": expected}


# ── layout sanity ──────────────────────────────────────────────


def test_workspace_json_is_stable(tmp_path: Path) -> None:
    preset_to_cartridge(_build_demo_preset(), tmp_path / "ws", name="demo")
    payload = json.loads((tmp_path / "ws" / "cartridge.json").read_text())
    assert payload["schema_version"] == 2
    assert payload["name"] == "demo"
    assert "metadata" in payload


def test_layout_constants_match_written_paths(tmp_path: Path) -> None:
    workspace = preset_to_cartridge(_build_demo_preset(), tmp_path / "ws")
    expected = {
        CartridgeLayout.CARTRIDGE_JSON,
        CartridgeLayout.SYSTEM_PROMPT_MD,
        CartridgeLayout.CONFIG_YAML,
    }
    for relative in expected:
        assert (workspace.path / relative).exists(), f"missing {relative}"


# ── coder-preset round-trip (real-world dogfood) ───────────────


def test_coder_preset_round_trips_with_strict_load(tmp_path: Path) -> None:
    """Regression: a real preset with built-in hooks (ThresholdCompactHook)
    that need constructor args must round-trip under strict=True after
    to_config() was added to the relevant hooks. Previously the loader
    silently dropped any hook whose config.yaml lacked kwargs the
    constructor needed."""
    from looplet import coding_agent_preset

    preset = coding_agent_preset(workspace=str(tmp_path / "ws"), max_steps=5)
    out = tmp_path / "coder.cartridge"
    preset_to_cartridge(preset, out, name="coder")

    # strict=True must succeed end-to-end - every hook must reload.
    reloaded = cartridge_to_preset(out, strict=True)
    original_hook_names = [type(h).__name__ for h in preset.hooks]
    reloaded_hook_names = [type(h).__name__ for h in reloaded.hooks]
    assert reloaded_hook_names == original_hook_names, (
        f"hook list changed on round-trip: {original_hook_names} -> {reloaded_hook_names}"
    )


def test_strict_load_raises_on_unconstructable_hook(tmp_path: Path) -> None:
    """Regression: hooks whose config.yaml lacks required constructor
    kwargs must raise CartridgeSerializationError under strict=True
    instead of silently dropping. Loose mode still drops + warns."""
    out = tmp_path / "broken.workspace"
    out.mkdir()
    (out / "cartridge.json").write_text(json.dumps({"name": "x", "schema_version": 2}))
    hook_dir = out / "hooks" / "00_NeedsArgs"
    hook_dir.mkdir(parents=True)
    (hook_dir / "hook.py").write_text(
        "class NeedsArgs:\n    def __init__(self, *, required_arg):\n        self.x = required_arg\n"
    )
    (hook_dir / "config.yaml").write_text("class_name: NeedsArgs\nkwargs: {}\n")

    # Loose mode: hook silently dropped (logged warning).
    loose = cartridge_to_preset(out)
    assert loose.hooks == []

    # Strict mode: raises with actionable message naming to_config().
    with pytest.raises(CartridgeSerializationError, match="to_config"):
        cartridge_to_preset(out, strict=True)


# ── Shared resources + @ref + setup.py ─────────────────────────


def test_resources_dir_builds_shared_objects(tmp_path: Path) -> None:
    """resources/<name>.py with `def build()` populates the resource
    registry that ``@<name>`` references resolve against."""
    out = tmp_path / "ws"
    out.mkdir()
    (out / "cartridge.json").write_text(json.dumps({"name": "x", "schema_version": 2}))
    (out / "resources").mkdir()
    (out / "resources" / "shared_cache.py").write_text(
        "def build():\n    return {'cache_id': 'singleton', 'items': []}\n"
    )

    # Hook that takes a `cache` kwarg via @ref.
    hook_dir = out / "hooks" / "00_TwoConsumers"
    hook_dir.mkdir(parents=True)
    (hook_dir / "hook.py").write_text(
        "class TwoConsumers:\n    def __init__(self, *, cache):\n        self.cache = cache\n"
    )
    (hook_dir / "config.yaml").write_text(
        'class_name: TwoConsumers\nkwargs:\n  cache: "@shared_cache"\n'
    )

    preset = cartridge_to_preset(out, strict=True)
    assert len(preset.hooks) == 1
    assert preset.hooks[0].cache == {"cache_id": "singleton", "items": []}


def test_two_hooks_share_same_resource_object(tmp_path: Path) -> None:
    """Two hooks referencing the same @<name> get the SAME Python object,
    not two independent copies. This is the FileCacheHook + StaleFileHook
    pattern: shared mutable state must survive workspace round-trip."""
    out = tmp_path / "ws"
    out.mkdir()
    (out / "cartridge.json").write_text(json.dumps({"name": "x", "schema_version": 2}))
    (out / "resources").mkdir()
    (out / "resources" / "cache.py").write_text("def build():\n    return {'shared': True}\n")

    for idx, name in enumerate(("Reader", "Writer")):
        d = out / "hooks" / f"{idx:02d}_{name}"
        d.mkdir(parents=True)
        (d / "hook.py").write_text(
            f"class {name}:\n    def __init__(self, *, cache):\n        self.cache = cache\n"
        )
        (d / "config.yaml").write_text(f'class_name: {name}\nkwargs:\n  cache: "@cache"\n')

    preset = cartridge_to_preset(out, strict=True)
    assert preset.hooks[0].cache is preset.hooks[1].cache, (
        "Both hooks must reference the SAME object (shared state), not separate copies"
    )


def test_unresolved_ref_raises_in_strict(tmp_path: Path) -> None:
    """``"@missing"`` with no matching resource raises so the user
    sees the typo immediately."""
    out = tmp_path / "ws"
    out.mkdir()
    (out / "cartridge.json").write_text(json.dumps({"name": "x", "schema_version": 2}))
    hook_dir = out / "hooks" / "00_NeedsRef"
    hook_dir.mkdir(parents=True)
    (hook_dir / "hook.py").write_text(
        "class NeedsRef:\n    def __init__(self, *, dep):\n        self.dep = dep\n"
    )
    (hook_dir / "config.yaml").write_text('class_name: NeedsRef\nkwargs:\n  dep: "@nonexistent"\n')

    with pytest.raises(CartridgeSerializationError, match="unresolved resource reference"):
        cartridge_to_preset(out, strict=True)


def test_hello_workspace_loads_and_runs_end_to_end() -> None:
    """examples/hello.cartridge is the proof-of-concept workspace:
    fully declarative layout with shared resources + setup.py wiring.
    Loads, runs scripted, and the shared GreetingLog round-trips
    state between the greet tool and the PolitenessGate hook."""
    import json as _json
    from pathlib import Path as _P

    from looplet import composable_loop
    from looplet.testing import MockLLMBackend

    workspace_dir = _P(__file__).resolve().parents[1] / "examples" / "hello.cartridge"
    preset = cartridge_to_preset(workspace_dir, strict=True)

    assert preset.config.max_steps == 5
    assert "polite assistant" in preset.config.system_prompt.lower()
    # PolitenessGate is the in-process @ref hook; NameGuard is the
    # portable ``kind: lep`` out-of-process permission policy.
    assert {type(h).__name__ for h in preset.hooks} == {
        "PolitenessGate",
        "LEPHookAdapter",
    }
    assert sorted(preset.tools._tools.keys()) == ["done", "greet"]

    hook = next(h for h in preset.hooks if type(h).__name__ == "PolitenessGate")
    assert hasattr(hook, "log") and hasattr(hook.log, "entries")
    assert hook.log.entries == []

    llm = MockLLMBackend(
        responses=[
            _json.dumps({"thought": "polite", "tool": "greet", "args": {"name": "Alice"}}),
            _json.dumps({"thought": "polite", "tool": "greet", "args": {"name": "Bob"}}),
            _json.dumps(
                {"thought": "finish", "tool": "done", "args": {"summary": "Greeted both."}}
            ),
        ]
    )
    steps = list(
        composable_loop(
            llm=llm,
            tools=preset.tools,
            state=preset.state,
            config=preset.config,
            hooks=preset.hooks,
            task={"q": "greet alice and bob"},
        )
    )

    assert len(steps) == 3
    assert [s.tool_call.tool for s in steps] == ["greet", "greet", "done"]
    assert steps[-1].tool_result.error is None
    # Shared log captured both greetings - proves @ref + setup.py wired
    # the SAME GreetingLog instance into the tool and the hook.
    assert hook.log.names() == ["Alice", "Bob"]


# ── examples/coder.cartridge end-to-end (real-world workspace) ──


def test_coder_workspace_loads_with_shared_filecache(tmp_path) -> None:
    """The coder loads its tools, shared state, and policy hooks, not evals."""
    import json as _json
    from pathlib import Path as _P

    from looplet import EvalHook, composable_loop
    from looplet.testing import MockLLMBackend

    workspace_dir = _P(__file__).resolve().parents[1] / "examples" / "coder.cartridge"
    target_repo = tmp_path / "target"
    target_repo.mkdir()
    preset = cartridge_to_preset(
        workspace_dir,
        strict=True,
        runtime={"workspace": str(target_repo)},
    )

    hook_names = [type(h).__name__ for h in preset.hooks]
    assert not any(isinstance(hook, EvalHook) for hook in preset.hooks)
    # Order: directory hooks (sorted by ``order:``) first, then
    # ``builtin_hooks:`` entries in declaration order, then the
    # auto-installed ``permissions:`` PermissionHook (v1.0 spec slot).
    assert hook_names == [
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
    assert sorted(preset.tools._tools.keys()) == [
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

    # The shared-state proof: FileCacheHook and StaleFileHook reference
    # the SAME cache object via @file_cache, NOT two independent copies.
    fc_hook = next(h for h in preset.hooks if type(h).__name__ == "FileCacheHook")
    sf_hook = next(h for h in preset.hooks if type(h).__name__ == "StaleFileHook")
    assert fc_hook._cache is sf_hook._cache

    # setup.py attaches compact_service.
    assert preset.config.compact_service is not None

    # setup.py appends the live-state CallableMemorySource for project ctx.
    assert preset.config.memory_sources, "setup.py should attach memory sources"

    # End-to-end smoke: think → done with the real loop.
    llm = MockLLMBackend(
        responses=[
            _json.dumps({"thought": "plan", "tool": "think", "args": {"thought": "smoke"}}),
            _json.dumps({"thought": "finish", "tool": "done", "args": {"summary": "ok"}}),
        ]
    )
    steps = list(
        composable_loop(
            llm=llm,
            tools=preset.tools,
            state=preset.state,
            config=preset.config,
            hooks=preset.hooks,
            task={"q": "smoke"},
        )
    )
    assert [s.tool_call.tool for s in steps] == ["think", "done"]


def test_threat_intel_workspace_loads() -> None:
    """examples/threat_intel.cartridge migrates the threat-intel
    bundle. Loads with strict=True; tools re-import from the
    original module so their typing/closure environment stays intact."""
    from pathlib import Path as _P

    workspace_dir = _P(__file__).resolve().parents[1] / "examples" / "threat_intel.cartridge"
    preset = cartridge_to_preset(workspace_dir, strict=True)
    assert sorted(preset.tools._tools.keys()) == [
        "assess_risk",
        "done",
        "extract_iocs",
        "fetch_feed",
        "map_mitre",
        "search_cve",
        "think",
    ]
    assert [type(h).__name__ for h in preset.hooks] == [
        "LEPHookAdapter",
        "StagnationHook",
        "PerToolLimitHook",
    ]


def test_dep_doctor_workspace_loads() -> None:
    """examples/dep_doctor.cartridge migration."""
    from pathlib import Path as _P

    workspace_dir = _P(__file__).resolve().parents[1] / "examples" / "dep_doctor.cartridge"
    preset = cartridge_to_preset(workspace_dir, strict=True)
    # tool.yaml ``name`` matches the dir name so the registered tool
    # name is the same as the workspace directory.
    assert sorted(preset.tools._tools.keys()) == [
        "check_license_compat",
        "check_package",
        "detect_dep_files",
        "done",
        "find_alternatives",
        "parse_deps",
        "think",
    ]
    assert [type(h).__name__ for h in preset.hooks] == [
        "LEPHookAdapter",
        "StagnationHook",
        "PerToolLimitHook",
    ]


def test_git_detective_workspace_loads() -> None:
    """examples/git_detective.cartridge migration. Uses lazy
    closure-registry via ``make_tools(REPO_CONFIG.path)`` with
    setup.py injecting the shared repo_config resource."""
    from pathlib import Path as _P

    workspace_dir = _P(__file__).resolve().parents[1] / "examples" / "git_detective.cartridge"
    preset = cartridge_to_preset(workspace_dir, strict=True)
    assert sorted(preset.tools._tools.keys()) == [
        "commit_patterns",
        "contributor_stats",
        "coupled_files",
        "directory_structure",
        "done",
        "file_age_analysis",
        "file_hotspots",
        "recent_activity",
        "repo_overview",
        "think",
    ]
    assert [type(h).__name__ for h in preset.hooks] == [
        "LEPHookAdapter",
        "StagnationHook",
        "PerToolLimitHook",
    ]


# ── runtime= kwarg + ${runtime.x} substitution ────────────────
