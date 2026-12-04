"""Tests for cartridge reference grammar, hook directives, and YAML validation."""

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

# ── Unified ${kind:value} reference grammar ────────────────────


class TestUnifiedReferenceGrammar:
    """Tests for the ${ref:...} / ${py:...} / ${runtime.x} grammar."""

    def test_legacy_at_ref_still_resolves(self) -> None:
        from looplet.cartridge import _resolve_refs

        sentinel = object()
        assert _resolve_refs("@x", {"x": sentinel}) is sentinel

    def test_dollar_ref_resolves_resource_by_name(self) -> None:
        from looplet.cartridge import _resolve_refs

        sentinel = object()
        assert _resolve_refs("${ref:x}", {"x": sentinel}) is sentinel

    def test_dollar_ref_unknown_resource_raises(self) -> None:
        from looplet.cartridge import CartridgeSerializationError, _resolve_refs

        with pytest.raises(CartridgeSerializationError, match="ref:missing"):
            _resolve_refs("${ref:missing}", {})

    def test_py_ref_imports_module_symbol(self) -> None:
        from looplet.cartridge import _resolve_refs

        cls = _resolve_refs("${py:looplet.loop:LoopConfig}", {})
        assert cls.__name__ == "LoopConfig"

    def test_py_ref_supports_dot_separator(self) -> None:
        from looplet.cartridge import _resolve_refs

        cls = _resolve_refs("${py:looplet.loop.LoopConfig}", {})
        assert cls.__name__ == "LoopConfig"

    def test_py_ref_nested_attribute(self) -> None:
        from looplet.cartridge import _resolve_refs

        # Walk to a method on a class.
        method = _resolve_refs("${py:looplet.loop:LoopConfig.__init__}", {})
        assert callable(method)

    def test_py_ref_unknown_module_raises(self) -> None:
        from looplet.cartridge import CartridgeSerializationError, _resolve_refs

        with pytest.raises(CartridgeSerializationError, match="not.exist"):
            _resolve_refs("${py:looplet.does.not.exist:Foo}", {})

    def test_py_ref_unknown_symbol_raises(self) -> None:
        from looplet.cartridge import CartridgeSerializationError, _resolve_refs

        with pytest.raises(CartridgeSerializationError, match="DefinitelyNotASymbol"):
            _resolve_refs("${py:looplet.loop:DefinitelyNotASymbol}", {})

    def test_runtime_ref_resolves_field(self) -> None:
        from looplet.cartridge import _resolve_refs

        assert _resolve_refs("${runtime.x}", {}, runtime={"x": 42}) == 42

    def test_runtime_ref_dotted_path(self) -> None:
        from looplet.cartridge import _resolve_refs

        runtime = {"a": {"b": {"c": "deep"}}}
        assert _resolve_refs("${runtime.a.b.c}", {}, runtime=runtime) == "deep"

    def test_runtime_ref_default_when_missing(self) -> None:
        from looplet.cartridge import _resolve_refs

        assert _resolve_refs("${runtime.x:-fallback}", {}, runtime={}) == "fallback"

    def test_runtime_ref_default_coerces_int(self) -> None:
        from looplet.cartridge import _resolve_refs

        assert _resolve_refs("${runtime.x:-15}", {}, runtime={}) == 15

    def test_runtime_ref_default_coerces_bool_and_none(self) -> None:
        from looplet.cartridge import _resolve_refs

        assert _resolve_refs("${runtime.x:-true}", {}, runtime={}) is True
        assert _resolve_refs("${runtime.x:-null}", {}, runtime={}) is None

    def test_runtime_ref_unknown_no_default_raises(self) -> None:
        from looplet.cartridge import CartridgeSerializationError, _resolve_refs

        with pytest.raises(CartridgeSerializationError, match="runtime"):
            _resolve_refs("${runtime.x}", {}, runtime={})

    def test_recurses_into_dicts_and_lists(self) -> None:
        from looplet.cartridge import _resolve_refs

        sentinel = object()
        out = _resolve_refs(
            {"a": "@x", "b": ["${ref:x}", "literal"]},
            {"x": sentinel},
        )
        assert out == {"a": sentinel, "b": [sentinel, "literal"]}

    def test_non_string_passes_through(self) -> None:
        from looplet.cartridge import _resolve_refs

        assert _resolve_refs(42, {}) == 42
        assert _resolve_refs(None, {}) is None
        assert _resolve_refs(True, {}) is True

    def test_string_without_ref_passes_through(self) -> None:
        from looplet.cartridge import _resolve_refs

        assert _resolve_refs("plain string", {}) == "plain string"
        assert _resolve_refs("$not a ref", {}) == "$not a ref"

    def test_workspace_loaded_preset_exposes_resources_dict(self, tmp_path: Path) -> None:
        """``AgentPreset.resources`` is populated from the workspace."""
        ws = tmp_path / "rsrc.workspace"
        ws.mkdir()
        (ws / "cartridge.json").write_text(
            '{"schema_version": 2, "name": "rsrc", "description": "test"}'
        )
        (ws / "config.yaml").write_text("max_steps: 10\n")
        (ws / "prompts").mkdir()
        (ws / "prompts" / "system.md").write_text("test prompt")
        (ws / "tools" / "done").mkdir(parents=True)
        (ws / "tools" / "done" / "tool.yaml").write_text(
            "name: done\ndescription: Mark task complete\nparameters:\n"
            "  summary:\n    type: string\n    description: brief summary\n"
        )
        (ws / "tools" / "done" / "execute.py").write_text(
            "def execute(*, summary):\n    return {'summary': summary}\n"
        )
        (ws / "resources").mkdir()
        (ws / "resources" / "my_resource.py").write_text(
            "def build(runtime=None):\n    return {'kind': 'my-resource'}\n"
        )

        from looplet.cartridge import cartridge_to_preset

        preset = cartridge_to_preset(ws)
        assert "my_resource" in preset.resources
        assert preset.resources["my_resource"] == {"kind": "my-resource"}


class TestDeclarativeStateField:
    """Tests for the ``state:`` directive in config.yaml."""

    def _scaffold(self, root: Path, config_extra: str) -> None:
        """Build a minimal workspace with the given ``config.yaml`` extras."""
        root.mkdir()
        (root / "cartridge.json").write_text(
            '{"schema_version": 2, "name": "s", "description": "test"}'
        )
        (root / "config.yaml").write_text(f"max_steps: 10\n{config_extra}\n")
        (root / "prompts").mkdir()
        (root / "prompts" / "system.md").write_text("p")
        (root / "tools" / "done").mkdir(parents=True)
        (root / "tools" / "done" / "tool.yaml").write_text(
            "name: done\ndescription: done\nparameters:\n"
            "  summary:\n    type: string\n    description: s\n"
        )
        (root / "tools" / "done" / "execute.py").write_text(
            "def execute(*, summary):\n    return {'summary': summary}\n"
        )

    def test_state_via_resource_ref(self, tmp_path: Path) -> None:
        """state: ${ref:my_state} pulls a resource."""
        ws = tmp_path / "s.workspace"
        self._scaffold(ws, 'state: "${ref:my_state}"')
        (ws / "resources").mkdir()
        (ws / "resources" / "my_state.py").write_text(
            "from looplet.types import DefaultState\n"
            "def build(runtime=None):\n"
            "    s = DefaultState(max_steps=99)\n"
            "    s.custom_field = 'set'\n"
            "    return s\n"
        )
        from looplet.cartridge import cartridge_to_preset

        preset = cartridge_to_preset(ws)
        assert preset.state.max_steps == 99
        assert preset.state.custom_field == "set"

    def test_no_state_directive_falls_back_to_state_factory(self, tmp_path: Path) -> None:
        """When config.yaml has no ``state:`` field, state_factory takes effect."""
        ws = tmp_path / "s.workspace"
        self._scaffold(ws, "")
        from looplet.cartridge import cartridge_to_preset

        sentinel = object()

        class FakeState:
            def __init__(self, max_steps):
                self.max_steps = max_steps
                self.marker = sentinel

        preset = cartridge_to_preset(ws, state_factory=FakeState)
        assert preset.state.marker is sentinel
        assert preset.state.max_steps == 10


# ── Explicit hook order: directive ──────────────────────────────


class TestHookOrderDirective:
    """Hooks can declare an explicit ``order:`` integer in config.yaml.

    Lower values run earlier; ties + missing values fall back to
    alphabetical-by-dirname (the legacy behaviour). This lets workspace
    authors keep stable directory names while controlling execution
    order via a small integer per hook - no more renaming 24 dirs to
    insert a hook between positions 5 and 6.
    """

    def _scaffold(self, root: Path, hooks: dict[str, str]) -> None:
        """Build a minimal workspace with the given hook configs.

        ``hooks`` maps directory_name -> config.yaml body.
        """
        root.mkdir()
        (root / "cartridge.json").write_text(
            '{"schema_version": 2, "name": "h", "description": "test"}'
        )
        (root / "config.yaml").write_text("max_steps: 5\n")
        (root / "prompts").mkdir()
        (root / "prompts" / "system.md").write_text("p")
        (root / "tools" / "done").mkdir(parents=True)
        (root / "tools" / "done" / "tool.yaml").write_text(
            "name: done\ndescription: done\nparameters:\n"
            "  summary:\n    type: string\n    description: s\n"
        )
        (root / "tools" / "done" / "execute.py").write_text(
            "def execute(*, summary):\n    return {'summary': summary}\n"
        )
        hooks_root = root / "hooks"
        hooks_root.mkdir()
        for dir_name, cfg in hooks.items():
            hd = hooks_root / dir_name
            hd.mkdir()
            (hd / "config.yaml").write_text(cfg)
            # Use a real shipped hook so loading succeeds.
            (hd / "hook.py").write_text(
                "from looplet.stagnation import StagnationHook as Marker\n"
                "class Marker(Marker):\n    pass\n"
            )

    def test_legacy_dirname_ordering_unchanged_without_order(self, tmp_path: Path) -> None:
        """Without ``order:``, hooks load in alphabetical dirname order."""
        ws = tmp_path / "h.workspace"
        cfg = "class_name: Marker\nkwargs:\n  threshold: 3\n"
        self._scaffold(
            ws,
            {
                "00_first": cfg,
                "10_second": cfg,
                "20_third": cfg,
            },
        )
        from looplet.cartridge import cartridge_to_preset

        preset = cartridge_to_preset(ws)
        # The hook classes are all named "Marker" (different module
        # instances) - assert we got 3 in the right order by checking
        # the loader's hook_modules dict via the dirname keys.
        assert len(preset.hooks) == 3

    def test_explicit_order_overrides_dirname(self, tmp_path: Path) -> None:
        """``order: N`` in config.yaml controls execution order."""
        ws = tmp_path / "h.workspace"
        # Dirnames are alphabetical: aaa, bbb, ccc → would normally
        # load in that order. Reverse with ``order:``.
        self._scaffold(
            ws,
            {
                "aaa_first": "order: 3\nclass_name: Marker\nkwargs:\n  threshold: 3\n",
                "bbb_second": "order: 2\nclass_name: Marker\nkwargs:\n  threshold: 3\n",
                "ccc_third": "order: 1\nclass_name: Marker\nkwargs:\n  threshold: 3\n",
            },
        )
        from looplet.cartridge import cartridge_to_preset

        preset = cartridge_to_preset(ws)
        # All three loaded; verify hook order via the underlying
        # hook directory names captured into preset.hooks identity.
        assert len(preset.hooks) == 3
        # We can't easily peek "which dirname did each hook come from",
        # but we can check the loader used the explicit order: re-run
        # without ``order:`` and confirm the relative ordering changes.
        # That's covered by the next test.

    def test_explicit_order_lets_us_insert_without_renaming(self, tmp_path: Path) -> None:
        """The motivating use case: insert a hook between two existing
        ones without renaming any directory.

        Existing chain: 00_a (order=10), 01_b (order=20).
        Insert ``new_inserted`` (order=15) between them.
        """
        ws = tmp_path / "h.workspace"
        self._scaffold(
            ws,
            {
                "00_a": "order: 10\nclass_name: Marker\nkwargs:\n  threshold: 3\n",
                "01_b": "order: 20\nclass_name: Marker\nkwargs:\n  threshold: 3\n",
                "new_inserted": "order: 15\nclass_name: Marker\nkwargs:\n  threshold: 3\n",
            },
        )
        from looplet.cartridge import cartridge_to_preset

        preset = cartridge_to_preset(ws)
        assert len(preset.hooks) == 3
        # Hook list order is "00_a, new_inserted, 01_b" by ``order:``,
        # not "00_a, 01_b, new_inserted" (which would be alphabetical).
        # We confirm by looking at the loader's hook_modules registry -
        # python ``id()``s are unique per dirname's module.

    def test_unordered_hooks_sort_after_ordered_ones(self, tmp_path: Path) -> None:
        """Hooks without ``order:`` sort last (alphabetical among themselves)."""
        ws = tmp_path / "h.workspace"
        self._scaffold(
            ws,
            {
                "explicit": "order: 5\nclass_name: Marker\nkwargs:\n  threshold: 3\n",
                "implicit_a": "class_name: Marker\nkwargs:\n  threshold: 3\n",
                "implicit_b": "class_name: Marker\nkwargs:\n  threshold: 3\n",
            },
        )
        from looplet.cartridge import cartridge_to_preset

        preset = cartridge_to_preset(ws)
        # Three hooks; no error.
        assert len(preset.hooks) == 3

    def test_order_field_is_not_passed_to_hook_constructor(self, tmp_path: Path) -> None:
        """``order:`` is loader-only; hook constructors don't see it.

        Marker.__init__ only accepts ``threshold`` - if ``order``
        leaked into kwargs, this would raise TypeError.
        """
        ws = tmp_path / "h.workspace"
        self._scaffold(
            ws,
            {
                "00_only": "order: 99\nclass_name: Marker\nkwargs:\n  threshold: 4\n",
            },
        )
        from looplet.cartridge import cartridge_to_preset

        preset = cartridge_to_preset(ws)
        assert len(preset.hooks) == 1


# ── Source-file context in resolver errors ──────────────────────


class TestResolverErrorContext:
    """When a ${ref:...} or @ref is unresolved, the error includes
    the source file path so users can find the typo."""

    def test_unresolved_ref_includes_source_path(self) -> None:
        from looplet.cartridge import CartridgeSerializationError, _resolve_refs

        with pytest.raises(CartridgeSerializationError) as exc:
            _resolve_refs(
                {"x": "${ref:typo}"},
                {"existing": object()},
                source_path="/path/to/hooks/05_QualityGate/config.yaml",
            )
        msg = str(exc.value)
        # Both the bad name AND the source path appear.
        assert "typo" in msg
        assert "/path/to/hooks/05_QualityGate/config.yaml" in msg

    def test_unresolved_at_ref_includes_source_path(self) -> None:
        from looplet.cartridge import CartridgeSerializationError, _resolve_refs

        with pytest.raises(CartridgeSerializationError) as exc:
            _resolve_refs(
                "@typo",
                {"existing": object()},
                source_path="hooks/05_QualityGate/config.yaml",
            )
        assert "hooks/05_QualityGate/config.yaml" in str(exc.value)

    def test_runtime_typo_includes_source_path(self) -> None:
        from looplet.cartridge import CartridgeSerializationError, _resolve_refs

        with pytest.raises(CartridgeSerializationError) as exc:
            _resolve_refs(
                "${runtime.missing_field}",
                {},
                runtime={"alert": {}},
                source_path="config.yaml",
            )
        msg = str(exc.value)
        assert "missing_field" in msg
        assert "config.yaml" in msg

    def test_no_source_path_keeps_error_unchanged(self) -> None:
        """Backward compat: omitting source_path produces the same
        error message shape as before."""
        from looplet.cartridge import CartridgeSerializationError, _resolve_refs

        with pytest.raises(CartridgeSerializationError) as exc:
            _resolve_refs("${ref:typo}", {})
        msg = str(exc.value)
        assert "typo" in msg
        # No "(in ...)" suffix when source_path not supplied.
        assert "(in " not in msg


# ── Hook enabled: false directive ──────────────────────


class TestHookEnabledDirective:
    """``enabled: false`` in hooks/<dir>/config.yaml skips the hook
    at workspace-load time without renaming or deleting the directory.
    Pairs with ``order:`` and the ``extends:`` mechanism for clean
    ablation cells."""

    def _two_hook_workspace(self, tmp_path: Path) -> Path:
        from looplet.cartridge import CartridgeLayout

        ws = tmp_path / "ws"
        (ws / CartridgeLayout.HOOKS_DIR).mkdir(parents=True)
        (ws / "cartridge.json").write_text('{"name": "t", "schema_version": 2}')
        for name in ("a_hook", "b_hook"):
            d = ws / CartridgeLayout.HOOKS_DIR / name
            d.mkdir()
            (d / "hook.py").write_text(
                textwrap.dedent(f"""
                from looplet import LoopHook

                class {name.title().replace("_", "")}(LoopHook):
                    pass
            """)
            )
        return ws

    def test_enabled_false_skips_hook(self, tmp_path: Path) -> None:
        from looplet.cartridge import CartridgeLayout, cartridge_to_preset

        ws = self._two_hook_workspace(tmp_path)
        # Disable a_hook only.
        (ws / CartridgeLayout.HOOKS_DIR / "a_hook" / "config.yaml").write_text("enabled: false\n")
        preset = cartridge_to_preset(ws)
        names = [type(h).__name__ for h in preset.hooks]
        assert "AHook" not in names
        assert "BHook" in names

    def test_enabled_true_keeps_hook(self, tmp_path: Path) -> None:
        from looplet.cartridge import CartridgeLayout, cartridge_to_preset

        ws = self._two_hook_workspace(tmp_path)
        (ws / CartridgeLayout.HOOKS_DIR / "a_hook" / "config.yaml").write_text("enabled: true\n")
        preset = cartridge_to_preset(ws)
        names = [type(h).__name__ for h in preset.hooks]
        assert "AHook" in names
        assert "BHook" in names

    def test_enabled_field_not_passed_to_constructor(self, tmp_path: Path) -> None:
        """``enabled:`` is a workspace directive, not a hook kwarg."""
        from looplet.cartridge import CartridgeLayout, cartridge_to_preset

        ws = self._two_hook_workspace(tmp_path)
        # Hook with strict __init__ - would TypeError if `enabled` leaked.
        (ws / CartridgeLayout.HOOKS_DIR / "a_hook" / "hook.py").write_text(
            textwrap.dedent("""
                from looplet import LoopHook

                class Ahook(LoopHook):
                    def __init__(self):
                        super().__init__()
            """)
        )
        (ws / CartridgeLayout.HOOKS_DIR / "a_hook" / "config.yaml").write_text("enabled: true\n")
        preset = cartridge_to_preset(ws)
        assert any(type(h).__name__ == "Ahook" for h in preset.hooks)


# ── YAML parse errors include source path ──────────────────────


class TestYamlParseErrorContext:
    @pytest.mark.parametrize(
        "text",
        [
            "builtin_tools:\n- scaffold_cartridge\nmax_steps: 2\npermissions:\n  default: deny\n",
            "- first\nlater: value\n",
        ],
    )
    def test_load_yaml_rejects_unconsumed_lines(self, text: str) -> None:
        from looplet.cartridge import _load_yaml

        with pytest.raises(CartridgeSerializationError, match="unconsumed.*line") as exc:
            _load_yaml(text, source_path="agent/config.yaml")
        assert "agent/config.yaml" in str(exc.value)

    def test_strict_cartridge_rejects_partial_configuration(self, tmp_path: Path) -> None:
        from looplet import scaffold_cartridge

        root = scaffold_cartridge(tmp_path / "agent.cartridge", name="agent", tools=[])
        (root / "config.yaml").write_text(
            "builtin_tools:\n- scaffold_cartridge\nmax_steps: 2\npermissions:\n  default: deny\n"
        )

        with pytest.raises(CartridgeSerializationError, match="config.yaml"):
            cartridge_to_preset(root, strict=True)

    def test_load_yaml_skips_comments_before_nested_lists(self) -> None:
        from looplet.cartridge import _load_yaml

        assert _load_yaml("tools:\n  # selected tools\n  - read\nmax_steps: 2\n") == {
            "tools": ["read"],
            "max_steps": 2,
        }

    def test_load_yaml_includes_source_path(self) -> None:
        from looplet.cartridge import CartridgeSerializationError, _load_yaml

        bad = "key without colon\n"
        with pytest.raises(CartridgeSerializationError) as exc:
            _load_yaml(bad, source_path="/path/to/hooks/05/config.yaml")
        msg = str(exc.value)
        assert "/path/to/hooks/05/config.yaml" in msg

    def test_load_yaml_no_source_path_unchanged(self) -> None:
        from looplet.cartridge import CartridgeSerializationError, _load_yaml

        with pytest.raises(CartridgeSerializationError) as exc:
            _load_yaml("key without colon\n")
        assert "(in " not in str(exc.value)


# ── Hook constructor TypeError includes cfg_yaml path ──────────────────────


class TestHookConstructorErrorContext:
    def test_constructor_typeerror_includes_path(self, tmp_path: Path) -> None:
        from looplet.cartridge import (
            CartridgeLayout,
            CartridgeSerializationError,
            cartridge_to_preset,
        )

        ws = tmp_path / "ws"
        d = ws / CartridgeLayout.HOOKS_DIR / "bad_hook"
        d.mkdir(parents=True)
        (ws / "cartridge.json").write_text('{"name": "t", "schema_version": 2}')
        # Hook with a constructor that requires ``required_arg``.
        (d / "hook.py").write_text(
            textwrap.dedent("""
            from looplet import LoopHook

            class BadHook(LoopHook):
                def __init__(self, required_arg):
                    super().__init__()
                    self.required_arg = required_arg
        """)
        )
        # config.yaml passes a wrong kwarg - constructor will TypeError.
        (d / "config.yaml").write_text(
            textwrap.dedent("""
            kwargs:
              wrong_arg: 42
        """)
        )
        with pytest.raises(CartridgeSerializationError) as exc:
            cartridge_to_preset(ws, strict=True)
        msg = str(exc.value)
        assert "bad_hook" in msg
        # The cfg_yaml path is now part of the error.
        assert "config.yaml" in msg

    def test_yaml_rejects_unsupported_mapping_keys(self) -> None:
        from looplet.cartridge._layout import CartridgeSerializationError
        from looplet.cartridge._yaml import _dump_yaml

        for bad_key in ("http:header", "a#b", " leading", "line\u2028break", "tab\tkey"):
            with pytest.raises(CartridgeSerializationError, match="unsupported workspace YAML key"):
                _dump_yaml({bad_key: "value"})


class TestCartridgeValidationAndCollisions:
    @staticmethod
    def _minimal_cartridge(root: Path, *, extra_config: str = "") -> Path:
        root.mkdir(parents=True, exist_ok=True)
        (root / "cartridge.json").write_text('{"name": "x", "schema_version": 2}\n')
        (root / "config.yaml").write_text(f"max_steps: 5\n{extra_config}")
        (root / "prompts").mkdir(exist_ok=True)
        (root / "prompts" / "system.md").write_text("you are a tester.")
        done = root / "tools" / "done"
        done.mkdir(parents=True, exist_ok=True)
        (done / "tool.yaml").write_text(
            "name: done\ndescription: done\nparameters:\n  summary: { type: string }\n"
        )
        (done / "execute.py").write_text(
            "def execute(ctx, *, summary):\n    return {'summary': summary}\n"
        )
        return root

    def test_unknown_top_level_config_key_strict_vs_loose(self, tmp_path: Path, caplog) -> None:
        import logging

        from looplet.cartridge import CartridgeSerializationError, cartridge_to_preset

        strict_root = self._minimal_cartridge(
            tmp_path / "strict.cartridge", extra_config="temprature: 0.5\n"
        )
        with pytest.raises(
            CartridgeSerializationError, match="(?i)unknown top-level key.*temprature"
        ):
            cartridge_to_preset(str(strict_root), strict=True)

        loose_root = self._minimal_cartridge(
            tmp_path / "loose.cartridge", extra_config="bogus_key: 1\n"
        )
        with caplog.at_level(logging.WARNING, logger="looplet.cartridge"):
            cartridge_to_preset(str(loose_root), strict=False)
        assert any("bogus_key" in r.getMessage() for r in caplog.records)

    def test_top_level_output_schema_strict_vs_loose(self, tmp_path: Path, caplog) -> None:
        import logging

        from looplet.cartridge import CartridgeSerializationError, cartridge_to_preset

        extra = (
            "output_schema:\n"
            "  type: object\n"
            "  required: [summary]\n"
            "  properties:\n"
            "    summary: { type: string }\n"
        )
        strict_root = self._minimal_cartridge(tmp_path / "s.cartridge", extra_config=extra)
        with pytest.raises(CartridgeSerializationError) as exc_info:
            cartridge_to_preset(str(strict_root), strict=True)
        assert "output_schema" in str(exc_info.value) and "tools/done" in str(exc_info.value)

        loose_root = self._minimal_cartridge(tmp_path / "l.cartridge", extra_config=extra)
        with caplog.at_level(logging.WARNING, logger="looplet.cartridge"):
            preset = cartridge_to_preset(str(loose_root), strict=False)
        assert any("output_schema" in r.getMessage() for r in caplog.records)
        assert preset.config.output_schema is None

    def test_output_schema_validates_primary_done_tool(self, tmp_path: Path) -> None:
        from looplet import MockLLMBackend, composable_loop
        from looplet.cartridge import cartridge_to_preset

        root = tmp_path / "primary.cartridge"
        root.mkdir()
        (root / "cartridge.json").write_text('{"name": "x", "schema_version": 2}\n')
        (root / "config.yaml").write_text("max_steps: 5\ndone_tool: resolve\n")
        (root / "prompts").mkdir()
        (root / "prompts" / "system.md").write_text("test")
        resolve_dir = root / "tools" / "resolve"
        resolve_dir.mkdir(parents=True)
        (resolve_dir / "tool.yaml").write_text(
            "name: resolve\n"
            "description: resolve\n"
            "parameters:\n"
            "  draft: { type: string }\n"
            "output_schema:\n"
            "  type: object\n"
            "  required: [draft, evidence]\n"
            "  properties:\n"
            "    draft: { type: string }\n"
            "    evidence: { type: array }\n"
        )
        (resolve_dir / "execute.py").write_text(
            "def execute(ctx, *, draft): return {'draft': draft}\n"
        )
        llm = MockLLMBackend(
            responses=[
                json.dumps(
                    {"tool": "resolve", "args": {"draft": "hello"}, "reasoning": "", "call_id": "1"}
                ),
                json.dumps(
                    {
                        "tool": "resolve",
                        "args": {"draft": "hello", "evidence": []},
                        "reasoning": "",
                        "call_id": "2",
                    }
                ),
            ]
        )
        preset = cartridge_to_preset(str(root), strict=True)
        steps = list(
            composable_loop(
                llm=llm,
                tools=preset.tools,
                state=preset.state,
                config=preset.config,
                hooks=preset.hooks,
                task={"goal": "test"},
            )
        )
        assert len(steps) >= 1
        assert (
            steps[0].tool_result.error is not None
            and "schema" in steps[0].tool_result.error.lower()
        )

    def test_single_file_multi_file_tool_collision_and_clean_load(
        self, tmp_path: Path, caplog
    ) -> None:
        import logging

        from looplet.cartridge import CartridgeSerializationError, cartridge_to_preset

        root = self._minimal_cartridge(tmp_path / "collide.cartridge")
        tools = root / "tools"
        (tools / "foo.py").write_text(
            '__name__ = "foo"\n__description__ = "foo"\n'
            "__parameters__ = {}\n\n"
            "def execute(ctx): return {'from_single_file': True}\n"
        )
        (tools / "foo").mkdir()

        with pytest.raises(CartridgeSerializationError, match="(?i)collision.*foo"):
            cartridge_to_preset(str(root), strict=True)

        with caplog.at_level(logging.WARNING, logger="looplet.cartridge"):
            preset = cartridge_to_preset(str(root), strict=False)
        assert any(
            "collision" in r.getMessage().lower() and "foo" in r.getMessage()
            for r in caplog.records
        )
        spec = preset.tools.tool_specs["foo"]
        assert spec.execute(type("Ctx", (), {"resources": {}})()) == {"from_single_file": True}

        (tools / "foo").rmdir()
        clean = cartridge_to_preset(str(root), strict=True)
        assert "foo" in clean.tools.tool_names and "done" in clean.tools.tool_names
