"""Smoke tests for runnable skill bundles."""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest

from looplet import (
    SkillRuntime,
    discover_skill_bundles,
    load_skill_bundle,
    run_skill_bundle,
    validate_skill_bundle,
)
from looplet.__main__ import main as cli_main
from looplet.bundles import _entrypoint_import_roots
from looplet.presets import AgentPreset
from looplet.testing import MockLLMBackend

pytestmark = pytest.mark.smoke

CODER_BUNDLE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "coder_skill_bundle"


class TestSkillBundles:
    @pytest.fixture(autouse=True)
    def existing_cli_workspace(self, tmp_path):
        (tmp_path / "workspace").mkdir()

    @pytest.mark.parametrize("entrypoint_kind", ["parent", "absolute", "symlink"])
    def test_rejects_outside_entrypoint_before_import(self, tmp_path, entrypoint_kind):
        bundle = tmp_path / "bundle"
        bundle.mkdir()
        marker = tmp_path / "unexpected-import"
        outside = tmp_path / "outside.py"
        outside.write_text(
            f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')\n",
            encoding="utf-8",
        )
        if entrypoint_kind == "symlink":
            entrypoint = bundle / "entrypoint.py"
            entrypoint.symlink_to(outside)
            entrypoint_name = entrypoint.name
        elif entrypoint_kind == "absolute":
            entrypoint_name = str(outside)
        else:
            entrypoint_name = "../outside.py"
        (bundle / "SKILL.md").write_text(
            "---\nname: boundary-test\ndescription: Entry point containment.\n"
            f"entrypoint: {entrypoint_name}\n---\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError):
            load_skill_bundle(bundle)

        assert not marker.exists()

    def test_cli_blueprint_redirects_authored_output_and_closes_resources(self, tmp_path, capsys):
        bundle = tmp_path / "noisy_bundle"
        bundle.mkdir()
        (bundle / "SKILL.md").write_text(
            "---\nname: noisy-blueprint\ndescription: Blueprint output regression.\n---\n"
        )
        (bundle / "looplet.py").write_text(
            "print('bundle import diagnostic')\n"
            "from looplet import AgentPreset, DefaultState, LoopConfig, tools_from\n"
            "class Resource:\n"
            "    def close(self):\n"
            "        print('resource cleanup diagnostic')\n"
            "def build(runtime):\n"
            "    print('bundle build diagnostic')\n"
            "    resource = Resource()\n"
            "    return AgentPreset(\n"
            "        config=LoopConfig(), state=DefaultState(), hooks=[],\n"
            "        tools=tools_from([], include_done=True),\n"
            "        resources={'session': resource}, owned_resources=[resource],\n"
            "    )\n"
        )

        assert cli_main(["blueprint", str(bundle), "--workspace", str(tmp_path)]) == 0

        output = capsys.readouterr()
        assert json.loads(output.out)["name"] == "noisy-blueprint"
        for phase in ("bundle import", "bundle build", "resource cleanup"):
            assert f"{phase} diagnostic" in output.err

    def test_cli_blueprint_declaration_mode_never_imports_authored_code(self, tmp_path, capsys):
        bundle = tmp_path / "declaration_bundle"
        bundle.mkdir()
        (bundle / "SKILL.md").write_text(
            "---\nname: declaration-blueprint\ndescription: Declaration regression.\n---\n"
        )
        (bundle / "looplet.py").write_text("raise AssertionError('authored code imported')\n")

        assert cli_main(["blueprint", str(bundle), "--declaration-only"]) == 0

        output = capsys.readouterr()
        payload = json.loads(output.out)
        assert payload["name"] == "declaration-blueprint"
        assert payload["metadata"]["inspection_mode"] == "declaration-only"
        assert payload["metadata"]["runtime_validated"] is False
        assert payload["metadata"]["runtime_required"] == [str(bundle / "looplet.py")]
        assert not output.err
        assert cli_main(["blueprint", str(bundle), "--instantiate"]) == 1
        assert "authored code imported" in capsys.readouterr().err

    @pytest.mark.parametrize("flag", ["--quiet", "--pretty", "--parent-trace"])
    def test_cli_rejects_cartridge_options_before_loading_bundle(
        self, tmp_path, monkeypatch, capsys, flag
    ):
        monkeypatch.setattr(
            "looplet.bundles.load_skill_bundle",
            lambda *_args: pytest.fail("unsupported options must fail before bundle loading"),
        )
        arguments = ["run-bundle", str(CODER_BUNDLE), "finish", "--workspace", str(tmp_path), flag]
        if flag == "--parent-trace":
            arguments.append(str(tmp_path / "parent"))

        assert cli_main(arguments) == 1
        assert f"{flag} is only for cartridges" in capsys.readouterr().err

    def test_cli_rejects_missing_workspace_before_loading_bundle(
        self, tmp_path, monkeypatch, capsys
    ):
        missing = tmp_path / "missing-workspace"
        monkeypatch.setattr(
            "looplet.bundles.load_skill_bundle",
            lambda *_args: pytest.fail("missing workspace must fail before bundle loading"),
        )
        assert cli_main(["run", str(CODER_BUNDLE), "finish", "--workspace", str(missing)]) == 1
        assert not missing.exists()
        assert "project root is not a directory" in capsys.readouterr().err

    @pytest.mark.parametrize("command", ["run", "run-bundle"])
    @pytest.mark.parametrize("require_completed", [False, True])
    def test_cli_bundle_json_reports_completion_and_preserves_stdin(
        self, tmp_path, monkeypatch, capsys, command, require_completed
    ):
        from types import ModuleType

        from looplet import DefaultState, LoopConfig, tools_from

        preset = AgentPreset(
            config=LoopConfig(max_steps=1, use_native_tools=False),
            hooks=[],
            tools=tools_from([], include_done=True),
            state=DefaultState(max_steps=1),
        )
        bundle = replace(
            load_skill_bundle(CODER_BUNDLE),
            build=lambda runtime: preset,
            module=ModuleType("build_only_bundle"),
        )
        monkeypatch.setattr("looplet.bundles.load_skill_bundle", lambda *_args: bundle)
        monkeypatch.setattr(sys, "stdin", io.StringIO("exact task\nsecond line\n"))
        assert (
            cli_main(
                [
                    command,
                    str(CODER_BUNDLE),
                    "-",
                    "--project-root",
                    str(tmp_path),
                    "--max-steps",
                    "1",
                    "--json",
                    *(["--require-completed"] if require_completed else []),
                    "--scripted-response",
                    '{"tool":"done","args":{"summary":"finished"}}',
                ]
            )
            == 0
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["completed"] is True
        assert payload["result"] == preset.state.steps[-1].tool_result.data
        assert payload["result"]["summary"] == "finished"
        trajectory = json.loads((Path(payload["trace_dir"]) / "trajectory.json").read_text())
        assert trajectory["task"] == {"description": "exact task\nsecond line\n"}

    @pytest.mark.parametrize("policy", [None, "--require-completed", "--allow-incomplete"])
    @pytest.mark.parametrize("json_output", [False, True])
    def test_cli_bundle_reports_budget_stop_without_trace(
        self, tmp_path, monkeypatch, capsys, policy, json_output
    ):
        from types import ModuleType

        from looplet import DefaultState, LoopConfig, tool, tools_from

        @tool
        def work() -> dict:
            return {"ok": True}

        preset = AgentPreset(
            config=LoopConfig(max_steps=1, use_native_tools=False),
            hooks=[],
            tools=tools_from([work], include_done=True),
            state=DefaultState(max_steps=1),
        )
        bundle = replace(
            load_skill_bundle(CODER_BUNDLE),
            build=lambda runtime: preset,
            module=ModuleType("build_only_bundle"),
        )
        if policy != "--allow-incomplete":
            bundle.module.run = lambda **kwargs: pytest.fail("completion requires observed state")
        monkeypatch.setattr("looplet.bundles.load_skill_bundle", lambda *_args: bundle)
        assert cli_main(
            [
                "run-bundle",
                str(CODER_BUNDLE),
                "finish",
                "--workspace",
                str(tmp_path),
                "--max-steps",
                "1",
                *(["--json"] if json_output else []),
                *([policy] if policy is not None else []),
                "--no-trace",
                "--scripted-response",
                '{"tool":"work","args":{}}',
            ]
        ) == int(policy != "--allow-incomplete")
        output = capsys.readouterr().out
        if json_output:
            payload = json.loads(output)
            assert payload["completed"] is False
            assert payload["termination_reason"] == "budget_exhausted"
            assert payload["trace_dir"] is None
            assert payload["result"] is None
        else:
            assert "stopped (budget_exhausted)" in output

    @pytest.mark.parametrize(
        "task, options, message",
        [
            ("-", [], "task read from stdin is empty"),
            ("finish", ["--max-steps", "0"], "--max-steps must be positive"),
            ("finish", ["--max-steps", "-1"], "--max-steps must be positive"),
        ],
    )
    def test_cli_rejects_invalid_inputs_before_bundle_import(
        self, tmp_path, monkeypatch, capsys, task, options, message
    ):
        monkeypatch.setattr(sys, "stdin", io.StringIO(" \n"))
        monkeypatch.setattr(
            "looplet.bundles.load_skill_bundle",
            lambda *_args: pytest.fail("invalid inputs must fail before bundle import"),
        )
        assert (
            cli_main(["run", str(CODER_BUNDLE), task, "--project-root", str(tmp_path), *options])
            == 1
        )
        assert message in capsys.readouterr().err

    def test_cli_json_uses_shipped_coder_build_instead_of_custom_runner(self, tmp_path, capsys):
        assert (
            cli_main(
                [
                    "run",
                    str(CODER_BUNDLE),
                    "Inspect only",
                    "--project-root",
                    str(tmp_path),
                    "--max-steps",
                    "1",
                    "--no-tests",
                    "--json",
                    "--no-trace",
                    "--scripted-response",
                    '{"tool":"done","args":{"summary":"inspected"}}',
                ]
            )
            == 0
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["completed"] is True
        assert payload["steps"] == 1
        assert payload["result"]["summary"] == "inspected"

    def test_cli_json_redirects_authored_output_to_stderr(self, tmp_path, capsys):
        bundle = tmp_path / "noisy-bundle"
        bundle.mkdir()
        (bundle / "SKILL.md").write_text(
            "---\nname: noisy\ndescription: Noisy bundle.\nentrypoint: looplet.py\n---\n"
        )
        (bundle / "looplet.py").write_text(
            "from looplet import AgentPreset, DefaultState, LoopConfig, tool, tools_from\n"
            "print('import diagnostic')\n"
            "class VerboseHook:\n"
            "    def check_done(self, state, session_log, context, step_num):\n"
            "        print('hook diagnostic')\n"
            "class Resource:\n"
            "    def close(self):\n"
            "        print('cleanup diagnostic')\n"
            "@tool\n"
            "def finish(*, summary: str) -> dict:\n"
            "    print('tool diagnostic')\n"
            "    return {'summary': summary}\n"
            "def build(runtime):\n"
            "    print('build diagnostic')\n"
            "    resource = Resource()\n"
            "    return AgentPreset(\n"
            "        config=LoopConfig(max_steps=runtime.max_steps, done_tool='finish', "
            "use_native_tools=False),\n"
            "        hooks=[VerboseHook()], tools=tools_from([finish]),\n"
            "        state=DefaultState(max_steps=runtime.max_steps),\n"
            "        resources={'session': resource}, owned_resources=[resource],\n"
            "    )\n"
        )

        assert (
            cli_main(
                [
                    "run",
                    str(bundle),
                    "finish",
                    "--project-root",
                    str(tmp_path),
                    "--max-steps",
                    "1",
                    "--json",
                    "--no-trace",
                    "--scripted-response",
                    '{"tool":"finish","args":{"summary":"finished"}}',
                ]
            )
            == 0
        )

        output = capsys.readouterr()
        payload = json.loads(output.out)
        assert payload["completed"] is True
        assert payload["result"] == {"summary": "finished"}
        for phase in ("import", "build", "hook", "tool", "cleanup"):
            assert f"{phase} diagnostic" in output.err

    def test_cli_json_does_not_publish_rejected_completion(self, tmp_path, monkeypatch, capsys):
        from types import ModuleType

        from looplet import Block, DefaultState, LoopConfig, tools_from

        class RejectCompletion:
            def check_done(self, state, session_log, context, step_num):
                return Block("Completion deliberately rejected")

        preset = AgentPreset(
            config=LoopConfig(max_steps=1, use_native_tools=False),
            hooks=[RejectCompletion()],
            tools=tools_from([], include_done=True),
            state=DefaultState(max_steps=1),
        )
        bundle = replace(
            load_skill_bundle(CODER_BUNDLE),
            build=lambda runtime: preset,
            module=ModuleType("rejected_completion_bundle"),
        )
        monkeypatch.setattr("looplet.bundles.load_skill_bundle", lambda *_args: bundle)
        assert (
            cli_main(
                [
                    "run",
                    str(CODER_BUNDLE),
                    "finish",
                    "--workspace",
                    str(tmp_path),
                    "--max-steps",
                    "1",
                    "--json",
                    "--no-trace",
                    "--scripted-response",
                    '{"tool":"done","args":{"summary":"not accepted"}}',
                ]
            )
            == 1
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["completed"] is False
        assert payload["result"] is None

    @pytest.mark.parametrize("json_output", [False, True])
    def test_generic_bundle_propagates_fatal_status(
        self, tmp_path, monkeypatch, capsys, json_output
    ):
        from types import ModuleType

        from looplet import DefaultState, LoopConfig, tools_from

        class FailingBackend:
            def generate(self, prompt, **kwargs):
                raise RuntimeError("provider unavailable")

        preset = AgentPreset(
            config=LoopConfig(max_steps=1, use_native_tools=False),
            hooks=[],
            tools=tools_from([], include_done=True),
            state=DefaultState(max_steps=1),
        )
        bundle = replace(
            load_skill_bundle(CODER_BUNDLE),
            build=lambda runtime: preset,
            module=ModuleType("failed_bundle"),
        )
        monkeypatch.setattr("looplet.bundles.load_skill_bundle", lambda *_args: bundle)
        monkeypatch.setattr("looplet.backends.make_backend", FailingBackend)
        options = ["--json"] if json_output else []
        assert (
            cli_main(
                [
                    "run",
                    str(CODER_BUNDLE),
                    "finish",
                    "--project-root",
                    str(tmp_path),
                    "--max-steps",
                    "1",
                    "--no-trace",
                    *options,
                ]
            )
            == 1
        )
        output = capsys.readouterr().out
        if json_output:
            payload = json.loads(output)
            assert payload["completed"] is False
            assert payload["termination_reason"] == "llm_error"
            assert payload["result"] is None
        else:
            assert "failed (llm_error)" in output

    def test_legacy_runner_interruption_closes_validation_preset(self, tmp_path, monkeypatch):
        from types import ModuleType

        from looplet import DefaultState, LoopConfig, tools_from

        preset = AgentPreset(
            config=LoopConfig(max_steps=1, use_native_tools=False),
            hooks=[],
            tools=tools_from([], include_done=True),
            state=DefaultState(max_steps=1),
        )
        module = ModuleType("interrupted_bundle")

        def interrupt(**kwargs):
            raise KeyboardInterrupt

        module.run = interrupt
        bundle = replace(
            load_skill_bundle(CODER_BUNDLE), build=lambda runtime: preset, module=module
        )
        closed = []
        original_close = AgentPreset.close

        def close(target):
            closed.append(target)
            original_close(target)

        monkeypatch.setattr("looplet.bundles.load_skill_bundle", lambda *_args: bundle)
        monkeypatch.setattr(AgentPreset, "close", close)
        with pytest.raises(KeyboardInterrupt):
            cli_main(
                [
                    "run",
                    "--allow-incomplete",
                    str(CODER_BUNDLE),
                    "finish",
                    "--workspace",
                    str(tmp_path),
                    "--max-steps",
                    "1",
                    "--no-trace",
                ]
            )
        assert closed == [preset]

    def test_bundle_uses_preset_claim_gateway_extra_hooks_and_return_trace(self, tmp_path):
        from types import SimpleNamespace

        from looplet import DefaultState, LoopConfig, tools_from

        trace = {"bundle": "trace"}
        envelopes = []
        backends = []
        hook = SimpleNamespace(
            set_run_envelope=envelopes.append, pre_prompt=lambda *args, **kwargs: None
        )
        gateway = SimpleNamespace(
            set_run_envelope=lambda envelope: None, set_backend=backends.append, close=lambda: None
        )
        preset = AgentPreset(
            tools=tools_from([], include_done=True),
            hooks=[],
            config=LoopConfig(
                max_steps=1, use_native_tools=False, build_trace=lambda **kwargs: trace
            ),
            state=DefaultState(max_steps=1),
            model_gateway=gateway,
        )
        llm = MockLLMBackend(responses=['{"tool":"done","args":{},"reasoning":"finish"}'])
        iterator = run_skill_bundle(
            CODER_BUNDLE,
            llm=llm,
            task="finish",
            preset=preset,
            extra_hooks=[hook],
            provenance=False,
            runtime=SkillRuntime(workspace=tmp_path, max_steps=1),
        )
        assert preset.run_claimed
        assert backends == [llm]
        assert envelopes == [preset.config.run_envelope]
        assert next(iterator).tool_call.tool == "done"
        with pytest.raises(StopIteration) as finished:
            next(iterator)
        assert finished.value.value is trace
        with pytest.raises(RuntimeError):
            run_skill_bundle(CODER_BUNDLE, llm=llm, task="again", preset=preset, provenance=False)
        preset.close()

    @pytest.mark.parametrize("owned", [False, True])
    def test_unstarted_bundle_close_preserves_resource_ownership(self, tmp_path, owned):
        from types import SimpleNamespace

        from looplet import DefaultState, LoopConfig, tools_from

        closed = []
        resource = SimpleNamespace(close=lambda: closed.append(True))
        preset = AgentPreset(
            tools=tools_from([], include_done=True),
            hooks=[],
            config=LoopConfig(max_steps=1, use_native_tools=False),
            state=DefaultState(max_steps=1),
            resources={"shared": resource},
            owned_resources=[resource],
        )
        bundle = replace(load_skill_bundle(CODER_BUNDLE), build=lambda runtime: preset)
        iterator = run_skill_bundle(
            bundle,
            llm=MockLLMBackend([]),
            task="unused",
            preset=None if owned else preset,
            provenance=False,
            runtime=SkillRuntime(workspace=tmp_path, max_steps=1),
        )
        iterator.close()
        iterator.close()
        assert closed == ([True] if owned else [])
        assert not preset.run_claimed
        if not owned:
            preset.close()
            assert closed == [True]

    @pytest.mark.parametrize("owned", [False, True])
    def test_bundle_setup_failure_releases_claim_and_keeps_caller_ownership(self, tmp_path, owned):
        from types import SimpleNamespace

        from looplet import DefaultState, LoopConfig, tools_from

        closed = []
        resource = SimpleNamespace(close=lambda: closed.append(True))
        preset = AgentPreset(
            tools=tools_from([], include_done=True),
            hooks=[],
            config=LoopConfig(max_steps=1, use_native_tools=False),
            state=DefaultState(max_steps=1),
            resources={"shared": resource},
            owned_resources=[resource],
        )
        bundle = replace(load_skill_bundle(CODER_BUNDLE), build=lambda runtime: preset)

        def fail(envelope):
            raise RuntimeError("binding failed")

        hook = SimpleNamespace(set_run_envelope=fail)
        with pytest.raises(RuntimeError, match="binding failed"):
            run_skill_bundle(
                bundle,
                llm=MockLLMBackend([]),
                task="unused",
                preset=None if owned else preset,
                extra_hooks=[hook],
                provenance=False,
                runtime=SkillRuntime(workspace=tmp_path, max_steps=1),
            )
        assert not preset.run_claimed
        assert closed == ([True] if owned else [])
        preset.close()
        assert closed == [True]

    @pytest.mark.parametrize("owned", [False, True])
    def test_bundle_trace_failure_still_flushes_and_closes_only_owned_preset(self, tmp_path, owned):
        from types import SimpleNamespace

        from looplet import DefaultState, LoopConfig, tools_from

        closed = []
        resource = SimpleNamespace(close=lambda: closed.append(True))

        def fail_trace(**kwargs):
            raise RuntimeError("trace failed")

        preset = AgentPreset(
            tools=tools_from([], include_done=True),
            hooks=[],
            config=LoopConfig(max_steps=1, use_native_tools=False, build_trace=fail_trace),
            state=DefaultState(max_steps=1),
            resources={"shared": resource},
            owned_resources=[resource],
        )
        bundle = replace(load_skill_bundle(CODER_BUNDLE), build=lambda runtime: preset)
        trace_dir = tmp_path / "trace"
        iterator = run_skill_bundle(
            bundle,
            llm=MockLLMBackend(['{"tool":"done","args":{},"reasoning":"finish"}']),
            task="finish",
            preset=None if owned else preset,
            trace_dir=trace_dir,
            runtime=SkillRuntime(workspace=tmp_path, max_steps=1),
        )
        with pytest.raises(RuntimeError, match="trace failed"):
            list(iterator)
        assert (trace_dir / "manifest.jsonl").is_file()
        assert closed == ([True] if owned else [])
        preset.close()
        assert closed == [True]

    def test_imports_from_top_level(self):
        from looplet import BundleCard, BundleValidation, SkillBundle  # noqa: F401

    def test_loads_coder_bundle_card(self):
        bundle = load_skill_bundle(CODER_BUNDLE)

        assert bundle.skill.name == "coder"
        assert bundle.card.name == "coder"
        assert "coding" in bundle.card.tags

    def test_discovers_runnable_bundle_cards_without_importing_entrypoints(self, tmp_path):
        root = tmp_path / "skills"
        runnable = root / "runnable"
        runnable.mkdir(parents=True)
        (runnable / "SKILL.md").write_text(
            "---\n"
            "name: runnable\n"
            "description: Runnable bundle.\n"
            "tags: [demo]\n"
            "entrypoint: looplet.py\n"
            "---\n"
            "# Runnable\n",
            encoding="utf-8",
        )
        (runnable / "looplet.py").write_text(
            "raise RuntimeError('discovery must not import this file')\n",
            encoding="utf-8",
        )
        instruction_only = root / "instruction-only"
        instruction_only.mkdir()
        (instruction_only / "SKILL.md").write_text(
            "---\nname: docs\ndescription: Instruction-only skill.\n---\n# Docs\n",
            encoding="utf-8",
        )

        cards = discover_skill_bundles(root)

        assert [card.name for card in cards] == ["runnable"]
        assert cards[0].path == str(runnable.resolve())
        assert cards[0].entrypoint == "looplet.py"
        assert cards[0].tags == ["demo"]
        assert cards[0].ok
        assert cards[0].errors == []

    def test_discovery_can_report_invalid_bundle_cards(self, tmp_path):
        root = tmp_path / "skills"
        broken = root / "broken"
        broken.mkdir(parents=True)
        (broken / "SKILL.md").write_text(
            "---\n"
            "name: broken\n"
            "description: Broken bundle.\n"
            "entrypoint: missing.py\n"
            "---\n"
            "# Broken\n",
            encoding="utf-8",
        )

        assert discover_skill_bundles(root) == []
        cards = discover_skill_bundles(root, include_invalid=True)

        assert [card.name for card in cards] == ["broken"]
        assert not cards[0].ok
        assert "entrypoint not found: missing.py" in cards[0].errors

    def test_discover_duplicate_names_raises_by_default(self, tmp_path):
        """Back-compat: ``on_duplicate='raise'`` is the default."""
        for sub in ("a", "b"):
            d = tmp_path / sub / "demo"
            d.mkdir(parents=True)
            (d / "SKILL.md").write_text(
                "---\nname: demo\ndescription: Demo.\nentrypoint: looplet.py\n---\n# Demo\n",
                encoding="utf-8",
            )
            (d / "looplet.py").write_text("# entrypoint\n", encoding="utf-8")

        with pytest.raises(ValueError, match="Duplicate bundle name 'demo'"):
            discover_skill_bundles(tmp_path)

    def test_discover_on_duplicate_first_wins_drops_collisions(self, tmp_path):
        """``on_duplicate='first_wins'`` keeps the first card and silently
        drops subsequent duplicates instead of raising."""
        for sub in ("a", "b", "c"):
            d = tmp_path / sub / "demo"
            d.mkdir(parents=True)
            (d / "SKILL.md").write_text(
                "---\nname: demo\ndescription: Demo.\nentrypoint: looplet.py\n---\n# Demo\n",
                encoding="utf-8",
            )
            (d / "looplet.py").write_text("# entrypoint\n", encoding="utf-8")

        cards = discover_skill_bundles(tmp_path, on_duplicate="first_wins")
        assert [c.name for c in cards] == ["demo"]

    def test_discover_on_duplicate_warn_emits_log(self, tmp_path, caplog):
        """``on_duplicate='warn'`` logs each collision but still returns
        the first card so the CLI can keep listing the rest."""
        import logging

        for sub in ("a", "b"):
            d = tmp_path / sub / "demo"
            d.mkdir(parents=True)
            (d / "SKILL.md").write_text(
                "---\nname: demo\ndescription: Demo.\nentrypoint: looplet.py\n---\n# Demo\n",
                encoding="utf-8",
            )
            (d / "looplet.py").write_text("# entrypoint\n", encoding="utf-8")

        with caplog.at_level(logging.WARNING, logger="looplet.bundles"):
            cards = discover_skill_bundles(tmp_path, on_duplicate="warn")

        assert [c.name for c in cards] == ["demo"]
        assert any("duplicate bundle name" in r.message for r in caplog.records)

    def test_discover_on_duplicate_invalid_value_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="on_duplicate must be"):
            discover_skill_bundles(tmp_path, on_duplicate="bogus")

    def test_cli_lists_discovered_bundles_as_json(self, tmp_path, capsys):
        bundle_root = tmp_path / "skills" / "demo"
        bundle_root.mkdir(parents=True)
        (bundle_root / "SKILL.md").write_text(
            "---\nname: demo\ndescription: Demo bundle.\nentrypoint: looplet.py\n---\n# Demo\n",
            encoding="utf-8",
        )
        (bundle_root / "looplet.py").write_text("# entrypoint\n", encoding="utf-8")

        rc = cli_main(["list-bundles", str(tmp_path / "skills"), "--json"])

        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload == [
            {
                "name": "demo",
                "description": "Demo bundle.",
                "path": str(bundle_root.resolve()),
                "entrypoint": "looplet.py",
                "tags": [],
                "metadata": {
                    "name": "demo",
                    "description": "Demo bundle.",
                    "entrypoint": "looplet.py",
                },
                "ok": True,
                "errors": [],
            }
        ]

    def test_bundle_entrypoint_can_import_project_local_helpers_from_external_cwd(
        self,
        tmp_path,
        monkeypatch,
    ):
        project = tmp_path / "project"
        bundle_root = project / "nested" / "skill"
        bundle_root.mkdir(parents=True)
        (project / "pyproject.toml").write_text("[project]\nname = 'demo'\n", encoding="utf-8")
        (project / "helper.py").write_text(
            "from looplet.presets import AgentPreset\n"
            "from looplet import DefaultState, LoopConfig, tools_from\n"
            "def build_preset():\n"
            "    return AgentPreset(\n"
            "        tools=tools_from([], include_done=True),\n"
            "        hooks=[],\n"
            "        config=LoopConfig(max_steps=3),\n"
            "        state=DefaultState(max_steps=3),\n"
            "    )\n",
            encoding="utf-8",
        )
        (bundle_root / "SKILL.md").write_text(
            "---\nname: demo\ndescription: Demo bundle.\nentrypoint: looplet.py\n---\n# Demo\n",
            encoding="utf-8",
        )
        (bundle_root / "looplet.py").write_text(
            "from helper import build_preset\ndef build(runtime):\n    return build_preset()\n",
            encoding="utf-8",
        )
        external = tmp_path / "external"
        external.mkdir()
        monkeypatch.chdir(external)

        result = validate_skill_bundle(bundle_root)

        assert result.ok, result.errors

    def test_bundle_entrypoint_directory_precedes_project_root_imports(self, tmp_path):
        project = tmp_path / "project"
        bundle_root = project / "skill"
        bundle_root.mkdir(parents=True)
        (project / "pyproject.toml").write_text("[project]\nname = 'demo'\n", encoding="utf-8")
        (project / "helper.py").write_text("VALUE = 'project'\n", encoding="utf-8")
        (bundle_root / "helper.py").write_text("VALUE = 'bundle'\n", encoding="utf-8")
        (bundle_root / "SKILL.md").write_text(
            "---\nname: import-order\ndescription: Import order bundle.\nentrypoint: looplet.py\n---\n# Order\n",
            encoding="utf-8",
        )
        (bundle_root / "looplet.py").write_text(
            "from helper import VALUE\n"
            "from looplet import DefaultState, LoopConfig, tools_from\n"
            "from looplet.presets import AgentPreset\n"
            "def loaded_value():\n"
            "    return VALUE\n"
            "def build(runtime):\n"
            "    return AgentPreset(\n"
            "        tools=tools_from([], include_done=True),\n"
            "        hooks=[],\n"
            "        config=LoopConfig(max_steps=1),\n"
            "        state=DefaultState(max_steps=1),\n"
            "    )\n",
            encoding="utf-8",
        )

        loaded = load_skill_bundle(bundle_root)

        assert loaded.module.loaded_value() == "bundle"

    def test_bundle_entrypoint_project_local_imports_are_isolated(self, tmp_path):
        loaded_values = []
        for name, value in (("one", "FIRST"), ("two", "SECOND")):
            project = tmp_path / name
            bundle_root = project / "skill"
            bundle_root.mkdir(parents=True)
            (project / "pyproject.toml").write_text(
                f"[project]\nname = '{name}'\n",
                encoding="utf-8",
            )
            (project / "helper.py").write_text(f"VALUE = '{value}'\n", encoding="utf-8")
            (bundle_root / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: {name} bundle.\nentrypoint: looplet.py\n---\n# {name}\n",
                encoding="utf-8",
            )
            (bundle_root / "looplet.py").write_text(
                "from helper import VALUE\n"
                "from looplet import DefaultState, LoopConfig, tools_from\n"
                "from looplet.presets import AgentPreset\n"
                "def build(runtime):\n"
                "    return AgentPreset(\n"
                "        tools=tools_from([], include_done=True),\n"
                "        hooks=[],\n"
                "        config=LoopConfig(max_steps=1),\n"
                "        state=DefaultState(max_steps=1),\n"
                "    )\n"
                "def loaded_value():\n"
                "    return VALUE\n",
                encoding="utf-8",
            )

            loaded_values.append(load_skill_bundle(bundle_root).module.loaded_value())

        assert loaded_values == ["FIRST", "SECOND"]

    def test_bundle_import_roots_do_not_accumulate_after_context_exit(self, tmp_path):
        from looplet.bundles import _BUNDLE_IMPORT_ROOTS

        for index in range(40):
            bundle_root = tmp_path / f"bundle-{index}" / "skill"
            bundle_root.mkdir(parents=True)
            (bundle_root / "SKILL.md").write_text(
                f"---\nname: bundle-{index}\ndescription: Bundle.\nentrypoint: looplet.py\n---\n# Bundle\n",
                encoding="utf-8",
            )
            (bundle_root / "looplet.py").write_text(
                "from looplet import DefaultState, LoopConfig, tools_from\n"
                "from looplet.presets import AgentPreset\n"
                "def build(runtime):\n"
                "    return AgentPreset(tools=tools_from([], include_done=True), hooks=[], "
                "config=LoopConfig(max_steps=1), state=DefaultState(max_steps=1))\n",
                encoding="utf-8",
            )
            load_skill_bundle(bundle_root)

        assert not _BUNDLE_IMPORT_ROOTS

    def test_bundle_import_context_keeps_protected_modules_loaded(self, tmp_path):
        project = tmp_path / "project"
        bundle_root = project / "skill"
        bundle_root.mkdir(parents=True)
        (project / "pyproject.toml").write_text("[project]\nname = 'demo'\n", encoding="utf-8")
        (project / "pytest.py").write_text("VALUE = 'local pytest'\n", encoding="utf-8")
        (bundle_root / "SKILL.md").write_text(
            "---\nname: demo\ndescription: Demo bundle.\nentrypoint: looplet.py\n---\n# Demo\n",
            encoding="utf-8",
        )
        (bundle_root / "looplet.py").write_text(
            "from looplet import DefaultState, LoopConfig, tools_from\n"
            "from looplet.presets import AgentPreset\n"
            "def build(runtime):\n"
            "    return AgentPreset(\n"
            "        tools=tools_from([], include_done=True),\n"
            "        hooks=[],\n"
            "        config=LoopConfig(max_steps=1),\n"
            "        state=DefaultState(max_steps=1),\n"
            "    )\n",
            encoding="utf-8",
        )
        loaded_pytest = sys.modules["pytest"]

        result = validate_skill_bundle(bundle_root)

        assert result.ok, result.errors
        assert sys.modules["pytest"] is loaded_pytest

    def test_bundle_import_context_preserves_lazily_imported_looplet_modules(self):
        import looplet
        from looplet.bundles import _bundle_import_context

        repo_root = Path(__file__).resolve().parents[1]
        saved_mod = sys.modules.pop("looplet.eval_diff", None)
        has_attr = "eval_diff" in looplet.__dict__
        saved_attr = looplet.__dict__.pop("eval_diff", None)
        try:
            with _bundle_import_context((repo_root,)):
                import looplet.eval_diff as eval_diff

                loaded = sys.modules["looplet.eval_diff"]
                assert loaded is eval_diff
            assert sys.modules.get("looplet.eval_diff") is loaded
        finally:
            sys.modules.pop("looplet.eval_diff", None)
            looplet.__dict__.pop("eval_diff", None)
            if saved_mod is not None:
                sys.modules["looplet.eval_diff"] = saved_mod
            if has_attr:
                looplet.__dict__["eval_diff"] = saved_attr

    def test_bundle_local_examples_package_can_shadow_loaded_examples(self, tmp_path):
        # Force the coder bundle to register its sibling modules under
        # ``examples.coder.*`` so we can verify the new bundle's load
        # does not disturb them.
        from tests.fixtures.coder_skill_bundle import _compat as coder  # noqa: F401

        original_tools_module = sys.modules["examples.coder.tools"]
        project = tmp_path / "project"
        bundle_root = project / "skill"
        examples_pkg = project / "examples"
        bundle_root.mkdir(parents=True)
        examples_pkg.mkdir()
        (project / "pyproject.toml").write_text("[project]\nname = 'demo'\n", encoding="utf-8")
        (examples_pkg / "helper.py").write_text("VALUE = 'local examples'\n", encoding="utf-8")
        (bundle_root / "SKILL.md").write_text(
            "---\nname: examples-shadow\ndescription: Examples shadow bundle.\nentrypoint: looplet.py\n---\n# Shadow\n",
            encoding="utf-8",
        )
        (bundle_root / "looplet.py").write_text(
            "from examples.helper import VALUE\n"
            "from looplet import DefaultState, LoopConfig, tools_from\n"
            "from looplet.presets import AgentPreset\n"
            "def loaded_value():\n"
            "    return VALUE\n"
            "def build(runtime):\n"
            "    return AgentPreset(\n"
            "        tools=tools_from([], include_done=True),\n"
            "        hooks=[],\n"
            "        config=LoopConfig(max_steps=1),\n"
            "        state=DefaultState(max_steps=1),\n"
            "    )\n",
            encoding="utf-8",
        )

        loaded = load_skill_bundle(bundle_root)

        assert loaded.module.loaded_value() == "local examples"
        assert "examples.helper" not in sys.modules
        assert sys.modules["examples.coder.tools"] is original_tools_module
        from tests.fixtures.coder_skill_bundle import _compat as restored_coder

        assert restored_coder is coder

    def test_bundle_import_context_rechecks_new_project_modules(self, tmp_path, monkeypatch):
        from looplet.bundles import _bundle_import_context

        bundle_root = tmp_path / "bundle"
        bundle_root.mkdir()
        module_name = "bundle_scope_fixture"
        original_module = ModuleType(module_name)
        original_module.__file__ = str(tmp_path / "external" / f"{module_name}.py")
        monkeypatch.setitem(sys.modules, module_name, original_module)

        with _bundle_import_context((bundle_root,)):
            assert import_module(module_name) is original_module

        local_module = bundle_root / f"{module_name}.py"
        local_module.write_text("FROM_BUNDLE = True\n", encoding="utf-8")
        with _bundle_import_context((bundle_root,)):
            loaded = import_module(module_name)
            assert loaded is not original_module
            assert loaded.__file__ == str(local_module)

        assert sys.modules[module_name] is original_module

    def test_standalone_bundle_import_roots_only_include_bundle_root(self, tmp_path):
        first_bundle = tmp_path / "first"
        first_bundle.mkdir()
        (first_bundle / "SKILL.md").write_text(
            "---\nname: first\ndescription: First bundle.\nentrypoint: looplet.py\n---\n# First\n",
            encoding="utf-8",
        )
        (first_bundle / "looplet.py").write_text(
            "from looplet import DefaultState, LoopConfig, tools_from\n"
            "from looplet.presets import AgentPreset\n"
            "def build(runtime):\n"
            "    return AgentPreset(\n"
            "        tools=tools_from([], include_done=True),\n"
            "        hooks=[],\n"
            "        config=LoopConfig(max_steps=1),\n"
            "        state=DefaultState(max_steps=1),\n"
            "    )\n",
            encoding="utf-8",
        )
        marked_project = tmp_path / "marked"
        second_bundle = marked_project / "skill"
        second_bundle.mkdir(parents=True)
        (marked_project / "pyproject.toml").write_text(
            "[project]\nname = 'marked'\n",
            encoding="utf-8",
        )
        (second_bundle / "SKILL.md").write_text(
            "---\nname: second\ndescription: Second bundle.\nentrypoint: looplet.py\n---\n# Second\n",
            encoding="utf-8",
        )
        (second_bundle / "looplet.py").write_text(
            "from looplet import DefaultState, LoopConfig, tools_from\n"
            "from looplet.presets import AgentPreset\n"
            "def build(runtime):\n"
            "    return AgentPreset(\n"
            "        tools=tools_from([], include_done=True),\n"
            "        hooks=[],\n"
            "        config=LoopConfig(max_steps=1),\n"
            "        state=DefaultState(max_steps=1),\n"
            "    )\n",
            encoding="utf-8",
        )

        first = load_skill_bundle(first_bundle)
        second = load_skill_bundle(second_bundle)

        assert first.import_roots == (first_bundle.resolve(),)
        assert second.import_roots == (second_bundle.resolve(), marked_project.resolve())
        assert second.skill.name == "second"
        assert os.path is not None

    def test_deep_bundle_import_roots_reach_project_marker(self, tmp_path):
        project = tmp_path / "project"
        bundle_root = project / "a" / "b" / "c" / "d" / "e" / "skill"
        bundle_root.mkdir(parents=True)
        (project / "pyproject.toml").write_text("[project]\nname = 'deep'\n", encoding="utf-8")
        (project / "helper.py").write_text(
            "from looplet import DefaultState, LoopConfig, tools_from\n"
            "from looplet.presets import AgentPreset\n"
            "def build_preset(runtime):\n"
            "    return AgentPreset(\n"
            "        tools=tools_from([], include_done=True),\n"
            "        hooks=[],\n"
            "        config=LoopConfig(max_steps=runtime.max_steps),\n"
            "        state=DefaultState(max_steps=runtime.max_steps),\n"
            "    )\n",
            encoding="utf-8",
        )
        (bundle_root / "SKILL.md").write_text(
            "---\nname: deep\ndescription: Deep bundle.\nentrypoint: looplet.py\n---\n# Deep\n",
            encoding="utf-8",
        )
        (bundle_root / "looplet.py").write_text(
            "from helper import build_preset\ndef build(runtime):\n    return build_preset(runtime)\n",
            encoding="utf-8",
        )

        bundle = load_skill_bundle(bundle_root)
        result = validate_skill_bundle(bundle, SkillRuntime(max_steps=3))

        assert result.ok, result.errors
        assert bundle.import_roots[0] == bundle_root.resolve()
        assert bundle.import_roots[-1] == project.resolve()
        assert tmp_path.resolve() not in bundle.import_roots

    def test_entrypoint_import_roots_do_not_include_temp_parent_without_marker(self, tmp_path):
        bundle_root = tmp_path / "standalone" / "skill"
        bundle_root.mkdir(parents=True)
        entrypoint = bundle_root / "looplet.py"
        entrypoint.write_text("", encoding="utf-8")

        assert _entrypoint_import_roots(entrypoint) == [bundle_root.resolve()]

    def test_bundle_local_stdlib_name_does_not_replace_loaded_stdlib(self, tmp_path):
        bundle_root = tmp_path / "stdlib_shadow_bundle"
        bundle_root.mkdir()
        (bundle_root / "os.py").write_text("VALUE = 'local os'\n", encoding="utf-8")
        (bundle_root / "SKILL.md").write_text(
            "---\nname: stdlib-shadow\ndescription: Stdlib shadow bundle.\nentrypoint: looplet.py\n---\n# Shadow\n",
            encoding="utf-8",
        )
        (bundle_root / "looplet.py").write_text(
            "import os\n"
            "from looplet import DefaultState, LoopConfig, tools_from\n"
            "from looplet.presets import AgentPreset\n"
            "def os_path_name():\n"
            "    return os.path.__name__\n"
            "def build(runtime):\n"
            "    return AgentPreset(\n"
            "        tools=tools_from([], include_done=True),\n"
            "        hooks=[],\n"
            "        config=LoopConfig(max_steps=1),\n"
            "        state=DefaultState(max_steps=1),\n"
            "    )\n",
            encoding="utf-8",
        )

        loaded = load_skill_bundle(bundle_root)

        assert loaded.module.os_path_name() == os.path.__name__
        assert os.path is not None

    def test_bundle_local_unloaded_stdlib_name_does_not_shadow_stdlib(self, tmp_path):
        sys.modules.pop("mailbox", None)
        bundle_root = tmp_path / "unloaded_stdlib_shadow_bundle"
        bundle_root.mkdir()
        local_mailbox = bundle_root / "mailbox.py"
        local_mailbox.write_text("VALUE = 'local mailbox'\n", encoding="utf-8")
        (bundle_root / "SKILL.md").write_text(
            "---\nname: unloaded-stdlib-shadow\ndescription: Unloaded stdlib shadow bundle.\nentrypoint: looplet.py\n---\n# Shadow\n",
            encoding="utf-8",
        )
        (bundle_root / "looplet.py").write_text(
            "import mailbox\n"
            "from pathlib import Path\n"
            "from looplet import DefaultState, LoopConfig, tools_from\n"
            "from looplet.presets import AgentPreset\n"
            "def mailbox_path():\n"
            "    return Path(mailbox.__file__).resolve()\n"
            "def mailbox_value():\n"
            "    return getattr(mailbox, 'VALUE', None)\n"
            "def build(runtime):\n"
            "    return AgentPreset(\n"
            "        tools=tools_from([], include_done=True),\n"
            "        hooks=[],\n"
            "        config=LoopConfig(max_steps=1),\n"
            "        state=DefaultState(max_steps=1),\n"
            "    )\n",
            encoding="utf-8",
        )

        loaded = load_skill_bundle(bundle_root)

        assert loaded.module.mailbox_path() != local_mailbox.resolve()
        assert loaded.module.mailbox_value() is None
        mailbox_file = sys.modules["mailbox"].__file__
        assert mailbox_file is not None
        assert Path(mailbox_file).resolve() != local_mailbox.resolve()

    def test_validates_coder_bundle(self, tmp_path):
        result = validate_skill_bundle(
            CODER_BUNDLE,
            SkillRuntime(workspace=tmp_path, max_steps=8),
        )

        assert result.ok, result.errors
        assert result.skill_name == "coder"
        assert result.errors == []

    def test_bundle_validation_close_is_idempotent(self, tmp_path):
        result = validate_skill_bundle(
            CODER_BUNDLE,
            SkillRuntime(workspace=tmp_path, max_steps=8),
        )
        closed: list[bool] = []
        assert result.preset is not None
        result.preset.close = lambda: closed.append(True)  # type: ignore[method-assign]

        result.close()
        result.close()

        assert closed == [True, True]

    def test_bundle_validation_context_manager_closes_preset(self, tmp_path):
        with validate_skill_bundle(
            CODER_BUNDLE,
            SkillRuntime(workspace=tmp_path, max_steps=8),
        ) as result:
            assert result.ok, result.errors
            assert result.preset is not None

    def test_validation_warns_when_bundle_ignores_runtime_max_steps(self, tmp_path):
        bundle_root = tmp_path / "fixed_budget_bundle"
        bundle_root.mkdir()
        (bundle_root / "SKILL.md").write_text(
            "---\nname: fixed-budget\ndescription: Fixed budget bundle.\nentrypoint: looplet.py\n---\n# Fixed\n",
            encoding="utf-8",
        )
        (bundle_root / "looplet.py").write_text(
            "from looplet import DefaultState, LoopConfig, tools_from\n"
            "from looplet.presets import AgentPreset\n"
            "def build(runtime):\n"
            "    return AgentPreset(\n"
            "        tools=tools_from([], include_done=True),\n"
            "        hooks=[],\n"
            "        config=LoopConfig(max_steps=2),\n"
            "        state=DefaultState(max_steps=2),\n"
            "    )\n",
            encoding="utf-8",
        )

        result = validate_skill_bundle(
            bundle_root,
            SkillRuntime(workspace=tmp_path / "workspace", max_steps=8),
        )

        assert result.ok, result.errors
        assert "config.max_steps differs from runtime.max_steps (2 != 8)" in result.warnings

    def test_validation_rejects_missing_tool_resource_dependency(self, tmp_path):
        bundle_root = tmp_path / "missing-resource-bundle"
        bundle_root.mkdir()
        (bundle_root / "SKILL.md").write_text(
            "---\nname: missing-resource\ndescription: Missing resource bundle.\n"
            "entrypoint: looplet.py\n---\n# Missing\n",
            encoding="utf-8",
        )
        (bundle_root / "looplet.py").write_text(
            "from looplet import DefaultState, LoopConfig, ToolSpec, tools_from\n"
            "from looplet.presets import AgentPreset\n"
            "def inspect(*, ctx):\n"
            "    return {'ok': 'cache' in ctx.resources}\n"
            "def build(runtime):\n"
            "    spec = ToolSpec('inspect', 'Inspect', {}, inspect, requires=['cache'])\n"
            "    return AgentPreset(tools=tools_from([spec], include_done=True), hooks=[], "
            "config=LoopConfig(max_steps=1), state=DefaultState(max_steps=1))\n",
            encoding="utf-8",
        )

        result = validate_skill_bundle(bundle_root)

        assert result.ok is False
        assert any("cache" in error for error in result.errors)

    def test_validation_rejects_unowned_closeable_resource(self, tmp_path):
        bundle_root = tmp_path / "unowned-resource-bundle"
        bundle_root.mkdir()
        (bundle_root / "SKILL.md").write_text(
            "---\nname: unowned-resource\ndescription: Unowned resource bundle.\n"
            "entrypoint: looplet.py\n---\n# Unowned\n",
            encoding="utf-8",
        )
        (bundle_root / "looplet.py").write_text(
            "from looplet import DefaultState, LoopConfig, tools_from\n"
            "from looplet.presets import AgentPreset\n"
            "class Resource:\n"
            "    def close(self):\n"
            "        pass\n"
            "def build(runtime):\n"
            "    return AgentPreset(tools=tools_from([], include_done=True), hooks=[], "
            "config=LoopConfig(max_steps=1), state=DefaultState(max_steps=1), "
            "resources={'resource': Resource()})\n",
            encoding="utf-8",
        )

        result = validate_skill_bundle(bundle_root)

        assert result.ok is False
        assert any("not owned" in error for error in result.errors)

    def test_validation_rejects_tool_schema_signature_mismatch(self, tmp_path):
        bundle_root = tmp_path / "mismatched-tool-bundle"
        bundle_root.mkdir()
        (bundle_root / "SKILL.md").write_text(
            "---\nname: mismatched-tool\ndescription: Mismatched tool bundle.\n"
            "entrypoint: looplet.py\n---\n# Mismatch\n",
            encoding="utf-8",
        )
        (bundle_root / "looplet.py").write_text(
            "from looplet import DefaultState, LoopConfig, ToolSpec, tools_from\n"
            "from looplet.presets import AgentPreset\n"
            "def inspect(*, query='default'):\n"
            "    return {'query': query}\n"
            "def build(runtime):\n"
            "    spec = ToolSpec('inspect', 'Inspect', {\"type\": \"object\", "
            '"properties": {"query": {"type": "string"}}, '
            '"required": ["query"]}, inspect)\n'
            "    return AgentPreset(tools=tools_from([spec], include_done=True), hooks=[], "
            "config=LoopConfig(max_steps=1), state=DefaultState(max_steps=1))\n",
            encoding="utf-8",
        )

        result = validate_skill_bundle(bundle_root)

        assert result.ok is False
        assert any("has a default but schema marks it required" in error for error in result.errors)

    def test_cli_reports_generic_bundle_runtime_step_warning(self, tmp_path, capsys):
        bundle_root = tmp_path / "fixed_budget_bundle"
        bundle_root.mkdir()
        (bundle_root / "SKILL.md").write_text(
            "---\nname: fixed-budget\ndescription: Fixed budget bundle.\nentrypoint: looplet.py\n---\n# Fixed\n",
            encoding="utf-8",
        )
        (bundle_root / "looplet.py").write_text(
            "from looplet import DefaultState, LoopConfig, tools_from\n"
            "from looplet.presets import AgentPreset\n"
            "def build(runtime):\n"
            "    return AgentPreset(\n"
            "        tools=tools_from([], include_done=True),\n"
            "        hooks=[],\n"
            "        config=LoopConfig(max_steps=1),\n"
            "        state=DefaultState(max_steps=1),\n"
            "    )\n",
            encoding="utf-8",
        )

        rc = cli_main(
            [
                "run",
                str(bundle_root),
                "Task",
                "--workspace",
                str(tmp_path / "workspace"),
                "--max-steps",
                "8",
                "--scripted-response",
                '{"tool": "done", "args": {"summary": "ok"}, "reasoning": "r"}',
            ]
        )

        captured = capsys.readouterr()
        assert rc == 0
        assert "warning: config.max_steps differs from runtime.max_steps (1 != 8)" in captured.err

    def test_coder_bundle_matches_coder_example_primitives(self, tmp_path):
        from tests.fixtures.coder_skill_bundle import _compat as coder

        bundle = load_skill_bundle(CODER_BUNDLE)
        preset = bundle.build_preset(SkillRuntime(workspace=tmp_path, max_steps=8))
        reference_tools = coder.make_tools(str(tmp_path.resolve()), coder.FileCache(str(tmp_path)))

        assert isinstance(preset, AgentPreset)
        assert preset.tools.tool_names == reference_tools.tool_names
        assert preset.config.system_prompt == coder.SYSTEM_PROMPT
        assert preset.config.max_steps == 8
        assert preset.state.max_steps == 8
        assert any(isinstance(hook, coder.TestGuardHook) for hook in preset.hooks)
        assert any(isinstance(hook, coder.StaleFileHook) for hook in preset.hooks)
        assert any(isinstance(hook, coder.LinterHook) for hook in preset.hooks)

    def test_coder_bundle_runs_scripted_loop_like_example(self, tmp_path):
        from tests.fixtures.coder_skill_bundle import _compat as coder

        bundle = load_skill_bundle(CODER_BUNDLE)
        llm = MockLLMBackend(responses=coder.scripted_responses())
        steps = list(
            run_skill_bundle(
                bundle,
                llm=llm,
                task="Create a tiny add function with tests",
                runtime=SkillRuntime(workspace=tmp_path, max_steps=8),
            )
        )

        assert [step.tool_call.tool for step in steps] == [
            "list_dir",
            "write_file",
            "write_file",
            "bash",
            "done",
        ]
        assert steps[-1].tool_result.error is None
        assert (tmp_path / "math_utils.py").read_text(encoding="utf-8").rstrip() == (
            "def add(left: int, right: int) -> int:\n    return left + right"
        )
        assert "test_add" in (tmp_path / "test_math_utils.py").read_text(encoding="utf-8")
        assert list((tmp_path / ".looplet" / "traces").glob("coder-*/trajectory.json"))

    def test_run_skill_bundle_can_disable_default_trace(self, tmp_path):
        from tests.fixtures.coder_skill_bundle import _compat as coder

        bundle = load_skill_bundle(CODER_BUNDLE)
        llm = MockLLMBackend(responses=coder.scripted_responses())
        list(
            run_skill_bundle(
                bundle,
                llm=llm,
                task="Create a tiny add function with tests",
                runtime=SkillRuntime(workspace=tmp_path, max_steps=8),
                provenance=False,
            )
        )

        assert not (tmp_path / ".looplet").exists()

    def test_validated_bundle_run_builds_once_and_closes_once(self, tmp_path):
        bundle = load_skill_bundle(CODER_BUNDLE)
        original_build = bundle.build
        built = []
        closed = []
        runtime = SkillRuntime(workspace=tmp_path, max_steps=1)

        def build(runtime):
            preset = original_build(runtime)
            built.append(preset)
            original_close = preset.close

            def close():
                closed.append(preset)
                original_close()

            preset.close = close
            return preset

        bundle = replace(bundle, build=build)
        with validate_skill_bundle(bundle, runtime) as report:
            assert report.ok, report.errors
            list(
                run_skill_bundle(
                    bundle,
                    llm=MockLLMBackend(responses=[]),
                    task="Task",
                    runtime=runtime,
                    provenance=False,
                    preset=report.preset,
                )
            )
            assert built == [report.preset]
            assert closed == []

        assert closed == built

    def test_run_skill_bundle_closes_owned_preset(self, tmp_path):
        bundle = load_skill_bundle(CODER_BUNDLE)
        original_build = bundle.build
        closed: list[bool] = []

        def build(runtime):
            preset = original_build(runtime)
            preset.close = lambda: closed.append(True)  # type: ignore[method-assign]
            return preset

        bundle = replace(bundle, build=build)
        list(
            run_skill_bundle(
                bundle,
                llm=MockLLMBackend(responses=[]),
                task="Task",
                runtime=SkillRuntime(workspace=tmp_path, max_steps=1),
                provenance=False,
            )
        )

        assert closed == [True]

    def test_run_skill_bundle_does_not_close_supplied_preset(self, tmp_path):
        bundle = load_skill_bundle(CODER_BUNDLE)
        preset = bundle.build_preset(SkillRuntime(workspace=tmp_path, max_steps=1))
        closed: list[bool] = []
        preset.close = lambda: closed.append(True)  # type: ignore[method-assign]

        list(
            run_skill_bundle(
                bundle,
                llm=MockLLMBackend(responses=[]),
                task="Task",
                runtime=SkillRuntime(workspace=tmp_path, max_steps=1),
                provenance=False,
                preset=preset,
            )
        )

        assert closed == []

    def test_run_skill_bundle_reports_invalid_bundle_contract(self, tmp_path):
        bundle_root = tmp_path / "bad_direct_run_bundle"
        bundle_root.mkdir()
        (bundle_root / "SKILL.md").write_text(
            "---\nname: bad-direct\ndescription: Bad direct bundle.\nentrypoint: looplet.py\n---\n# Bad\n",
            encoding="utf-8",
        )
        (bundle_root / "looplet.py").write_text(
            "def build(runtime):\n    return object()\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="build returned object, expected AgentPreset"):
            list(
                run_skill_bundle(
                    bundle_root,
                    llm=MockLLMBackend(responses=[]),
                    task="Task",
                    runtime=SkillRuntime(workspace=tmp_path),
                    provenance=False,
                )
            )

    def test_run_skill_bundle_runtime_tools_use_bundle_import_context(self, tmp_path):
        project = tmp_path / "project"
        bundle_root = project / "skill"
        bundle_root.mkdir(parents=True)
        (project / "pyproject.toml").write_text(
            "[project]\nname = 'runtime-import'\n",
            encoding="utf-8",
        )
        (project / "runtime_helper.py").write_text(
            "VALUE = 'runtime-ok'\n",
            encoding="utf-8",
        )
        (bundle_root / "SKILL.md").write_text(
            "---\nname: runtime-import\ndescription: Runtime import bundle.\nentrypoint: looplet.py\n---\n# Runtime\n",
            encoding="utf-8",
        )
        (bundle_root / "looplet.py").write_text(
            "from looplet import DefaultState, LoopConfig, tool, tools_from\n"
            "from looplet.presets import AgentPreset\n"
            "@tool\n"
            "def local_value() -> dict:\n"
            "    import runtime_helper\n"
            "    return {'value': runtime_helper.VALUE}\n"
            "def build(runtime):\n"
            "    return AgentPreset(\n"
            "        tools=tools_from([local_value], include_done=True),\n"
            "        hooks=[],\n"
            "        config=LoopConfig(max_steps=2),\n"
            "        state=DefaultState(max_steps=2),\n"
            "    )\n",
            encoding="utf-8",
        )

        steps = list(
            run_skill_bundle(
                bundle_root,
                llm=MockLLMBackend(
                    responses=[
                        '{"tool": "local_value", "args": {}}',
                        '{"tool": "done", "args": {"summary": "ok"}}',
                    ]
                ),
                task="Task",
                runtime=SkillRuntime(workspace=tmp_path / "workspace", max_steps=2),
                provenance=False,
            )
        )

        assert steps[0].tool_result.error is None
        assert steps[0].tool_result.data == {"value": "runtime-ok"}
