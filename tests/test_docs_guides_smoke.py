"""Smoke tests for documented guides, hooks, provenance, and CLI examples."""

from __future__ import annotations

import ast
import inspect
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from looplet import MockLLMBackend, RunResult, async_composable_loop, composable_loop
from tests._docs_helpers import (
    named_python_blocks as _named_python_blocks,
)
from tests._docs_helpers import (
    python_blocks as _python_blocks,
)

pytestmark = pytest.mark.smoke


@pytest.mark.parametrize("loop_function", [composable_loop, async_composable_loop])
def test_public_loop_help_documents_inputs_and_cleanup(loop_function):
    documentation = inspect.getdoc(loop_function)
    assert documentation is not None
    for parameter in inspect.signature(loop_function).parameters:
        assert f"{parameter}:" in documentation
    assert "dict" in documentation
    assert "task string" in documentation
    assert "Python functions" in documentation
    assert "Explicit registries stay unchanged" in documentation
    assert "override" in documentation
    assert "close()" in documentation


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("operation", ["directory", "policy"])
async def test_run_evidence_setup_error_explains_remedies(
    tmp_path, monkeypatch, asynchronous, operation
):
    import errno

    from looplet import LoopConfig, run_result, run_result_async
    from looplet.testing import AsyncMockLLMBackend

    run_dir = tmp_path / "run"
    path = run_dir if operation == "directory" else run_dir / ".gitignore"
    failure = PermissionError(errno.EACCES, "Evidence directory is not writable", str(path))
    method = "mkdir" if operation == "directory" else "write_text"
    original = getattr(Path, method)

    def fail_setup(target, *args, **kwargs):
        if target == path:
            raise failure
        return original(target, *args, **kwargs)

    monkeypatch.setattr(Path, method, fail_setup)
    backend_type = AsyncMockLLMBackend if asynchronous else MockLLMBackend
    backend = backend_type(['{"tool":"done","args":{"summary":"finished"}}'], cycle=False)
    kwargs = {"task": "Finish", "tools": [], "config": LoopConfig(run_dir=str(run_dir))}
    with pytest.raises(PermissionError, match="Cannot initialize run evidence") as captured:
        if asynchronous:
            await run_result_async(backend, **kwargs)
        else:
            run_result(backend, **kwargs)
    assert captured.value.errno == failure.errno
    assert captured.value.filename == failure.filename
    assert captured.value.__cause__ is failure
    assert "LoopConfig(run_dir=...)" in str(captured.value)
    assert "disabled_defaults=('persistence',)" in str(captured.value)
    assert backend.calls == 0


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("remedy", ["directory", "opt_out"])
async def test_run_evidence_readonly_remedies(tmp_path, monkeypatch, asynchronous, remedy):
    import errno

    from looplet import LoopConfig, run_result, run_result_async
    from looplet.testing import AsyncMockLLMBackend

    monkeypatch.chdir(tmp_path)
    original = Path.mkdir

    def deny_default_directory(path, *args, **kwargs):
        if path.is_relative_to(tmp_path / ".looplet"):
            raise PermissionError(errno.EACCES, "Working directory is not writable", str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", deny_default_directory)
    config = (
        LoopConfig(run_dir=str(tmp_path / "writable-run"))
        if remedy == "directory"
        else LoopConfig(disabled_defaults=("persistence",))
    )
    backend_type = AsyncMockLLMBackend if asynchronous else MockLLMBackend
    backend = backend_type(['{"tool":"done","args":{"summary":"finished"}}'], cycle=False)
    kwargs = {"task": "Finish", "tools": [], "config": config}
    result = (
        await run_result_async(backend, **kwargs) if asynchronous else run_result(backend, **kwargs)
    )
    assert result.completed
    assert result.output["summary"] == "finished"
    assert backend.calls == 1
    assert not (tmp_path / ".looplet").exists()
    assert (tmp_path / "writable-run" / ".gitignore").exists() is (remedy == "directory")


@pytest.mark.parametrize(
    "guide_name", ["README.md", "docs/index.md", "docs/python.md", "docs/install.md"]
)
def test_frontdoor_install_matches_its_documented_release_stage(guide_name):
    root = Path(__file__).resolve().parents[1]
    content = (root / guide_name).read_text()
    if guide_name == "docs/index.md":
        assert "](python.md#install)" in content
        content = (root / "docs/python.md").read_text()
    command = re.findall(r"^```bash[^\n]*\n(.*?)^```[ \t]*$", content, re.M | re.S)[0]
    arguments = shlex.split(command.replace("\\\n", " "))
    assert "unreleased" in content[: content.index(command)].lower()
    preview = re.search(
        r"looplet @ https://github.com/hsaghir/looplet/archive/[a-f0-9]{40}\.zip",
        (root / "docs/install.md").read_text(),
    )
    assert preview is not None
    assert preview.group() in arguments
    assert "-e" not in arguments
    archive = preview.group().removeprefix("looplet @ ")
    archives = re.findall(r"https://github.com/hsaghir/looplet/archive/[a-f0-9]{40}\.zip", content)
    assert set(archives) == {archive}


def test_beginner_paths_defer_source_only_and_advanced_features():
    docs = Path(__file__).resolve().parents[1] / "docs"
    python = (docs / "python.md").read_text()
    assert python.index("## Run one loop") < python.index("## Collect and check the result")
    assert python.index("## Collect and check the result") < python.index(
        "## How the loop fits together"
    )
    quickstart = (docs / "quickstart.md").read_text()
    released, preview = quickstart.split("## Optional experiment starter", 1)
    assert "resolve_harness" not in released
    assert "looplet.examples.default_harness" not in released
    assert preview.index("python -m pip install") < preview.index(
        '<a id="standard-harness-in-source-builds"></a>'
    )


@pytest.mark.parametrize("guide_name", ["README.md", "docs/index.md", "docs/python.md"])
def test_python_first_intro_executes_the_same_loop(guide_name, tmp_path, monkeypatch):
    from looplet import OpenAIBackend

    root = Path(__file__).resolve().parents[1]
    content = (root / guide_name).read_text()
    code = re.findall(r"^```python[^\n]*\n(.*?)^```[ \t]*$", content, re.M | re.S)[0]
    canonical = re.findall(
        r"^```python[^\n]*\n(.*?)^```[ \t]*$", (root / "docs/python.md").read_text(), re.M | re.S
    )[0]
    assert ast.dump(ast.parse(code)) == ast.dump(ast.parse(canonical))
    monkeypatch.setattr(
        OpenAIBackend,
        "from_env",
        staticmethod(Mock(side_effect=AssertionError("The first loop must stay offline"))),
    )
    monkeypatch.chdir(tmp_path)
    namespace = {}
    exec(compile(code, guide_name, "exec"), namespace)
    assert namespace["lookup_owner"]("payments") == "fintech-platform"
    assert namespace["step"].tool_result.tool == "done"
    assert isinstance(namespace["llm"], MockLLMBackend)
    assert namespace["llm"].calls == 2
    assert not {"LoopConfig", "DefaultState", "AgentPreset", "tools_from"}.intersection(namespace)


def test_python_first_guide_all_python_fences_execute(tmp_path, monkeypatch):
    from looplet import OpenAIBackend

    guide = Path(__file__).resolve().parents[1] / "docs/python.md"
    blocks = re.findall(r"^```python[^\n]*\n(.*?)^```[ \t]*$", guide.read_text(), re.M | re.S)
    responses = [
        '{"tool":"lookup_owner","args":{"service":"payments"}}',
        '{"tool":"done","args":{"summary":"fintech-platform"}}',
    ]
    monkeypatch.setattr(
        OpenAIBackend, "from_env", staticmethod(lambda: MockLLMBackend(responses, cycle=False))
    )
    monkeypatch.chdir(tmp_path)
    namespace = {}
    for index, code in enumerate(blocks):
        exec(compile(code, f"python.md fence {index + 1}", "exec"), namespace)
    assert namespace["result"].completed
    assert namespace["captured"].completed
    assert namespace["replayed"][0].tool_result.data == "fintech-platform"
    assert namespace["llm"].calls == 1
    assert namespace["step"].tool_call.tool == "lookup_owner"
    assert namespace["steps"].gi_frame is None


def test_readme_progressive_configuration_uses_the_intro_functions(tmp_path, monkeypatch):
    from looplet import run_result

    guide = Path(__file__).resolve().parents[1] / "README.md"
    blocks = _python_blocks(guide)
    observed_run = Mock(wraps=run_result)
    monkeypatch.setattr("looplet.run_result", observed_run)
    monkeypatch.chdir(tmp_path)
    namespace = {}
    exec(compile(blocks[0], "README.md intro", "exec"), namespace)
    lookup_owner = namespace["lookup_owner"]
    advanced = next(block for block in blocks if "result = run_result(" in block)
    exec(compile(advanced, "README.md configuration", "exec"), namespace)
    observed_run.assert_called_once()
    backend = observed_run.call_args.args[0]
    assert backend.calls == 2
    assert observed_run.call_args.kwargs["tools"] == [lookup_owner]
    assert observed_run.call_args.kwargs["max_steps"] == 4
    assert namespace["result"].completed
    assert namespace["result"].steps[0].tool_result.data == "fintech-platform"
    assert namespace["result"].output == {
        "status": "completed",
        "summary": "fintech-platform",
    }


@pytest.mark.parametrize("completed", [False, True])
def test_primary_cli_run_example_requires_completion(tmp_path, completed):
    guide = Path(__file__).resolve().parents[1] / "docs" / "cli.md"
    section = guide.read_text().split("### `looplet run <path> <task>`", 1)[1]
    command = re.findall(r"^```bash[^\n]*\n(.*?)^```[ \t]*$", section, re.M | re.S)[0]
    arguments = shlex.split(command.replace("\\\n", " "))
    assert arguments[:2] == ["looplet", "run"]
    assert "--require-completed" in arguments
    arguments[arguments.index("--max-steps") + 1] = "1"

    scaffold = subprocess.run(
        [
            sys.executable,
            "-m",
            "looplet",
            "new",
            "Finish with a summary",
            "./agent.cartridge",
            "--offline",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert scaffold.returncode == 0, scaffold.stderr
    response = {
        "tool": "done" if completed else "never_registered",
        "args": {"summary": "Reviewed"} if completed else {},
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "looplet",
            *arguments[1:],
            "--scripted-response",
            json.dumps(response),
            "--json",
            "--no-trace",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert result.returncode == (0 if completed else 1), result.stderr
    outcome = json.loads(result.stdout)
    assert outcome["completed"] is completed
    assert outcome["termination_reason"] == ("done" if completed else "budget_exhausted")


def _interrupt_after_calls(backend, calls, async_driver, monkeypatch):
    generate = backend.generate
    if async_driver:

        async def interrupt(*arguments, **keywords):
            if backend.calls == calls:
                raise KeyboardInterrupt("Synthetic interruption")
            return await generate(*arguments, **keywords)

    else:

        def interrupt(*arguments, **keywords):
            if backend.calls == calls:
                raise KeyboardInterrupt("Synthetic interruption")
            return generate(*arguments, **keywords)

    monkeypatch.setattr(backend, "generate", interrupt)


def test_documented_migration_adapter_matches_loop_protocol():
    guide = Path(__file__).resolve().parents[1] / "docs" / "migrate.md"
    blocks = _python_blocks(guide)
    owner = {"service": "payments", "owner": "fintech-platform"}
    ownership_service = SimpleNamespace(lookup=Mock(return_value=owner))
    client = Mock()
    client.complete.side_effect = [
        '{"tool":"lookup_owner","args":{"service":"payments"}}',
        '{"tool":"done","args":{"summary":"The payments owner is fintech-platform."}}',
    ]
    logger = Mock()
    namespace = {
        "__name__": "documented_migration",
        "ownership_service": ownership_service,
        "existing_logger": logger,
        "user_request": "Find the payments owner, then finish.",
    }
    tool_block = next(block for block in blocks if "include_done=True" in block)
    adapter_block = next(block for block in blocks if "class ExistingBackend:" in block)
    loop_block = next(block for block in blocks if "config = LoopConfig(" in block)
    for block in (tool_block, adapter_block):
        exec(compile(block, str(guide), "exec"), namespace)
    namespace["current_backend"] = namespace["ExistingBackend"](client)
    exec(compile(loop_block, str(guide), "exec"), namespace)

    ownership_service.lookup.assert_called_once_with("payments")
    assert client.complete.call_count == 2
    assert logger.info.call_count == 2
    final_step = namespace["step"]
    assert final_step.tool_call.tool == "done"
    assert final_step.tool_result.error is None
    assert final_step.tool_result.data["summary"] == "The payments owner is fintech-platform."


@pytest.mark.parametrize("async_driver", [False, True])
@pytest.mark.parametrize("native", [False, True])
async def test_documented_application_metadata_survives_resume(
    tmp_path, monkeypatch, async_driver, native
):
    from looplet import (
        AsyncMockLLMBackend,
        DefaultState,
        async_composable_loop,
        tools_from,
    )
    from looplet.checkpoint import FileCheckpointStore

    guide = Path(__file__).resolve().parents[1] / "docs" / "operations.md"
    block = next(
        block for block in _python_blocks(guide) if "def checkpoint_application_state(" in block
    )
    namespace = {"__name__": "documented_metadata_recovery"}
    exec(compile(block, str(guide), "exec"), namespace)
    config = namespace["config"]
    config.checkpoint_dir = str(tmp_path)
    config.max_steps = 2
    config.use_native_tools = native
    application = {"entities": ["customer-42"], "limits": {"allowed": [1, 2]}}
    original = DefaultState(max_steps=2, metadata={"app": application})

    def lookup() -> dict:
        """Read one synthetic record."""
        return {"observed": True}

    tools = tools_from([lookup], include_done=True, validate=True)
    backend_class = AsyncMockLLMBackend if async_driver else MockLLMBackend
    backend = backend_class(['{"tool":"lookup","args":{}}'], cycle=False)
    _interrupt_after_calls(backend, 1, async_driver, monkeypatch)

    async def run(llm, state, hooks=()):
        arguments = {"llm": llm, "tools": tools, "state": state, "config": config, "hooks": hooks}
        if async_driver:
            return [step async for step in async_composable_loop(**arguments)]
        return list(composable_loop(**arguments))

    with pytest.raises(KeyboardInterrupt, match="Synthetic interruption"):
        await run(backend, original)
    checkpoint = FileCheckpointStore(tmp_path).load_latest_for_resume()
    assert checkpoint is not None and checkpoint.step_number == 1
    assert checkpoint.domain_state == {"app": application}
    recorded = json.loads(json.dumps(checkpoint.to_dict()))
    observations = []

    class ObserveRestore:
        def pre_prompt(self, state, session_log, context, step_num):
            observations.append(
                (step_num, len(state.steps), state.budget_remaining, state.metadata["app"])
            )

    restored = DefaultState(max_steps=2, metadata={"host_marker": "retained"})
    resumed_backend = backend_class(['{"tool":"done","args":{"summary":"Finished."}}'], cycle=False)
    steps = await run(resumed_backend, restored, [ObserveRestore()])
    assert RunResult.from_state(restored).completed
    assert observations == [(2, 0, 1, application)]
    assert [step.tool_call.tool for step in steps] == ["done"]
    assert restored.metadata["host_marker"] == "retained"
    assert restored.metadata["app"] == application
    assert restored.budget_remaining == 0
    assert restored.queries_used == 1
    assert backend.calls == resumed_backend.calls == 1
    assert checkpoint.to_dict() == recorded


def test_documented_metadata_callbacks_copy_values_and_accept_legacy_snapshots():
    from looplet import DefaultState

    guide = Path(__file__).resolve().parents[1] / "docs" / "operations.md"
    block = next(
        block for block in _python_blocks(guide) if "def checkpoint_application_state(" in block
    )
    namespace = {"__name__": "documented_metadata_callbacks"}
    exec(compile(block, str(guide), "exec"), namespace)
    state = DefaultState(metadata={"app": {"entities": ["customer-42"]}, "run_status": "running"})
    snapshot = namespace["checkpoint_application_state"](SimpleNamespace(state=state))
    state.metadata["app"]["entities"].append("later")
    assert snapshot == {"app": {"entities": ["customer-42"]}}
    restored = DefaultState(metadata={"app": {"existing": True}, "host_marker": "retained"})
    namespace["restore_application_state"](SimpleNamespace(state=restored), {})
    assert restored.metadata["app"] == {"existing": True}
    namespace["restore_application_state"](SimpleNamespace(state=restored), snapshot)
    restored.metadata["app"]["entities"].append("new")
    assert snapshot == {"app": {"entities": ["customer-42"]}}
    assert restored.metadata["host_marker"] == "retained"


@pytest.mark.parametrize("async_driver", [False, True])
@pytest.mark.parametrize("native", [False, True])
async def test_documented_hooks_share_entities_across_turns(async_driver, native, monkeypatch):
    from looplet import (
        AsyncMockLLMBackend,
        DefaultState,
        LoopConfig,
        async_composable_loop,
        tools_from,
    )

    guide = Path(__file__).resolve().parents[1] / "docs" / "hooks.md"
    block = next(block for block in _python_blocks(guide) if "class EntityExtractor:" in block)
    extractions = []
    briefings = []

    def extract_from(data):
        entities = data.get("entities", [])
        extractions.append(entities)
        return entities

    namespace = {"__name__": "documented_hook_sharing", "extract_from": extract_from}
    exec(compile(block, str(guide), "exec"), namespace)
    hooks = namespace["hooks"]
    pre_prompt = hooks[1].pre_prompt

    def observe_briefing(state, session_log, context, step_num):
        value = pre_prompt(state, session_log, context, step_num)
        if value:
            briefings.append(value)
        return value

    monkeypatch.setattr(hooks[1], "pre_prompt", observe_briefing)

    def lookup() -> dict:
        """Find one synthetic entity."""
        return {"entities": ["customer-42"]}

    responses = [
        '{"tool":"lookup","args":{}}',
        '{"tool":"done","args":{"summary":"Finished."}}',
    ]
    state = DefaultState(max_steps=2)
    arguments = {
        "llm": (AsyncMockLLMBackend if async_driver else MockLLMBackend)(responses),
        "tools": tools_from([lookup], include_done=True, validate=True),
        "state": state,
        "config": LoopConfig(max_steps=2, use_native_tools=native),
        "hooks": hooks,
    }
    if async_driver:
        steps = [step async for step in async_composable_loop(**arguments)]
    else:
        steps = list(composable_loop(**arguments))
    assert [step.tool_call.tool for step in steps] == ["lookup", "done"]
    assert ["customer-42"] in extractions
    assert briefings == ["Entities found so far: customer-42"]
    assert RunResult.from_state(state).completed


@pytest.mark.parametrize("async_driver", [False, True])
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(
    "scenario",
    ["successful-work", "failed-work", "rejected-done", "custom-completion", "rejected-then-work"],
)
async def test_documented_quality_gate_requires_successful_work(async_driver, native, scenario):
    from looplet import (
        AsyncMockLLMBackend,
        DefaultState,
        LoopConfig,
        async_composable_loop,
        tools_from,
    )

    guide = Path(__file__).resolve().parents[1] / "docs" / "hooks.md"
    block = next(block for block in _python_blocks(guide) if "class MinimumEvidenceGate:" in block)
    namespace = {"__name__": "documented_quality_gate"}
    exec(compile(block, str(guide), "exec"), namespace)
    executed = []

    def lookup_owner(service: str) -> dict:
        """Find the team that owns a service."""
        if scenario == "failed-work":
            raise ValueError("Synthetic lookup failure")
        executed.append(service)
        return {"service": service, "owner": "fintech-platform"}

    def complete(summary: str) -> dict:
        """Finish the task."""
        return {"summary": summary}

    terminal = "finish" if scenario == "custom-completion" else "done"
    complete.__name__ = terminal
    lookup = json.dumps({"tool": "lookup_owner", "args": {"service": "payments"}})
    done = json.dumps({"tool": terminal, "args": {"summary": "Finished."}})
    responses = [lookup] * 3 + [done]
    if scenario in ("rejected-done", "custom-completion"):
        responses = [done] * 4
    elif scenario == "rejected-then-work":
        responses = [done] + responses
    gate_class = namespace["MinimumEvidenceGate"]
    gate = gate_class(done_tools=(terminal,)) if terminal != "done" else gate_class()
    state = DefaultState(max_steps=len(responses))
    arguments = {
        "llm": (AsyncMockLLMBackend if async_driver else MockLLMBackend)(responses),
        "tools": tools_from([lookup_owner, complete], validate=True),
        "state": state,
        "config": LoopConfig(max_steps=len(responses), done_tool=terminal, use_native_tools=native),
        "hooks": [gate],
    }
    if async_driver:
        steps = [step async for step in async_composable_loop(**arguments)]
    else:
        steps = list(composable_loop(**arguments))

    expected_completion = scenario in ("successful-work", "rejected-then-work")
    assert RunResult.from_state(state).completed is expected_completion
    assert len(executed) == (3 if expected_completion else 0)
    assert len(steps) == len(responses)
    completion_steps = [step for step in steps if step.tool_call.tool == terminal]
    if expected_completion:
        assert completion_steps[-1].tool_result.error is None
    else:
        assert all(
            "successful non-completion" in step.tool_result.error for step in completion_steps
        )


@pytest.mark.parametrize(
    "test_name", ["test_quality_gate_rejects_early", "test_quality_gate_allows_enough"]
)
def test_documented_quality_gate_unit_examples(test_name):
    guide = Path(__file__).resolve().parents[1] / "docs" / "hooks.md"
    blocks = _python_blocks(guide)
    namespace = {"__name__": "documented_gate_tests"}
    for marker in ("class MinimumEvidenceGate:", "def test_quality_gate_rejects_early("):
        block = next(block for block in blocks if marker in block)
        exec(compile(block, str(guide), "exec"), namespace)
    namespace[test_name]()


@pytest.mark.parametrize("async_driver", [False, True])
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("terminal", ["done", "finish"])
@pytest.mark.parametrize("persist_metadata", [False, True])
async def test_documented_quality_gate_restores_checkpointed_progress(
    tmp_path, monkeypatch, async_driver, native, terminal, persist_metadata
):
    from copy import deepcopy

    from looplet import (
        AsyncMockLLMBackend,
        DefaultState,
        async_composable_loop,
        tools_from,
    )
    from looplet.checkpoint import FileCheckpointStore

    root = Path(__file__).resolve().parents[1]
    namespace = {"__name__": "documented_gate_recovery"}
    for guide_name, marker in (
        ("operations.md", "def checkpoint_application_state("),
        ("hooks.md", "class MinimumEvidenceGate:"),
    ):
        guide = root / "docs" / guide_name
        block = next(block for block in _python_blocks(guide) if marker in block)
        exec(compile(block, str(guide), "exec"), namespace)
    config = namespace["config"]
    config.checkpoint_dir = str(tmp_path)
    config.use_native_tools = native
    config.done_tool = terminal
    if not persist_metadata:
        config.checkpoint_state = None
        config.restore_checkpoint_state = None
    executed = []

    def lookup() -> dict:
        """Read one synthetic record."""
        executed.append("lookup")
        return {"observed": True}

    tools = tools_from([lookup], include_done=True, done_name=terminal, validate=True)
    backend_class = AsyncMockLLMBackend if async_driver else MockLLMBackend
    backend = backend_class(['{"tool":"lookup","args":{}}'] * 3, cycle=False)
    _interrupt_after_calls(backend, 3, async_driver, monkeypatch)
    gate_class = namespace["MinimumEvidenceGate"]

    async def run(llm, state, observers=()):
        arguments = {
            "llm": llm,
            "tools": tools,
            "state": state,
            "config": config,
            "hooks": [gate_class(done_tools=(terminal,)), *observers],
        }
        if async_driver:
            return [step async for step in async_composable_loop(**arguments)]
        return list(composable_loop(**arguments))

    original = DefaultState(max_steps=4, metadata={"app": {"entities": ["customer-42"]}})
    with pytest.raises(KeyboardInterrupt, match="Synthetic interruption"):
        await run(backend, original)
    checkpoint = FileCheckpointStore(tmp_path).load_latest_for_resume()
    assert checkpoint is not None and checkpoint.step_number == 3
    recorded = json.loads(json.dumps(checkpoint.to_dict()))
    observations = []

    class ObserveRestore:
        def pre_prompt(self, state, session_log, context, step_num):
            observations.append(
                {
                    "step_num": step_num,
                    "steps": len(state.steps),
                    "budget": state.budget_remaining,
                    "session_entries": len(session_log.entries),
                    "app": deepcopy(state.metadata.get("app", {})),
                }
            )

    restored = DefaultState(max_steps=4)
    resumed_backend = backend_class(
        [json.dumps({"tool": terminal, "args": {"summary": "Finished."}})], cycle=False
    )
    steps = await run(resumed_backend, restored, [ObserveRestore()])
    assert RunResult.from_state(restored).completed is persist_metadata
    assert observations[0] == {
        "step_num": 4,
        "steps": 0,
        "budget": 1,
        "session_entries": 3,
        "app": ({"entities": ["customer-42"], "successful_calls": 3} if persist_metadata else {}),
    }
    assert [step.number for step in steps] == [4]
    assert [step.tool_call.tool for step in steps] == [terminal]
    assert executed == ["lookup"] * 3
    assert backend.calls == 3 and resumed_backend.calls == 1
    assert restored.budget_remaining == 0 and restored.queries_used == 3
    assert checkpoint.to_dict() == recorded
    if persist_metadata:
        assert steps[0].tool_result.error is None
        assert restored.metadata["app"]["successful_calls"] == 3
    else:
        assert "successful non-completion" in steps[0].tool_result.error


def test_documented_shell_replay_works_without_provider(tmp_path):
    guide = Path(__file__).resolve().parents[1] / "docs" / "cli.md"
    section = guide.read_text().split("### Replay captured responses\n", 1)[1]
    block = re.search(r"```bash\n(.*?)```", section, re.S).group(1)
    commands = block.replace("\\\n", "").strip().splitlines()
    original = None
    for command in commands:
        arguments = shlex.split(command)
        assert arguments[0] == "looplet"
        if arguments[1] == "replay":
            original = (tmp_path / "original-trace" / "trajectory.json").read_bytes()
        result = subprocess.run(
            [sys.executable, "-m", "looplet", *arguments[1:]],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    replayed = json.loads(result.stdout)
    assert replayed["completed"]
    assert Path(replayed["trace_dir"]).is_relative_to(tmp_path / "replayed-workspace")
    assert original == (tmp_path / "original-trace" / "trajectory.json").read_bytes()


def test_documented_bundle_replay_works_without_provider(tmp_path, monkeypatch, capsys):
    from looplet.__main__ import main

    root = Path(__file__).resolve().parents[1]
    guide = root / "docs" / "cli.md"
    block = next(block for block in _python_blocks(guide) if "load_skill_bundle" in block)
    shutil.copytree(
        root / "tests" / "fixtures" / "coder_skill_bundle", tmp_path / "skills" / "coder"
    )
    original_workspace = tmp_path / "original-workspace"
    original_workspace.mkdir()
    monkeypatch.setattr(
        "looplet.backends.make_backend", lambda **kwargs: pytest.fail("no provider")
    )
    monkeypatch.chdir(tmp_path)
    assert (
        main(
            [
                "run",
                "skills/coder",
                "Review this repository",
                "--project-root",
                str(original_workspace),
                "--trace-dir",
                "bundle-trace",
                "--scripted-response",
                '{"tool":"done","args":{"summary":"Reviewed"}}',
                "--no-tests",
                "--require-completed",
                "--json",
            ]
        )
        == 0
    )
    original = {
        path.relative_to(tmp_path / "bundle-trace"): path.read_bytes()
        for path in (tmp_path / "bundle-trace").rglob("*")
        if path.is_file()
    }
    capsys.readouterr()
    namespace = {"__name__": "__main__"}
    exec(compile(block, str(guide), "exec"), namespace)
    assert namespace["result"].completed
    assert namespace["result"].output["summary"] == "Reviewed"
    assert namespace["runtime"].workspace == Path("replay-workspaces/bundle-001")
    assert {
        path.relative_to(tmp_path / "bundle-trace"): path.read_bytes()
        for path in (tmp_path / "bundle-trace").rglob("*")
        if path.is_file()
    } == original
    with pytest.raises(FileExistsError):
        exec(compile(block, str(guide), "exec"), {"__name__": "__main__"})


def test_documented_summary_omits_private_evidence(tmp_path, monkeypatch):
    from looplet import EvalContext, save_eval_run

    guide = Path(__file__).resolve().parents[1] / "docs" / "provenance.md"
    block = next(block for block in _python_blocks(guide) if "reviewed-summary.json" in block)
    save_eval_run(
        tmp_path / "eval-runs" / "run-001" / "hello",
        context=EvalContext(
            steps=[], final_output="PRIVATE_RESPONSE", artifacts={"raw": "PRIVATE_ARTIFACT"}
        ),
    )
    monkeypatch.chdir(tmp_path)
    exec(compile(block, str(guide), "exec"), {"__name__": "__main__"})
    exported = (tmp_path / "reviewed-summary.json").read_text()
    assert json.loads(exported) == {"completed": False, "step_count": 0}
    assert "PRIVATE" not in exported
    assert exported.endswith("\n")
    with pytest.raises(FileExistsError):
        exec(compile(block, str(guide), "exec"), {"__name__": "__main__"})


@pytest.mark.parametrize("document", ["README.md", "docs/index.md"])
def test_documented_first_loop(document: str, tmp_path, monkeypatch) -> None:
    from looplet import OpenAIBackend
    from looplet.testing import LLMResponsesExhausted

    root = Path(__file__).resolve().parents[1]
    path = root / document
    blocks = _python_blocks(path)
    assert blocks, f"No Python example in {document}"
    observations = []
    generate_calls = []
    monkeypatch.setattr(
        OpenAIBackend,
        "from_env",
        staticmethod(Mock(side_effect=AssertionError("The first loop must stay offline"))),
    )

    class ObserveRun:
        def bind(self, context):
            registry = context.tools
            dispatch = Mock(wraps=registry.dispatch)
            monkeypatch.setattr(registry, "dispatch", dispatch)
            observations.append((context.state, dispatch))

    def observed_loop(*args, **kwargs):
        backend = args[0]
        assert isinstance(backend, MockLLMBackend)
        generate = Mock(wraps=backend.generate)
        monkeypatch.setattr(backend, "generate", generate)
        generate_calls.append(generate)
        return composable_loop(*args, hooks=[ObserveRun()], **kwargs)

    monkeypatch.setattr("looplet.composable_loop", observed_loop)
    monkeypatch.chdir(tmp_path)
    namespace = {"__name__": "__main__"}
    exec(compile(blocks[0], str(path), "exec"), namespace)
    state, dispatch = observations[0]
    assert [step.tool_call.tool for step in state.steps] == ["lookup_owner", "done"]
    assert state.steps[0].tool_result.data == "fintech-platform"
    assert state.termination_reason == "done"
    result = RunResult.from_state(state)
    assert result.completed
    assert result.output == {"status": "completed", "summary": "fintech-platform"}
    assert len(generate_calls) == 1
    assert generate_calls[0].call_count == 2
    assert dispatch.call_count == 2
    with pytest.raises(LLMResponsesExhausted):
        namespace["llm"].generate("Unexpected extra model call")

    first_loop = _python_blocks(root / "README.md")[0]
    assert ast.dump(ast.parse(blocks[0])) == ast.dump(ast.parse(first_loop))
    script = tmp_path / "first_loop.py"
    script.write_text(blocks[0])
    typed = subprocess.run(
        [sys.executable, "-m", "pyright", "--pythonpath", sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert typed.returncode == 0, typed.stdout + typed.stderr


async def test_provenance_async_replay_documented_example(tmp_path):
    from looplet import DefaultState, ProvenanceSink, tools_from

    guide = Path(__file__).resolve().parents[1] / "docs" / "provenance.md"
    block = _named_python_blocks(guide)["replay_async.py"]
    namespace = {"__name__": "replay_async"}
    exec(compile(block, str(guide), "exec"), namespace)
    effects = []
    checked = []

    def record_probe(value: str) -> dict:
        effects.append(value)
        return {"value": value}

    class Gate:
        async def check_permission(self, tool_call, state):
            checked.append(tool_call.tool)
            return tool_call.tool != "record_probe"

    tools = tools_from([record_probe], include_done=True, validate=True)
    sink = ProvenanceSink(dir=tmp_path / "capture")
    state = DefaultState(max_steps=2)
    captured = [
        step
        async for step in async_composable_loop(
            llm=sink.wrap_llm(
                MockLLMBackend(
                    [
                        '{"tool":"record_probe","args":{"value":"synthetic"}}',
                        '{"tool":"done","args":{"summary":"Finished."}}',
                    ],
                    cycle=False,
                )
            ),
            tools=tools,
            state=state,
            hooks=[Gate(), sink.trajectory_hook()],
            max_steps=2,
        )
    ]
    trace = sink.flush()
    assert "Permission denied" in captured[0].tool_result.error
    checked.clear()

    replayed = await namespace["replay_agent"](trace, tools, hooks=[Gate()])

    assert effects == [] and "record_probe" in checked
    assert "Permission denied" in replayed[0].tool_result.error
    assert replayed[-1].tool_call.tool == "done"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("record_only", [False, True])
async def test_provenance_redaction_modes_are_explicit_upfront(
    tmp_path, monkeypatch, asynchronous, record_only
):
    guide = Path(__file__).resolve().parents[1] / "docs" / "provenance.md"
    text = guide.read_text()
    assert text.index("redact_upstream=False") < text.index("## Quick start:")
    block = _named_python_blocks(guide)["capture_redaction.py"]
    namespace = {"__name__": "capture_redaction"}
    monkeypatch.chdir(tmp_path)
    exec(compile(block, str(guide), "exec"), namespace)
    seen = []

    class Backend:
        def generate(self, prompt, **kwargs):
            seen.append(prompt)
            return "Observed acct-example-42"

    class AsyncBackend(Backend):
        async def generate(self, prompt, **kwargs):
            return super().generate(prompt, **kwargs)

    sink = namespace["record_only" if record_only else "provider_and_record"]
    recorder = sink.wrap_llm(AsyncBackend() if asynchronous else Backend())
    prompt = "Look up acct-example-42"
    result = await recorder.generate(prompt) if asynchronous else recorder.generate(prompt)
    trace = sink.flush()

    assert seen == [prompt if record_only else "Look up [REDACTED]"]
    assert result == "Observed acct-example-42"
    assert recorder.calls[0].prompt == "Look up [REDACTED]"
    assert all("acct-example-42" not in path.read_text() for path in trace.glob("*.txt"))


def test_provenance_golden_fixture_is_reviewable_and_git_addable(tmp_path, monkeypatch):
    from looplet import DefaultState, ProvenanceSink, replay_loop, tools_from

    repository = Path(__file__).resolve().parents[1]
    guide = repository / "docs" / "provenance.md"
    block = _named_python_blocks(guide)["reviewed_replay_fixture.py"]
    environment = os.environ.copy()
    names = subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", "--local-env-vars"], text=True
    ).splitlines()
    for name in names:
        environment.pop(name, None)
    subprocess.run(
        ["git", "-c", "init.defaultBranch=master", "init", "--quiet", str(tmp_path)],
        env=environment,
        check=True,
    )
    monkeypatch.chdir(tmp_path)
    raw = ProvenanceSink(dir=tmp_path / "raw-capture")
    raw.wrap_llm(MockLLMBackend(["private-marker"], cycle=False)).generate("private-marker")
    raw_path = raw.flush()
    before = {path: path.read_bytes() for path in raw_path.rglob("*") if path.is_file()}
    namespace = {"__name__": "reviewed_replay_fixture"}

    exec(compile(block, str(guide), "exec"), namespace)

    fixture = namespace["fixture"]
    assert {path: path.read_bytes() for path in raw_path.rglob("*") if path.is_file()} == before
    assert all(
        "private-marker" not in path.read_text() for path in fixture.iterdir() if path.is_file()
    )
    (fixture / "not-reviewed.txt").write_text("private-marker")
    subprocess.run(["git", "add", "--", str(fixture)], env=environment, check=True)
    staged = subprocess.check_output(
        ["git", "diff", "--cached", "--name-only"], env=environment, text=True
    ).splitlines()
    expected = {
        ".gitignore",
        "artifact.json",
        "manifest.jsonl",
        "call_00_prompt.txt",
        "call_00_response.txt",
    }
    assert set(staged) == {str(fixture / name) for name in expected}
    state = DefaultState(max_steps=1)
    steps = list(replay_loop(fixture, tools=tools_from([], include_done=True), state=state))
    assert len(steps) == 1 and steps[0].tool_result.error is None
    assert RunResult.from_state(state).completed


@pytest.mark.parametrize(("observed", "passed"), [("hello\n", True), ("wrong\n", False)])
async def test_documented_async_host_collection_grades_observed_artifacts(
    tmp_path, observed, passed
):
    guide = Path(__file__).resolve().parents[1] / "docs" / "evals.md"
    block = next(block for block in _python_blocks(guide) if "async def assess_report" in block)
    namespace = {"__name__": "async_host_example"}
    exec(compile(block, str(guide), "exec"), namespace)
    report_path = tmp_path / "result.txt"
    report_path.write_text(observed, encoding="utf-8")

    report = await namespace["assess_report"](report_path, "hello\n")

    assert report.valid
    assert report.passed is passed


@pytest.mark.parametrize(
    ("remaining", "expected"), [(2, "Only 2 steps"), (4, "4 steps remaining"), (8, None)]
)
def test_documented_budget_warning_uses_remaining_count(remaining, expected):
    from looplet import DefaultState

    guide = Path(__file__).resolve().parents[1] / "docs" / "hooks.md"
    block = next(block for block in _python_blocks(guide) if "class BudgetWarningHook:" in block)
    namespace = {}
    exec(compile(block, str(guide), "exec"), namespace)

    message = namespace["BudgetWarningHook"]().pre_prompt(
        DefaultState(max_steps=remaining), None, None, 1
    )

    if expected is None:
        assert message is None
    else:
        assert expected in message
        assert "{remaining}" not in message


def test_eval_introduction_is_self_contained() -> None:
    guide = Path(__file__).resolve().parents[1] / "docs" / "evals.md"
    namespace = {}
    exec(compile(_python_blocks(guide)[0], str(guide), "exec"), namespace)
    assert namespace["report"].passed


@pytest.mark.parametrize("record_state", ["absent", "committed", "conflicting", "missing"])
def test_documented_checkpoint_reconciliation(tmp_path: Path, record_state: str) -> None:
    from contextlib import closing

    from looplet import DefaultState, LoopConfig, RunEnvelope, tools_from
    from looplet.checkpoint import FileCheckpointStore, UncertainToolEffect

    guide = Path(__file__).resolve().parents[1] / "docs" / "host-integration.md"
    block = next(block for block in _python_blocks(guide) if "def reconcile_create_record" in block)
    namespace = {}
    exec(compile(block, str(guide), "exec"), namespace)
    database = tmp_path / "records.sqlite3"
    if record_state != "missing":
        with closing(sqlite3.connect(database)) as connection:
            connection.execute(
                "CREATE TABLE records (record_id TEXT PRIMARY KEY, body TEXT NOT NULL)"
            )
            connection.commit()
    interrupted = True
    calls = []

    def create_record(record_id: str, body: str) -> dict:
        calls.append(record_id)
        if interrupted and record_state in {"absent", "missing"}:
            raise KeyboardInterrupt
        with closing(sqlite3.connect(database)) as connection:
            stored_body = "conflicting body" if record_state == "conflicting" else body
            connection.execute("INSERT INTO records VALUES (?, ?)", (record_id, stored_body))
            connection.commit()
        if interrupted:
            raise KeyboardInterrupt
        return {"record_id": record_id, "body": body}

    tools = tools_from([create_record], include_done=True, validate=True)
    config = LoopConfig(
        max_steps=3,
        use_native_tools=False,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        run_envelope=RunEnvelope(run_id="record-run"),
    )
    response = json.dumps(
        {"tool": "create_record", "args": {"record_id": "record-42", "body": "verified"}}
    )
    with pytest.raises(KeyboardInterrupt):
        list(composable_loop(MockLLMBackend([response]), tools=tools, config=config))
    store = FileCheckpointStore(config.checkpoint_dir)
    pending = store.load_latest_for_resume(run_id="record-run")
    assert pending is not None
    original = {path.name: path.read_bytes() for path in Path(config.checkpoint_dir).glob("*.json")}
    retry_backend = MockLLMBackend([response])
    with pytest.raises(UncertainToolEffect, match="reconcile-an-interrupted-tool"):
        list(composable_loop(retry_backend, tools=tools, config=config))
    assert retry_backend.calls == 0

    reconcile = namespace["reconcile_create_record"]
    if record_state in {"conflicting", "missing"}:
        expected = ValueError if record_state == "conflicting" else sqlite3.OperationalError
        with pytest.raises(expected):
            reconcile(store, database, run_id="record-run")
        assert original == {
            path.name: path.read_bytes() for path in Path(config.checkpoint_dir).glob("*.json")
        }
        assert store.load_latest_for_resume(run_id="record-run").metadata["pending_calls"]
        assert calls == ["record-42"]
        return

    decision = reconcile(store, database, run_id="record-run")
    resolved = store.load(f"step_{pending.step_number}_pending", run_id="record-run")
    assert resolved is not None
    assert resolved.config_snapshot == pending.config_snapshot
    assert resolved.domain_state == pending.domain_state
    assert resolved.conversation_data == pending.conversation_data
    assert not resolved.metadata["pending_calls"]
    assert resolved.metadata["reconciliation"]["call"] == pending.metadata["pending_calls"][0]
    if record_state == "committed":
        assert decision == "stopped"
        assert resolved.is_terminal and resolved.run_status == "failed"
        assert resolved.termination_reason == "reconciled_tool_effect"
        assert store.load_latest_for_resume(run_id="record-run") is None
        assert calls == ["record-42"]
    else:
        assert decision == "retry" and not resolved.is_terminal
        interrupted = False
        state = DefaultState(max_steps=3)
        steps = list(
            composable_loop(
                MockLLMBackend([response, '{"tool":"done","args":{"summary":"created"}}']),
                tools=tools,
                config=config,
                state=state,
            )
        )
        assert [step.tool_call.tool for step in steps] == ["create_record", "done"]
        assert RunResult.from_state(state).completed
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("SELECT * FROM records").fetchall() == [("record-42", "verified")]


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "incomplete",
        "required-failed",
        "required-skipped",
        "required-error",
        "missing-required",
    ],
)
def test_documented_report_contract(tmp_path: Path, monkeypatch, fault: str) -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "docs/tutorial.md"
    blocks = re.findall(r'^```\w+ title="([^"]+)"\n(.*?)^```[ \t]*$', path.read_text(), re.M | re.S)
    cartridge = tmp_path / "report_agent.cartridge"
    section = path.read_text().split("## 1. Use the example cartridge\n", 1)[1]
    commands = re.search(r"```bash\n(.*?)```", section, re.S).group(1).strip().splitlines()
    for command in commands:
        arguments = shlex.split(command)
        if arguments[0] == "looplet-proof":
            arguments = [sys.executable, "-m", "looplet.examples.regression_demo", *arguments[1:]]
        result = subprocess.run(arguments, cwd=tmp_path, capture_output=True, text=True, timeout=20)
        assert result.returncode == 0, result.stdout + result.stderr
    assert (cartridge / "cartridge.json").is_file()
    for name, code in blocks:
        if name.startswith("tests/") or name.startswith(".github/"):
            continue
        target = cartridge / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code)

    faulty_returns = {
        "required-failed": "False",
        "required-skipped": "None",
        "required-error": "1 / 0",
    }
    if fault in faulty_returns:
        grader_path = next((cartridge / "evals").glob("eval_*.py"))
        module = ast.parse(grader_path.read_text())
        grader = next(
            node
            for node in module.body
            if isinstance(node, ast.FunctionDef) and node.name == "eval_completed"
        )
        grader.body = [ast.Return(value=ast.parse(faulty_returns[fault], mode="eval").body)]
        grader_path.write_text(ast.unparse(ast.fix_missing_locations(module)) + "\n")

    monkeypatch.chdir(tmp_path)
    namespace = {"__name__": "__main__"}
    test_code = dict(blocks)["tests/test_report_agent.py"]
    exec(compile(test_code, str(path), "exec"), namespace)
    run_evals = namespace["run_cartridge_evals"]
    observed = []

    def observed_run(*args, **kwargs):
        if fault == "incomplete":
            kwargs["llm"] = MockLLMBackend(
                [
                    json.dumps({"tool": "publish_report", "args": {"revenue": 120, "cost": 80}}),
                    json.dumps({"tool": "missing_completion_tool", "args": {}}),
                ],
                cycle=True,
            )
        records = run_evals(*args, **kwargs)
        if fault == "missing-required":
            records[0].results[:] = [
                result for result in records[0].results if result.name != "eval_completed"
            ]
        observed.extend(records)
        return records

    namespace["run_cartridge_evals"] = observed_run
    if fault == "none":
        namespace["test_report_contract"](tmp_path)
    else:
        with pytest.raises(AssertionError, match="eval_completed"):
            namespace["test_report_contract"](tmp_path)
    assert observed[0].context.artifacts["observed_profit"] == 40
    assert (
        next(
            result.score
            for result in observed[0].results
            if result.name == "eval_profit_is_correct"
        )
        == 1.0
    )
    assert observed[0].context.completed is (fault != "incomplete")
