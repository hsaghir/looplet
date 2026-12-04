"""Smoke tests for docs/quickstart.md starter snippets and CLI recipes."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from looplet import MockLLMBackend, RunResult
from tests._docs_helpers import (
    named_python_blocks as _named_python_blocks,
)
from tests._docs_helpers import (
    quickstart_agent_source as _quickstart_agent_source,
)
from tests._docs_helpers import (
    run_documented_shell as _run_documented_shell,
)

pytestmark = pytest.mark.smoke


def test_quickstart_starts_with_the_release_and_defers_preview_setup():
    docs = Path(__file__).resolve().parents[1] / "docs"
    guide = (docs / "quickstart.md").read_text()
    install = (docs / "install.md").read_text()
    pin = re.search(
        r"looplet @ (https://github.com/hsaghir/looplet/archive/[a-f0-9]{40}\.zip)", install
    )
    assert pin is not None
    commands = re.findall(r"^```bash[^\n]*\n(.*?)^```[ \t]*$", guide, re.M | re.S)
    first = shlex.split(commands[0])
    assert "looplet==0.4.1" in first
    assert ".venv" in first
    optional = guide.index("## Optional experiment starter\n")
    for name in ("first_loop.py", "test_first_loop.py", "first_loop_replay.py"):
        assert guide.index(f'title="{name}"') < optional
    assert guide.index(pin.group(1)) > optional
    preview = shlex.split(next(command for command in commands if pin.group(1) in command))
    assert f"looplet @ {pin.group(1)}" in preview
    assert ".venv-looplet-preview" in preview
    assert "Keep this preview environment active" in guide[optional:]
    installs = re.findall(r'python -m pip install "([^"]+)"', guide)
    assert set(installs) == {
        "looplet==0.4.1",
        "looplet[openai]==0.4.1",
        f"looplet @ {pin.group(1)}",
        f"looplet[openai] @ {pin.group(1)}",
    }


def test_quickstart_provider_extra_keeps_the_released_version():
    guide = Path(__file__).resolve().parents[1] / "docs" / "quickstart.md"
    section = guide.read_text().split("## Use the same agent with a real model", 1)[1]
    command = re.findall(r"^```bash[^\n]*\n(.*?)^```[ \t]*$", section, re.M | re.S)[0]
    arguments = shlex.split(command.replace("\\\n", " "))
    assert "looplet[openai]==0.4.1" in arguments
    assert "-e" not in arguments
    assert not any("github.com" in argument for argument in arguments)


def test_factory_shell_workflow_has_a_pinned_preview_install():
    from looplet import __version__

    docs = Path(__file__).resolve().parents[1] / "docs"
    install = (docs / "install.md").read_text()
    section = install.split("## Try unreleased factory commands\n", 1)[1].split("\n## ", 1)[0]
    current = install.split("## Install the current build\n", 1)[1].split("\n## ", 1)[0]
    command = re.findall(r"^```bash[^\n]*\n(.*?)^```[ \t]*$", current, re.M | re.S)[0]
    arguments = shlex.split(command.replace("\\\n", " "))
    assert ".venv-looplet" in arguments
    assert "-e" not in arguments
    assert any(
        re.fullmatch(
            r"looplet @ https://github.com/hsaghir/looplet/archive/[a-f0-9]{40}\.zip", item
        )
        for item in arguments
    )
    assert "same fixed revision" in section
    assert "source fingerprint" in current
    assert f"Development source builds use `{__version__}`" in current
    assert "(install.md#try-unreleased-factory-commands)" in (docs / "quickstart.md").read_text()


def test_python_eval_guidance_distinguishes_released_and_preview_runners():
    docs = Path(__file__).resolve().parents[1] / "docs"
    guide = (docs / "evals.md").read_text()
    assert "Published `0.4.1` requires a cartridge for CLI case execution." in guide
    assert "looplet eval run --factory first_loop:build --evals first_loop.py" in guide
    for name in ("evals.md", "cli.md"):
        assert "(install.md#try-unreleased-factory-commands)" in (docs / name).read_text()


def test_factory_run_help_uses_agent_target_name(capsys):
    from looplet.__main__ import main

    with pytest.raises(SystemExit) as exit_status:
        main(["run", "--help"])
    assert exit_status.value.code == 0
    output = capsys.readouterr().out
    assert "AGENT task" in output
    assert "bundle task" not in output
    assert "Python module:factory reference" in output


@pytest.mark.parametrize("owner", ["fintech-platform", "data-platform"])
def test_documented_custom_agent_starter_is_complete_and_repeatable(tmp_path, owner):
    from looplet import load_eval_run
    from looplet.examples import quickstart

    guide = Path(__file__).resolve().parents[1] / "docs" / "quickstart.md"
    project = tmp_path / "custom agent with spaces"
    project.mkdir()
    exported = _run_documented_shell(guide, "copy_agent_starter.sh", project)
    assert exported.returncode == 0, exported.stdout + exported.stderr
    agent = project / "my_agent.py"
    assert agent.read_bytes() == Path(quickstart.__file__).read_bytes()
    assert list(project.glob("*.py")) == [agent]
    agent.write_text(agent.read_text().replace("fintech-platform", owner))
    authored_source = agent.read_bytes()

    first = _run_documented_shell(guide, "custom_agent_workflow.sh", project)
    assert first.returncode == 0, first.stdout + first.stderr
    assert owner in first.stdout
    experiments = project / ".looplet" / "experiments"
    before = {path: path.read_bytes() for path in experiments.rglob("*") if path.is_file()}
    assert before

    second = _run_documented_shell(guide, "custom_agent_workflow.sh", project)
    assert second.returncode == 0, second.stdout + second.stderr
    assert owner in second.stdout
    assert all(path.read_bytes() == content for path, content in before.items())
    directories = list(experiments.iterdir())
    assert len(directories) == 2
    for directory in directories:
        report = json.loads((directory / "experiment.json").read_text())
        assert report["passed"]
        assert report["capture_dir"] == "capture"
        replayed = load_eval_run(directory / report["replay_dir"])
        assert replayed.context.completed and replayed.context.final_output["owner"] == owner
        assert replayed.results and all(result.passed for result in replayed.results)
        saved = load_eval_run(directory / "capture")
        assert saved.context.completed
        assert saved.context.expected["owner"] == owner
        assert saved.context.final_output["owner"] == owner
        assert (
            "expected"
            not in json.loads((directory / "capture" / "trajectory.json").read_text())["task"]
        )

    duplicate = _run_documented_shell(guide, "copy_agent_starter.sh", project)
    assert duplicate.returncode != 0
    assert "FileExistsError" in duplicate.stderr
    assert agent.read_bytes() == authored_source


def test_documented_one_file_case_uses_the_exported_agent(tmp_path):
    from looplet import load_eval_run

    guide = Path(__file__).resolve().parents[1] / "docs" / "quickstart.md"
    project = tmp_path / "case project with spaces"
    project.mkdir()
    exported = _run_documented_shell(guide, "copy_agent_starter.sh", project)
    assert exported.returncode == 0, exported.stdout + exported.stderr
    block = re.search(
        r'^```json title="owner_case\.json"\n(.*?)^```[ \t]*$', guide.read_text(), re.M | re.S
    )
    assert block is not None
    case = json.loads(block.group(1))
    (project / "owner_case.json").write_text(block.group(1))
    result = _run_documented_shell(guide, "one_file_case.sh", project)
    assert result.returncode == 0, result.stdout + result.stderr
    experiment = next((project / ".looplet/experiments").iterdir())
    assert json.loads((experiment / "experiment.json").read_text())["passed"]
    for name in ("capture", "replay"):
        saved = load_eval_run(experiment / name)
        assert saved.case is not None
        assert saved.case.id == case["id"]
        assert saved.case.task == case["task"]
        assert saved.context.expected == case["expected"]
        assert saved.results and all(result.passed for result in saved.results)


def test_documented_one_file_factory_inspection(tmp_path):
    guide = Path(__file__).resolve().parents[1] / "docs" / "quickstart.md"
    _run_documented_shell(guide, "copy_agent_starter.sh", tmp_path)
    result = _run_documented_shell(guide, "inspect_agent.sh", tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["factory"] == "my_agent:build"
    assert report["mode"] == "runtime"
    assert report["runtime_validated"] is True
    assert {tool["name"] for tool in report["tools"]} == {"lookup_owner", "done"}


def test_documented_one_file_provider_handoff_uses_the_exported_agent(tmp_path, monkeypatch):
    from looplet.examples import quickstart

    guide = Path(__file__).resolve().parents[1] / "docs" / "quickstart.md"
    script = re.search(
        r'^```bash title="one_file_live\.sh"\n(.*?)^```[ \t]*$', guide.read_text(), re.M | re.S
    )
    assert script is not None
    install = (guide.parent / "install.md").read_text()
    pin = re.search(
        r"looplet @ (https://github.com/hsaghir/looplet/archive/[a-f0-9]{40}\.zip)", install
    )
    assert pin is not None and f"looplet[openai] @ {pin.group(1)}" in script.group(1)
    command = next(
        line for line in script.group(1).splitlines() if line.startswith("python my_agent.py ")
    )
    arguments = shlex.split(command)
    assert arguments[:2] == ["python", "my_agent.py"]
    module = ModuleType("my_agent")
    monkeypatch.setitem(sys.modules, "my_agent", module)
    monkeypatch.chdir(tmp_path)
    exec(compile(Path(quickstart.__file__).read_text(), "my_agent.py", "exec"), module.__dict__)
    backend = quickstart.scripted_backend()
    factory = Mock(return_value=backend)
    monkeypatch.setattr("looplet.OpenAIBackend.from_env", factory)

    assert module.main(arguments[2:]) == 0

    factory.assert_called_once_with()
    assert backend.calls == 2
    assert not (tmp_path / "first_loop.py").exists()
    assert len(list((tmp_path / ".looplet/experiments").iterdir())) == 1


def test_quickstart_offers_companion_before_file_assembly():
    guide = Path(__file__).resolve().parents[1] / "docs" / "quickstart.md"
    text = guide.read_text()
    companion = text.index("python -m looplet.examples.quickstart")
    assert companion < text.index('title="first_loop.py"')
    for mode in ("--capture", "--rescore", "--replay", "--stop-after-lookup"):
        assert f"python -m looplet.examples.quickstart {mode}" in text
    assert "Keep running this agent with Python and testing it with pytest." in text
    assert "You do not need a skill bundle for that transition." in text
    cli = (guide.parent / "cli.md").read_text()
    primary = cli.split("## Choose an agent format\n", 1)[1].split(
        "## Diagnose and inspect runs\n", 1
    )[0]
    assert (
        "| Workflow | Python, including unreleased factory commands | Optional cartridge |"
        in primary
    )
    assert "replay --factory module:factory" in primary
    assert "| Workflow | Python agent | Cartridge | Skill bundle |" not in primary


def test_quickstart_real_model_handoff_precedes_advanced_workflows(tmp_path, monkeypatch):
    guide = Path(__file__).resolve().parents[1] / "docs" / "quickstart.md"
    text = guide.read_text()
    first_run = text.index("## 2. Run the agent and get its answer")
    live = text.index("## Use the same agent with a real model")
    grading = text.index("## 3. Check the answer")
    capture = text.index("## 4. Capture the same agent")
    assert first_run < live < grading < capture
    assert "This step is optional." in text[live:grading]
    examples = _named_python_blocks(guide)
    module = ModuleType("first_loop")
    monkeypatch.setitem(sys.modules, "first_loop", module)
    monkeypatch.chdir(tmp_path)
    exec(compile(examples["first_loop.py"], str(guide), "exec"), module.__dict__)
    assert not hasattr(module, "assess_result")
    backend = module.scripted_backend()
    from_env = Mock(return_value=backend)
    monkeypatch.setattr("looplet.OpenAIBackend.from_env", from_env)
    namespace = {"__name__": "__main__"}

    exec(compile(examples["first_loop_live.py"], str(guide), "exec"), namespace)

    from_env.assert_called_once_with()
    assert namespace["result"].completed
    assert backend.calls == 2


def test_copied_quickstart_factory_cli_workflow(tmp_path):
    guide = Path(__file__).resolve().parents[1] / "docs" / "quickstart.md"
    source = guide.read_text()
    project = tmp_path / "factory project with spaces"
    project.mkdir()
    (project / "first_loop.py").write_text(_quickstart_agent_source(guide))
    case = re.search(r'^```json title="cases/owner\.json"\n(.*?)^```[ \t]*$', source, re.M | re.S)
    assert case is not None
    (project / "cases").mkdir()
    (project / "cases" / "owner.json").write_text(case.group(1))
    first = _run_documented_shell(guide, "python_factory_cli.sh", project)
    assert first.returncode == 0, first.stdout + first.stderr
    experiments = project / ".looplet" / "experiments"
    before = {path: path.read_bytes() for path in experiments.rglob("*") if path.is_file()}
    assert before

    second = _run_documented_shell(guide, "python_factory_cli.sh", project)
    assert second.returncode == 0, second.stdout + second.stderr
    assert all(path.read_bytes() == content for path, content in before.items())
    directories = list(experiments.iterdir())
    assert len(directories) == 2
    for directory in directories:
        run = json.loads((directory / "run.json").read_text())
        assessment = json.loads((directory / "eval.json").read_text())
        replay = json.loads((directory / "replay.json").read_text())
        grading = json.loads((directory / "grade.json").read_text())
        assert run["completed"] and run["grading_status"] == "not_graded"
        assert assessment["passed"] and assessment["valid"]
        assert replay["completed"] and replay["grading_status"] == "not_graded"
        assert grading["passed"] and grading["valid"]
        saved_case = project / assessment["output_dir"] / assessment["cases"][0]["id"]
        assert (saved_case / "case.json").is_file()
        assert (directory / "replay").is_dir()
        assert Path(replay["trace_dir"]).is_dir()
    assert not list(project.rglob("cartridge.json"))
    assert not list(project.rglob("SKILL.md"))


def test_quickstart_scripted_backend_rejects_extra_model_calls() -> None:
    from looplet.testing import LLMResponsesExhausted

    guide = Path(__file__).resolve().parents[1] / "docs" / "quickstart.md"
    namespace = {"__name__": "first_loop"}
    exec(compile(_quickstart_agent_source(guide), str(guide), "exec"), namespace)
    backend = namespace["scripted_backend"]()
    backend.generate("First scripted call")
    backend.generate("Second scripted call")
    with pytest.raises(LLMResponsesExhausted):
        backend.generate("Unexpected extra model call")


@pytest.mark.parametrize("max_steps, stop_reason", [(1, "budget_exhausted"), (2, "done")])
def test_copied_quickstart_failed_capture_reports_saved_evidence(
    tmp_path, monkeypatch, max_steps, stop_reason
):
    from looplet import ProvenanceSink, load_eval_run

    guide = Path(__file__).resolve().parents[1] / "docs" / "quickstart.md"
    module = ModuleType("first_loop")
    monkeypatch.setitem(sys.modules, "first_loop", module)
    exec(compile(_quickstart_agent_source(guide), str(guide), "exec"), module.__dict__)
    original = module.run_agent
    monkeypatch.setattr(
        module, "run_agent", lambda llm, **kwargs: original(llm, max_steps=max_steps, **kwargs)
    )
    if max_steps == 2:
        monkeypatch.setattr(module, "EXPECTED_OWNER", {"service": "payments", "owner": "wrong"})
    trace = tmp_path / "saved run"
    monkeypatch.setattr("looplet.ProvenanceSink", lambda: ProvenanceSink(dir=trace))
    namespace = {"__name__": "first_loop_capture"}
    exec(
        compile(_named_python_blocks(guide)["first_loop_capture.py"], str(guide), "exec"),
        namespace,
    )
    assert not trace.exists()

    with pytest.raises(AssertionError, match="eval_owner: fail") as failure:
        namespace["capture_agent"](module.scripted_backend())

    message = str(failure.value)
    assert f"Stop reason: {stop_reason}" in message
    command = next(
        line.removeprefix("Inspect with: ")
        for line in message.splitlines()
        if line.startswith("Inspect with: ")
    )
    assert shlex.split(command) == ["looplet", "inspect", str(trace)]
    assert load_eval_run(trace).context.stop_reason == stop_reason
    from looplet.__main__ import main

    original = {
        path.relative_to(trace): path.read_bytes() for path in trace.rglob("*") if path.is_file()
    }
    assert main(shlex.split(command)[1:]) == 0
    assert {
        path.relative_to(trace): path.read_bytes() for path in trace.rglob("*") if path.is_file()
    } == original


def test_quickstart_runs_grades_captures_and_replays(tmp_path: Path, monkeypatch) -> None:
    guide = Path(__file__).resolve().parents[1] / "docs" / "quickstart.md"
    examples = _named_python_blocks(guide)
    assert examples
    from_env = Mock()
    monkeypatch.setattr("looplet.OpenAIBackend.from_env", from_env)
    module = ModuleType("first_loop")
    monkeypatch.setitem(sys.modules, "first_loop", module)
    monkeypatch.chdir(tmp_path)
    exec(compile(_quickstart_agent_source(guide), str(guide), "exec"), module.__dict__)
    tests = {}
    exec(compile(examples["test_first_loop.py"], str(guide), "exec"), tests)

    assert not hasattr(module, "result")
    assert not (tmp_path / "traces").exists()
    from_env.assert_not_called()
    tests["test_tools_are_regular_functions"]()
    tests["test_owner"]()
    tests["test_repeated_runs_are_independent"]()
    native_responses = module.scripted_backend()
    native_backend = SimpleNamespace(
        generate=Mock(side_effect=AssertionError("live example must use native tools")),
        generate_with_tools=Mock(wraps=native_responses.generate_with_tools),
    )
    from_env.return_value = native_backend
    observed_agent = Mock(wraps=module.run_agent)
    monkeypatch.setattr(module, "run_agent", observed_agent)
    capture_block = examples["first_loop_capture.py"]
    imported_capture = {"__name__": "first_loop_capture"}
    exec(compile(capture_block, str(guide), "exec"), imported_capture)
    observed_agent.assert_not_called()
    assert not (tmp_path / ".looplet").exists()

    captured = {"__name__": "__main__"}
    exec(compile(capture_block, str(guide), "exec"), captured)
    assert observed_agent.call_count == 1
    assert captured["captured_backend"].calls == 2
    trace_dir = captured["trace_dir"]
    assert len(list(tmp_path.rglob("trajectory.json"))) == 1
    monkeypatch.setattr(sys, "argv", ["first_loop_rescore.py", str(trace_dir)])
    rescored = {"__name__": "__main__"}
    with monkeypatch.context() as released_api:
        released_api.delattr("looplet.EvalReport.save")
        exec(compile(examples["first_loop_rescore.py"], str(guide), "exec"), rescored)
    assert rescored["saved_report"].passed
    replayed = {"__name__": "__main__"}
    monkeypatch.setattr(sys, "argv", ["first_loop_replay.py", str(trace_dir)])
    exec(compile(examples["first_loop_replay.py"], str(guide), "exec"), replayed)
    assert captured["captured_result"].output == replayed["replayed_result"].output
    assert observed_agent.call_count == 1

    stopped = {"__name__": "__main__"}
    exec(compile(examples["first_loop_stop.py"], str(guide), "exec"), stopped)
    assert stopped["state"].termination_reason == "stream_closed"
    assert stopped["backend"].calls == 1
    assert [step.tool_call.tool for step in stopped["state"].steps] == ["lookup_owner"]
    assert not RunResult.from_state(stopped["state"]).completed
    live = {"__name__": "__main__"}
    exec(compile(examples["first_loop_live.py"], str(guide), "exec"), live)
    assert observed_agent.call_count == 2
    from_env.assert_called_once_with()
    native_backend.generate.assert_not_called()
    assert native_backend.generate_with_tools.call_count == 2
    assert [step.tool_call.tool for step in live["result"].steps] == ["lookup_owner", "done"]
    assert (trace_dir / "trajectory.json").is_file()
    assert (trace_dir / "manifest.jsonl").is_file()
    assert rescored["saved_run"].context.expected == module.EXPECTED_OWNER
    trajectory = json.loads((trace_dir / "trajectory.json").read_text())
    assert "expected" not in trajectory["task"]
    assert json.loads((trace_dir / "expected.json").read_text()) == module.EXPECTED_OWNER

    from looplet.evals import eval_cli

    (tmp_path / "first_loop.py").write_text(_quickstart_agent_source(guide))
    assert eval_cli([str(trace_dir), "--evals", str(tmp_path / "first_loop.py"), "--json"]) == 0
    original = (trace_dir / "trajectory.json").read_bytes()
    exec(compile(capture_block, str(guide), "exec"), captured)
    assert observed_agent.call_count == 3
    assert captured["trace_dir"] != trace_dir
    assert (trace_dir / "trajectory.json").read_bytes() == original
    captured["captured_result"].output["owner"] = "wrong-owner"
    assert not module.assess_result(captured["captured_result"]).passed


@pytest.mark.parametrize(
    ("owner", "summary", "passed"),
    [
        ("fintech-platform", "The payments owner is fintech-platform.", True),
        ("fintech-platform", "fintech-platform owns payments.", True),
        ("fintech-platform", "", True),
        ("wrong-owner", "The payments owner is fintech-platform.", False),
    ],
)
def test_quickstart_grades_structured_facts_not_prose(owner, summary, passed):
    guide = Path(__file__).resolve().parents[1] / "docs" / "quickstart.md"
    namespace = {"__name__": "first_loop"}
    exec(compile(_quickstart_agent_source(guide), str(guide), "exec"), namespace)
    backend = MockLLMBackend(
        [
            json.dumps({"tool": "lookup_owner", "args": {"service": "payments"}}),
            json.dumps(
                {
                    "tool": "done",
                    "args": {"service": "payments", "owner": owner, "summary": summary},
                }
            ),
        ]
    )

    result = namespace["run_agent"](backend)

    assert result.completed
    assert namespace["assess_result"](result).passed is passed


@pytest.mark.parametrize(("max_steps", "completed"), [(None, False), (3, True)])
def test_quickstart_run_budget_is_configurable(max_steps, completed):
    guide = Path(__file__).resolve().parents[1] / "docs" / "quickstart.md"
    namespace = {"__name__": "first_loop"}
    exec(compile(_quickstart_agent_source(guide), str(guide), "exec"), namespace)
    lookup = json.dumps({"tool": "lookup_owner", "args": {"service": "payments"}})
    backend = MockLLMBackend(
        [
            lookup,
            lookup,
            json.dumps(
                {"tool": "done", "args": {"service": "payments", "owner": "fintech-platform"}}
            ),
        ]
    )
    options = {} if max_steps is None else {"max_steps": max_steps}

    result = namespace["run_agent"](backend, **options)

    assert result.completed is completed
    assert namespace["assess_result"](result).passed is completed
    assert result.termination_reason == ("done" if completed else "budget_exhausted")


def test_quickstart_python_test_and_definition_commands(tmp_path: Path) -> None:
    guide = Path(__file__).resolve().parents[1] / "docs" / "quickstart.md"
    examples = _named_python_blocks(guide)
    (tmp_path / "first_loop.py").write_text(_quickstart_agent_source(guide))
    (tmp_path / "test_first_loop.py").write_text(examples["test_first_loop.py"])
    tested = subprocess.run(
        [sys.executable, "-m", "pytest", "test_first_loop.py", "-q"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert tested.returncode == 0, tested.stdout + tested.stderr
    assert "3 passed" in tested.stdout
    checked = subprocess.run(
        [sys.executable, "-m", "looplet", "eval", "check", "first_loop.py", "--json"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert checked.returncode == 0, checked.stdout + checked.stderr
    report = json.loads(checked.stdout)
    assert report["valid"]
    assert [grader["name"] for grader in report["graders"]] == ["eval_owner"]

    examples["first_loop.py"] = _quickstart_agent_source(guide)
    examples["first_loop.py"] += (
        "\nreused_tools = [lookup_owner, done]\n"
        "with minimal_preset(tools=reused_tools) as typed_run:\n"
        "    pass\n"
    )
    for name, code in examples.items():
        (tmp_path / name).write_text(code)
    typed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pyright",
            "--pythonpath",
            sys.executable,
            "--outputjson",
            *examples,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert typed.returncode == 0, typed.stdout + typed.stderr
