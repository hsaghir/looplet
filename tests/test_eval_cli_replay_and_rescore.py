"""CLI tests for looplet eval replay, rescore, init, cases, and provider flags."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from looplet import (
    EvalReport,
    EvalRunRecord,
    assert_evals_pass,
    eval_assess,
    eval_cli,
    eval_discover,
    eval_run,
    load_eval_run,
    load_evals,
    run_cartridge_evals,
)
from looplet.testing import MockLLMBackend
from tests._eval_cli_helpers import (
    _CASE,
    _COLLECTOR,
    _GRADERS,
    _SYSTEM,
    _WRITE_EXEC,
    _add_embedded_eval_hook,
    _make_cartridge,
    _scripted,
)


@pytest.fixture(autouse=True)
def _isolated_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("json_output", [False, True])
@pytest.mark.parametrize("max_steps", [None, 1])
@pytest.mark.parametrize("native_tools", [False, True])
def test_cli_replay_uses_fresh_workspace_without_provider(
    tmp_path, monkeypatch, capsys, json_output, max_steps, native_tools
):
    from looplet.__main__ import main

    cart = _make_cartridge(tmp_path)
    (cart / "runtime.yaml").write_text(f"use_native_tools: {str(native_tools).lower()}\n")
    (cart / "tools" / "write_file" / "execute.py").write_text(
        _WRITE_EXEC.replace(
            "    root = Path", "    print('authored replay diagnostic')\n    root = Path"
        )
    )
    case_file = cart / "evals" / "cases" / "make_greeting.json"
    case_data = json.loads(case_file.read_text())
    case_data["expected"]["private_marker"] = "ORACLE_ONLY_FOR_GRADING"
    case_file.write_text(json.dumps(case_data))
    records = run_cartridge_evals(
        cart, llm=MockLLMBackend(_scripted()), output_dir=tmp_path / "original"
    )
    original = records[0].directory
    snapshot = {
        path.relative_to(original): path.read_bytes()
        for path in original.rglob("*")
        if path.is_file()
    }
    capsys.readouterr()

    def unexpected_provider(**kwargs):
        pytest.fail("replay must not construct a provider")

    monkeypatch.setattr("looplet.backends.make_backend", unexpected_provider)
    workspace = tmp_path / "replay workspace"
    arguments = [
        "replay",
        str(original),
        "--cartridge",
        str(cart),
        "--workspace",
        str(workspace),
        "--require-completed",
    ]
    if json_output:
        arguments.append("--json")
    if max_steps is not None:
        arguments.extend(["--max-steps", str(max_steps)])
    assert main(arguments) == (1 if max_steps == 1 else 0)
    output = capsys.readouterr()
    assert (workspace / "greeting.py").read_bytes() == (
        original / "workspace" / "greeting.py"
    ).read_bytes()
    assert (workspace / "test_greeting.py").is_file()
    if json_output:
        completion = json.loads(output.out)
        assert completion["completed"] is (max_steps is None)
        assert "authored replay diagnostic" in output.err
        replay_trace = Path(completion["trace_dir"])
    else:
        assert "captured responses" in output.out
        replay_trace = next((workspace / ".looplet" / "traces").iterdir())
    assert replay_trace.is_relative_to(workspace)
    source_id = json.loads((original / "trajectory.json").read_text())["run_id"]
    replayed = json.loads((replay_trace / "trajectory.json").read_text())
    assert replayed["metadata"]["parent_run_id"] == source_id
    assert replayed["metadata"]["source_case_id"] == "make_greeting"
    saved = load_eval_run(replay_trace)
    assert saved.case.id == "make_greeting"
    assert saved.context.expected == case_data["expected"]
    assert saved.context.artifacts == {"file_written": True, "expected_leaked": False}
    assert saved.results == []
    assert "ORACLE_ONLY_FOR_GRADING" not in (replay_trace / "call_00_prompt.txt").read_text()
    assert (replay_trace / ".gitignore").read_text() == "*\n"
    assert snapshot == {
        path.relative_to(original): path.read_bytes()
        for path in original.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("outcome", ["unchanged", "changed_tool", "collector_error"])
def test_cli_replay_collects_fresh_results_for_rescoring(tmp_path, monkeypatch, capsys, outcome):
    import shlex

    from looplet.__main__ import main

    cart = _make_cartridge(tmp_path)
    content = json.loads(_scripted()[0])["args"]["content"]
    (cart / "evals" / "collect_outcome.py").write_text(
        "def collect_output(state, runtime):\n"
        "    from pathlib import Path\n"
        '    root = Path(runtime["project_root"])\n'
        '    return {"file_contents": (root / "greeting.py").read_text()}\n'
    )
    (cart / "evals" / "eval_correctness.py").write_text(
        f'def eval_output(ctx):\n    return ctx.artifacts["file_contents"] == {content!r}\n'
    )
    original = run_cartridge_evals(
        cart, llm=MockLLMBackend(_scripted()), output_dir=tmp_path / "original"
    )[0]
    EvalReport.from_records([original]).assert_passed()
    if outcome == "changed_tool":
        implementation = cart / "tools" / "write_file" / "execute.py"
        implementation.write_text(
            _WRITE_EXEC.replace("target.write_text(content)", 'target.write_text("changed result")')
        )
    elif outcome == "collector_error":
        (cart / "evals" / "collect_outcome.py").write_text(
            'def collect_output(state, runtime):\n    raise RuntimeError("fresh collection failed")\n'
        )
    monkeypatch.setattr(
        "looplet.backends.make_backend", lambda **kwargs: pytest.fail("no provider")
    )
    capsys.readouterr()
    workspace = tmp_path / "replay workspace"
    assert (
        main(
            [
                "replay",
                str(original.directory),
                "--cartridge",
                str(cart),
                "--workspace",
                str(workspace),
                "--require-completed",
            ]
        )
        == 0
    )
    output = capsys.readouterr()
    command = next(
        line.strip().removeprefix("Grade: ")
        for line in output.out.splitlines()
        if line.strip().startswith("Grade: ")
    )
    replayed = load_eval_run(next((workspace / ".looplet" / "traces").iterdir()))
    assert replayed.context.expected == original.context.expected
    if outcome == "collector_error":
        assert "file_contents" not in replayed.context.artifacts
        assert any(
            result.name == "collector:collect_output" and result.label == "error"
            for result in replayed.results
        )
    else:
        assert replayed.context.artifacts["file_contents"] == (
            "changed result" if outcome == "changed_tool" else content
        )
        assert replayed.results == []
    assert main(shlex.split(command)[1:]) == (0 if outcome == "unchanged" else 1)
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] is (outcome == "unchanged")
    assert report["valid"] is (outcome != "collector_error")
    assert report["cases"][0]["id"] == "make_greeting"


@pytest.mark.parametrize("skill_file", [False, True])
def test_cli_replay_explains_skill_bundle_format(tmp_path, monkeypatch, capsys, skill_file):
    from looplet.__main__ import main

    bundle = Path(__file__).parent / "fixtures" / "coder_skill_bundle"
    monkeypatch.setattr("looplet.bundles.load_skill_bundle", lambda *args: pytest.fail("no import"))
    workspace = tmp_path / "replayed"
    assert (
        main(
            [
                "replay",
                str(tmp_path / "capture"),
                "--cartridge",
                str(bundle / "SKILL.md" if skill_file else bundle),
                "--workspace",
                str(workspace),
                "--task",
                "Review this repository",
                "--json",
            ]
        )
        == 1
    )
    output = capsys.readouterr()
    assert output.out == ""
    assert "not skill bundles" in output.err
    assert "load_skill_bundle() with replay_loop()" in output.err
    assert "#replay-skill-bundles" in output.err
    assert "cartridge not found" not in output.err
    assert not workspace.exists()


def test_cli_replay_executes_changed_tools(tmp_path, monkeypatch, capsys):
    from looplet.__main__ import main

    cart = _make_cartridge(tmp_path)
    original = run_cartridge_evals(
        cart, llm=MockLLMBackend(_scripted()), output_dir=tmp_path / "original"
    )[0].directory
    original_contents = (original / "workspace" / "greeting.py").read_text()
    implementation = cart / "tools" / "write_file" / "execute.py"
    implementation.write_text(
        _WRITE_EXEC.replace(
            "target.write_text(content)", 'target.write_text(content + "\\nreplayed = True\\n")'
        )
    )
    monkeypatch.setattr(
        "looplet.backends.make_backend", lambda **kwargs: pytest.fail("no provider")
    )
    capsys.readouterr()
    workspace = tmp_path / "changed-tool-replay"
    assert (
        main(
            [
                "replay",
                str(original),
                "--cartridge",
                str(cart),
                "--workspace",
                str(workspace),
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["completed"]
    assert (workspace / "greeting.py").read_text() == original_contents + "\nreplayed = True\n"
    assert (original / "workspace" / "greeting.py").read_text() == original_contents


@pytest.mark.parametrize("python_test", [False, True])
def test_cli_eval_init_prints_runnable_next_steps(tmp_path, capsys, python_test):
    import subprocess
    import sys

    from looplet.__main__ import main

    definitions = tmp_path / "project with spaces" / "evals"
    arguments = ["eval", "init", str(definitions)]
    if python_test:
        arguments.append("--python")
    assert main(arguments) == 0
    output = capsys.readouterr()
    assert "Check: looplet eval check" in output.out
    starters = list(definitions.glob("test_agent*.py"))
    assert len(starters) == int(python_test)
    assert main(["eval", "check", str(definitions), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True
    if not python_test:
        return
    assert "Test: python -m pytest" in output.out
    starter = starters[0]
    command = [sys.executable, "-m", "pytest", str(starter), "-q"]
    passing = subprocess.run(
        command, cwd=definitions.parent, capture_output=True, text=True, timeout=20
    )
    assert passing.returncode == 0, passing.stdout + passing.stderr
    case_path = definitions / "cases" / "hello.json"
    case = json.loads(case_path.read_text())
    case["expected"]["content"] = "The grader must reject the observed hello output."
    case_path.write_text(json.dumps(case))
    failing = subprocess.run(
        command, cwd=definitions.parent, capture_output=True, text=True, timeout=20
    )
    assert failing.returncode == 1, failing.stdout + failing.stderr
    assert "1 failed" in failing.stdout


def test_cli_eval_init_python_preserves_case_marks(tmp_path, capsys):
    import subprocess
    import sys

    from looplet.__main__ import main

    definitions = tmp_path / "evals"
    assert main(["eval", "init", str(definitions), "--python"]) == 0
    capsys.readouterr()
    case_path = definitions / "cases" / "hello.json"
    case = json.loads(case_path.read_text())
    case["marks"] = ["smoke"]
    case_path.write_text(json.dumps(case))
    for selection, exit_code, expected in [
        ("smoke", 0, "1 passed"),
        ("not smoke", 5, "1 deselected"),
    ]:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                str(definitions),
                "-q",
                "-m",
                selection,
                "-o",
                "markers=smoke: Fast eval cases.",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert completed.returncode == exit_code, completed.stdout + completed.stderr
        assert expected in completed.stdout


@pytest.mark.parametrize(
    "relative", ["cases/hello.json", "eval_outcome.py", "test_agent.py", "test_agent_custom.py"]
)
def test_cli_eval_init_python_preserves_existing_files(tmp_path, capsys, relative):
    from looplet.__main__ import main

    definitions = tmp_path / "evals"
    existing = definitions / relative
    existing.parent.mkdir(parents=True)
    existing.write_text("user-owned content\n")
    assert main(["eval", "init", str(definitions), "--python"]) == 1
    assert "Refusing to overwrite" in capsys.readouterr().err
    assert existing.read_text() == "user-owned content\n"
    assert [path for path in definitions.rglob("*") if path.is_file()] == [existing]


@pytest.mark.parametrize("custom_names", [False, True])
def test_cli_eval_init_adds_python_test_to_existing_definitions(tmp_path, capsys, custom_names):
    import subprocess
    import sys

    from looplet.__main__ import main

    definitions = tmp_path / "project with spaces" / "evals"
    assert main(["eval", "init", str(definitions)]) == 0
    capsys.readouterr()
    if custom_names:
        (definitions / "eval_outcome.py").rename(definitions / "eval_custom.py")
        (definitions / "cases" / "hello.json").rename(definitions / "cases" / "custom.json")
    preserved = {path: path.read_bytes() for path in definitions.rglob("*") if path.is_file()}

    with patch(
        "looplet.evals.load_evals", side_effect=AssertionError("Imported authored definitions")
    ):
        assert main(["eval", "init", str(definitions), "--python"]) == 0
    assert "Test: python -m pytest" in capsys.readouterr().out
    assert all(path.read_bytes() == content for path, content in preserved.items())
    assert len(list(definitions.glob("test_agent*.py"))) == 1
    assert {path.name for path in definitions.glob("eval_*.py")} == {
        "eval_custom.py" if custom_names else "eval_outcome.py"
    }
    generated = {path: path.read_bytes() for path in definitions.rglob("*") if path.is_file()}
    assert main(["eval", "init", str(definitions), "--python"]) == 1
    assert "Refusing to overwrite" in capsys.readouterr().err
    assert all(path.read_bytes() == content for path, content in generated.items())
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", str(definitions), "-q"],
        cwd=definitions.parent,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_cli_eval_init_python_collects_multiple_suites(tmp_path, capsys):
    import subprocess
    import sys

    from looplet.__main__ import main

    suites = [tmp_path / name / "evals" for name in ("agent_a", "agent_b")]
    for definitions in suites:
        assert main(["eval", "init", str(definitions), "--python"]) == 0
    capsys.readouterr()
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", *(str(path) for path in suites), "-q"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.parametrize("json_output", [False, True])
@pytest.mark.parametrize("save_evidence", [False, True])
def test_cli_eval_exposes_failed_grader_explanations(
    tmp_path, monkeypatch, capsys, json_output, save_evidence
):
    import looplet.evals as evaluation
    from looplet import EvalResult, eval_mark
    from looplet.__main__ import main

    cart = _make_cartridge(tmp_path)
    load_original = evaluation.load_cartridge_evals

    @eval_mark("required")
    def eval_validation(ctx):
        return EvalResult(
            score=0.0,
            label="fail",
            explanation="No validation result was collected",
            details=["The host did not supply validation evidence."],
        )

    def eval_success(ctx):
        return EvalResult(score=1.0, explanation="Passing grader detail")

    def load_definitions(*arguments, **keywords):
        return load_original(*arguments, **keywords)._replace(
            graders=[eval_validation, eval_success]
        )

    monkeypatch.setattr(evaluation, "load_cartridge_evals", load_definitions)
    monkeypatch.setattr(
        "looplet.backends.make_backend", lambda **kwargs: MockLLMBackend(_scripted())
    )
    arguments = ["eval", "run", str(cart)]
    if save_evidence:
        arguments.extend(["--out", str(tmp_path / "records")])
    else:
        arguments.append("--no-save")
    if json_output:
        arguments.append("--json")
    assert main(arguments) == 1
    output = capsys.readouterr()
    assert not output.err
    assert "No validation result was collected" in output.out
    assert "The host did not supply validation evidence." in output.out
    if json_output:
        report = json.loads(output.out)
        assert report["passed"] is False
        assert "Passing grader detail" in output.out
    else:
        assert "make_greeting" in output.out
        assert "eval_validation" in output.out
        assert "Passing grader detail" not in output.out


@pytest.mark.parametrize("saved_case", [False, True])
@pytest.mark.parametrize("original_budget", [1, 2])
@pytest.mark.parametrize(
    ("native_tools", "batched_turn"), [(False, False), (True, False), (True, True)]
)
def test_cli_replay_restores_task_and_bounds_default_budget(
    tmp_path, monkeypatch, capsys, saved_case, original_budget, native_tools, batched_turn
):
    from looplet.__main__ import main

    cart = _make_cartridge(tmp_path)
    (cart / "runtime.yaml").write_text(f"use_native_tools: {str(native_tools).lower()}\n")
    responses = _scripted()
    if batched_turn:
        responses = [json.dumps({"tools": [json.loads(response) for response in responses]})]
    if saved_case:
        original = run_cartridge_evals(
            cart,
            llm=MockLLMBackend(responses),
            output_dir=tmp_path / "original",
            max_steps=original_budget,
        )[0].directory
    else:
        project = tmp_path / "project"
        project.mkdir()
        original = tmp_path / "original"
        arguments = [
            "run",
            str(cart),
            "Write greeting.py",
            "--project-root",
            str(project),
            "--trace-dir",
            str(original),
            "--max-steps",
            str(original_budget),
            "--json",
        ]
        for response in responses:
            arguments.extend(["--scripted-response", response])
        assert main(arguments) == int(original_budget == 1)
    snapshot = {
        path.relative_to(original): path.read_bytes()
        for path in original.rglob("*")
        if path.is_file()
    }
    monkeypatch.setattr(
        "looplet.backends.make_backend", lambda **kwargs: pytest.fail("no provider")
    )
    capsys.readouterr()
    workspace = tmp_path / "replayed"
    assert main(
        [
            "replay",
            str(original),
            "--cartridge",
            str(cart),
            "--workspace",
            str(workspace),
            "--require-completed",
            "--json",
        ]
    ) == (1 if original_budget == 1 else 0)
    output = capsys.readouterr()
    completion = json.loads(output.out)
    assert completion["completed"] is (original_budget == 2)
    assert completion["termination_reason"] == (
        "budget_exhausted" if original_budget == 1 else "done"
    )
    assert completion["steps"] == original_budget
    assert "replay exhausted" not in output.err
    replayed = json.loads((Path(completion["trace_dir"]) / "trajectory.json").read_text())
    assert replayed["task"]["goal"] == "Write greeting.py"
    assert (workspace / "greeting.py").is_file()
    assert snapshot == {
        path.relative_to(original): path.read_bytes()
        for path in original.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("explicit_task", [False, True])
@pytest.mark.parametrize(
    "recorded_task",
    [
        None,
        {
            "goal": "Recorded original task",
            "ticket": {"id": 7},
            "files": {"private.txt": "not agent task data"},
            "expected": {"private_marker": "ORACLE_ONLY_FOR_GRADING"},
        },
        "invalid task",
        {"files": {}, "expected": {"private_marker": "ORACLE_ONLY_FOR_GRADING"}},
    ],
)
def test_cli_raw_replay_uses_saved_task_or_requires_override(
    tmp_path, monkeypatch, capsys, explicit_task, recorded_task
):
    from looplet import ProvenanceSink
    from looplet.__main__ import main

    cart = _make_cartridge(tmp_path)
    sink = ProvenanceSink(tmp_path / "raw")
    backend = sink.wrap_llm(MockLLMBackend(_scripted()))
    backend.generate("original task")
    backend.generate("original task after tool")
    trace = sink.flush()
    if recorded_task is not None:
        (trace / "trajectory.json").write_text(
            json.dumps({"run_id": "raw-capture", "task": recorded_task})
        )
    monkeypatch.setattr(
        "looplet.backends.make_backend", lambda **kwargs: pytest.fail("no provider")
    )
    workspace = tmp_path / "raw replay"
    arguments = [
        "replay",
        str(trace),
        "--cartridge",
        str(cart),
        "--workspace",
        str(workspace),
        "--json",
    ]
    if explicit_task:
        arguments.extend(["--task", "Write greeting.py"])
    has_saved_task = isinstance(recorded_task, dict) and "goal" in recorded_task
    assert main(arguments) == (0 if explicit_task or has_saved_task else 1)
    output = capsys.readouterr()
    if explicit_task or has_saved_task:
        completion = json.loads(output.out)
        assert completion["completed"]
        replay_trace = Path(completion["trace_dir"])
        replayed = json.loads((replay_trace / "trajectory.json").read_text())
        assert replayed["task"] == (
            {"goal": "Write greeting.py"}
            if explicit_task
            else {"goal": "Recorded original task", "ticket": {"id": 7}}
        )
        assert "ORACLE_ONLY_FOR_GRADING" not in (replay_trace / "call_00_prompt.txt").read_text()
    else:
        assert "raw traces need --task" in output.err
        assert not workspace.exists()


@pytest.mark.parametrize("layout", ["root", "cases", "file", "jsonl"])
def test_cli_cases_browses_initialized_eval_paths(tmp_path, capsys, layout):
    from looplet.__main__ import main

    root = tmp_path / "evals"
    assert main(["eval", "init", str(root)]) == 0
    capsys.readouterr()
    case_file = root / "cases/hello.json"
    payload = json.loads(case_file.read_text())
    (root / "eval_outcome.py").write_text("raise AssertionError('must not import graders')\n")
    if layout == "root":
        selected = root
    elif layout == "cases":
        selected = root / "cases"
    elif layout == "file":
        selected = case_file
    else:
        selected = tmp_path / "cases.jsonl"
        selected.write_text(json.dumps(payload) + "\n")
    assert main(["eval", "cases", "ls", str(selected)]) == 0
    listing = capsys.readouterr().out
    assert "hello" in listing
    assert payload["task"]["goal"] in listing
    assert main(["eval", "cases", "show", str(selected), "hello"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["id"] == "hello"
    assert shown["task"] == payload["task"]


def test_cli_cases_eval_root_reports_duplicate_ids(tmp_path, capsys):
    from looplet.__main__ import main

    root = tmp_path / "evals"
    assert main(["eval", "init", str(root)]) == 0
    capsys.readouterr()
    (root / "cases/duplicate.json").write_bytes((root / "cases/hello.json").read_bytes())
    assert main(["eval", "cases", "ls", str(root)]) == 1
    output = capsys.readouterr().out
    assert "duplicate" in output.lower()
    assert "hello" in output


def test_cli_raw_replay_seeds_input_directory(tmp_path, monkeypatch, capsys):
    from looplet.__main__ import main

    source = tmp_path / "seed inputs"
    cart = _make_cartridge(source)
    (cart / "tools/write_file/execute.py").write_text(
        _WRITE_EXEC.replace(
            "    target = root / path",
            '    content = (root / "inputs/source.txt").read_text() + content\n'
            "    target = root / path",
        )
    )
    (source / "inputs/empty").mkdir(parents=True)
    (source / "inputs/source.txt").write_text("observed seed input\n")
    (source / "inputs/data.bin").write_bytes(b"\x00\x80\xff")
    (source / "inputs/data.bin").chmod(0o750)
    for metadata in (".git", ".looplet"):
        (source / metadata).mkdir()
        (source / metadata / "private.txt").write_text("not a replay input")
    original = source / "captured trace"
    arguments = [
        "run",
        str(cart),
        "Write greeting.py",
        "--project-root",
        str(source),
        "--trace-dir",
        str(original),
        "--json",
    ]
    for response in _scripted():
        arguments.extend(["--scripted-response", response])
    assert main(arguments) == 0
    capsys.readouterr()
    expected = (source / "greeting.py").read_bytes()
    (source / "greeting.py").unlink()
    source_before = {
        path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()
    }
    trace_before = {
        path.relative_to(original): path.read_bytes()
        for path in original.rglob("*")
        if path.is_file()
    }
    monkeypatch.setattr(
        "looplet.backends.make_backend", lambda **kwargs: pytest.fail("no provider")
    )
    fresh = tmp_path / "fresh replay"
    assert (
        main(
            [
                "replay",
                str(original),
                "--cartridge",
                str(cart),
                "--workspace",
                str(fresh),
                "--seed-from",
                str(source),
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["completed"]
    assert (fresh / "greeting.py").read_bytes() == expected
    assert (fresh / "inputs/data.bin").read_bytes() == b"\x00\x80\xff"
    assert stat.S_IMODE((fresh / "inputs/data.bin").stat().st_mode) == stat.S_IMODE(
        (source / "inputs/data.bin").stat().st_mode
    )
    assert (fresh / "inputs/empty").is_dir()
    assert not (fresh / ".git").exists()
    assert not (fresh / ".looplet/private.txt").exists()
    assert not (fresh / original.name).exists()
    assert not (fresh / cart.name).exists()
    assert source_before == {
        path.relative_to(source): path.read_bytes() for path in source.rglob("*") if path.is_file()
    }
    assert trace_before == {
        path.relative_to(original): path.read_bytes()
        for path in original.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "file",
        "source_symlink",
        "symlink_file",
        "symlink_directory",
        "fifo",
        "nested_workspace",
        "trace_source",
        "cartridge_source",
        "saved_case",
    ],
)
def test_cli_replay_rejects_invalid_seed_before_authored_load(
    tmp_path, monkeypatch, capsys, failure
):
    from looplet import ProvenanceSink
    from looplet.__main__ import main

    cart = _make_cartridge(tmp_path)
    sink = ProvenanceSink(tmp_path / "trace")
    sink.wrap_llm(MockLLMBackend(_scripted())).generate("captured response")
    trace = sink.flush()
    source = tmp_path / "seed"
    fresh = tmp_path / "fresh"
    if failure == "file":
        source.write_text("not a directory")
    elif failure == "source_symlink":
        source.symlink_to(tmp_path / "outside", target_is_directory=True)
    elif failure == "trace_source":
        source = trace
    elif failure == "cartridge_source":
        source = cart
    elif failure != "missing":
        source.mkdir()
        if failure.startswith("symlink_"):
            (source / "linked").symlink_to(
                tmp_path / "outside", target_is_directory=failure == "symlink_directory"
            )
        elif failure == "fifo":
            if not hasattr(os, "mkfifo"):
                pytest.skip("FIFOs are not supported")
            os.mkfifo(source / "pipe")
        elif failure == "nested_workspace":
            fresh = source / "nested"
        elif failure == "saved_case":
            (trace / "case.json").write_text(json.dumps(_CASE))
    monkeypatch.setattr(
        "looplet.cartridge_to_preset", lambda *args, **kwargs: pytest.fail("no authored load")
    )
    assert (
        main(
            [
                "replay",
                str(trace),
                "--cartridge",
                str(cart),
                "--workspace",
                str(fresh),
                "--task",
                "Write greeting.py",
                "--seed-from",
                str(source),
                "--json",
            ]
        )
        == 1
    )
    output = capsys.readouterr()
    assert not output.out
    assert "cannot prepare replay" in output.err
    assert "Traceback" not in output.err
    assert not fresh.exists()


@pytest.mark.parametrize(
    "failure",
    [
        "existing_workspace",
        "symlink_workspace",
        "nested_workspace",
        "missing_calls",
        "invalid_budget",
    ],
)
def test_cli_replay_preflights_before_authored_load(tmp_path, monkeypatch, capsys, failure):
    from looplet import ProvenanceSink
    from looplet.__main__ import main

    cart = _make_cartridge(tmp_path)
    sink = ProvenanceSink(tmp_path / "trace")
    sink.wrap_llm(MockLLMBackend(_scripted())).generate("original task")
    trace = sink.flush()
    workspace = tmp_path / "fresh"
    if failure == "existing_workspace":
        workspace.mkdir()
        (workspace / "keep.txt").write_text("untouched")
    elif failure == "symlink_workspace":
        workspace.symlink_to(tmp_path / "symlink-target", target_is_directory=True)
    elif failure == "nested_workspace":
        workspace = trace / "nested"
    elif failure == "missing_calls":
        (trace / "call_00_response.txt").unlink()
    arguments = [
        "replay",
        str(trace),
        "--cartridge",
        str(cart),
        "--workspace",
        str(workspace),
        "--task",
        "Write greeting.py",
        "--json",
    ]
    if failure == "invalid_budget":
        arguments.extend(["--max-steps", "0"])

    def unexpected_load(*args, **kwargs):
        pytest.fail("invalid replay must fail before authored cartridge load")

    monkeypatch.setattr("looplet.cartridge_to_preset", unexpected_load)
    assert main(arguments) == 1
    output = capsys.readouterr()
    assert not output.out
    assert "cannot prepare replay" in output.err
    assert "Traceback" not in output.err
    if failure == "existing_workspace":
        assert (workspace / "keep.txt").read_text() == "untouched"
    elif failure == "symlink_workspace":
        assert workspace.is_symlink()
        assert not (tmp_path / "symlink-target").exists()
    else:
        assert not workspace.exists()


@pytest.mark.parametrize("json_output", [False, True])
def test_cli_no_save_explicitly_disables_evidence(tmp_path, monkeypatch, capsys, json_output):
    cart = _make_cartridge(tmp_path)
    monkeypatch.setattr(
        "looplet.backends.make_backend", lambda **kwargs: MockLLMBackend(_scripted())
    )
    arguments = ["run", str(cart), "--no-save"]
    if json_output:
        arguments.append("--json")
    assert eval_cli(arguments) == 0
    output = capsys.readouterr()
    if json_output:
        assert json.loads(output.out)["output_dir"] is None
    else:
        assert "evidence not saved (--no-save)" in output.out
    assert not (tmp_path / ".looplet").exists()


def test_cli_no_save_rejects_explicit_output_before_backend(tmp_path, monkeypatch):
    cart = _make_cartridge(tmp_path)

    def unexpected_backend(**kwargs):
        pytest.fail("must reject conflicting output options before backend setup")

    monkeypatch.setattr("looplet.backends.make_backend", unexpected_backend)
    with pytest.raises(SystemExit) as stopped:
        eval_cli(["run", str(cart), "--no-save", "--out", str(tmp_path / "runs")])
    assert stopped.value.code == 2
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("json_output", [False, True])
def test_cli_unwritable_default_output_fails_before_model_call(
    tmp_path, monkeypatch, capsys, json_output
):
    cart = _make_cartridge(tmp_path)
    backend = MockLLMBackend(_scripted())
    original_mkdir = Path.mkdir

    def fail_evidence_directory(directory, *args, **kwargs):
        if directory.is_relative_to(tmp_path / ".looplet"):
            raise PermissionError("read-only evidence directory")
        return original_mkdir(directory, *args, **kwargs)

    monkeypatch.setattr("looplet.backends.make_backend", lambda **kwargs: backend)
    monkeypatch.setattr(Path, "mkdir", fail_evidence_directory)
    arguments = ["run", str(cart)] + (["--json"] if json_output else [])
    assert eval_cli(arguments) == 1
    output = capsys.readouterr()
    if json_output:
        assert not output.out
    assert "read-only evidence directory" in output.err
    assert "writable --out" in output.err and "--no-save" in output.err
    assert "Traceback" not in output.err
    assert backend.calls == 0


def test_cli_human_table_aligns_long_names_and_metrics(tmp_path, monkeypatch, capsys):
    cart = _make_cartridge(tmp_path)
    (cart / "evals" / "eval_metrics.py").write_text(
        "def eval_extremely_long_metric_grader_name(ctx):\n"
        "    return {'observed_artifact_count_exceeding_column_width': 1234567890.0}\n"
    )
    monkeypatch.setattr(
        "looplet.backends.make_backend", lambda **kwargs: MockLLMBackend(_scripted())
    )
    assert eval_cli(["run", str(cart), "--no-save"]) == 0
    output = capsys.readouterr().out.splitlines()
    header = next(line for line in output if line.startswith("case "))
    row = next(line for line in output if line.startswith("make_greeting "))
    assert [cell.strip() for cell in header.split("|")] == [
        "case",
        "eval_completed",
        "eval_expected_available",
        "eval_extremely_long_metric_grader_name",
        "eval_judge_quality",
        "eval_wrote_file",
    ]
    assert "observed_artifact_count_exceeding_column_width=1.23457e+09" in row
    assert [index for index, character in enumerate(header) if character == "|"] == [
        index for index, character in enumerate(row) if character == "|"
    ]
    assert len(header) == len(row)


@pytest.mark.parametrize("json_output", [False, True])
@pytest.mark.parametrize("case_ids", [("typo",), ("make_greeting", "typo")])
def test_cli_run_unknown_case_returns_failure(
    tmp_path: Path, capsys, json_output, case_ids
) -> None:
    cart = _make_cartridge(tmp_path)
    arguments = ["run", str(cart), "--judge-model", "unused-judge"]
    for case_id in case_ids:
        arguments.extend(["--case", case_id])
    if json_output:
        arguments.append("--json")
    with patch("looplet.cli.build_cli_backend") as backend:
        backend.side_effect = AssertionError("Constructed a provider for invalid case ids")
        assert eval_cli(arguments) == 1
    captured = capsys.readouterr()
    assert "Unknown eval case id(s): typo; available: make_greeting" in captured.err
    assert not captured.out
    backend.assert_not_called()
    assert not (tmp_path / ".looplet").exists()


def test_cli_run_rejects_invalid_threshold_before_backend_setup(tmp_path: Path) -> None:
    cart = _make_cartridge(tmp_path)
    assert eval_cli(["run", str(cart), "--threshold", "nan"]) == 1


def test_cli_run_fails_on_evaluator_error(tmp_path: Path, monkeypatch, capsys) -> None:
    cart = _make_cartridge(tmp_path)
    (cart / "evals" / "eval_broken.py").write_text(
        "def eval_broken(ctx):\n    raise RuntimeError('grader broke')\n"
    )
    monkeypatch.setenv("OPENAI_BASE_URL", "http://x")
    import looplet.backends as _backends

    monkeypatch.setattr(
        _backends,
        "make_backend",
        lambda **kw: MockLLMBackend(responses=_scripted()),
    )
    assert eval_cli(["run", str(cart), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    broken = next(
        result for result in payload["cases"][0]["results"] if result["name"] == "eval_broken"
    )
    assert broken["state"] == "grader_error"
    assert broken["error"] == "grader broke"
    assert payload["passed"] is False


def test_cli_run_fails_on_failing_verdict_label(tmp_path: Path, monkeypatch) -> None:
    cart = _make_cartridge(tmp_path)
    (cart / "evals" / "eval_verdict.py").write_text("def eval_verdict(ctx):\n    return 'wrong'\n")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://x")
    import looplet.backends as _backends

    monkeypatch.setattr(
        _backends,
        "make_backend",
        lambda **kw: MockLLMBackend(responses=_scripted()),
    )
    assert eval_cli(["run", str(cart)]) == 1


def test_cli_run_fails_when_required_judge_is_skipped(tmp_path: Path, monkeypatch) -> None:
    cart = _make_cartridge(tmp_path)
    (cart / "evals" / "eval_required.py").write_text(
        "from looplet import eval_mark\n\n"
        "@eval_mark('required')\n"
        "def eval_required_judge(ctx, llm):\n"
        "    raise AssertionError('must not run without a judge')\n"
    )
    monkeypatch.setenv("OPENAI_BASE_URL", "http://x")
    import looplet.backends as _backends

    monkeypatch.setattr(
        _backends,
        "make_backend",
        lambda **kw: MockLLMBackend(responses=_scripted()),
    )
    out = tmp_path / "runs"
    assert eval_cli(["run", str(cart), "--out", str(out)]) == 1
    by_name = {result.name: result for result in load_eval_run(out / "make_greeting").results}
    assert by_name["eval_required_judge"].label == "skipped"
    assert "must not run" not in by_name["eval_required_judge"].explanation


def test_cli_run_fails_on_collector_error(tmp_path: Path, monkeypatch, capsys) -> None:
    cart = _make_cartridge(tmp_path)
    (cart / "evals" / "collect_outcome.py").write_text(
        "def collect_broken(state, runtime):\n    raise RuntimeError('collector broke')\n"
    )
    monkeypatch.setenv("OPENAI_BASE_URL", "http://x")
    import looplet.backends as _backends

    monkeypatch.setattr(
        _backends,
        "make_backend",
        lambda **kw: MockLLMBackend(responses=_scripted()),
    )
    assert eval_cli(["run", str(cart), "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    broken = next(
        result
        for result in payload["cases"][0]["results"]
        if result["name"] == "collector:collect_broken"
    )
    assert broken["state"] == "collector_error"
    assert broken["error"] == "RuntimeError: collector broke"
    assert payload["passed"] is False


# ── CLI preflight / error paths (no live model needed) ───────────


@pytest.mark.parametrize("explanation", ["Expected hello; observed goodbye.", ""])
@pytest.mark.parametrize("verbose", [False, True])
@pytest.mark.parametrize("version", [1, 2])
def test_cli_rescore_shows_failure_explanations(
    tmp_path, capsys, explanation, verbose, version
) -> None:
    cart = _make_cartridge(tmp_path)
    suite = tmp_path / "saved suite"
    run_cartridge_evals(cart, llm=MockLLMBackend(responses=_scripted()), output_dir=suite)
    before = {path: path.read_bytes() for path in suite.rglob("*") if path.is_file()}
    (cart / "evals" / "eval_correctness.py").write_text(
        "from looplet import EvalResult\n\n"
        "def eval_current(ctx):\n"
        "    return EvalResult(name='eval_current', score=0.0, label='fail', "
        f"explanation={explanation!r})\n"
    )
    arguments = [
        str(suite),
        "--evals",
        str(cart / "evals"),
        "--assessment-version",
        str(version),
    ]
    if verbose:
        arguments.append("--verbose")
    assert eval_cli(arguments) == 1
    detail = f"fail: {explanation}" if explanation else "fail"
    assert f"make_greeting/eval_current: {detail}" in capsys.readouterr().out
    assert {path: path.read_bytes() for path in suite.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("passed", [False, True])
@pytest.mark.parametrize("json_output", [False, True])
@pytest.mark.parametrize("version", [1, 2])
def test_cli_rescore_persists_separate_current_assessment(
    tmp_path, monkeypatch, capsys, passed, json_output, version
) -> None:
    cart = _make_cartridge(tmp_path)
    suite = tmp_path / "saved suite"
    run_cartridge_evals(cart, llm=MockLLMBackend(responses=_scripted()), output_dir=suite)
    before = {path: path.read_bytes() for path in suite.rglob("*") if path.is_file()}
    (cart / "evals" / "eval_correctness.py").write_text(
        "def eval_current(ctx):\n    print('grader diagnostic')\n" + f"    return {passed!r}\n"
    )
    target = tmp_path / "current assessment.json"
    arguments = [
        str(suite),
        "--evals",
        str(cart / "evals"),
        "--out",
        str(target),
        "--assessment-version",
        str(version),
    ]
    if json_output:
        arguments.append("--json")
    assert eval_cli(arguments) == int(not passed)
    captured = capsys.readouterr()
    saved = json.loads(target.read_text())
    assert saved["assessment"]["passed"] is passed
    assert saved["assessment"]["version"] == version
    assert saved["evidence"] == {"make_greeting": "saved suite/make_greeting"}
    if json_output:
        assert json.loads(captured.out) == saved["assessment"]
        assert "grader diagnostic" in captured.err
    else:
        assert "New assessment using current graders" in captured.out
        assert str(target) in captured.out
    report_before = target.read_bytes()
    assert eval_cli(arguments) == 1
    assert "could not save assessment" in capsys.readouterr().err
    assert target.read_bytes() == report_before
    assert {path: path.read_bytes() for path in suite.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("damage", ["malformed", "missing", "legacy_missing", "pending"])
@pytest.mark.parametrize("layout", ["case", "suite", "mixed_suite"])
@pytest.mark.parametrize("version", [1, 2])
def test_cli_rescore_retains_all_failed_loads_in_named_assessment(
    tmp_path, capsys, damage, layout, version
) -> None:
    cart = _make_cartridge(tmp_path)
    if layout == "mixed_suite":
        (cart / "evals" / "cases" / "healthy.json").write_text(
            json.dumps({**_CASE, "id": "healthy"})
        )
    suite = tmp_path / "saved suite"
    run_cartridge_evals(cart, llm=MockLLMBackend(responses=_scripted() * 2), output_dir=suite)
    case_dir = suite / "make_greeting"
    if damage == "malformed":
        (case_dir / "trajectory.json").write_text("{\n")
    elif damage == "pending":
        (case_dir / ".artifact.json.pending").write_text("incomplete\n")
    else:
        (case_dir / "trajectory.json").unlink()
        if damage == "legacy_missing":
            (case_dir / "artifact.json").unlink()
    before = {path: path.read_bytes() for path in suite.rglob("*") if path.is_file()}
    (cart / "evals" / "eval_correctness.py").write_text("def eval_current(ctx):\n    return True\n")
    capsys.readouterr()
    target = tmp_path / "invalid assessment.json"
    source = case_dir if layout == "case" else suite
    assert (
        eval_cli(
            [
                str(source),
                "--evals",
                str(cart / "evals"),
                "--out",
                str(target),
                "--assessment-version",
                str(version),
                "--json",
            ]
        )
        == 1
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary == json.loads(target.read_text())["assessment"]
    assert summary["passed"] is False
    if version == 2:
        assert summary["valid"] is False
    assert any(
        "trajectory load failed: make_greeting:" in error for error in summary["integrity_failures"]
    )
    assert [case["id"] for case in summary["cases"]] == (
        ["healthy"] if layout == "mixed_suite" else []
    )
    assert (
        eval_cli(
            [
                str(source),
                "--evals",
                str(cart / "evals"),
                "--assessment-version",
                str(version),
                "--json",
            ]
        )
        == 1
    )
    unsaved = capsys.readouterr()
    if layout == "mixed_suite":
        assert json.loads(unsaved.out)["passed"] is False
    else:
        assert "ERROR make_greeting:" in unsaved.err
    assert {path: path.read_bytes() for path in suite.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("passed", [False, True])
@pytest.mark.parametrize("version", [1, 2])
def test_cli_rescore_links_only_saved_runs_when_reports_share_suite(
    tmp_path, capsys, passed, version
) -> None:
    cart = _make_cartridge(tmp_path)
    suite = tmp_path / "saved suite"
    run_cartridge_evals(cart, llm=MockLLMBackend(responses=_scripted()), output_dir=suite)
    case_dir = suite / "make_greeting"
    before = {path: path.read_bytes() for path in case_dir.rglob("*") if path.is_file()}
    (cart / "evals" / "eval_correctness.py").write_text(
        f"def eval_current(ctx):\n    return {passed!r}\n"
    )
    previous = None
    previous_bytes = None
    for name in ("assessment-one.json", "assessment-two.json"):
        target = suite / name
        assert eval_cli(
            [
                str(suite),
                "--evals",
                str(cart / "evals"),
                "--out",
                str(target),
                "--assessment-version",
                str(version),
                "--json",
            ]
        ) == int(not passed)
        saved = json.loads(target.read_text())
        assert json.loads(capsys.readouterr().out) == saved["assessment"]
        assert saved["assessment"]["passed"] is passed
        assert saved["evidence"] == {"make_greeting": "make_greeting"}
        if previous is not None:
            assert previous.read_bytes() == previous_bytes
        previous, previous_bytes = target, target.read_bytes()
    assert {path: path.read_bytes() for path in case_dir.rglob("*") if path.is_file()} == before


def test_cli_run_help_advertises_json(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        eval_cli(["run", "--help"])
    assert exc.value.code == 0
    assert "--json" in capsys.readouterr().out


def test_cli_run_missing_cartridge() -> None:
    assert eval_cli(["run", "/no/such/cartridge"]) == 1


def test_cli_run_no_evals_dir(tmp_path: Path, monkeypatch) -> None:
    # A cartridge directory with no evals/ → error.
    cart = tmp_path / "empty.cartridge"
    cart.mkdir()
    (cart / "cartridge.json").write_text('{"name": "x", "schema_version": 2}')
    assert eval_cli(["run", str(cart)]) == 1


def test_cli_run_broken_eval_module_fails_preflight(tmp_path: Path) -> None:
    cart = _make_cartridge(tmp_path)
    (cart / "evals" / "eval_broken.py").write_text("def broken(:\n")
    assert eval_cli(["run", str(cart)]) == 1


def test_cli_run_no_backend_configured(tmp_path: Path, monkeypatch) -> None:
    cart = _make_cartridge(tmp_path)
    with patch.dict(os.environ, {}, clear=True):
        assert eval_cli(["run", str(cart)]) == 1


@pytest.mark.parametrize(
    ("environment", "provider"),
    [
        ({"OPENAI_API_KEY": "fixture-key"}, "OpenAIBackend"),
        ({"OPENAI_BASE_URL": "http://localhost:12345/v1"}, "OpenAIBackend"),
        ({"ANTHROPIC_API_KEY": "fixture-key"}, "AnthropicBackend"),
    ],
)
def test_cli_uses_shared_provider_defaults(tmp_path, monkeypatch, environment, provider) -> None:
    from looplet import backends

    cart = _make_cartridge(tmp_path)
    selected = []

    def resolve(**kwargs):
        selected.append(kwargs)
        return MockLLMBackend(_scripted())

    monkeypatch.setattr(getattr(backends, provider), "from_env", resolve)
    with patch.dict(os.environ, environment, clear=True):
        assert eval_cli(["run", str(cart), "--json"]) == 0
    assert selected == [{"model": None}]


def test_cli_judge_model_uses_selected_provider(tmp_path, monkeypatch, capsys) -> None:
    cart = _make_cartridge(tmp_path)
    selected = []

    def resolve(*, model):
        selected.append(model)
        return MockLLMBackend(["0.8"] if model == "judge-model" else _scripted())

    monkeypatch.setattr("looplet.backends.make_backend", resolve)
    assert (
        eval_cli(
            ["run", str(cart), "--model", "agent-model", "--judge-model", "judge-model", "--json"]
        )
        == 0
    )
    assert selected == ["agent-model", "judge-model"]
    report = json.loads(capsys.readouterr().out)
    by_name = {item["name"]: item for item in report["cases"][0]["results"]}
    assert by_name["eval_judge_quality"]["score"] == 0.8


def test_cli_explicit_endpoint_applies_to_agent_and_judge(tmp_path, monkeypatch) -> None:
    cart = _make_cartridge(tmp_path)
    selected = []

    def construct(**kwargs):
        selected.append(kwargs)
        return MockLLMBackend(["0.8"] if kwargs["model"] == "judge-model" else _scripted())

    monkeypatch.setattr("looplet.backends.OpenAIBackend", construct)
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "fixture-key"}, clear=True):
        assert (
            eval_cli(
                [
                    "run",
                    str(cart),
                    "--base-url",
                    "http://localhost:12345/v1",
                    "--model",
                    "agent-model",
                    "--judge-model",
                    "judge-model",
                    "--json",
                ]
            )
            == 0
        )
    assert selected == [
        {"base_url": "http://localhost:12345/v1", "api_key": "x", "model": "agent-model"},
        {"base_url": "http://localhost:12345/v1", "api_key": "x", "model": "judge-model"},
    ]
