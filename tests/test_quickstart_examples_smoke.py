"""Smoke tests for the packaged quickstart agent and copied starter workflows."""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from looplet import MockLLMBackend

pytestmark = pytest.mark.smoke


def test_copied_quickstart_exports_cli_factory(tmp_path):
    from looplet.examples import quickstart

    agent = tmp_path / "my_agent.py"
    agent.write_bytes(Path(quickstart.__file__).read_bytes())
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "looplet",
            "run",
            "my_agent:build",
            "Find the payments owner, then finish.",
            "--scripted-response",
            '{"tool":"lookup_owner","args":{"service":"payments"}}',
            "--scripted-response",
            '{"tool":"done","args":{"service":"payments","owner":"fintech-platform"}}',
            "--max-steps",
            "2",
            "--json",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    outcome = json.loads(result.stdout)
    assert outcome["completed"]
    assert outcome["grading_status"] == "not_graded"
    assert outcome["result"]["owner"] == "fintech-platform"


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("saved_case", [False, True])
@pytest.mark.parametrize("with_evals", [False, True])
def test_copied_quickstart_factory_replays_captured_protocol(
    tmp_path, native, saved_case, with_evals
):
    from looplet import EvalCase, EvalHook, ProvenanceSink, load_eval_run, save_eval_run
    from looplet.examples import quickstart
    from looplet.provenance import _load_trace_calls

    (tmp_path / "my_agent.py").write_bytes(Path(quickstart.__file__).read_bytes())
    source = tmp_path / "captured run"
    sink = ProvenanceSink(dir=source)
    grading = EvalHook(evaluators=[quickstart.eval_owner], expected=quickstart.EXPECTED_OWNER)
    quickstart.run_agent(
        sink.wrap_llm(quickstart.scripted_backend()),
        hooks=[sink.trajectory_hook(), grading],
        use_native_tools=native,
    )
    sink.flush()
    case = (
        EvalCase(
            id="owner",
            task={"goal": "Find the payments owner, then finish."},
            expected=quickstart.EXPECTED_OWNER,
        )
        if saved_case
        else None
    )
    save_eval_run(source, recorder=sink.trajectory_hook(), eval_hook=grading, case=case)
    original = {path: path.read_bytes() for path in source.rglob("*") if path.is_file()}
    arguments = [
        sys.executable,
        "-m",
        "looplet",
        "replay",
        str(source),
        "--factory",
        "my_agent:build",
        "--workspace",
        str(tmp_path / "replay workspace"),
        "--json",
    ]
    if with_evals:
        arguments.extend(["--evals", "my_agent.py"])
    if not saved_case and with_evals:
        seed = tmp_path / "legacy seed inputs"
        seed.mkdir()
        (seed / "notes.txt").write_text("fresh replay input")
        arguments.extend(["--seed-from", str(seed)])
    result = subprocess.run(
        arguments,
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    outcome = json.loads(result.stdout)
    assert outcome["completed"]
    assert outcome["grading_status"] == "not_graded"
    assert outcome["result"]["owner"] == "fintech-platform"
    if not saved_case and with_evals:
        assert (tmp_path / "replay workspace" / "notes.txt").read_text() == "fresh replay input"
    replayed = load_eval_run(outcome["trace_dir"])
    assert replayed.case is not None
    assert replayed.context.expected == quickstart.EXPECTED_OWNER
    assert replayed.case.task == {"goal": "Find the payments owner, then finish."}
    assert (
        "expected"
        not in json.loads((Path(outcome["trace_dir"]) / "trajectory.json").read_text())["task"]
    )
    assert [call["method"] for call in _load_trace_calls(Path(outcome["trace_dir"]))] == [
        call["method"] for call in _load_trace_calls(source)
    ]
    assessed = subprocess.run(
        [
            sys.executable,
            "-m",
            "looplet",
            "eval",
            outcome["trace_dir"],
            "--evals",
            "my_agent.py",
            "--json",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert assessed.returncode == 0, assessed.stdout + assessed.stderr
    assert json.loads(assessed.stdout)["passed"]
    assert {path: path.read_bytes() for path in original} == original


def test_packaged_quickstart_runs_without_authored_files(tmp_path, monkeypatch, capsys):
    from looplet.examples import quickstart

    monkeypatch.chdir(tmp_path)
    first = quickstart.run_agent(quickstart.scripted_backend())
    second = quickstart.run_agent(quickstart.scripted_backend())
    assert first.completed and second.completed
    assert first.output == second.output
    assert first.steps[0] is not second.steps[0]
    assert quickstart.assess_result(first).passed
    assert quickstart.main([]) == 0
    output = capsys.readouterr().out
    assert "Completed: True (done)" in output
    assert "Grade: passed" in output
    assert list(tmp_path.iterdir()) == []


def test_quickstart_failed_grade_explains_expected_and_observed(tmp_path, monkeypatch, capsys):
    from looplet import load_eval_run
    from looplet.__main__ import main
    from looplet.examples import quickstart

    monkeypatch.chdir(tmp_path)
    case = quickstart.owner_case()
    case.expected["owner"] = "security-team"
    case_file = tmp_path / "case.json"
    case_file.write_text(json.dumps({"id": case.id, "task": case.task, "expected": case.expected}))
    trace = tmp_path / "failed capture"
    mismatch = "owner: expected 'security-team', observed 'fintech-platform'."
    assert quickstart.main(["--case", str(case_file), "--capture", str(trace)]) == 1
    assert mismatch in capsys.readouterr().err
    saved = load_eval_run(trace)
    assert saved.context.completed
    assert saved.results[0].explanation == mismatch
    assert "security-team" not in (trace / "manifest.jsonl").read_text()
    assert quickstart.main(["--rescore", str(trace)]) == 1
    assert mismatch in capsys.readouterr().err
    assert main(["inspect", str(trace)]) == 0
    assert mismatch in capsys.readouterr().out
    assert main(["eval", str(trace), "--evals", quickstart.__file__, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["cases"][0]["results"][0]["explanation"] == mismatch


def test_packaged_quickstart_capture_rescore_and_replay(tmp_path, monkeypatch):
    from looplet.examples import quickstart

    monkeypatch.chdir(tmp_path)
    scripted = Mock(wraps=quickstart.scripted_backend)
    monkeypatch.setattr(quickstart, "scripted_backend", scripted)
    trace = tmp_path / "saved-run"
    assert quickstart.main(["--capture", str(trace)]) == 0
    assert scripted.call_count == 1
    before = {
        str(path.relative_to(trace)): path.read_bytes()
        for path in trace.rglob("*")
        if path.is_file()
    }
    assert json.loads((trace / "expected.json").read_text()) == quickstart.EXPECTED_OWNER
    assert "expected" not in json.loads((trace / "trajectory.json").read_text())["task"]
    assert quickstart.main(["--rescore", str(trace)]) == 0
    assert quickstart.main(["--replay", str(trace)]) == 0
    assert scripted.call_count == 1
    assert {
        str(path.relative_to(trace)): path.read_bytes()
        for path in trace.rglob("*")
        if path.is_file()
    } == before


def test_packaged_quickstart_replay_saves_evidence_and_honors_limits(
    tmp_path, monkeypatch, capsys, recwarn
):
    from looplet import load_eval_run
    from looplet.examples import quickstart

    monkeypatch.chdir(tmp_path)
    responses = [
        '{"tool":"lookup_owner","args":{"service":"search"}}',
        '{"tool":"lookup_owner","args":{"service":"payments"}}',
        '{"tool":"done","args":{"service":"payments","owner":"fintech-platform"}}',
    ]
    monkeypatch.setattr(
        quickstart, "scripted_backend", lambda: MockLLMBackend(responses, cycle=False)
    )
    source = tmp_path / "original capture"
    assert quickstart.main(["--capture", str(source), "--max-steps", "3"]) == 0
    original = {path: path.read_bytes() for path in source.rglob("*") if path.is_file()}
    replay = tmp_path / "replayed record"
    assert quickstart.main(["--replay", str(source), "--out", str(replay)]) == 0
    assert load_eval_run(replay).context.completed
    assert len((replay / "manifest.jsonl").read_text().split("\n")) == 4
    assert (
        json.loads((replay / "trajectory.json").read_text())["metadata"]["parent_run_id"]
        == json.loads((source / "trajectory.json").read_text())["run_id"]
    )
    limited = tmp_path / "limited replay"
    assert (
        quickstart.main(["--replay", str(source), "--out", str(limited), "--max-steps", "1"]) == 1
    )
    record = load_eval_run(limited)
    assert record.context.step_count == 1
    assert record.context.stop_reason == "budget_exhausted"
    assert not record.context.completed
    assert "Stop reason: budget_exhausted" in capsys.readouterr().err
    assert not any("differs from LoopConfig" in str(warning.message) for warning in recwarn)
    assert {path: path.read_bytes() for path in source.rglob("*") if path.is_file()} == original


def test_packaged_quickstart_experiments_are_repeat_safe(tmp_path, monkeypatch):
    from looplet import load_eval_run
    from looplet.examples import quickstart

    monkeypatch.chdir(tmp_path)
    assert quickstart.main(["--experiment"]) == 0
    experiments = tmp_path / ".looplet/experiments"
    original = {path: path.read_bytes() for path in experiments.rglob("*") if path.is_file()}
    assert quickstart.main(["--experiment"]) == 0
    assert {path: path.read_bytes() for path in original} == original
    directories = list(experiments.iterdir())
    assert len(directories) == 2
    for directory in directories:
        report = json.loads((directory / "experiment.json").read_text())
        assert report["passed"]
        assert report["stage"] == "complete"
        assert report["stages"] == dict.fromkeys(("capture", "rescore", "replay"), "passed")
        assert report["error"] is None
        assert (directory / ".gitignore").read_text() == "*\n"
        for key in ("capture_dir", "replay_dir"):
            assert not Path(report[key]).is_absolute()
            record = load_eval_run(directory / report[key])
            assert record.context.completed
            assert record.results and all(result.passed for result in record.results)


@pytest.mark.parametrize("failure", ["correctness", "budget"])
@pytest.mark.parametrize("report_file", [False, True])
def test_quickstart_failed_experiment_is_inspectable(
    tmp_path, monkeypatch, capsys, failure, report_file
):
    from looplet import load_eval_run
    from looplet.__main__ import main
    from looplet.examples import quickstart

    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "failed experiment"
    arguments = ["--experiment", "--out", str(directory)]
    if failure == "budget":
        arguments.extend(["--max-steps", "1"])
    else:
        monkeypatch.setattr(
            quickstart, "EXPECTED_OWNER", {"service": "payments", "owner": "security-team"}
        )
    assert quickstart.main(arguments) == 1
    capsys.readouterr()
    report_path = directory / "experiment.json"
    report = json.loads(report_path.read_text())
    assert report["passed"] is False
    assert report["stage"] == "capture"
    assert report["stages"] == {"capture": "failed", "rescore": "not_run", "replay": "not_run"}
    assert report["capture_dir"] == "capture"
    assert report["replay_dir"] is None
    assert not (directory / "replay").exists()
    assert (
        "Stop reason: " + ("budget_exhausted" if failure == "budget" else "done") in report["error"]
    )
    assert (
        "security-team" in report["error"]
        if failure == "correctness"
        else "did not complete" in report["error"]
    )
    assert load_eval_run(directory / "capture").context.completed is (failure == "correctness")
    original = {path: path.read_bytes() for path in directory.rglob("*") if path.is_file()}
    target = report_path if report_file else directory
    assert main(["inspect", str(target)]) == 0
    human = capsys.readouterr().out
    assert "capture: failed" in human
    assert "rescore: not_run" in human and "replay: not_run" in human
    assert "looplet inspect " + shlex.quote(str(directory / "capture")) in human
    assert report["error"] in human
    assert main(["inspect", str(target), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == report
    assert {path: path.read_bytes() for path in original} == original


@pytest.mark.parametrize("stage", ["rescore", "replay"])
def test_quickstart_experiment_records_later_stage_failure(tmp_path, monkeypatch, stage):
    from looplet import load_eval_run
    from looplet.examples import quickstart

    monkeypatch.chdir(tmp_path)
    if stage == "rescore":

        def fail_rescore(*arguments, **options):
            raise AssertionError("controlled rescore failure")

        monkeypatch.setattr(quickstart, "eval_assess", fail_rescore)
    else:
        original = quickstart.replay_agent

        def limited_replay(*arguments, **options):
            return original(*arguments, max_steps=1, **options)

        monkeypatch.setattr(quickstart, "replay_agent", limited_replay)
    directory = tmp_path / "later failure"
    assert quickstart.main(["--experiment", "--out", str(directory)]) == 1
    report = json.loads((directory / "experiment.json").read_text())
    assert report["passed"] is False
    assert report["stage"] == stage and report["stages"][stage] == "failed"
    assert report["stages"]["capture"] == "passed"
    assert load_eval_run(directory / report["capture_dir"]).context.completed
    if stage == "rescore":
        assert report["stages"]["replay"] == "not_run"
        assert report["replay_dir"] is None
        assert "controlled rescore failure" in report["error"]
    else:
        assert report["stages"]["rescore"] == "passed"
        assert (
            load_eval_run(directory / report["replay_dir"]).context.stop_reason
            == "budget_exhausted"
        )
        assert "Stop reason: budget_exhausted" in report["error"]


def test_quickstart_customized_service_keeps_task_and_expectations_together(tmp_path, monkeypatch):
    from looplet import load_eval_run
    from looplet.examples import quickstart

    monkeypatch.chdir(tmp_path)
    expected = {"service": "search", "owner": "discovery"}
    monkeypatch.setattr(quickstart, "EXPECTED_OWNER", expected)
    monkeypatch.setattr(
        quickstart,
        "scripted_backend",
        lambda: MockLLMBackend(
            [
                '{"tool":"lookup_owner","args":{"service":"search"}}',
                '{"tool":"done","args":{"service":"search","owner":"discovery"}}',
            ],
            cycle=False,
        ),
    )
    trace = tmp_path / "search capture"
    assert quickstart.main(["--capture", str(trace)]) == 0
    saved = load_eval_run(trace)
    assert saved.case is not None
    assert saved.case.task == {"goal": "Find the search owner, then finish."}
    assert saved.case.expected == saved.context.expected == expected
    assert saved.context.final_output["service"] == "search"
    assert all(result.passed for result in saved.results)
    assert json.loads((trace / "trajectory.json").read_text())["task"] == saved.case.task


@pytest.mark.parametrize("action", ["--rescore", "--replay"])
@pytest.mark.parametrize("artifact", ["evals.json", "case.json", "trajectory.json"])
def test_exported_quickstart_malformed_evidence_is_actionable(tmp_path, action, artifact):
    from looplet.examples import quickstart

    script = tmp_path / "my_agent.py"
    script.write_bytes(Path(quickstart.__file__).read_bytes())
    original = tmp_path / "intact capture"
    quickstart.capture_agent(quickstart.scripted_backend(), original)
    damaged = tmp_path / "damaged capture"
    shutil.copytree(original, damaged)
    (damaged / artifact).write_text("{\n")
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    result = subprocess.run(
        [sys.executable, str(script), action, str(damaged)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert result.returncode == 1
    assert result.stdout == ""
    assert "error: Could not read saved evidence" in result.stderr
    assert str(damaged) in result.stderr
    assert "Preserve these files" in result.stderr
    assert "--capture NEW_TRACE_DIR" in result.stderr
    assert "Traceback" not in result.stderr
    assert {path: path.read_bytes() for path in before} == before
    assert quickstart.main(["--rescore", str(original)]) == 0


@pytest.mark.parametrize("action", ["--rescore", "--replay"])
def test_quickstart_saved_input_handling_does_not_hide_runtime_errors(
    tmp_path, monkeypatch, action
):
    from looplet.examples import quickstart

    original = tmp_path / "capture"
    quickstart.capture_agent(quickstart.scripted_backend(), original)
    symbol = "eval_assess" if action == "--rescore" else "build"
    monkeypatch.setattr(quickstart, symbol, Mock(side_effect=ValueError("runtime defect")))
    with pytest.raises(ValueError, match="runtime defect"):
        quickstart.main([action, str(original)])


def test_quickstart_explicit_case_survives_python_and_cli_replay(tmp_path, monkeypatch):
    from looplet import load_eval_run
    from looplet.examples import quickstart

    monkeypatch.chdir(tmp_path)
    case = {
        "id": "search-case",
        "task": {"goal": "Identify who owns the search service."},
        "expected": {"service": "search", "owner": "discovery"},
    }
    case_path = tmp_path / "search case.json"
    case_path.write_text(json.dumps(case))
    monkeypatch.setattr(
        quickstart,
        "scripted_backend",
        lambda: MockLLMBackend(
            [
                '{"tool":"lookup_owner","args":{"service":"search"}}',
                '{"tool":"done","args":{"service":"search","owner":"discovery"}}',
            ],
            cycle=False,
        ),
    )
    experiment = tmp_path / "search experiment"
    assert (
        quickstart.main(["--case", str(case_path), "--experiment", "--out", str(experiment)]) == 0
    )
    for directory in (experiment / "capture", experiment / "replay"):
        saved = load_eval_run(directory)
        assert saved.case is not None
        assert saved.case.id == case["id"]
        assert saved.case.task == case["task"]
        assert saved.case.expected == saved.context.expected == case["expected"]
        assert saved.results and all(result.passed for result in saved.results)
        assert json.loads((directory / "trajectory.json").read_text())["task"] == case["task"]
    (tmp_path / "my_agent.py").write_bytes(Path(quickstart.__file__).read_bytes())
    replayed = subprocess.run(
        [
            sys.executable,
            "-m",
            "looplet",
            "replay",
            str(experiment / "capture"),
            "--factory",
            "my_agent:build",
            "--evals",
            "my_agent.py",
            "--workspace",
            str(tmp_path / "CLI replay"),
            "--json",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert replayed.returncode == 0, replayed.stdout + replayed.stderr
    trace = json.loads(replayed.stdout)["trace_dir"]
    assert load_eval_run(trace).context.expected == case["expected"]
    assessed = subprocess.run(
        [sys.executable, "-m", "looplet", "eval", trace, "--evals", "my_agent.py", "--json"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert assessed.returncode == 0, assessed.stdout + assessed.stderr
    assert json.loads(assessed.stdout)["passed"]


@pytest.mark.parametrize("seeded", [False, True])
def test_quickstart_case_rejects_ambiguous_or_seeded_input(tmp_path, seeded):
    from looplet.examples import quickstart

    case = {"id": "owner", "task": {}, "expected": quickstart.EXPECTED_OWNER}
    if seeded:
        case["task"] = {"files": {"input.txt": "private seed"}}
        cases = case
    else:
        cases = [case, {**case, "id": "other"}]
    case_path = tmp_path / "cases.json"
    case_path.write_text(json.dumps(cases))
    with pytest.raises(SystemExit) as error:
        quickstart.main(["--case", str(case_path)])
    assert error.value.code == 2
    assert list(tmp_path.iterdir()) == [case_path]


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("json_text", [False, True])
def test_packaged_quickstart_live_capture_uses_the_same_agent(
    tmp_path, monkeypatch, provider, json_text
):
    from looplet import load_eval_run
    from looplet.examples import quickstart

    monkeypatch.chdir(tmp_path)
    backend = quickstart.scripted_backend()
    factory = Mock(return_value=backend)
    adapter = "OpenAIBackend" if provider == "openai" else "AnthropicBackend"
    monkeypatch.setattr(f"looplet.{adapter}.from_env", factory)
    monkeypatch.setattr(
        quickstart, "scripted_backend", Mock(side_effect=AssertionError("scripted"))
    )
    arguments = ["--capture", "live", "--backend", provider]
    if json_text:
        arguments.append("--json-text")
    assert quickstart.main(arguments) == 0
    factory.assert_called_once_with()
    assert backend.calls == 2
    assert load_eval_run(tmp_path / "live").context.completed


@pytest.mark.parametrize(
    "arguments",
    [
        ["--replay", "missing", "--backend", "openai"],
        ["--rescore", "missing", "--max-steps", "1"],
        ["--out", "unused"],
        ["--replay", "missing", "--case", "unused"],
        ["--rescore", "missing", "--case", "unused"],
        ["--json"],
        ["--experiment", "--json"],
        ["--backend", "openai", "--json"],
    ],
)
def test_packaged_quickstart_rejects_ignored_options(arguments, monkeypatch):
    from looplet.examples import quickstart

    scripted = Mock(side_effect=AssertionError("unexpected scripted backend"))
    provider = Mock(side_effect=AssertionError("unexpected provider setup"))
    monkeypatch.setattr(quickstart, "scripted_backend", scripted)
    monkeypatch.setattr(quickstart.OpenAIBackend, "from_env", provider)
    with pytest.raises(SystemExit) as error:
        quickstart.main(arguments)
    assert error.value.code == 2
    scripted.assert_not_called()
    provider.assert_not_called()


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("missing provider settings"),
        ImportError("missing provider extra"),
        ValueError("invalid provider settings"),
    ],
)
def test_packaged_quickstart_provider_setup_errors_are_actionable(
    tmp_path, monkeypatch, capsys, provider, failure
):
    from looplet.examples import quickstart

    adapter = quickstart.OpenAIBackend if provider == "openai" else quickstart.AnthropicBackend
    setup = Mock(side_effect=failure)
    monkeypatch.setattr(adapter, "from_env", setup)
    output = tmp_path / "experiment"
    assert quickstart.main(["--backend", provider, "--experiment", "--out", str(output)]) == 1
    setup.assert_called_once_with()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"error: {provider} setup failed: {failure}" in captured.err
    assert f"https://hsaghir.com/looplet/install/#configure-{provider}" in captured.err
    assert "Traceback" not in captured.err
    assert not output.exists()


def test_packaged_quickstart_stop_is_explicit(tmp_path, monkeypatch, capsys):
    from looplet.examples import quickstart

    monkeypatch.chdir(tmp_path)
    backend = quickstart.scripted_backend()
    stopped = quickstart.stop_after_lookup(backend)
    assert backend.calls == 1
    assert stopped.termination_reason == "stream_closed"
    assert not stopped.completed
    assert [step.tool_call.tool for step in stopped.steps] == ["lookup_owner"]
    assert quickstart.main(["--stop-after-lookup"]) == 0
    output = capsys.readouterr().out
    assert "Completed: False (stream_closed)" in output
    assert "Grade: passed" not in output


def test_packaged_quickstart_launcher_propagates_failure(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "looplet.examples.quickstart", "--max-steps", "1"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1, result.stderr
    assert "budget_exhausted" in result.stdout


@pytest.mark.parametrize("max_steps, stop_reason", [(1, "budget_exhausted"), (2, "done")])
def test_packaged_quickstart_failed_capture_reports_saved_evidence(
    tmp_path, monkeypatch, capsys, max_steps, stop_reason
):
    from looplet import load_eval_run
    from looplet.__main__ import main
    from looplet.examples import quickstart

    if max_steps == 2:
        monkeypatch.setattr(quickstart, "EXPECTED_OWNER", {"service": "payments", "owner": "wrong"})
    trace = tmp_path / "saved run"

    assert quickstart.main(["--capture", str(trace), "--max-steps", str(max_steps)]) == 1
    output = capsys.readouterr()
    assert "eval_owner:" in output.err
    explanation = (
        "Run did not complete; stop reason: budget_exhausted."
        if max_steps == 1
        else "owner: expected 'wrong', observed 'fintech-platform'."
    )
    assert explanation in output.err
    assert f"Stop reason: {stop_reason}" in output.err
    command = next(
        line.removeprefix("Inspect with: ")
        for line in output.err.splitlines()
        if line.startswith("Inspect with: ")
    )
    assert shlex.split(command) == ["looplet", "inspect", str(trace)]
    assert load_eval_run(trace).context.stop_reason == stop_reason
    before = {
        str(path.relative_to(trace)): path.read_bytes()
        for path in trace.rglob("*")
        if path.is_file()
    }
    assert main(["inspect", str(trace)]) == 0
    assert stop_reason in capsys.readouterr().out
    assert {
        str(path.relative_to(trace)): path.read_bytes()
        for path in trace.rglob("*")
        if path.is_file()
    } == before


def test_packaged_quickstart_capture_launcher_reports_recovery(tmp_path):
    trace = tmp_path / "saved run"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "looplet.examples.quickstart",
            "--capture",
            str(trace),
            "--max-steps",
            "1",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 1
    assert "Stop reason: budget_exhausted" in result.stderr
    assert "Inspect with: looplet inspect" in result.stderr
    assert str(trace) in result.stderr
    assert (trace / "trajectory.json").is_file()


def test_packaged_quickstart_preserves_existing_capture(tmp_path):
    from looplet.examples import quickstart

    trace = tmp_path / "saved-run"
    assert quickstart.main(["--capture", str(trace)]) == 0
    before = {
        str(path.relative_to(trace)): path.read_bytes()
        for path in trace.rglob("*")
        if path.is_file()
    }
    assert quickstart.main(["--capture", str(trace)]) == 1
    assert {
        str(path.relative_to(trace)): path.read_bytes()
        for path in trace.rglob("*")
        if path.is_file()
    } == before


def test_packaged_quickstart_failed_rescore_returns_nonzero(tmp_path, monkeypatch):
    from looplet.examples import quickstart

    trace = tmp_path / "saved-run"
    assert quickstart.main(["--capture", str(trace)]) == 0
    monkeypatch.setattr(quickstart, "eval_owner", lambda context: False)
    assert quickstart.main(["--rescore", str(trace)]) == 1


@pytest.mark.parametrize("passed", [False, True])
def test_quickstart_rescore_saves_new_verdict_without_replacing_capture(
    tmp_path, monkeypatch, capsys, passed
):
    from looplet import load_eval_run
    from looplet.examples import quickstart

    trace = tmp_path / "saved run"
    assert quickstart.main(["--capture", str(trace)]) == 0
    capsys.readouterr()
    before = {path: path.read_bytes() for path in trace.rglob("*") if path.is_file()}
    monkeypatch.setattr(quickstart, "eval_owner", lambda context: passed)
    monkeypatch.setattr(
        quickstart, "scripted_backend", Mock(side_effect=AssertionError("no agent"))
    )
    target = tmp_path / "new assessment.json"
    assert quickstart.main(["--rescore", str(trace), "--out", str(target)]) == int(not passed)
    captured = capsys.readouterr()
    assert "New assessment using current graders" in captured.out
    assert str(target) in captured.out
    assessment = json.loads(target.read_text())
    assert assessment["assessment"]["passed"] is passed
    assert load_eval_run(trace).results[0].score == 1.0
    report_before = target.read_bytes()
    assert quickstart.main(["--rescore", str(trace), "--out", str(target)]) == 1
    assert "could not save assessment" in capsys.readouterr().err
    assert target.read_bytes() == report_before
    assert quickstart.main(["--rescore", str(trace), "--out", str(trace / "new.json")]) == 1
    assert "outside saved evidence" in capsys.readouterr().err
    assert {path: path.read_bytes() for path in trace.rglob("*") if path.is_file()} == before
