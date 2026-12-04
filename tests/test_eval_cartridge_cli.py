"""End-to-end: run a cartridge against its shipped evals (the CLI core).

``run_cartridge_evals`` ties the whole "evals ship with the agent
version" story together - seed each case's sandbox, run the cartridge as
a live agent with an online :class:`EvalHook`, grade, and optionally
persist. Driven here with a :class:`MockLLMBackend` and a minimal
in-test cartridge so it is fully deterministic (no network). Also covers
the ``looplet eval run`` CLI preflight/error paths.
"""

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


@pytest.mark.parametrize("passed", [False, True])
@pytest.mark.parametrize("save", [False, True])
def test_python_factory_cli_evaluates_cases_without_packaging(
    tmp_path, register_factory_module, capsys, passed, save
):
    from looplet import minimal_preset

    builds = []
    closed = []

    class Resource:
        def close(self):
            closed.append(True)

    def build(runtime):
        workspace = Path(runtime.workspace)
        assert (workspace / "input.txt").read_text() == "seeded"
        builds.append(workspace)

        def done(summary: str):
            (workspace / "answer.txt").write_text(summary)
            return {"summary": summary}

        preset = minimal_preset(tools=[done], max_steps=runtime.max_steps, validate=True)
        preset.owned_resources.append(Resource())
        return preset

    factory_ref = register_factory_module("test_eval_python_factory", build)
    definitions = tmp_path / "evals"
    (definitions / "cases").mkdir(parents=True)
    (definitions / "eval_answer.py").write_text(
        "from pathlib import Path\n\n"
        "def collect_answer(state, runtime):\n"
        "    assert 'expected' not in state.task\n"
        "    return {'written': (Path(runtime['project_root']) / 'answer.txt').exists()}\n\n"
        "def eval_answer(ctx):\n"
        "    return ctx.completed and ctx.artifacts['written'] == ctx.expected['written']\n"
    )
    for case_id in ("first", "second"):
        (definitions / "cases" / f"{case_id}.json").write_text(
            json.dumps(
                {
                    "id": case_id,
                    "task": {"goal": "finish", "files": {"input.txt": "seeded"}},
                    "expected": {"written": passed},
                }
            )
        )
    arguments = [
        "run",
        "--factory",
        factory_ref,
        "--evals",
        str(definitions),
        "--max-steps",
        "1",
        "--json",
        "--scripted-response",
        '{"tool":"done","args":{"summary":"finished"}}',
        "--scripted-response",
        '{"tool":"done","args":{"summary":"finished"}}',
    ]
    if save:
        arguments.extend(["--out", str(tmp_path / "saved runs")])
    else:
        arguments.append("--no-save")

    assert eval_cli(arguments) == int(not passed)
    assert isinstance(json.loads(capsys.readouterr().out), dict)
    assert len(builds) == 2 and len(set(builds)) == 2 and len(closed) == 2
    if save:
        for case_id in ("first", "second"):
            record = load_eval_run(tmp_path / "saved runs" / case_id)
            assert record.context.completed
            assert record.context.expected == {"written": passed}
            assert record.context.artifacts["written"] is True
        from looplet.__main__ import main

        source = tmp_path / "saved runs" / "first"
        original = {
            path.relative_to(source): path.read_bytes()
            for path in source.rglob("*")
            if path.is_file()
        }
        assert (
            main(
                [
                    "replay",
                    str(source),
                    "--factory",
                    factory_ref,
                    "--evals",
                    str(definitions),
                    "--workspace",
                    str(tmp_path / "replayed case"),
                    "--json",
                ]
            )
            == 0
        )
        replay = json.loads(capsys.readouterr().out)
        assert replay["grading_status"] == "not_graded"
        replayed = load_eval_run(replay["trace_dir"])
        assert replayed.context.artifacts["written"] is True
        assert replayed.context.expected == {"written": passed}
        assert len(builds) == 3 and len(closed) == 3
        assert eval_cli([replay["trace_dir"], "--evals", str(definitions), "--json"]) == int(
            not passed
        )
        assert isinstance(json.loads(capsys.readouterr().out), dict)
        assert {
            path.relative_to(source): path.read_bytes()
            for path in source.rglob("*")
            if path.is_file()
        } == original
    else:
        assert all(not workspace.exists() for workspace in builds)


@pytest.mark.parametrize(
    "problem, message",
    [
        ("bad-reference", "module:factory syntax"),
        ("missing-definitions", "requires --evals"),
        ("missing-cases", "--cases <JSON file or directory>"),
        ("missing-cases-path", "No such case path"),
    ],
)
def test_python_factory_eval_preflight_has_actionable_errors(
    tmp_path, monkeypatch, capsys, problem, message
):
    definitions = tmp_path / "eval_answer.py"
    definitions.write_text("def eval_answer(ctx):\n    return True\n")
    arguments = ["run", "--factory", "example:build", "--evals", str(definitions)]
    if problem == "bad-reference":
        arguments[2] = "example.py"
    elif problem == "missing-definitions":
        arguments = arguments[:3]
    elif problem == "missing-cases-path":
        arguments.extend(["--cases", str(tmp_path / "missing cases")])
    monkeypatch.setattr(
        "looplet.cli.build_cli_backend",
        lambda **kwargs: pytest.fail("preflight constructed a backend"),
    )

    assert eval_cli(arguments) == 1
    output = capsys.readouterr()
    assert message in output.err
    assert "Traceback" not in output.err
    assert not (tmp_path / ".looplet").exists()


def test_python_factory_eval_build_failure_cleans_all_unsaved_cases(
    tmp_path, register_factory_module, capsys
):
    from looplet import minimal_preset

    workspaces = []

    def build(runtime):
        workspaces.append(Path(runtime.workspace))
        if len(workspaces) == 2:
            raise RuntimeError("factory could not connect")

        def done(summary: str):
            return {"summary": summary}

        return minimal_preset(tools=[done], max_steps=runtime.max_steps, validate=True)

    factory_ref = register_factory_module("test_eval_factory_failure", build)
    definitions = tmp_path / "evals"
    (definitions / "cases").mkdir(parents=True)
    (definitions / "eval_done.py").write_text("def eval_done(ctx):\n    return ctx.completed\n")
    for case_id in ("first", "second"):
        (definitions / "cases" / f"{case_id}.json").write_text(
            json.dumps({"id": case_id, "task": {"goal": "finish"}})
        )

    assert (
        eval_cli(
            [
                "run",
                "--factory",
                factory_ref,
                "--evals",
                str(definitions),
                "--no-save",
                "--json",
                "--scripted-response",
                '{"tool":"done","args":{"summary":"finished"}}',
            ]
        )
        == 1
    )
    output = capsys.readouterr()
    assert "factory could not connect" in output.err
    assert "Traceback" not in output.err
    assert len(workspaces) == 2 and all(not workspace.exists() for workspace in workspaces)


@pytest.mark.parametrize("path_kind", ["directory", "file"])
def test_standalone_python_eval_has_actionable_run_guidance(
    tmp_path, monkeypatch, capsys, path_kind
):
    definitions = tmp_path / "evals"
    assert eval_cli(["init", str(definitions)]) == 0
    assert eval_cli(["check", str(definitions), "--json"]) == 0
    capsys.readouterr()
    grader = definitions / "eval_outcome.py"
    grader.write_text("raise AssertionError('must not import')\n")
    monkeypatch.setattr(
        "looplet.backends.make_backend", lambda **kwargs: pytest.fail("must not build a provider")
    )
    path = definitions if path_kind == "directory" else grader
    assert eval_cli(["run", str(path)]) == 1
    output = capsys.readouterr()
    assert not output.out
    assert "standalone Python eval directory" in output.err
    assert "pytest" in output.err and "--factory module:factory --evals" in output.err
    assert "eval check" in output.err
    assert "evals/evals/cases" not in output.err


def test_generated_definitions_work_with_existing_cartridge_runner(tmp_path):
    cartridge = _make_cartridge(tmp_path, with_evals=False)
    assert eval_cli(["init", str(cartridge / "evals")]) == 0
    assert eval_cli(["check", str(cartridge / "evals")]) == 0
    definitions = load_evals(cartridge / "evals")
    records = run_cartridge_evals(
        cartridge,
        llm=MockLLMBackend(
            [
                json.dumps(
                    {"tool": "write_file", "args": {"path": "result.txt", "content": "hello"}}
                ),
                json.dumps({"tool": "done", "args": {"summary": "written"}}),
            ]
        ),
        output_dir=tmp_path / "runs",
        capture=False,
    )
    assert records[0].case == definitions.cases[0]
    assert records[0].context.expected == definitions.cases[0].expected
    assert (
        "expected" not in json.loads((records[0].directory / "trajectory.json").read_text())["task"]
    )
    EvalReport.from_records(records).assert_passed()


# ── run_cartridge_evals (the CLI core) ───────────────────────────


def test_run_cartridge_evals_end_to_end(tmp_path: Path) -> None:
    cart = _make_cartridge(tmp_path)
    out = tmp_path / "runs"

    records = run_cartridge_evals(
        cart,
        llm=MockLLMBackend(responses=_scripted()),
        output_dir=out,
    )

    assert len(records) == 1
    rec = records[0]
    assert isinstance(rec, EvalRunRecord)
    assert rec.case.id == "make_greeting"
    # online graders scored the live run
    scores = {r.name: r.score for r in rec.results}
    assert scores["eval_completed"] == 1.0
    assert scores["eval_wrote_file"] == 1.0
    assert scores["eval_expected_available"] == 1.0
    # collector populated artifacts from the seeded+written sandbox
    assert rec.context.artifacts.get("file_written") is True
    assert rec.context.artifacts.get("expected_leaked") is False

    # persisted as an offline fixture, reloadable + re-gradable
    persisted = out / "make_greeting"
    assert (persisted / "trajectory.json").is_file()
    assert (persisted / "artifacts.json").is_file()
    assert (persisted / "manifest.jsonl").is_file()
    model_calls = [
        json.loads(line) for line in (persisted / "manifest.jsonl").read_text().split("\n") if line
    ]
    assert len(model_calls) == 2
    trajectory = json.loads((persisted / "trajectory.json").read_text())
    assert "expected" not in trajectory["task"]
    assert json.loads((persisted / "expected.json").read_text()) == {"file_written": True}
    reloaded = load_eval_run(persisted)
    assert reloaded.context.tool_sequence == ["write_file", "done"]
    assert reloaded.context.task["expected"] == {"file_written": True}


@pytest.mark.parametrize("capture", [False, True])
def test_repeated_eval_preserves_evidence_before_model_calls(tmp_path, capture):
    cart = _make_cartridge(tmp_path)
    output = tmp_path / "runs"
    run_cartridge_evals(cart, llm=MockLLMBackend(_scripted()), output_dir=output, capture=capture)
    original = {
        path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()
    }
    (cart / "evals" / "cases" / "a_fresh_case.json").write_text(
        json.dumps({**_CASE, "id": "a_fresh_case"})
    )
    backend = MockLLMBackend(_scripted())

    with pytest.raises(FileExistsError, match="Choose a new output_dir"):
        run_cartridge_evals(cart, llm=backend, output_dir=output, capture=capture)

    assert backend.calls == 0
    assert not (output / "a_fresh_case").exists()
    assert {
        path.relative_to(output): path.read_bytes() for path in output.rglob("*") if path.is_file()
    } == original


def test_repeated_eval_cli_reports_existing_output_without_a_traceback(tmp_path, capsys):
    cart = _make_cartridge(tmp_path)
    output = tmp_path / "runs"
    run_cartridge_evals(cart, llm=MockLLMBackend(_scripted()), output_dir=output)
    backend = MockLLMBackend(_scripted())

    with patch("looplet.backends.make_backend", return_value=backend):
        assert eval_cli(["run", str(cart), "--out", str(output), "--json"]) == 1

    captured = capsys.readouterr()
    assert not captured.out
    assert "Choose a new output_dir (CLI: --out)" in captured.err
    assert "Traceback" not in captured.err
    assert backend.calls == 0


def test_run_cartridge_evals_no_output_uses_tempdir(tmp_path: Path) -> None:
    cart = _make_cartridge(tmp_path)
    records = run_cartridge_evals(cart, llm=MockLLMBackend(responses=_scripted()))
    assert len(records) == 1
    # sandbox dir exists and was seeded.
    assert (records[0].directory / "test_greeting.py").is_file()


def test_persisted_eval_capture_can_be_disabled_explicitly(tmp_path):
    from looplet.artifact_compat import read_artifact_descriptor

    cart = _make_cartridge(tmp_path)
    record = run_cartridge_evals(
        cart, llm=MockLLMBackend(_scripted()), output_dir=tmp_path / "runs", capture=False
    )[0]
    assert record.context.completed
    assert not (record.directory / "manifest.jsonl").exists()
    assert "model_calls" not in read_artifact_descriptor(record.directory)["components"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory permissions")
def test_captured_eval_directory_is_private_before_model_call(tmp_path):
    cart = _make_cartridge(tmp_path)
    out = tmp_path / "runs"
    run_dir = out / "make_greeting"
    calls = []

    class Backend(MockLLMBackend):
        def generate(self, prompt, **kwargs):
            assert stat.S_IMODE(run_dir.stat().st_mode) == 0o700
            calls.append(prompt)
            return super().generate(prompt, **kwargs)

    previous_umask = os.umask(0)
    try:
        record = run_cartridge_evals(cart, llm=Backend(_scripted()), output_dir=out)[0]
    finally:
        os.umask(previous_umask)

    assert len(calls) == 2 and record.context.completed
    assert stat.S_IMODE(record.directory.stat().st_mode) == 0o700
    assert (record.directory / "manifest.jsonl").is_file()
    assert load_eval_run(record.directory).context.completed


@pytest.mark.parametrize("native", [False, True])
def test_saved_eval_replays_captured_responses_with_fresh_tool_effects(tmp_path, native):
    from looplet import cartridge_to_preset
    from looplet.provenance import replay_loop

    cart = _make_cartridge(tmp_path)
    if native:
        (cart / "runtime.yaml").write_text("use_native_tools: true\n")

        class Backend:
            def __init__(self):
                self.responses = iter(_scripted())

            def generate(self, prompt, **kwargs):
                raise AssertionError("native protocol expected")

            def generate_with_tools(self, prompt, **kwargs):
                response = json.loads(next(self.responses))
                return [
                    {
                        "type": "tool_use",
                        "id": response["tool"],
                        "name": response["tool"],
                        "input": response["args"],
                    }
                ]

        backend = Backend()
    else:
        backend = MockLLMBackend(_scripted())
    record = run_cartridge_evals(cart, llm=backend, output_dir=tmp_path / "runs")[0]
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    with cartridge_to_preset(cart, runtime={"project_root": str(fresh)}) as preset:
        steps = list(replay_loop(record.directory, tools=preset.tools, config=preset.config))
    assert [step.tool_call.tool for step in steps] == ["write_file", "done"]
    assert (fresh / "greeting.py").read_text() == "def hi():\n    return 'hi'\n"
    assert (record.directory / "workspace" / "greeting.py").is_file()


@pytest.mark.parametrize("capture", [False, True])
def test_eval_evidence_redaction_scrubs_upstream_and_persisted_records(tmp_path, capture):
    cart = _make_cartridge(tmp_path)
    marker = "PRIVATE_MARKER"
    case_file = cart / "evals" / "cases" / "make_greeting.json"
    case = json.loads(case_file.read_text())
    case["task"]["goal"] += marker
    case["expected"]["private"] = marker
    case_file.write_text(json.dumps(case))
    seen = []

    class Backend(MockLLMBackend):
        def generate(self, prompt, **kwargs):
            seen.append(prompt)
            return super().generate(prompt, **kwargs)

    record = run_cartridge_evals(
        cart,
        llm=Backend(_scripted()),
        output_dir=tmp_path / "runs",
        capture=capture,
        redact=lambda text: text.replace(marker, "[REDACTED]"),
    )[0]
    assert seen and all(marker not in prompt for prompt in seen)
    for path in record.directory.rglob("*"):
        if path.is_file() and "workspace" not in path.relative_to(record.directory).parts:
            assert marker not in path.read_text()
    assert (record.directory / "manifest.jsonl").exists() is capture


def test_interrupted_eval_persists_partial_capture_without_claiming_completion(tmp_path):
    cart = _make_cartridge(tmp_path)
    hook_dir = cart / "hooks" / "01_Interrupt"
    hook_dir.mkdir(parents=True)
    (hook_dir / "config.yaml").write_text("class_name: Interrupt\n")
    (hook_dir / "hook.py").write_text(
        "class Interrupt:\n    def pre_prompt(self, state, session_log, context, step_num):\n        if state.steps:\n            raise RuntimeError('interrupted run')\n"
    )
    output = tmp_path / "runs"
    with pytest.raises(RuntimeError, match="interrupted run"):
        run_cartridge_evals(cart, llm=MockLLMBackend(_scripted()), output_dir=output)
    record = load_eval_run(output / "make_greeting")
    assert not record.context.completed
    assert record.context.stop_reason == "error"
    assert record.context.tool_sequence == ["write_file"]
    assert len((record.directory / "manifest.jsonl").read_text().strip().split("\n")) == 1


@pytest.mark.parametrize("capture", [False, True])
def test_cli_capture_policy_matches_api(tmp_path, monkeypatch, capture):
    cart = _make_cartridge(tmp_path)
    monkeypatch.setattr(
        "looplet.backends.OpenAIBackend", lambda **kwargs: MockLLMBackend(_scripted())
    )
    out = tmp_path / "runs"
    args = ["run", str(cart), "--out", str(out), "--base-url", "http://unused.invalid/v1", "--json"]
    if not capture:
        args.append("--no-capture")
    assert eval_cli(args) == 0
    assert (out / "make_greeting" / "manifest.jsonl").exists() is capture


def test_failed_no_output_run_cleans_owned_sandbox(tmp_path, monkeypatch):
    import tempfile

    cart = _make_cartridge(tmp_path)
    hook_dir = cart / "hooks" / "01_Interrupt"
    hook_dir.mkdir(parents=True)
    (hook_dir / "config.yaml").write_text("class_name: Interrupt\n")
    (hook_dir / "hook.py").write_text(
        "class Interrupt:\n    def pre_prompt(self, *args, **kwargs):\n        raise RuntimeError('interrupted run')\n"
    )
    created = []
    original = tempfile.mkdtemp

    def make(*args, **kwargs):
        path = Path(original(*args, **kwargs))
        if kwargs.get("prefix", "").startswith("evalcase_"):
            created.append(path)
        return str(path)

    monkeypatch.setattr("looplet.evals.tempfile.mkdtemp", make)
    with pytest.raises(RuntimeError, match="interrupted run"):
        run_cartridge_evals(cart, llm=MockLLMBackend(_scripted()))
    assert created and all(not path.exists() for path in created)


def test_self_test_runner_collects_once_instead_of_using_embedded_eval_hook(tmp_path: Path) -> None:
    cart = _make_cartridge(tmp_path)
    _add_embedded_eval_hook(cart)
    collector_file = cart / "evals" / "collect_outcome.py"
    collector_file.write_text(
        _COLLECTOR + "\ndef collect_count(state, runtime):\n"
        "    from pathlib import Path\n"
        "    marker = Path(runtime['project_root']) / 'self-test-collector-count.txt'\n"
        "    count = int(marker.read_text()) if marker.exists() else 0\n"
        "    marker.write_text(str(count + 1))\n"
        "    return {'collection_count': count + 1}\n"
    )

    record = run_cartridge_evals(
        cart,
        llm=MockLLMBackend(responses=_scripted()),
        output_dir=tmp_path / "runs",
    )[0]

    workspace = record.directory / "workspace"
    assert record.context.artifacts["collection_count"] == 1
    assert record.context.artifacts["expected_leaked"] is False
    assert (workspace / "self-test-collector-count.txt").read_text() == "1"
    assert not (workspace / "embedded-collector-count.txt").exists()
    assert "<lambda>" not in {result.name for result in record.results}


def test_host_can_still_explicitly_load_an_embedded_eval_hook(tmp_path: Path) -> None:
    from looplet import cartridge_to_preset

    cart = _make_cartridge(tmp_path)
    _add_embedded_eval_hook(cart)
    workspace = tmp_path / "host-workspace"
    workspace.mkdir()
    with cartridge_to_preset(cart, runtime={"project_root": str(workspace)}) as preset:
        list(preset.run(MockLLMBackend(responses=_scripted()), task={"goal": "Write greeting.py"}))

    assert (workspace / "embedded-collector-count.txt").read_text() == "1"


@pytest.mark.parametrize("version", [None, 1, 2])
@pytest.mark.parametrize(
    ("body", "required", "judge", "collector_body", "passed"),
    [
        pytest.param("return True", False, False, None, True, id="boolean-pass"),
        pytest.param("return False", False, False, None, False, id="boolean-fail"),
        pytest.param("return 0.5", False, False, None, True, id="score-boundary"),
        pytest.param("return 0.4999", False, False, None, False, id="score-below-boundary"),
        pytest.param("return 0.0", False, False, None, False, id="zero-score"),
        pytest.param("return 'correct'", False, False, None, True, id="legacy-pass-label"),
        pytest.param("return 'partial'", False, False, None, False, id="unknown-label"),
        pytest.param("return {'score': 0.0}", True, False, None, False, id="explicit-zero"),
        pytest.param("return {'steps': 20}", False, False, None, (True, False), id="metric-only"),
        pytest.param("return {'steps': 20}", True, False, None, False, id="required-metric"),
        pytest.param(
            "return EvalResult(metrics={'f1': 0.1})",
            False,
            False,
            None,
            (True, False),
            id="passive-f1",
        ),
        pytest.param("return {'f1': 0.1}", False, False, None, False, id="legacy-f1-gate"),
        pytest.param("return True", False, True, None, (True, False), id="optional-judge-skipped"),
        pytest.param("return True", True, True, None, False, id="required-judge-skipped"),
        pytest.param(
            "return EvalResult(score=1.0, label='wrong')",
            False,
            False,
            None,
            False,
            id="contradictory-fail",
        ),
        pytest.param(
            "return EvalResult(score=0.0, label='pass')",
            False,
            False,
            None,
            False,
            id="contradictory-pass",
        ),
        pytest.param("return float('nan')", False, False, None, False, id="invalid-score"),
        pytest.param(
            "return {'latency': float('inf')}", False, False, None, False, id="invalid-metric"
        ),
        pytest.param(
            "raise RuntimeError('grader exploded')", False, False, None, False, id="grader-error"
        ),
        pytest.param("return EvalResult()", False, False, None, False, id="empty-result"),
        pytest.param("return None", False, False, None, False, id="missing-return"),
        pytest.param(
            "return EvalResult(name='not_eval_gate', score=1.0)",
            False,
            False,
            None,
            False,
            id="spoofed-grader-name",
        ),
        pytest.param(
            "return True",
            False,
            False,
            "raise RuntimeError('collector exploded')",
            False,
            id="collector-error",
        ),
        pytest.param(
            "return True", False, False, "return 'not a dict'", False, id="collector-shape-error"
        ),
    ],
)
@pytest.mark.filterwarnings("ignore:Inferring an eval gate score:DeprecationWarning")
def test_verdict_agrees_live_saved_pytest_and_cli(
    tmp_path: Path,
    monkeypatch,
    capsys,
    body: str,
    required: bool,
    judge: bool,
    collector_body: str | None,
    passed: bool | tuple[bool, bool],
    version: int | None,
) -> None:
    cart = _make_cartridge(tmp_path)
    (cart / "evals" / "eval_correctness.py").write_text(
        "from looplet import EvalResult, eval_mark\n\n"
        + ("@eval_mark('required')\n" if required else "")
        + f"def eval_gate(ctx{', llm' if judge else ''}):\n    {body}\n"
    )
    if collector_body is not None:
        (cart / "evals" / "collect_outcome.py").write_text(
            _COLLECTOR + f"\ndef collect_fault(state):\n    {collector_body}\n"
        )

    record = run_cartridge_evals(
        cart,
        llm=MockLLMBackend(responses=_scripted()),
        output_dir=tmp_path / "live",
    )[0]
    reloaded = load_eval_run(record.directory)
    graders = eval_discover(cart / "evals", strict=True)
    offline = eval_run(graders, reloaded.context)
    signature = lambda results: [
        (result.name, result.score, result.label, result.metrics, result.explanation)
        for result in results
    ]
    assert signature(offline) == signature(record.results)
    assert record.context.artifacts["expected_leaked"] is False
    effective_version = 2 if version is None else version
    assessment_args = {} if version is None else {"version": version}
    if isinstance(passed, tuple):
        passed = passed[effective_version - 1]
    captured = EvalReport.from_records([reloaded], **assessment_args)
    assert captured.passed is passed
    rescored = eval_assess(graders, reloaded.context, case=reloaded.case, **assessment_args)
    assert rescored.passed is passed
    assert captured.grader_manifest == rescored.grader_manifest
    if passed:
        assert_evals_pass(reloaded.context, graders, **assessment_args)
    else:
        with pytest.raises(AssertionError):
            assert_evals_pass(reloaded.context, graders, **assessment_args)

    expected_exit = 0 if passed else 1
    policy_args = (
        []
        if version is None
        else ["--summary-version" if version == 1 else "--assessment-version", str(version)]
    )
    assert (
        eval_cli([str(tmp_path / "live"), "--evals", str(cart / "evals"), *policy_args])
        == expected_exit
    )
    capsys.readouterr()
    assert (
        eval_cli([str(tmp_path / "live"), "--evals", str(cart / "evals"), "--json", *policy_args])
        == expected_exit
    )
    saved_report = json.loads(capsys.readouterr().out)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://looplet.invalid/v1")
    monkeypatch.setattr(
        "looplet.backends.make_backend",
        lambda **kwargs: MockLLMBackend(responses=_scripted()),
    )
    assert (
        eval_cli(["run", str(cart), "--out", str(tmp_path / "cli"), *policy_args]) == expected_exit
    )
    capsys.readouterr()
    assert eval_cli(["run", str(cart), "--no-save", "--json", *policy_args]) == expected_exit
    report = json.loads(capsys.readouterr().out)
    for assessment in (report, saved_report):
        for case in assessment["cases"]:
            for result in case["results"]:
                result.pop("duration_ms", None)
    assert report == saved_report
    assert report["version"] == effective_version
    assert report["passed"] is passed
    assert report["state"] == ("pass" if passed else "fail")


def test_no_output_eval_record_cleans_up_owned_tempdir(tmp_path: Path) -> None:
    cart = _make_cartridge(tmp_path)
    record = run_cartridge_evals(cart, llm=MockLLMBackend(responses=_scripted()))[0]
    sandbox = record.directory

    record.cleanup()

    assert not sandbox.exists()


def test_persisted_eval_record_cleanup_preserves_evidence(tmp_path: Path) -> None:
    cart = _make_cartridge(tmp_path)
    output = tmp_path / "runs"
    record = run_cartridge_evals(
        cart,
        llm=MockLLMBackend(responses=_scripted()),
        output_dir=output,
    )[0]
    persisted = record.directory

    record.cleanup()

    assert (persisted / "trajectory.json").is_file()


def test_run_cartridge_evals_case_filter(tmp_path: Path) -> None:
    cart = _make_cartridge(tmp_path)
    records = run_cartridge_evals(
        cart,
        llm=MockLLMBackend(responses=_scripted()),
        cases=["make_greeting"],
    )
    assert [record.case.id for record in records] == ["make_greeting"]


def test_run_cartridge_evals_rejects_unknown_case_filter(tmp_path: Path) -> None:
    cart = _make_cartridge(tmp_path)
    with pytest.raises(ValueError, match="Unknown eval case"):
        run_cartridge_evals(
            cart,
            llm=MockLLMBackend(responses=_scripted()),
            cases=["typo"],
        )


@pytest.mark.parametrize(
    "marks, case_ids, expected",
    [
        (["regression"], None, ["make_greeting"]),
        (["smoke"], None, ["smoke_case"]),
        (["smoke", "regression"], None, ["make_greeting", "smoke_case"]),
        (["smoke", "smoke"], None, ["smoke_case"]),
        (["smoke"], ["make_greeting", "smoke_case"], ["smoke_case"]),
    ],
)
def test_run_cartridge_evals_case_marks(tmp_path, marks, case_ids, expected):
    cart = _make_cartridge(tmp_path)
    (cart / "evals" / "cases" / "smoke.json").write_text(
        json.dumps(dict(_CASE, id="smoke_case", marks=["smoke"]))
    )

    records = run_cartridge_evals(
        cart,
        llm=MockLLMBackend(_scripted() * 2),
        output_dir=tmp_path / "runs",
        cases=case_ids,
        case_marks=marks,
    )

    assert [record.case.id for record in records] == expected
    assert sorted(path.name for path in (tmp_path / "runs").iterdir()) == expected


@pytest.mark.parametrize(
    "marks, case_ids, message",
    [
        (["typo"], None, "Unknown eval case mark"),
        ([], None, "No eval cases selected"),
        (["smoke"], ["make_greeting"], "No eval cases selected"),
    ],
)
def test_run_cartridge_evals_rejects_case_marks_before_execution(
    tmp_path, marks, case_ids, message
):
    cart = _make_cartridge(tmp_path)
    (cart / "evals" / "cases" / "smoke.json").write_text(
        json.dumps(dict(_CASE, id="smoke_case", marks=["smoke"]))
    )
    output = tmp_path / "runs"

    with pytest.raises(ValueError, match=message):
        run_cartridge_evals(
            cart, llm=MockLLMBackend([]), output_dir=output, cases=case_ids, case_marks=marks
        )
    assert not output.exists()


@pytest.mark.parametrize(
    "selection, expected",
    [
        (["--case-mark", "regression"], ["make_greeting"]),
        (["--case-mark", "regression", "--case-mark", "smoke"], ["make_greeting", "smoke_case"]),
        (
            ["--case-mark", "smoke", "--case", "make_greeting", "--case", "smoke_case"],
            ["smoke_case"],
        ),
    ],
)
def test_cli_run_case_marks_select_cases_not_graders(tmp_path, capsys, selection, expected):
    cart = _make_cartridge(tmp_path)
    (cart / "evals" / "cases" / "smoke.json").write_text(
        json.dumps(dict(_CASE, id="smoke_case", marks=["smoke"]))
    )
    with patch("looplet.cli.build_cli_backend", return_value=MockLLMBackend(_scripted() * 2)):
        code = eval_cli(["run", str(cart), *selection, "--out", str(tmp_path / "runs"), "--json"])

    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert [case["id"] for case in report["cases"]] == expected
    assert len(report["grader_manifest"]) == 4
    assert sorted(path.name for path in (tmp_path / "runs").iterdir()) == expected


@pytest.mark.parametrize("json_output", [False, True])
def test_cli_run_unknown_case_mark_precedes_backend(tmp_path, capsys, json_output):
    cart = _make_cartridge(tmp_path)
    arguments = ["run", str(cart), "--case-mark", "typo", "--judge"]
    if json_output:
        arguments.append("--json")
    with patch("looplet.cli.build_cli_backend") as backend_factory:
        assert eval_cli(arguments) == 1
    backend_factory.assert_not_called()
    captured = capsys.readouterr()
    assert "Unknown eval case mark" in captured.err
    assert "regression" in captured.err
    assert not (tmp_path / ".looplet").exists()


def test_run_cartridge_evals_rejects_empty_cases_and_graders(tmp_path):
    cart = _make_cartridge(tmp_path)
    with pytest.raises(ValueError, match="No eval cases selected"):
        run_cartridge_evals(cart, llm=MockLLMBackend(_scripted()), cases=[])
    (cart / "evals" / "eval_correctness.py").unlink()
    with pytest.raises(ValueError, match="No graders selected"):
        run_cartridge_evals(cart, llm=MockLLMBackend(_scripted()))


def test_run_cartridge_evals_rejects_expected_inside_agent_task(tmp_path: Path) -> None:
    cart = _make_cartridge(tmp_path)
    case_path = cart / "evals" / "cases" / "make_greeting.json"
    case_data = json.loads(case_path.read_text())
    case_data["task"]["expected"] = {"file_written": True}
    case_path.write_text(json.dumps(case_data))
    with pytest.raises(ValueError, match="reserved grader data"):
        run_cartridge_evals(cart, llm=MockLLMBackend(responses=_scripted()))


def test_new_eval_output_has_fresh_workspace_and_preserves_previous_run(tmp_path: Path) -> None:
    cart = _make_cartridge(tmp_path)
    out = tmp_path / "runs"
    stale = out / "make_greeting" / "workspace" / "stale.py"
    stale.parent.mkdir(parents=True)
    stale.write_text("previous run\n")

    records = run_cartridge_evals(
        cart,
        llm=MockLLMBackend(responses=_scripted()),
        output_dir=tmp_path / "next-runs",
    )
    assert not (records[0].directory / "workspace" / "stale.py").exists()
    assert stale.read_text() == "previous run\n"


def test_case_sandbox_overrides_base_runtime_project_root(tmp_path: Path) -> None:
    cart = _make_cartridge(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    records = run_cartridge_evals(
        cart,
        llm=MockLLMBackend(responses=_scripted()),
        runtime={"project_root": str(outside)},
    )
    assert not (outside / "greeting.py").exists()
    assert (records[0].directory / "greeting.py").is_file()


# ── LLM-as-judge wiring (deterministic via MockLLMBackend) ───────


def test_judge_grader_runs_when_judge_llm_supplied(tmp_path: Path) -> None:
    cart = _make_cartridge(tmp_path)
    records = run_cartridge_evals(
        cart,
        llm=MockLLMBackend(responses=_scripted()),
        judge_llm=MockLLMBackend(responses=["0.8"]),
    )
    by = {r.name: r for r in records[0].results}
    assert by["eval_judge_quality"].score == 0.8


def test_judge_grader_skipped_without_judge_llm(tmp_path: Path) -> None:
    cart = _make_cartridge(tmp_path)
    records = run_cartridge_evals(cart, llm=MockLLMBackend(responses=_scripted()))
    by = {r.name: r for r in records[0].results}
    # eval_run marks llm-requiring graders "skipped" when no judge is supplied.
    assert by["eval_judge_quality"].label == "skipped"


def test_cli_run_with_judge_flag(tmp_path: Path, monkeypatch) -> None:
    cart = _make_cartridge(tmp_path)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://x")
    # --judge (no --judge-model) reuses the agent backend, so one FIFO queue:
    # agent consumes _scripted() (2), then the judge grader consumes "0.8".
    shared = MockLLMBackend(responses=_scripted() + ["0.8"])
    import looplet.backends as _backends

    monkeypatch.setattr(_backends, "make_backend", lambda **kw: shared)
    out = tmp_path / "runs"
    rc = eval_cli(["run", str(cart), "--judge", "--out", str(out)])
    assert rc == 0
    reloaded = load_eval_run(out / "make_greeting")
    scores = {r.name: r.score for r in reloaded.results}
    assert scores.get("eval_judge_quality") == 0.8


def test_cli_run_without_judge_skips_judge_grader(tmp_path: Path, monkeypatch) -> None:
    cart = _make_cartridge(tmp_path)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://x")
    shared = MockLLMBackend(responses=_scripted())  # only agent calls, no judge
    import looplet.backends as _backends

    monkeypatch.setattr(_backends, "make_backend", lambda **kw: shared)
    out = tmp_path / "runs"
    rc = eval_cli(["run", str(cart), "--out", str(out)])
    assert rc == 0
    reloaded = load_eval_run(out / "make_greeting")
    by = {r.name: r for r in reloaded.results}
    assert by["eval_judge_quality"].label == "skipped"


def test_cli_run_json_emits_one_eval_report(tmp_path: Path, monkeypatch, capsys) -> None:
    cart = _make_cartridge(tmp_path)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://x")
    import looplet.backends as _backends

    monkeypatch.setattr(
        _backends,
        "make_backend",
        lambda **kw: MockLLMBackend(responses=_scripted()),
    )
    out = tmp_path / "runs"

    rc = eval_cli(["run", str(cart), "--out", str(out), "--threshold", "1.0", "--json"])

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "looplet.eval-summary"
    assert payload["version"] == 2
    assert payload["state"] == "pass"
    assert payload["passed"] is True
    assert payload["threshold"] == 1.0
    assert payload["output_dir"] == str(out)
    assert payload["integrity_failures"] == []
    assert payload["cases"][0]["id"] == "make_greeting"
    assert payload["cases"][0]["marks"] == ["regression"]
    assert payload["cases"][0]["completed"] is True
    by_name = {result["name"]: result for result in payload["cases"][0]["results"]}
    assert set(by_name) >= {
        "eval_completed",
        "eval_wrote_file",
    }
    assert by_name["eval_completed"]["marks"] == ["smoke"]
    assert by_name["eval_completed"]["state"] == "pass"
    assert by_name["eval_completed"]["required_status"] == "not_required"
    manifest = {item["name"]: item for item in payload["grader_manifest"]}
    assert manifest["eval_completed"] == {
        "name": "eval_completed",
        "marks": ["smoke"],
        "required": False,
    }


@pytest.mark.parametrize(
    ("score", "label", "threshold", "required", "state"),
    [
        (0.25, None, 0.5, False, "threshold_fail"),
        (0.25, None, 0.0, True, "explicit_fail"),
        (None, "skipped", 0.5, True, "skipped"),
        (None, "skipped", 0.5, False, None),
        (None, "error", 0.5, False, "grader_error"),
        (0.5, None, 0.5, False, None),
        (1.0, "fail", 0.5, False, "explicit_fail"),
        (1.0, "pass", 0.5, False, None),
    ],
)
def test_cli_eval_human_failure_details_follow_policy(
    tmp_path, monkeypatch, capsys, score, label, threshold, required, state
):
    import looplet.evals as evaluation
    from looplet import EvalResult, eval_mark
    from looplet.__main__ import main

    cart = _make_cartridge(tmp_path)
    load_original = evaluation.load_cartridge_evals

    @eval_mark(*(["required"] if required else []))
    def eval_policy(ctx):
        return EvalResult(score=score, label=label, explanation="Policy diagnostic marker")

    def eval_success(ctx):
        return True

    def load_definitions(*arguments, **keywords):
        return load_original(*arguments, **keywords)._replace(graders=[eval_policy, eval_success])

    monkeypatch.setattr(evaluation, "load_cartridge_evals", load_definitions)
    monkeypatch.setattr(
        "looplet.backends.make_backend", lambda **kwargs: MockLLMBackend(_scripted())
    )
    arguments = ["eval", "run", str(cart), "--no-save", "--threshold", str(threshold)]
    assert main(arguments) == (1 if state is not None else 0)
    output = capsys.readouterr().out
    assert ("Policy diagnostic marker" in output) is (state is not None)
    if state is not None:
        assert f"make_greeting / eval_policy: {state}" in output


@pytest.mark.parametrize("json_output", [False, True])
def test_cli_run_routes_authored_output_without_changing_human_mode(
    tmp_path: Path, monkeypatch, capsys, json_output: bool
) -> None:
    cart = _make_cartridge(tmp_path)
    (cart / "evals" / "eval_correctness.py").write_text(
        "print('grader import diagnostic')\n" + _GRADERS + "\ndef eval_noisy(ctx):\n"
        "    print('grader execution diagnostic')\n"
        "    return True\n"
    )
    (cart / "tools" / "done" / "execute.py").write_text(
        "print('tool import diagnostic')\n"
        "def execute(*, summary: str) -> dict:\n"
        "    print('tool execution diagnostic')\n"
        "    return {'status': 'completed', 'summary': summary}\n"
    )
    (cart / "resources" / "project_dir.py").write_text(
        "def build(runtime=None):\n"
        "    print('resource build diagnostic')\n"
        "    return (runtime or {}).get('project_root', '.')\n"
    )
    monkeypatch.setattr(
        "looplet.backends.make_backend", lambda **kwargs: MockLLMBackend(responses=_scripted())
    )
    arguments = ["run", str(cart)]
    if json_output:
        arguments.append("--json")

    assert eval_cli(arguments) == 0

    output = capsys.readouterr()
    if json_output:
        assert json.loads(output.out)["passed"] is True
    diagnostics = output.err if json_output else output.out
    for phase in (
        "grader import",
        "grader execution",
        "tool import",
        "tool execution",
        "resource build",
    ):
        assert f"{phase} diagnostic" in diagnostics


def test_cli_run_json_preserves_threshold_failure_exit(tmp_path: Path, monkeypatch, capsys) -> None:
    cart = _make_cartridge(tmp_path)
    (cart / "evals" / "eval_zero.py").write_text("def eval_zero(ctx):\n    return 0.0\n")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://x")
    import looplet.backends as _backends

    monkeypatch.setattr(
        _backends,
        "make_backend",
        lambda **kw: MockLLMBackend(responses=_scripted()),
    )

    rc = eval_cli(["run", str(cart), "--threshold", "1.0", "--json"])

    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["state"] == "fail"
    assert payload["passed"] is False
    zero = next(
        result for result in payload["cases"][0]["results"] if result["name"] == "eval_zero"
    )
    assert zero["score"] == 0.0
    assert zero["state"] == "threshold_fail"


@pytest.mark.parametrize("json_output", [False, True])
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("passed", [False, True])
def test_cli_default_output_preserves_each_run(
    tmp_path, monkeypatch, capsys, json_output, capture, passed
):
    cart = _make_cartridge(tmp_path)
    responses = (
        _scripted() if passed else [json.dumps({"tool": "done", "args": {"summary": "done"}})]
    )
    monkeypatch.setattr("looplet.backends.make_backend", lambda **kwargs: MockLLMBackend(responses))
    arguments = ["run", str(cart)]
    if json_output:
        arguments.append("--json")
    if not capture:
        arguments.append("--no-capture")
    saved = []
    for _ in range(2):
        assert eval_cli(arguments) == (0 if passed else 1)
        output = capsys.readouterr()
        if json_output:
            directory = Path(json.loads(output.out)["output_dir"])
        else:
            directory = next(
                directory
                for directory in (tmp_path / ".looplet" / "evals").iterdir()
                if directory not in saved
            )
            assert str(directory) in output.out
        assert directory.parent == tmp_path / ".looplet" / "evals"
        assert directory not in saved
        record = load_eval_run(directory / "make_greeting")
        assert record.context.completed
        assert (record.directory / "manifest.jsonl").exists() is capture
        assert (record.directory / ".gitignore").read_text() == "*\n"
        if not json_output:
            import shlex

            from looplet.__main__ import main

            command = next(
                line.removeprefix("Inspect: ")
                for line in output.out.splitlines()
                if line.startswith("Inspect: ")
            )
            assert main(shlex.split(command)[1:]) == 0
            capsys.readouterr()
        saved.append(directory)
    assert len(list((tmp_path / ".looplet" / "evals").iterdir())) == 2
    assert all((directory / "make_greeting" / "trajectory.json").is_file() for directory in saved)
