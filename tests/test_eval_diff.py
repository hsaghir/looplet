"""Tests and golden fixtures for persisted eval-run outcome diff (#104)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import looplet
from looplet.eval_diff import (
    EVAL_DIFF_SCHEMA,
    EVAL_DIFF_VERSION,
    EvalRunDiff,
    diff_eval_runs,
)
from looplet.evals import (
    EvalCase,
    EvalContext,
    EvalResult,
    eval_cli,
    save_eval_run,
)

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "eval_diff"


def _manifest_entry(name: str, *, required: bool = False) -> dict[str, Any]:
    return {
        "name": name,
        "marks": ["required"] if required else [],
        "required": required,
    }


def _write_run(
    directory: Path,
    *,
    case_id: str = "case_alpha",
    stop_reason: str = "done",
    artifacts: dict[str, Any] | None = None,
    results: list[EvalResult] | None = None,
    manifest: list[dict[str, Any]] | None = None,
    include_manifest: bool = True,
    task: dict[str, Any] | None = None,
    expected: dict[str, Any] | None = None,
    session_log_text: str = "step 1 log",
) -> Path:
    metadata: dict[str, Any] = {"run_id": f"run-{case_id}"}
    if include_manifest:
        resolved_manifest = (
            manifest
            if manifest is not None
            else [
                _manifest_entry("eval_accuracy", required=False),
                _manifest_entry("eval_tests", required=True),
            ]
        )
        metadata["eval_grader_manifest"] = resolved_manifest

    ctx = EvalContext(
        steps=[],
        task=dict(task) if task is not None else {"goal": f"solve {case_id}"},
        final_output={"summary": "done"},
        session_log_text=session_log_text,
        metadata=metadata,
        artifacts=dict(artifacts) if artifacts is not None else {"tests_ok": True},
        stop_reason=stop_reason,
    )
    case = EvalCase(
        id=case_id,
        task=dict(task) if task is not None else {"goal": f"solve {case_id}"},
        expected=dict(expected) if expected is not None else {},
    )
    save_eval_run(
        directory,
        context=ctx,
        case=case,
        results=results
        if results is not None
        else [
            EvalResult(name="eval_accuracy", score=1.0, label="pass"),
            EvalResult(name="eval_tests", score=1.0, label="pass"),
        ],
    )
    return directory


def _assert_golden(name: str, actual: str) -> None:
    golden_path = GOLDEN_DIR / name
    assert golden_path.is_file(), f"Missing golden fixture: {golden_path}"
    expected = golden_path.read_text(encoding="utf-8")
    assert actual == expected


def test_top_level_and_evals_exports() -> None:
    assert looplet.EvalRunDiff is EvalRunDiff
    assert looplet.diff_eval_runs is diff_eval_runs
    assert looplet.evals.EvalRunDiff is EvalRunDiff
    assert looplet.evals.diff_eval_runs is diff_eval_runs


def test_golden_pass_to_fail(tmp_path: Path) -> None:
    before = _write_run(
        tmp_path / "before",
        results=[
            EvalResult(name="eval_accuracy", score=1.0, label="pass"),
            EvalResult(name="eval_tests", score=1.0, label="pass"),
        ],
    )
    after = _write_run(
        tmp_path / "after",
        stop_reason="budget",
        artifacts={"tests_ok": False, "failure_log": "traceback"},
        results=[
            EvalResult(name="eval_accuracy", score=1.0, label="pass"),
            EvalResult(name="eval_tests", score=0.0, label="fail"),
        ],
    )
    diff = diff_eval_runs(before, after)
    assert diff.valid is True
    assert diff.status == "changed"
    assert diff.has_differences is True
    assert diff.exit_code == 1
    _assert_golden("pass_to_fail.txt", diff.format_text())


def test_golden_fail_to_pass(tmp_path: Path) -> None:
    before = _write_run(
        tmp_path / "before",
        results=[
            EvalResult(name="eval_accuracy", score=0.8, label="pass"),
            EvalResult(name="eval_tests", score=0.0, label="fail"),
        ],
    )
    after = _write_run(
        tmp_path / "after",
        results=[
            EvalResult(name="eval_accuracy", score=0.8, label="pass"),
            EvalResult(name="eval_tests", score=1.0, label="pass"),
        ],
    )
    diff = diff_eval_runs(before, after)
    assert diff.valid is True
    assert diff.status == "changed"
    assert diff.has_differences is True
    assert diff.exit_code == 0
    _assert_golden("fail_to_pass.txt", diff.format_text())


def test_golden_removed_required_grader(tmp_path: Path) -> None:
    before = _write_run(
        tmp_path / "before",
        manifest=[
            _manifest_entry("eval_accuracy", required=False),
            _manifest_entry("eval_safety", required=True),
        ],
        results=[
            EvalResult(name="eval_accuracy", score=1.0, label="pass"),
            EvalResult(name="eval_safety", score=1.0, label="pass"),
        ],
    )
    after = _write_run(
        tmp_path / "after",
        manifest=[
            _manifest_entry("eval_accuracy", required=False),
        ],
        results=[
            EvalResult(name="eval_accuracy", score=1.0, label="pass"),
        ],
    )
    diff = diff_eval_runs(before, after)
    assert diff.valid is False
    assert diff.status == "invalid"
    assert diff.exit_code == 2
    assert diff.to_dict()["manifest_diff"]["removed_required"] == ["eval_safety"]
    _assert_golden("removed_required_grader.txt", diff.format_text())


def test_golden_collector_error(tmp_path: Path) -> None:
    before = _write_run(
        tmp_path / "before",
        results=[
            EvalResult(name="eval_accuracy", score=1.0, label="pass"),
            EvalResult(name="eval_tests", score=1.0, label="pass"),
        ],
    )
    after = _write_run(
        tmp_path / "after",
        results=[
            EvalResult(name="eval_accuracy", score=1.0, label="pass"),
            EvalResult(name="eval_tests", score=0.0, label="fail"),
            EvalResult(
                name="collector:pytest",
                score=0.0,
                label="error",
                explanation="RAW_COLLECTOR_SECRET_STACKTRACE",
                details=["secret env dump"],
            ),
        ],
    )
    diff = diff_eval_runs(before, after)
    assert diff.valid is False
    assert diff.status == "invalid"
    assert diff.exit_code == 2
    text = diff.format_text()
    assert "RAW_COLLECTOR_SECRET_STACKTRACE" not in text
    assert "secret env dump" not in text
    _assert_golden("collector_error.txt", text)


def test_golden_case_mismatch(tmp_path: Path) -> None:
    before_batch = tmp_path / "before"
    after_batch = tmp_path / "after"
    _write_run(before_batch / "case_alpha", case_id="case_alpha")
    _write_run(before_batch / "case_beta", case_id="case_beta")
    _write_run(after_batch / "case_alpha", case_id="case_alpha")
    _write_run(after_batch / "case_gamma", case_id="case_gamma")

    diff = diff_eval_runs(before_batch, after_batch)
    assert diff.valid is False
    assert diff.status == "incompatible"
    assert diff.exit_code == 2
    assert diff.to_dict()["case_mismatch"] == {
        "only_in_before": ["case_beta"],
        "only_in_after": ["case_gamma"],
    }
    _assert_golden("case_mismatch.txt", diff.format_text())


def test_golden_malformed_input(tmp_path: Path) -> None:
    before = _write_run(tmp_path / "before")
    after = _write_run(tmp_path / "after")
    (after / "evals.json").write_text("{not-valid-json", encoding="utf-8")

    diff = diff_eval_runs(before, after)
    assert diff.valid is False
    assert diff.status == "invalid"
    assert diff.exit_code == 2
    _assert_golden("malformed_input.txt", diff.format_text())


def test_golden_legacy_missing_inventory(tmp_path: Path) -> None:
    before = _write_run(tmp_path / "before", include_manifest=False)
    after = _write_run(tmp_path / "after", include_manifest=True)

    diff = diff_eval_runs(before, after)
    assert diff.valid is False
    assert diff.status == "invalid"
    assert diff.exit_code == 2
    assert diff.to_dict()["before"]["inventory_status"] == "missing"
    _assert_golden("legacy_missing_inventory.txt", diff.format_text())


def test_redaction_never_leaks_sensitive_sentinels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sentinels = [
        "SENTINEL_TASK_SECRET_001",
        "SENTINEL_EXPECTED_ORACLE_002",
        "SENTINEL_SESSION_LOG_003",
        "SENTINEL_PROMPT_TEXT_004",
        "SENTINEL_MODEL_RESPONSE_005",
        "SENTINEL_ARTIFACT_VALUE_006",
        "SENTINEL_COLLECTOR_DIAG_007",
        "SENTINEL_GRADER_ERROR_DIAG_008",
        "SENTINEL_GRADER_EXPLANATION_009",
        "SENTINEL_GRADER_DETAIL_010",
    ]

    before = _write_run(
        tmp_path / "before",
        task={"goal": sentinels[0]},
        expected={"oracle": sentinels[1]},
        session_log_text=sentinels[2],
        artifacts={"public_artifact_key": sentinels[5]},
        results=[
            EvalResult(
                name="eval_accuracy",
                score=1.0,
                label="pass",
                explanation=sentinels[8],
                details=[sentinels[9]],
            ),
            EvalResult(name="eval_tests", score=1.0, label="pass"),
        ],
    )
    after = _write_run(
        tmp_path / "after",
        task={"goal": sentinels[0]},
        expected={"oracle": sentinels[1]},
        session_log_text=sentinels[2],
        artifacts={"public_artifact_key": sentinels[5], "new_artifact_key": sentinels[5]},
        results=[
            EvalResult(
                name="eval_accuracy",
                score=0.0,
                label="error",
                explanation=sentinels[7],
                details=[sentinels[9]],
            ),
            EvalResult(
                name="eval_tests",
                score=0.0,
                label="fail",
                explanation=sentinels[8],
                details=[sentinels[9]],
            ),
            EvalResult(
                name="collector:audit",
                score=0.0,
                label="error",
                explanation=sentinels[6],
                details=[sentinels[9]],
            ),
        ],
    )
    # Write recorded prompt/response files containing sentinels.
    (after / "call_00_prompt.txt").write_text(sentinels[3], encoding="utf-8")
    (after / "call_00_response.txt").write_text(sentinels[4], encoding="utf-8")

    diff = diff_eval_runs(before, after)
    assert diff.exit_code == 2
    rendered = diff.format_text(include_unchanged=True)
    serialized = json.dumps(diff.to_dict(), sort_keys=True)

    # Artifact key names ARE surfaced (keys only).
    assert "new_artifact_key" in rendered
    assert "new_artifact_key" in serialized

    # CLI stdout/stderr (text and JSON) must also preserve redaction.
    rc_text = eval_cli(["diff", str(before), str(after), "--all"])
    cap_text = capsys.readouterr()
    assert rc_text == 2

    rc_json = eval_cli(["diff", str(before), str(after), "--json"])
    cap_json = capsys.readouterr()
    assert rc_json == 2

    combined = "\n".join(
        [rendered, serialized, cap_text.out, cap_text.err, cap_json.out, cap_json.err]
    )
    for sentinel in sentinels:
        assert sentinel not in combined, f"Leaked sensitive sentinel: {sentinel}"


def test_batch_unchanged_suppression_and_all_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before_batch = tmp_path / "before"
    after_batch = tmp_path / "after"
    _write_run(before_batch / "case_a", case_id="case_a")
    _write_run(before_batch / "case_b", case_id="case_b")
    _write_run(after_batch / "case_a", case_id="case_a")
    _write_run(
        after_batch / "case_b",
        case_id="case_b",
        results=[
            EvalResult(name="eval_accuracy", score=1.0, label="pass"),
            EvalResult(name="eval_tests", score=0.0, label="fail"),
        ],
    )

    diff = diff_eval_runs(before_batch, after_batch)
    assert diff.valid is True
    assert diff.exit_code == 1
    default_text = diff.format_text()
    assert "case case_a:" not in default_text
    assert "case case_b:" in default_text
    assert "(1 unchanged case(s) suppressed)" in default_text
    assert "(1 unchanged grader(s) suppressed)" in default_text

    full_text = diff.format_text(include_unchanged=True)
    assert "case case_a:" in full_text
    assert "= eval_accuracy: pass (score=1.00, label=pass) (unchanged)" in full_text

    rc = eval_cli(["diff", str(before_batch), str(after_batch), "--json"])
    out = capsys.readouterr().out
    assert rc == 1
    payload = json.loads(out)
    assert payload["schema"] == EVAL_DIFF_SCHEMA
    assert payload["version"] == EVAL_DIFF_VERSION
    assert payload["exit_code"] == 1


def test_downgraded_required_grader_fails_closed(tmp_path: Path) -> None:
    before = _write_run(
        tmp_path / "before",
        manifest=[_manifest_entry("eval_tests", required=True)],
        results=[EvalResult(name="eval_tests", score=1.0, label="pass")],
    )
    after = _write_run(
        tmp_path / "after",
        manifest=[_manifest_entry("eval_tests", required=False)],
        results=[EvalResult(name="eval_tests", score=1.0, label="pass")],
    )
    diff = diff_eval_runs(before, after)
    assert diff.valid is False
    assert diff.exit_code == 2
    assert diff.to_dict()["manifest_diff"]["downgraded_required"] == ["eval_tests"]


def test_pending_marker_and_unsupported_version_fail_closed(tmp_path: Path) -> None:
    before = _write_run(tmp_path / "before")

    pending_after = _write_run(tmp_path / "pending_after")
    (pending_after / ".artifact.json.pending").write_text("{}", encoding="utf-8")
    diff_pending = diff_eval_runs(before, pending_after)
    assert diff_pending.valid is False
    assert diff_pending.exit_code == 2

    bad_version_after = _write_run(tmp_path / "bad_version_after")
    descriptor = json.loads((bad_version_after / "artifact.json").read_text(encoding="utf-8"))
    descriptor["version"] = 99
    (bad_version_after / "artifact.json").write_text(json.dumps(descriptor), encoding="utf-8")
    diff_version = diff_eval_runs(before, bad_version_after)
    assert diff_version.valid is False
    assert diff_version.exit_code == 2


def test_unchanged_passing_and_failing_exit_codes(tmp_path: Path) -> None:
    p1 = _write_run(tmp_path / "p1")
    p2 = _write_run(tmp_path / "p2")
    diff_pass = diff_eval_runs(p1, p2)
    assert diff_pass.valid is True
    assert diff_pass.status == "unchanged"
    assert diff_pass.has_differences is False
    assert diff_pass.exit_code == 0
    assert "(no outcome differences)" in diff_pass.format_text()

    f1 = _write_run(
        tmp_path / "f1",
        results=[
            EvalResult(name="eval_accuracy", score=1.0, label="pass"),
            EvalResult(name="eval_tests", score=0.0, label="fail"),
        ],
    )
    f2 = _write_run(
        tmp_path / "f2",
        results=[
            EvalResult(name="eval_accuracy", score=1.0, label="pass"),
            EvalResult(name="eval_tests", score=0.0, label="fail"),
        ],
    )
    diff_fail = diff_eval_runs(f1, f2)
    assert diff_fail.valid is True
    assert diff_fail.status == "unchanged"
    assert diff_fail.exit_code == 1


def test_mixed_single_and_batch_and_duplicate_cases_fail_closed(tmp_path: Path) -> None:
    single = _write_run(tmp_path / "single", case_id="case_alpha")
    batch = tmp_path / "batch"
    _write_run(batch / "case_alpha", case_id="case_alpha")

    diff_mixed = diff_eval_runs(single, batch)
    assert diff_mixed.valid is False
    assert diff_mixed.status == "incompatible"
    assert diff_mixed.exit_code == 2

    dup_before = tmp_path / "dup_before"
    _write_run(dup_before / "dir_1", case_id="same_id")
    _write_run(dup_before / "dir_2", case_id="same_id")
    ok_after = tmp_path / "ok_after"
    _write_run(ok_after / "dir_1", case_id="same_id")

    diff_dup = diff_eval_runs(dup_before, ok_after)
    assert diff_dup.valid is False
    assert diff_dup.exit_code == 2
    assert any("duplicate case id" in msg for msg in diff_dup.integrity_failures)


def test_main_cli_routes_eval_diff_and_validates_threshold(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from looplet.__main__ import main

    before = _write_run(tmp_path / "before")
    after = _write_run(tmp_path / "after")

    rc = main(["eval", "diff", str(before), str(after)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Status: UNCHANGED (valid=true, before=pass, after=pass, exit_code=0)" in out

    rc_bad = eval_cli(["diff", str(before), str(after), "--threshold", "1.5"])
    err = capsys.readouterr().err
    assert rc_bad == 2
    assert "--threshold" in err

    with pytest.raises(ValueError, match="threshold"):
        diff_eval_runs(before, after, threshold=float("nan"))


def test_v0_legacy_without_artifact_descriptor(tmp_path: Path) -> None:
    before = _write_run(tmp_path / "before", include_manifest=False)
    after = _write_run(tmp_path / "after", include_manifest=True)
    # Remove artifact.json from before to simulate a legacy v0 directory.
    (before / "artifact.json").unlink()

    diff = diff_eval_runs(before, after)
    assert diff.valid is False
    assert diff.exit_code == 2
    assert diff.to_dict()["before"]["inventory_status"] == "missing"

    # A v0 directory WITH a recorded eval_grader_manifest remains comparable.
    before_with_manifest = _write_run(tmp_path / "before_v0_ok", include_manifest=True)
    (before_with_manifest / "artifact.json").unlink()
    diff_ok = diff_eval_runs(before_with_manifest, after)
    assert diff_ok.valid is True
    assert diff_ok.exit_code == 0


def test_terminal_control_escaping_and_symlink_confinement(tmp_path: Path) -> None:
    before = _write_run(tmp_path / "before")
    after = _write_run(
        tmp_path / "after",
        stop_reason="done\x1b[31mFAKE",
        artifacts={"tests_ok": True, "bad\x1b[2Jkey": "v"},
        results=[
            EvalResult(name="eval_accuracy", score=1.0, label="pass\x1b[32m"),
            EvalResult(name="eval_tests", score=1.0, label="pass"),
        ],
    )
    diff = diff_eval_runs(before, after)
    text = diff.format_text()
    assert "\x1b" not in text
    assert "\\x1b[31mFAKE" in text
    assert "\\x1b[2Jkey" in text

    # Batch directory with escaping symlink fails closed.
    outside = _write_run(tmp_path / "outside_run", case_id="case_alpha")
    batch_before = tmp_path / "batch_before"
    batch_after = tmp_path / "batch_after"
    _write_run(batch_before / "case_alpha", case_id="case_alpha")
    batch_after.mkdir()
    (batch_after / "case_alpha").symlink_to(outside, target_is_directory=True)

    diff_escape = diff_eval_runs(batch_before, batch_after)
    assert diff_escape.valid is False
    assert diff_escape.exit_code == 2
    assert any("escaping or broken link" in f for f in diff_escape.integrity_failures)

    # Batch directory with broken symlink fails closed.
    batch_broken = tmp_path / "batch_broken"
    batch_broken.mkdir()
    _write_run(batch_broken / "case_alpha", case_id="case_alpha")
    (batch_broken / "dangling").symlink_to(tmp_path / "does_not_exist")
    diff_broken = diff_eval_runs(batch_before, batch_broken)
    assert diff_broken.valid is False
    assert diff_broken.exit_code == 2


def test_provenance_sink_cross_directory_save_eval_run_and_diff(tmp_path: Path) -> None:
    """Saving an eval run to a different dir than ProvenanceSink exports CAS blobs cleanly."""
    from looplet import (
        EvalHook,
        LoopConfig,
        MockLLMBackend,
        ProvenanceSink,
        composable_loop,
        eval_mark,
        tool,
        tools_from,
    )

    def _run_once(slot: Path, *, answer: str) -> Path:
        @tool
        def echo(*, text: str) -> dict[str, str]:
            """Echo text."""
            return {"text": text}

        @eval_mark("required")
        def eval_ok(ctx: Any) -> bool:
            return ctx.final_output.get("answer") == "good"

        sink = ProvenanceSink(dir=slot / "live_trace")
        recorder = sink.trajectory_hook()
        hook = EvalHook(evaluators=[eval_ok])
        tools = tools_from([echo], include_done=True, done_parameters={"answer": "Answer"})
        llm = MockLLMBackend(
            responses=[
                f'{{"tool": "echo", "args": {{"text": "{answer}"}}}}',
                f'{{"tool": "done", "args": {{"answer": "{answer}"}}}}',
            ]
        )
        for _step in composable_loop(
            llm=sink.wrap_llm(llm),
            task="test",
            tools=tools,
            config=LoopConfig(max_steps=4, use_native_tools=False),
            hooks=[recorder, hook],
        ):
            pass
        return save_eval_run(
            slot / "exported_eval",
            recorder=recorder,
            eval_hook=hook,
            case=EvalCase(id="cross_dir_case", task={"goal": "test"}),
        )

    before = _run_once(tmp_path / "before", answer="bad")
    after = _run_once(tmp_path / "after", answer="good")
    diff = diff_eval_runs(before, after)
    assert diff.valid is True
    assert diff.status == "changed"
    assert diff.exit_code == 0
