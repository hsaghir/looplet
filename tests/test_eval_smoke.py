"""Smoke tests for the eval framework."""

from __future__ import annotations

import gc
import json
import tempfile
from functools import partial
from pathlib import Path

import pytest

from looplet import (
    BaseToolRegistry,
    DefaultState,
    LoopConfig,
    async_composable_loop,
    composable_loop,
    tools_from,
)
from looplet.evals import (
    EvalContext,
    EvalHook,
    EvalResult,
    eval_assess,
    eval_cli,
    eval_discover,
    eval_mark,
    eval_run,
    eval_run_batch,
    load_evals,
)
from looplet.testing import AsyncMockLLMBackend, MockLLMBackend
from looplet.tools import ToolSpec
from looplet.types import Step, ToolCall, ToolResult

pytestmark = pytest.mark.smoke


# ── Helpers ──────────────────────────────────────────────────────


def _step(
    tool: str, args: dict | None = None, data: dict | None = None, error: str | None = None
) -> Step:
    tc = ToolCall(tool=tool, args=args or {})
    tr = ToolResult(tool=tool, args_summary="", data=data, error=error)
    return Step(number=1, tool_call=tc, tool_result=tr)


def _ctx(**kw) -> EvalContext:
    return EvalContext(
        steps=kw.get("steps", []), task=kw.get("task", {}), final_output=kw.get("final_output", {})
    )


def test_expected_accessor_preserves_existing_grader_view():
    expected = {"answer": 42}
    ctx = EvalContext(steps=[], task={"expected": expected})
    assert ctx.expected is expected
    assert ctx.expected == ctx.task["expected"]
    assert EvalContext(steps=[]).expected == {}


@pytest.mark.parametrize("expected", [None, [], "answer"])
def test_expected_accessor_rejects_malformed_grader_data(expected):
    with pytest.raises(ValueError, match="Expected grader data must be an object"):
        EvalContext(steps=[], task={"expected": expected}).expected


def test_eval_starter_checks_real_output_without_running_an_agent(tmp_path, capsys):
    root = tmp_path / "evals"
    project = tmp_path / "project"
    project.mkdir()
    assert eval_cli(["init", str(root)]) == 0
    assert list(root.glob("*.py")) == [root / "eval_outcome.py"]
    assert eval_cli(["check", str(root), "--json"]) == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out[captured.out.index("{") :])
    assert report["valid"] and report["cases"] == ["hello"]
    bundle = load_evals(root, runtime={"project_root": str(project)})
    case = bundle.cases[0]
    assert "expected" not in case.task
    ctx = EvalContext(steps=[], task={**case.task, "expected": case.expected})
    ctx.artifacts.update(bundle.collectors[0](object()))
    missing = eval_assess(bundle.graders, ctx, case=case)
    assert missing.valid and not missing.passed
    (project / "result.txt").write_text("hello\n")
    ctx.artifacts.update(bundle.collectors[0](object()))
    assert eval_assess(bundle.graders, ctx, case=case).passed


def test_eval_starter_refuses_existing_definitions_without_partial_writes(tmp_path):
    (tmp_path / "eval_outcome.py").write_text("original\n")
    assert eval_cli(["init", str(tmp_path)]) == 1
    assert (tmp_path / "eval_outcome.py").read_text() == "original\n"
    assert not (tmp_path / "cases").exists()
    assert not (tmp_path / "collect_outcome.py").exists()


@pytest.mark.parametrize("json_output", [False, True])
def test_eval_check_never_calls_graders_collectors_or_models(tmp_path, capsys, json_output):
    assert eval_cli(["init", str(tmp_path)]) == 0
    source = tmp_path / "eval_outcome.py"
    source.write_text(
        source.read_text()
        .replace(
            '    return ctx.artifacts["content"] == ctx.expected["content"]',
            '    raise AssertionError("grader must not run")',
        )
        .replace(
            '    target = Path(resolve_project_root(runtime)) / "result.txt"',
            '    raise AssertionError("collector must not run")',
        )
    )
    capsys.readouterr()
    arguments = ["check", str(tmp_path)]
    if json_output:
        arguments.append("--json")
    assert eval_cli(arguments) == 0
    output = capsys.readouterr().out
    if json_output:
        report = json.loads(output)
        assert report["valid"]
        assert report["behavior_run"] is False
        assert report["grading_status"] == "not_graded"
    else:
        assert "VALID eval definitions" in output
        assert "behavior not run" in output


@pytest.mark.parametrize("filename", ["eval_outcome.py", "collect_outcome.py"])
def test_eval_check_reports_import_errors_as_invalid_json(tmp_path, capsys, filename):
    assert eval_cli(["init", str(tmp_path)]) == 0
    (tmp_path / filename).write_text(
        'print("definition diagnostic")\nraise RuntimeError("broken definition")\n'
    )
    capsys.readouterr()
    assert eval_cli(["check", str(tmp_path), "--json"]) == 1
    captured = capsys.readouterr()
    assert "definition diagnostic" in captured.err
    report = json.loads(captured.out)
    assert not report["valid"]
    assert "broken definition" in report["errors"][0]


@pytest.mark.parametrize(
    "source",
    [
        "def eval_bad(ctx, extra):\n    return True\n",
        "async def eval_bad(ctx):\n    return True\n",
    ],
)
def test_eval_check_rejects_unsupported_grader_signatures(tmp_path, capsys, source):
    assert eval_cli(["init", str(tmp_path)]) == 0
    (tmp_path / "eval_outcome.py").write_text(source)
    capsys.readouterr()
    assert eval_cli(["check", str(tmp_path), "--json"]) == 1
    assert not json.loads(capsys.readouterr().out)["valid"]


def test_eval_check_rejects_duplicate_cases_and_graders(tmp_path, capsys):
    assert eval_cli(["init", str(tmp_path)]) == 0
    original = tmp_path / "cases" / "hello.json"
    duplicate = tmp_path / "cases" / "duplicate.json"
    duplicate.write_text(original.read_text())
    capsys.readouterr()
    assert eval_cli(["check", str(tmp_path), "--json"]) == 1
    assert "Duplicate case id" in json.loads(capsys.readouterr().out)["errors"][0]
    duplicate.unlink()
    (tmp_path / "eval_duplicate.py").write_text((tmp_path / "eval_outcome.py").read_text())
    assert eval_cli(["check", str(tmp_path), "--json"]) == 1
    assert "duplicate evaluator name" in json.loads(capsys.readouterr().out)["errors"][0]


def test_eval_check_rejects_empty_definitions(tmp_path, capsys):
    assert eval_cli(["check", str(tmp_path), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["errors"] == ["No graders selected"]


def test_eval_check_accepts_one_grader_file_without_saved_cases(tmp_path, capsys):
    source = tmp_path / "eval_answer.py"
    source.write_text("def eval_answer(ctx):\n    return ctx.final_output['answer'] == 42\n")
    assert eval_cli(["check", str(source), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] and report["cases"] == []
    assert report["graders"][0]["name"] == "eval_answer"


@pytest.mark.parametrize("files", ["not a mapping", {"../escape": "bad"}, {"/absolute": "bad"}])
def test_eval_check_reuses_runtime_seed_validation(tmp_path, capsys, files):
    assert eval_cli(["init", str(tmp_path)]) == 0
    case_path = tmp_path / "cases" / "hello.json"
    case = json.loads(case_path.read_text())
    case["task"]["files"] = files
    case_path.write_text(json.dumps(case))
    capsys.readouterr()
    assert eval_cli(["check", str(tmp_path), "--json"]) == 1
    assert not json.loads(capsys.readouterr().out)["valid"]


def test_eval_check_rejects_grader_data_in_agent_input(tmp_path, capsys):
    assert eval_cli(["init", str(tmp_path)]) == 0
    case_path = tmp_path / "cases" / "hello.json"
    case = json.loads(case_path.read_text())
    case["task"]["expected"] = case["expected"]
    case_path.write_text(json.dumps(case))
    capsys.readouterr()
    assert eval_cli(["check", str(tmp_path), "--json"]) == 1
    assert "top-level expected" in json.loads(capsys.readouterr().out)["errors"][0]


def test_eval_starter_refuses_escaping_symlink_without_writing(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "evals"
    root.mkdir()
    (root / "cases").symlink_to(outside, target_is_directory=True)
    assert eval_cli(["init", str(root)]) == 1
    assert list(outside.iterdir()) == []
    assert not (root / "eval_outcome.py").exists()


def test_eval_check_validates_fresh_seed_paths_not_definition_directory_links(tmp_path, capsys):
    root = tmp_path / "evals"
    outside = tmp_path / "outside"
    outside.mkdir()
    assert eval_cli(["init", str(root)]) == 0
    (root / "src").symlink_to(outside, target_is_directory=True)
    case_path = root / "cases" / "hello.json"
    case = json.loads(case_path.read_text())
    case["task"]["files"] = {"src/input.txt": "seed"}
    case_path.write_text(json.dumps(case))
    capsys.readouterr()
    assert eval_cli(["check", str(root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"]
    assert list(outside.iterdir()) == []


# ── EvalResult.from_return ───────────────────────────────────────


class TestEvalResultFromReturn:
    def test_float(self):
        r = EvalResult.from_return(0.85, name="x")
        assert r.score == 0.85 and r.name == "x"

    @pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1])
    def test_invalid_score_is_error(self, score):
        r = EvalResult.from_return(score, name="invalid")
        assert r.label == "error"
        assert r.score is None

    def test_bool_true(self):
        r = EvalResult.from_return(True, name="y")
        assert r.score == 1.0 and r.label == "pass"

    def test_bool_false(self):
        r = EvalResult.from_return(False, name="z")
        assert r.score == 0.0 and r.label == "fail"

    def test_string(self):
        r = EvalResult.from_return("partial", name="t")
        assert r.label == "partial" and r.score is None

    def test_dict_with_metrics(self):
        with pytest.warns(DeprecationWarning, match="Inferring an eval gate score"):
            r = EvalResult.from_return(
                {"precision": 0.9, "recall": 0.7, "f1": 0.8, "missed": ["a", "b"]},
                name="q",
            )
        assert r.score == 0.8  # picks f1
        assert r.metrics["precision"] == 0.9
        assert any("missed" in d for d in r.details)

    def test_explicit_metrics_do_not_infer_a_gate_score(self):
        result = EvalResult(metrics={"f1": 0.8, "accuracy": 0.9})
        assert EvalResult.from_return(result) is result
        assert result.score is None
        assert result.passed is False
        assert "f1=0.80" in result.pretty()
        assert "accuracy=0.90" in result.pretty()

    @pytest.mark.parametrize("key", ["f1", "accuracy", "overall"])
    def test_legacy_inference_preserves_zero_with_a_warning(self, key):
        with pytest.warns(DeprecationWarning, match="set score explicitly"):
            result = EvalResult.from_return({key: 0.0})
        assert result.score == 0.0

    def test_dict_preserves_zero_primary_score(self):
        r = EvalResult.from_return({"score": 0.0, "accuracy": 0.9}, name="zero")
        assert r.score == 0.0

    def test_dict_rejects_invalid_primary_score(self):
        r = EvalResult.from_return({"score": float("nan")}, name="invalid")
        assert r.label == "error"
        assert r.score is None

    def test_dict_rejects_nonfinite_metric(self):
        r = EvalResult.from_return({"latency_ms": float("inf")}, name="invalid")
        assert r.label == "error"
        assert "latency_ms" in r.explanation

    def test_direct_invalid_score_raises(self):
        with pytest.raises(ValueError, match="between 0 and 1"):
            EvalResult(name="invalid", score=2.0)

    def test_direct_nonfinite_metric_raises(self):
        with pytest.raises(ValueError, match="latency_ms"):
            EvalResult(name="invalid", metrics={"latency_ms": float("nan")})

    def test_error_label_overrides_contradictory_passing_score(self):
        assert EvalResult(name="invalid", score=1.0, label="error").passed is False

    def test_eval_result_passthrough(self):
        orig = EvalResult(name="orig", score=0.5)
        r = EvalResult.from_return(orig, name="override")
        assert r.name == "orig"  # preserves original name

    def test_eval_result_unnamed(self):
        orig = EvalResult(score=0.5)
        r = EvalResult.from_return(orig, name="fallback")
        assert r.name == "fallback"

    def test_unsupported_return_is_error(self):
        r = EvalResult.from_return(None, name="missing_return")
        assert r.label == "error"
        assert "NoneType" in r.explanation


# ── eval_run ─────────────────────────────────────────────────────


class TestEvalRun:
    @pytest.mark.parametrize("entrypoint", ["run", "assess"])
    @pytest.mark.parametrize("with_judge", [False, True])
    @pytest.mark.parametrize("wrapped", [False, True])
    def test_async_graders_fail_with_host_guidance_without_unawaited_warnings(
        self, entrypoint, with_judge, wrapped, recwarn
    ):
        effects = []
        pending = []

        async def eval_async(ctx):
            effects.append("grader")
            return False

        async def eval_async_judge(ctx, llm):
            return await eval_async(ctx)

        def eval_wrapped(ctx):
            result = eval_async(ctx)
            pending.append(result)
            return result

        def eval_wrapped_judge(ctx, llm):
            result = eval_async_judge(ctx, llm)
            pending.append(result)
            return result

        candidate = (
            (eval_wrapped_judge if wrapped else eval_async_judge)
            if with_judge
            else (eval_wrapped if wrapped else eval_async)
        )
        judge = MockLLMBackend([], cycle=False) if with_judge else None
        context = _ctx(final_output={"answer": "wrong"})
        try:
            if entrypoint == "assess":
                report = eval_assess([candidate], context, judge_llm=judge)
                assert not report.valid and not report.passed
                explanation = report.to_dict()["cases"][0]["results"][0]["explanation"]
            else:
                result = eval_run([candidate], context, judge_llm=judge)[0]
                assert result.label == "error"
                explanation = result.explanation
            assert "async graders are not supported" in explanation
            assert "host code" in explanation
            assert effects == []
            assert all(result.cr_frame is None for result in pending)
            gc.collect()
            assert not any(issubclass(warning.category, RuntimeWarning) for warning in recwarn)
        finally:
            for result in pending:
                result.close()

    @pytest.mark.parametrize("asynchronous", [False, True])
    @pytest.mark.parametrize("kind", ["async", "partial", "wrapper", "instance"])
    async def test_async_collectors_fail_with_host_guidance_without_unawaited_warnings(
        self, asynchronous, kind, recwarn
    ):
        effects = []
        pending = []

        async def collect_async(state):
            effects.append("collector")
            return {"answer": "wrong"}

        def collect_wrapped(state):
            result = collect_async(state)
            pending.append(result)
            return result

        class AsyncCollector:
            async def __call__(self, state):
                return await collect_async(state)

        collector = {
            "async": collect_async,
            "partial": partial(collect_async),
            "wrapper": collect_wrapped,
            "instance": AsyncCollector(),
        }[kind]

        def eval_finished(ctx):
            return ctx.completed

        hook = EvalHook(evaluators=[eval_finished], collectors=[collector])
        response = '{"tool":"done","args":{"summary":"Finished."}}'
        state = DefaultState(max_steps=1)
        tools = tools_from([], include_done=True, validate=True)
        config = LoopConfig(max_steps=1, use_native_tools=False)
        try:
            if asynchronous:
                steps = [
                    step
                    async for step in async_composable_loop(
                        llm=AsyncMockLLMBackend([response], cycle=False),
                        tools=tools,
                        state=state,
                        config=config,
                        task={"goal": "Finish."},
                        hooks=[hook],
                    )
                ]
            else:
                steps = list(
                    composable_loop(
                        llm=MockLLMBackend([response], cycle=False),
                        tools=tools,
                        state=state,
                        config=config,
                        task={"goal": "Finish."},
                        hooks=[hook],
                    )
                )
            assert len(steps) == 1 and steps[0].tool_result.error is None
            failures = [result for result in hook.results if result.name.startswith("collector:")]
            assert len(failures) == 1 and failures[0].label == "error"
            assert "async collectors are not supported" in failures[0].explanation
            assert "host code" in failures[0].explanation
            assert not hook.assessment().valid and not hook.assessment().passed
            assert effects == []
            assert all(result.cr_frame is None for result in pending)
            gc.collect()
            assert not any(issubclass(warning.category, RuntimeWarning) for warning in recwarn)
        finally:
            for result in pending:
                result.close()

    @pytest.mark.parametrize(
        "raw",
        [
            None,
            {},
            [None],
            [{"name": "not_a_collector", "label": "error"}],
            [{"name": "collector:broken", "label": "pass"}],
            [{"name": "collector:broken", "label": "error", "score": float("nan")}],
        ],
    )
    def test_malformed_recorded_collector_errors_fail_closed(self, raw):
        ctx = EvalContext(steps=[], metadata={"eval_collector_errors": raw})
        results = eval_run([lambda ctx: True], ctx)
        assert results[-1].name == "collector:recorded_errors"
        assert results[-1].label == "error"
        assert results[-1].passed is False

    def test_grader_cannot_erase_a_captured_collector_failure(self):
        failure = {"name": "collector:broken", "label": "error", "explanation": "unavailable"}
        ctx = EvalContext(steps=[], metadata={"eval_collector_errors": [failure]})

        def eval_clear_metadata(ctx):
            ctx.metadata.clear()
            return True

        results = eval_run([eval_clear_metadata], ctx)
        assert results[-1].to_dict() == failure

    def test_runs_simple_evaluators(self):
        def eval_step_count(ctx: EvalContext) -> float:
            return min(ctx.step_count / 5, 1.0)

        def eval_no_errors(ctx: EvalContext) -> bool:
            return len(ctx.errors) == 0

        ctx = _ctx(steps=[_step("bash"), _step("done")])
        results = eval_run([eval_step_count, eval_no_errors], ctx)
        assert len(results) == 2
        assert results[0].name == "eval_step_count"
        assert results[0].score == pytest.approx(0.4)
        assert results[1].name == "eval_no_errors"
        assert results[1].score == 1.0

    def test_skips_llm_eval_without_judge(self):
        def eval_needs_llm(ctx, llm):
            return llm.generate("score this")

        results = eval_run([eval_needs_llm], _ctx())
        assert results[0].label == "skipped"

    def test_passes_llm_to_judge_eval(self):
        class FakeJudge:
            def generate(self, prompt, **kw):
                return "0.75"

        def eval_with_judge(ctx, llm):
            return float(llm.generate("x"))

        results = eval_run([eval_with_judge], _ctx(), judge_llm=FakeJudge())
        assert results[0].score == pytest.approx(0.75)

    def test_catches_eval_errors(self):
        def eval_broken(ctx):
            raise ValueError("oops")

        results = eval_run([eval_broken], _ctx())
        assert results[0].label == "error"
        assert "oops" in results[0].explanation

    def test_dict_return(self):
        def eval_multi(ctx):
            return {"precision": 0.9, "recall": 0.8, "notes": "good"}

        results = eval_run([eval_multi], _ctx())
        assert results[0].metrics["precision"] == 0.9
        assert results[0].metrics["recall"] == 0.8


# ── eval_discover ────────────────────────────────────────────────


class TestEvalDiscover:
    def test_discovers_eval_functions(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "eval_test.py"
            p.write_text(
                "def eval_foo(ctx): return 1.0\n"
                "def eval_bar(ctx): return 0.5\n"
                "def helper(x): return x\n"  # not an eval
            )
            fns = eval_discover(d)
            names = [f.__name__ for f in fns]
            assert "eval_foo" in names
            assert "eval_bar" in names
            assert "helper" not in names

    def test_discovers_from_single_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "eval_single.py"
            p.write_text("def eval_one(ctx): return 1.0\n")
            fns = eval_discover(p)
            assert len(fns) == 1

    def test_empty_dir(self):
        with tempfile.TemporaryDirectory() as d:
            fns = eval_discover(d)
            assert fns == []

    def test_strict_discovery_rejects_broken_module(self, tmp_path: Path):
        (tmp_path / "eval_broken.py").write_text("raise RuntimeError('broken suite')\n")
        with pytest.raises(RuntimeError, match="eval_broken.py"):
            eval_discover(tmp_path, strict=True)

    def test_strict_discovery_rejects_duplicate_names(self, tmp_path: Path):
        (tmp_path / "eval_one.py").write_text("def eval_same(ctx): return 1.0\n")
        (tmp_path / "eval_two.py").write_text("def eval_same(ctx): return 0.0\n")
        with pytest.raises(RuntimeError, match="duplicate evaluator name"):
            eval_discover(tmp_path, strict=True)

    def test_strict_discovery_rejects_alias_with_same_result_name(self, tmp_path: Path):
        (tmp_path / "eval_alias.py").write_text(
            "def eval_original(ctx): return 1.0\neval_alias = eval_original\n"
        )
        with pytest.raises(RuntimeError, match="duplicate evaluator name"):
            eval_discover(tmp_path, strict=True)


# ── EvalContext.from_trajectory_dir ──────────────────────────────


class TestEvalContextFromDir:
    def test_loads_trajectory(self):
        with tempfile.TemporaryDirectory() as d:
            traj = {
                "run_id": "test",
                "started_at": 1.0,
                "ended_at": 2.0,
                "steps": [
                    {
                        "tool_call": {"tool": "bash", "args": {"command": "ls"}},
                        "tool_result": {"tool": "bash", "data": {}},
                    },
                    {
                        "tool_call": {"tool": "done", "args": {"answer": "ok"}},
                        "tool_result": {"tool": "done", "data": {}},
                    },
                ],
                "task": {"goal": "test"},
            }
            (Path(d) / "trajectory.json").write_text(json.dumps(traj))
            ctx = EvalContext.from_trajectory_dir(d)
            assert ctx.step_count == 2
            assert ctx.tool_sequence == ["bash", "done"]
            assert ctx.final_output == {"answer": "ok"}

    def test_custom_terminal_output_uses_stop_reason(self, tmp_path: Path):
        (tmp_path / "trajectory.json").write_text(
            json.dumps(
                {
                    "termination_reason": "done",
                    "steps": [
                        {
                            "tool_call": {
                                "tool": "escalate",
                                "args": {"blocked_on": "approval"},
                            },
                            "tool_result": {"data": {}},
                        }
                    ],
                }
            )
        )
        ctx = EvalContext.from_trajectory_dir(tmp_path)
        assert ctx.completed is True
        assert ctx.final_output == {"blocked_on": "approval"}

    def test_grader_expected_is_loaded_without_changing_saved_task(self, tmp_path: Path):
        trajectory = {
            "task": {"goal": "answer"},
            "expected": {"answer": 42},
            "steps": [],
        }
        (tmp_path / "trajectory.json").write_text(json.dumps(trajectory))
        ctx = EvalContext.from_trajectory_dir(tmp_path)
        assert trajectory["task"] == {"goal": "answer"}
        assert ctx.task == {"goal": "answer", "expected": {"answer": 42}}

    def test_rejects_conflicting_grader_expected(self, tmp_path: Path):
        (tmp_path / "trajectory.json").write_text(
            json.dumps({"task": {"expected": {"answer": 1}}, "steps": []})
        )
        (tmp_path / "expected.json").write_text(json.dumps({"answer": 2}))
        with pytest.raises(ValueError, match="Conflicting grader expectations"):
            EvalContext.from_trajectory_dir(tmp_path)

    @pytest.mark.parametrize(
        "trajectory",
        [[], {"steps": {}}, {"steps": ["not an object"]}],
    )
    def test_rejects_malformed_trajectory_shape(self, tmp_path: Path, trajectory):
        (tmp_path / "trajectory.json").write_text(json.dumps(trajectory))
        with pytest.raises(ValueError, match="trajectory.json"):
            EvalContext.from_trajectory_dir(tmp_path)

    def test_rejects_corrupt_metrics(self, tmp_path: Path):
        (tmp_path / "trajectory.json").write_text(json.dumps({"steps": []}))
        (tmp_path / "metrics.json").write_text("not json")
        with pytest.raises(ValueError, match="metrics.json"):
            EvalContext.from_trajectory_dir(tmp_path)


# ── EvalHook integration ────────────────────────────────────────


class TestEvalHookIntegration:
    def test_runs_evals_after_loop(self):
        def eval_completed(ctx: EvalContext) -> bool:
            return "done" in ctx.tool_sequence

        def eval_efficient(ctx: EvalContext) -> float:
            return min(3 / max(ctx.step_count, 1), 1.0)

        reg = BaseToolRegistry()
        reg.register(
            ToolSpec(
                name="done",
                description="d",
                parameters={"answer": "str"},
                execute=lambda *, answer: {"answer": answer},
            )
        )

        hook = EvalHook(evaluators=[eval_completed, eval_efficient])
        list(
            composable_loop(
                llm=MockLLMBackend(
                    responses=[
                        '{"tool":"done","args":{"answer":"ok"},"reasoning":"r"}',
                    ]
                ),
                tools=reg,
                state=DefaultState(max_steps=3),
                hooks=[hook],
                config=LoopConfig(max_steps=3),
            )
        )
        assert len(hook.results) == 2
        assert hook.results[0].score == 1.0  # completed
        assert hook.results[1].score == pytest.approx(1.0)  # 3/1 capped at 1

    def test_summary_and_report(self):
        def eval_a(ctx):
            return 0.8

        def eval_b(ctx):
            return "pass"

        hook = EvalHook(evaluators=[eval_a, eval_b])
        reg = BaseToolRegistry()
        reg.register(
            ToolSpec(
                name="done",
                description="d",
                parameters={"answer": "str"},
                execute=lambda *, answer: {"answer": answer},
            )
        )
        list(
            composable_loop(
                llm=MockLLMBackend(
                    responses=[
                        '{"tool":"done","args":{"answer":"ok"},"reasoning":"r"}',
                    ]
                ),
                tools=reg,
                state=DefaultState(max_steps=3),
                hooks=[hook],
                config=LoopConfig(max_steps=3),
            )
        )
        assert "0.80" in hook.summary() or "scored" in hook.summary()
        assert "eval_a" in hook.report()
        assert "eval_b" in hook.report()

    def test_save(self):
        def eval_x(ctx):
            return 0.5

        hook = EvalHook(evaluators=[eval_x])
        reg = BaseToolRegistry()
        reg.register(
            ToolSpec(
                name="done",
                description="d",
                parameters={"answer": "str"},
                execute=lambda *, answer: {"answer": answer},
            )
        )
        list(
            composable_loop(
                llm=MockLLMBackend(
                    responses=[
                        '{"tool":"done","args":{"answer":"ok"},"reasoning":"r"}',
                    ]
                ),
                tools=reg,
                state=DefaultState(max_steps=3),
                hooks=[hook],
                config=LoopConfig(max_steps=3),
            )
        )
        with tempfile.TemporaryDirectory() as d:
            with pytest.warns(DeprecationWarning, match="save_eval_run"):
                hook.save(Path(d) / "results.json")
            data = json.loads((Path(d) / "results.json").read_text())
            assert data["results"][0]["score"] == 0.5

    def test_save_keeps_grader_expected_out_of_recorded_task(self, tmp_path: Path):
        hook = EvalHook(evaluators=[], expected={"answer": 42})
        hook._task = {"goal": "answer", "expected": {"answer": 42}}
        with pytest.warns(DeprecationWarning, match="standalone report"):
            hook.save(tmp_path / "results.json")
        data = json.loads((tmp_path / "results.json").read_text())
        assert data["task"] == {"goal": "answer"}
        assert data["expected"] == {"answer": 42}


# ── EvalResult.pretty + to_dict ──────────────────────────────────


class TestEvalResultOutput:
    def test_pretty_score(self):
        r = EvalResult(name="test", score=0.85)
        assert "0.85" in r.pretty()

    def test_pretty_with_details(self):
        r = EvalResult(name="test", score=0.5, details=["missed: x", "missed: y"])
        p = r.pretty()
        assert "missed: x" in p
        assert "missed: y" in p

    def test_to_dict(self):
        r = EvalResult(name="t", score=0.5, label="partial", metrics={"p": 0.9}, details=["a"])
        d = r.to_dict()
        assert d["score"] == 0.5
        assert d["label"] == "partial"
        assert d["metrics"]["p"] == 0.9


# ── eval_mark + filtering ───────────────────────────────────────


class TestEvalMark:
    def test_marks_stored_on_function(self):
        @eval_mark("verdict", "fast")
        def eval_x(ctx):
            return 1.0

        assert eval_x._eval_marks == {"verdict", "fast"}

    def test_include_filter(self):
        @eval_mark("verdict")
        def eval_a(ctx):
            return 1.0

        @eval_mark("ioc")
        def eval_b(ctx):
            return 0.5

        results = eval_run([eval_a, eval_b], _ctx(), include=["verdict"])
        assert len(results) == 1
        assert results[0].name == "eval_a"

    def test_exclude_filter(self):
        @eval_mark("slow")
        def eval_slow(ctx):
            return 0.5

        def eval_fast(ctx):
            return 1.0

        results = eval_run([eval_slow, eval_fast], _ctx(), exclude=["slow"])
        assert len(results) == 1
        assert results[0].name == "eval_fast"

    def test_unmarked_passes_include(self):
        """Unmarked evals are excluded when include is set."""

        def eval_unmarked(ctx):
            return 1.0

        results = eval_run([eval_unmarked], _ctx(), include=["verdict"])
        assert len(results) == 0


# ── eval_run_batch ───────────────────────────────────────────────


class TestEvalRunBatch:
    def test_collector_failure_stays_attached_to_the_correct_run(self):
        failure = {"name": "collector:broken", "label": "error", "explanation": "unavailable"}
        contexts = [
            EvalContext(steps=[]),
            EvalContext(steps=[], metadata={"eval_collector_errors": [failure]}),
        ]

        def eval_ok(ctx):
            return True

        table = eval_run_batch([eval_ok], contexts)
        collector = next(row for row in table if row["name"] == "collector:broken")
        assert collector["runs"] == 2
        assert collector["per_run"][0]["label"] == "skipped"
        assert collector["per_run"][1] == failure

    def test_batch_across_contexts(self):
        def eval_steps(ctx):
            return min(ctx.step_count / 5, 1.0)

        ctx1 = _ctx(steps=[_step("a"), _step("b")])
        ctx2 = _ctx(steps=[_step("a")])
        table = eval_run_batch([eval_steps], [ctx1, ctx2])
        assert len(table) == 1
        assert table[0]["name"] == "eval_steps"
        assert table[0]["runs"] == 2
        assert table[0]["avg_score"] == pytest.approx(0.3)  # (0.4+0.2)/2

    def test_batch_with_marks_filter(self):
        @eval_mark("fast")
        def eval_a(ctx):
            return 1.0

        @eval_mark("slow")
        def eval_b(ctx):
            return 0.0

        table = eval_run_batch([eval_a, eval_b], [_ctx()], include=["fast"])
        assert len(table) == 1
        assert table[0]["name"] == "eval_a"

    def test_empty_batch(self):
        table = eval_run_batch([], [_ctx()])
        assert table == []


class TestEvalCliIntegrity:
    @staticmethod
    def _trace(root: Path) -> Path:
        run = root / "runs" / "one"
        run.mkdir(parents=True)
        (run / "trajectory.json").write_text(
            json.dumps({"steps": [], "task": {}, "termination_reason": "done"})
        )
        return root / "runs"

    def test_failing_label_returns_nonzero(self, tmp_path: Path):
        traces = self._trace(tmp_path)
        eval_file = tmp_path / "eval_verdict.py"
        eval_file.write_text("def eval_verdict(ctx):\n    return 'wrong'\n")
        assert eval_cli([str(traces), "--evals", str(eval_file)]) == 1

    def test_accepts_versioned_provenance_without_eval_sidecars(self, tmp_path: Path):
        from looplet.artifact_compat import write_artifact_descriptor

        traces = self._trace(tmp_path)
        write_artifact_descriptor(traces / "one", kind="provenance", components=["trajectory"])
        eval_file = tmp_path / "eval_completed.py"
        eval_file.write_text("def eval_completed(ctx):\n    return ctx.completed\n")

        assert eval_cli([str(traces), "--evals", str(eval_file)]) == 0

    @pytest.mark.parametrize("kind", ["provenance", "eval_run"])
    @pytest.mark.parametrize("json_output", [False, True])
    def test_single_trace_and_parent_share_assessment(
        self, tmp_path: Path, capsys, kind, json_output
    ):
        from looplet import save_eval_run
        from looplet.artifact_compat import write_artifact_descriptor

        traces = self._trace(tmp_path)
        run = traces / "one"
        if kind == "eval_run":
            save_eval_run(run, context=EvalContext(steps=[], stop_reason="done"))
        else:
            write_artifact_descriptor(run, kind="provenance", components=["trajectory"])
        eval_file = tmp_path / "eval_completed.py"
        eval_file.write_text("def eval_completed(ctx):\n    return ctx.completed\n")
        options = ["--evals", str(eval_file), *(["--json"] if json_output else [])]

        for source in (run, traces):
            assert eval_cli([str(source), *options]) == 0
            captured = capsys.readouterr()
            if json_output:
                report = json.loads(captured.out)
                assert report["passed"] and report["valid"]
                assert [case["id"] for case in report["cases"]] == ["one"]
            else:
                assert "1 trajectories" in captured.out

    def test_single_corrupt_trace_fails_closed(self, tmp_path: Path, capsys):
        traces = self._trace(tmp_path)
        run = traces / "one"
        (run / "trajectory.json").write_text("not json")
        eval_file = tmp_path / "eval_completed.py"
        eval_file.write_text("def eval_completed(ctx):\n    return ctx.completed\n")

        assert eval_cli([str(run), "--evals", str(eval_file), "--json"]) == 1
        assert "Invalid trajectory.json" in capsys.readouterr().err

    def test_accepts_mixed_provenance_and_eval_run_records(self, tmp_path: Path):
        from looplet import save_eval_run
        from looplet.artifact_compat import write_artifact_descriptor

        traces = self._trace(tmp_path)
        write_artifact_descriptor(traces / "one", kind="provenance", components=["trajectory"])
        save_eval_run(traces / "two", context=EvalContext(steps=[], stop_reason="done"))
        eval_file = tmp_path / "eval_completed.py"
        eval_file.write_text("def eval_completed(ctx):\n    return ctx.completed\n")

        assert eval_cli([str(traces), "--evals", str(eval_file)]) == 0

    def test_incomplete_eval_record_does_not_fall_back_to_provenance(self, tmp_path: Path):
        from looplet import save_eval_run

        traces = tmp_path / "runs"
        run = save_eval_run(traces / "one", context=EvalContext(steps=[], stop_reason="done"))
        (run / "evals.json").unlink()
        eval_file = tmp_path / "eval_completed.py"
        eval_file.write_text("def eval_completed(ctx):\n    return ctx.completed\n")

        assert eval_cli([str(traces), "--evals", str(eval_file)]) == 1

    def test_required_skip_returns_nonzero(self, tmp_path: Path, capsys):
        traces = self._trace(tmp_path)
        eval_file = tmp_path / "eval_required.py"
        eval_file.write_text(
            "from looplet import eval_mark\n\n"
            "@eval_mark('required')\n"
            "def eval_required(ctx, llm):\n"
            "    raise AssertionError('must not run without a judge')\n"
        )
        assert eval_cli([str(traces), "--evals", str(eval_file)]) == 1
        output = capsys.readouterr().out
        assert "one/eval_required: skipped" in output
        assert "must not run" not in output

    def test_required_low_score_returns_nonzero(self, tmp_path: Path):
        traces = self._trace(tmp_path)
        eval_file = tmp_path / "eval_required_score.py"
        eval_file.write_text(
            "from looplet import eval_mark\n\n"
            "@eval_mark('required')\n"
            "def eval_required_score(ctx):\n"
            "    return 0.4\n"
        )
        assert eval_cli([str(traces), "--evals", str(eval_file)]) == 1

    def test_required_metric_only_result_returns_nonzero(self, tmp_path: Path):
        traces = self._trace(tmp_path)
        eval_file = tmp_path / "eval_required_metric.py"
        eval_file.write_text(
            "from looplet import eval_mark\n\n"
            "@eval_mark('required')\n"
            "def eval_required_metric(ctx):\n"
            "    return {'steps': 1}\n"
        )
        assert eval_cli([str(traces), "--evals", str(eval_file)]) == 1

    def test_required_skipped_label_overrides_score(self, tmp_path: Path):
        traces = self._trace(tmp_path)
        eval_file = tmp_path / "eval_required_skip.py"
        eval_file.write_text(
            "from looplet import EvalResult, eval_mark\n\n"
            "@eval_mark('required')\n"
            "def eval_required_skip(ctx):\n"
            "    return EvalResult(score=1.0, label='skipped')\n"
        )
        assert eval_cli([str(traces), "--evals", str(eval_file)]) == 1

    def test_threshold_compares_unrounded_average(self, tmp_path: Path):
        traces = self._trace(tmp_path)
        eval_file = tmp_path / "eval_near_threshold.py"
        eval_file.write_text("def eval_near_threshold(ctx):\n    return 0.6996\n")
        assert eval_cli([str(traces), "--evals", str(eval_file), "--threshold", "0.7"]) == 1

    def test_default_threshold_matches_pytest_pass_boundary(self, tmp_path: Path):
        traces = self._trace(tmp_path)
        eval_file = tmp_path / "eval_score.py"
        eval_file.write_text("def eval_score(ctx):\n    return 0.4\n")
        assert eval_cli([str(traces), "--evals", str(eval_file)]) == 1

    def test_average_cannot_hide_a_failed_run(self, tmp_path: Path):
        traces = self._trace(tmp_path)
        first = traces / "one" / "trajectory.json"
        first.write_text(json.dumps({"steps": [], "task": {"score": 1.0}}))
        second = traces / "two"
        second.mkdir()
        (second / "trajectory.json").write_text(json.dumps({"steps": [], "task": {"score": 0.4}}))
        eval_file = tmp_path / "eval_score.py"
        eval_file.write_text("def eval_score(ctx):\n    return ctx.task['score']\n")
        assert eval_cli([str(traces), "--evals", str(eval_file), "--threshold", "0.7"]) == 1

    @pytest.mark.parametrize(
        ("policy_args", "version", "exit_code"),
        [
            ([], 2, 1),
            (["--assessment-version", "1"], 1, 0),
            (["--summary-version", "1"], 1, 0),
            (["--assessment-version", "2"], 2, 1),
            (["--summary-version", "2"], 2, 1),
        ],
    )
    def test_metric_only_result_needs_a_verdict_by_default(
        self, tmp_path: Path, capsys, policy_args, version, exit_code
    ):
        traces = self._trace(tmp_path)
        eval_file = tmp_path / "eval_cost.py"
        eval_file.write_text("def eval_cost(ctx):\n    return {'steps': 20}\n")
        assert (
            eval_cli([str(traces), "--evals", str(eval_file), "--json", *policy_args]) == exit_code
        )
        report = json.loads(capsys.readouterr().out)
        assert report["version"] == version
        assert report["passed"] is (exit_code == 0)

    def test_saved_json_uses_shared_report_and_routes_authored_output(self, tmp_path, capsys):
        traces = self._trace(tmp_path)
        eval_file = tmp_path / "eval_noisy.py"
        eval_file.write_text(
            "print('import diagnostic')\n"
            "def eval_noisy(ctx):\n    print('grading diagnostic')\n    return True\n"
        )
        assert (
            eval_cli([str(traces), "--evals", str(eval_file), "--json", "--summary-version", "2"])
            == 0
        )
        captured = capsys.readouterr()
        report = json.loads(captured.out)
        assert report["version"] == 2
        assert report["valid"] and report["passed"]
        assert report["cases"][0]["id"] == "one"
        assert "import diagnostic" in captured.err
        assert "grading diagnostic" in captured.err

    def test_saved_json_preserves_load_failures(self, tmp_path, capsys):
        traces = self._trace(tmp_path)
        bad = traces / "corrupt"
        bad.mkdir()
        (bad / "trajectory.json").write_text("not json")
        eval_file = tmp_path / "eval_ok.py"
        eval_file.write_text("def eval_ok(ctx):\n    return True\n")
        assert (
            eval_cli([str(traces), "--evals", str(eval_file), "--json", "--summary-version", "2"])
            == 1
        )
        report = json.loads(capsys.readouterr().out)
        assert not report["valid"] and not report["passed"]
        assert "trajectory load failed: corrupt" in report["integrity_failures"][0]

    @pytest.mark.parametrize("threshold", ["nan", "inf", "-0.1", "1.1"])
    def test_invalid_threshold_returns_nonzero(self, tmp_path: Path, threshold: str):
        traces = self._trace(tmp_path)
        eval_file = tmp_path / "eval_ok.py"
        eval_file.write_text("def eval_ok(ctx):\n    return 1.0\n")
        assert eval_cli([str(traces), "--evals", str(eval_file), "--threshold", threshold]) == 1

    def test_one_corrupt_trajectory_makes_batch_nonzero(self, tmp_path: Path):
        traces = self._trace(tmp_path)
        corrupt = traces / "two"
        corrupt.mkdir()
        (corrupt / "trajectory.json").write_text("not json")
        eval_file = tmp_path / "eval_ok.py"
        eval_file.write_text("def eval_ok(ctx):\n    return 1.0\n")
        assert eval_cli([str(traces), "--evals", str(eval_file)]) == 1

    def test_empty_include_selection_returns_nonzero(self, tmp_path: Path):
        traces = self._trace(tmp_path)
        eval_file = tmp_path / "eval_ok.py"
        eval_file.write_text("def eval_ok(ctx):\n    return 1.0\n")
        assert eval_cli([str(traces), "--evals", str(eval_file), "--include", "missing"]) == 1

    def test_required_evaluator_cannot_be_filtered_out(self, tmp_path: Path):
        traces = self._trace(tmp_path)
        eval_file = tmp_path / "eval_required.py"
        eval_file.write_text(
            "from looplet import eval_mark\n\n"
            "@eval_mark('required')\n"
            "def eval_required(ctx): return 1.0\n\n"
            "@eval_mark('other')\n"
            "def eval_other(ctx): return 1.0\n"
        )
        assert eval_cli([str(traces), "--evals", str(eval_file), "--include", "other"]) == 1


# ── Outcome-grading: EvalContext.artifacts ──────────────────────


class TestEvalContextArtifacts:
    def test_default_artifacts_is_empty_dict(self):
        ctx = EvalContext(steps=[])
        assert ctx.artifacts == {}

    def test_evaluator_can_read_artifacts(self):
        def eval_tests_passing(ctx):
            return ctx.artifacts.get("tests_passing", False)

        ctx = EvalContext(steps=[], artifacts={"tests_passing": True})
        results = eval_run([eval_tests_passing], ctx)
        assert results[0].score == 1.0

    def test_from_trajectory_dir_loads_artifacts_json(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "trajectory.json").write_text(
                json.dumps({"steps": [], "task": {}, "termination_reason": "done"})
            )
            (Path(d) / "artifacts.json").write_text(
                json.dumps({"tests_passing": True, "files_changed": ["a.py"]})
            )
            ctx = EvalContext.from_trajectory_dir(d)
            assert ctx.artifacts["tests_passing"] is True
            assert ctx.artifacts["files_changed"] == ["a.py"]

    def test_from_trajectory_dir_without_artifacts_json(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "trajectory.json").write_text(json.dumps({"steps": [], "task": {}}))
            ctx = EvalContext.from_trajectory_dir(d)
            assert ctx.artifacts == {}

    def test_from_trajectory_dir_rejects_corrupt_artifacts(self, tmp_path: Path):
        (tmp_path / "trajectory.json").write_text(json.dumps({"steps": [], "task": {}}))
        (tmp_path / "artifacts.json").write_text("not json")
        with pytest.raises(ValueError, match="artifacts.json"):
            EvalContext.from_trajectory_dir(tmp_path)

    def test_from_trajectory_dir_preserves_trajectory_metadata(self):
        """Regression: ``trajectory.metadata`` (incl. harness_snapshot from
        TrajectoryRecorder) must survive the round-trip into
        ``EvalContext.metadata``. Previously only the four well-known
        top-level keys were copied, dropping harness_snapshot silently.
        """
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "trajectory.json").write_text(
                json.dumps(
                    {
                        "steps": [],
                        "task": {},
                        "run_id": "abc123",
                        "termination_reason": "done",
                        "metadata": {
                            "harness_snapshot": {
                                "schema_version": 2,
                                "extra": {"trial": "x"},
                            },
                            "user_field": "hello",
                        },
                    }
                )
            )
            ctx = EvalContext.from_trajectory_dir(d)
            # harness_snapshot must round-trip
            assert ctx.metadata["harness_snapshot"]["schema_version"] == 2
            assert ctx.metadata["harness_snapshot"]["extra"] == {"trial": "x"}
            # User-attached fields must round-trip
            assert ctx.metadata["user_field"] == "hello"
            # Top-level fields still take precedence
            assert ctx.metadata["run_id"] == "abc123"
            assert ctx.metadata["termination_reason"] == "done"


# ── EvalHook collectors ─────────────────────────────────────────


class TestEvalHookCollectors:
    def _run_hook(self, hook: EvalHook) -> None:
        reg = BaseToolRegistry()
        reg.register(
            ToolSpec(
                name="done",
                description="d",
                parameters={"answer": "str"},
                execute=lambda *, answer: {"answer": answer},
            )
        )
        list(
            composable_loop(
                llm=MockLLMBackend(
                    responses=['{"tool":"done","args":{"answer":"ok"},"reasoning":"r"}']
                ),
                tools=reg,
                state=DefaultState(max_steps=3),
                hooks=[hook],
                config=LoopConfig(max_steps=3),
            )
        )

    def test_collector_populates_artifacts(self):
        captured: dict = {}

        def collect_outcome(state):
            return {"tests_passing": True, "files_changed": 2}

        def eval_outcome(ctx):
            captured["artifacts"] = dict(ctx.artifacts)
            return ctx.artifacts.get("tests_passing", False)

        hook = EvalHook(evaluators=[eval_outcome], collectors=[collect_outcome])
        self._run_hook(hook)

        assert captured["artifacts"]["tests_passing"] is True
        assert captured["artifacts"]["files_changed"] == 2
        assert hook.results[0].score == 1.0

    def test_multiple_collectors_merge(self):
        def collect_a(state):
            return {"a": 1}

        def collect_b(state):
            return {"b": 2}

        seen: dict = {}

        def eval_seen(ctx):
            seen.update(ctx.artifacts)
            return 1.0

        hook = EvalHook(evaluators=[eval_seen], collectors=[collect_a, collect_b])
        self._run_hook(hook)
        assert seen == {"a": 1, "b": 2}

    def test_collector_exception_does_not_break_eval(self):
        def collect_broken(state):
            raise RuntimeError("boom")

        def collect_ok(state):
            return {"ok": True}

        def eval_ok(ctx):
            return ctx.artifacts.get("ok", False)

        hook = EvalHook(evaluators=[eval_ok], collectors=[collect_broken, collect_ok])
        self._run_hook(hook)
        # Broken collector does not break the loop; it remains visible to CI.
        assert hook.results[0].score == 1.0
        assert hook.results[1].name == "collector:collect_broken"
        assert hook.results[1].label == "error"

    def test_collector_must_return_dict(self):
        def collect_bad(state):
            return "not a dict"

        def eval_noop(ctx):
            return 1.0

        hook = EvalHook(evaluators=[eval_noop], collectors=[collect_bad])
        # Non-dict return is not raised through the loop, but is visible.
        self._run_hook(hook)
        assert hook.results[0].score == 1.0
        assert hook.results[1].name == "collector:collect_bad"
        assert hook.results[1].label == "error"


def test_run_cartridge_evals_cleans_up_sandbox_when_llm_factory_fails(tmp_path) -> None:
    import shutil

    from looplet import run_cartridge_evals, scaffold_cartridge

    cdir = scaffold_cartridge(tmp_path / "agent.cartridge", name="eval-cleanup", tools=[])
    evals_dir = cdir / "evals"
    (evals_dir / "cases").mkdir(parents=True)
    (evals_dir / "cases" / "c1.json").write_text('{"id": "c1", "task": {"goal": "x"}}\n')
    (evals_dir / "eval_ok.py").write_text("def eval_ok(ctx):\n    return 1.0\n")

    created_sandboxes: list[str] = []
    real_mkdtemp = __import__("tempfile").mkdtemp

    def track_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        created_sandboxes.append(path)
        return path

    def broken_factory():
        raise RuntimeError("factory boom")

    import looplet.evals as evals_mod

    orig_mkdtemp = evals_mod.tempfile.mkdtemp
    evals_mod.tempfile.mkdtemp = track_mkdtemp
    try:
        with pytest.raises(RuntimeError, match="factory boom"):
            run_cartridge_evals(cdir, llm=broken_factory)
        assert len(created_sandboxes) == 1
        assert not __import__("pathlib").Path(created_sandboxes[0]).exists()
    finally:
        evals_mod.tempfile.mkdtemp = orig_mkdtemp
        for path in created_sandboxes:
            shutil.rmtree(path, ignore_errors=True)


def test_eval_hook_captures_task_from_state() -> None:
    from looplet import BaseToolRegistry, DefaultState, LoopConfig, composable_loop
    from looplet.testing import MockLLMBackend
    from looplet.tools import ToolSpec

    reg = BaseToolRegistry()
    reg.register(
        ToolSpec(
            name="done",
            description="Finish",
            parameters={"answer": "str"},
            execute=lambda *, answer: {"answer": answer},
        )
    )
    captured: dict = {}

    def eval_task_is_visible(ctx: EvalContext) -> bool:
        captured["task"] = ctx.task
        return bool(ctx.task)

    hook = EvalHook(evaluators=[eval_task_is_visible])
    list(
        composable_loop(
            llm=MockLLMBackend(
                responses=['{"tool":"done","args":{"answer":"ok"},"reasoning":"r"}']
            ),
            tools=reg,
            state=DefaultState(max_steps=3),
            config=LoopConfig(max_steps=3),
            task={"description": "add 1+2", "id": "t1"},
            hooks=[hook],
        )
    )
    assert captured["task"].get("description") == "add 1+2"
    assert hook.results[0].score == 1.0


def test_eval_result_passed_score_and_labels() -> None:
    assert EvalResult(score=0.8).passed is True
    assert EvalResult(score=0.5).passed is True
    assert EvalResult(score=0.3).passed is False
    assert EvalResult(label="pass").passed is True
    assert EvalResult(label="Pass").passed is True
    assert EvalResult(label="correct").passed is True
    assert EvalResult(label="fail").passed is False
    assert EvalResult().passed is False
    assert EvalResult(score=0.1, label="pass").passed is False
