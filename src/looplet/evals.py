"""Eval framework - pytest-style evaluation for agent runs.

Write functions named ``eval_*`` that take an :class:`EvalContext`
and return a score, label, dict, or :class:`EvalResult`. The
framework discovers them, runs them, and aggregates results.

Quick start::

    # eval_my_agent.py (anywhere in your project)

    def eval_task_completed(ctx):
        return "correct" if ctx.final_output.get("answer") == ctx.task.get("expected") else "wrong"

    def eval_tests_passed(ctx):
        # Outcome-grounded: read from artifacts the collector populated,
        # not from the trajectory.
        return ctx.artifacts.get("tests_passing", False)

    def eval_step_cost(ctx):
        # Cost metric, NOT a quality score. Surface it as data so you
        # can plot cost-vs-quality without conflating them.
        return {"steps": float(ctx.step_count)}

    def eval_reasoning_quality(ctx, llm):
        resp = llm.generate(f"Score 0-1: is {ctx.final_output} a well-supported answer given {ctx.session_log_text}?")
        return float(resp.strip())

Run evals::

    from looplet.evals import eval_discover, eval_run, EvalContext

    fns = eval_discover("eval_my_agent.py")
    ctx = EvalContext.from_trajectory_dir("traces/run_1/")
    results = eval_run(fns, ctx)
    for r in results:
        print(r.pretty())

Or attach to the loop for live scoring with outcome collectors::

    from looplet.evals import EvalHook

    def collect_test_results(state):
        # Re-run the test suite or read its last exit code from disk.
        return {"tests_passing": _tests_pass()}

    hook = EvalHook(
        evaluators=[eval_task_completed, eval_tests_passed],
        collectors=[collect_test_results],
    )
    for step in composable_loop(..., hooks=[hook]):
        ...
    print(hook.summary())

Prefer evaluating ``ctx.final_output`` and ``ctx.artifacts`` over
indexing ``ctx.tool_sequence`` or grepping ``ctx.steps`` - the
former survives the model changing its workflow, the latter
encodes today's expected trajectory as a permanent grade.
"""

from __future__ import annotations

import logging
import tempfile  # noqa: F401
from typing import TYPE_CHECKING, Any

from looplet._eval.io import (  # noqa: F401
    CARTRIDGE_CASES_SUBPATH,
    CARTRIDGE_EVALS_SUBPATH,
    _bind_collectors,
    _case_seed_targets,
    _eval_context_to_trajectory,
    _iter_case_dicts,
    _merge_context_into_recorder,
    _merge_context_into_saved_trajectory,
    _write_json,
    discover_collectors,
    load_cartridge_cases,
    load_cartridge_evals,
    load_cases,
    load_eval_run,
    load_evals,
    promote_to_offline,
    save_cartridge_cases,
    save_case,
    save_cases,
    save_eval_run,
    seed_case_workspace,
)
from looplet._eval.policy import (  # noqa: F401
    _assess_eval_records,
    _eval_grader_manifest,
    _eval_result_state,
    _eval_state_fails,
    _eval_summary_result,
    _recorded_collector_errors,
    _required_status,
    _result_is_integrity_failure,
    _validate_eval_policy,
)
from looplet._eval.runner import (  # noqa: F401
    _bind_eval_case_execution,
    _finalize_eval_context_metadata,
    _make_eval_run_record,
    _prepare_eval_case_workspace,
    _rebind_eval_bundle,
    _run_case_evals,
    _select_eval_cases,
    _try_build_forkable_eval_preset,
    _validate_eval_run_inputs,
    parametrize_cases,
    pytest_param_cases,
    run_cartridge_evals,
    run_cartridge_evals_async,
)
from looplet._eval.scoring import (  # noqa: F401
    EvalHook,
    _call_sync_eval,
    _discover_cached,
    _discover_functions,
    _eval_batch_table,
    _filter_evals,
    _format_summary,
    _rescore_eval_records,
    assert_evals_pass,
    eval_assess,
    eval_discover,
    eval_run,
    eval_run_batch,
)
from looplet._eval.types import (  # noqa: F401
    _EVAL_RESULT_STATES,
    _EVAL_SUMMARY_SCHEMA,
    _EVAL_SUMMARY_VERSION,
    _REQUIRED_EVAL_MARK,
    CartridgeEvals,
    EvalCase,
    EvalContext,
    EvalReport,
    EvalResult,
    EvalRunRecord,
    _contained_child,
    _DictStep,
    _DictView,
    _get_marks,
    _resolve_expected_graders,
    _validate_case_id,
    eval_mark,
)
from looplet._eval_cli import (  # noqa: F401
    _cases_cli,
    _check_eval_definitions,
    _eval_definitions_cli,
    _init_eval_definitions,
    _run_cartridge_cli,
    _run_cartridge_evaluation,
    _run_saved_evaluation,
    eval_cli,
)

if TYPE_CHECKING:
    from looplet.eval_diff import EvalRunDiff, diff_eval_runs

__all__ = [
    "EvalCase",
    "EvalContext",
    "EvalResult",
    "EvalReport",
    "EvalHook",
    "assert_evals_pass",
    "eval_discover",
    "eval_assess",
    "eval_run",
    "eval_run_batch",
    "eval_mark",
    "eval_cli",
    "load_cases",
    "parametrize_cases",
    "save_case",
    "save_cases",
    "pytest_param_cases",
    "CARTRIDGE_CASES_SUBPATH",
    "load_cartridge_cases",
    "save_cartridge_cases",
    "CARTRIDGE_EVALS_SUBPATH",
    "CartridgeEvals",
    "discover_collectors",
    "load_evals",
    "load_cartridge_evals",
    "EvalRunRecord",
    "EvalRunDiff",
    "diff_eval_runs",
    "save_eval_run",
    "load_eval_run",
    "seed_case_workspace",
    "promote_to_offline",
    "run_cartridge_evals",
    "run_cartridge_evals_async",
]

logger = logging.getLogger(__name__)


def __getattr__(name: str) -> Any:
    if name in {"EvalRunDiff", "diff_eval_runs"}:
        from looplet import eval_diff

        return getattr(eval_diff, name)
    raise AttributeError(f"module 'looplet.evals' has no attribute {name!r}")
