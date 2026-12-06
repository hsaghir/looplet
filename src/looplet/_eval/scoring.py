"""Discovery, grader execution, batch evaluation, and live EvalHook."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import inspect
import json
import logging
import sys
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from looplet._eval.policy import (
    _eval_grader_manifest,
    _recorded_collector_errors,
    _validate_eval_policy,
)
from looplet._eval.types import (
    _REQUIRED_EVAL_MARK,
    EvalCase,
    EvalContext,
    EvalReport,
    EvalResult,
    EvalRunRecord,
    _get_marks,
)
from looplet.backend_contract import fast_clone

if TYPE_CHECKING:
    from looplet.session import SessionLog
    from looplet.types import AgentState, LLMBackend

logger = logging.getLogger(__name__)


def _filter_evals(
    evaluators: list[Callable],
    include: list[str] | None,
    exclude: list[str] | None,
) -> list[Callable]:
    """Filter evaluators by include/exclude marks."""
    if not include and not exclude:
        return evaluators
    result = []
    for fn in evaluators:
        marks = _get_marks(fn)
        if include and not (marks & set(include)):
            continue
        if exclude and (marks & set(exclude)):
            continue
        result.append(fn)
    return result


@functools.cache
def _discover_cached(path: str) -> tuple[Callable, ...]:
    return tuple(eval_discover(path, strict=True))


def assert_evals_pass(
    ctx: EvalContext,
    evals: str | Path | list[Callable],
    *,
    judge_llm: "LLMBackend | None" = None,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    threshold: float = 0.5,
    version: int = 2,
) -> None:
    """Run ``evals`` against ``ctx`` and assert nothing failed."""
    if isinstance(evals, (str, Path)):
        evaluators: list[Callable] = list(_discover_cached(str(Path(evals))))
    else:
        evaluators = list(evals)
    eval_assess(
        evaluators,
        ctx,
        judge_llm=judge_llm,
        include=include,
        exclude=exclude,
        threshold=threshold,
        version=version,
    ).assert_passed()


def eval_discover(
    path: str | Path,
    *,
    pattern: str = "eval_*.py",
    prefix: str = "eval_",
    strict: bool = False,
) -> list[Callable]:
    """Find evaluator functions in files matching ``pattern``."""
    return _discover_functions(path, patterns=(pattern,), prefixes=(prefix,), strict=strict)[prefix]


def _discover_functions(
    path: str | Path, *, patterns: tuple[str, ...], prefixes: tuple[str, ...], strict: bool
) -> dict[str, list[Callable]]:
    root = Path(path)
    files = (
        [root]
        if root.is_file()
        else sorted({file for pattern in patterns for file in root.rglob(pattern)})
    )

    evaluators: dict[str, list[Callable]] = {prefix: [] for prefix in prefixes}
    seen_names: dict[tuple[str, str], Path] = {}
    for fpath in files:
        module_name = "_eval_" + hashlib.sha256(str(fpath.resolve()).encode()).hexdigest()[:16]
        try:
            spec = importlib.util.spec_from_file_location(module_name, fpath)
            if spec is None or spec.loader is None:
                if strict:
                    raise RuntimeError("no Python module loader available")
                continue
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod.__name__] = mod
            spec.loader.exec_module(mod)
            for name, obj in inspect.getmembers(mod, inspect.isfunction):
                prefix = next((value for value in prefixes if name.startswith(value)), None)
                if prefix is None:
                    continue
                target = inspect.unwrap(obj)
                if getattr(target, "__module__", None) != mod.__name__:
                    continue
                result_name = obj.__name__
                identity = (prefix, result_name)
                if strict and identity in seen_names:
                    raise RuntimeError(
                        f"duplicate evaluator name {result_name!r} in "
                        f"{seen_names[identity]} and {fpath}"
                    )
                seen_names[identity] = fpath
                evaluators[prefix].append(obj)
        except Exception as exc:  # noqa: BLE001
            sys.modules.pop(module_name, None)
            if strict:
                raise RuntimeError(f"Failed to load eval file {fpath}: {exc}") from exc
            logger.warning("Failed to load eval file: %s", fpath, exc_info=True)

    return evaluators


def _call_sync_eval(function: Callable[..., Any], *arguments: Any, role: str) -> Any:
    message = (
        f"async {role}s are not supported. "
        "Await asynchronous work in host code, then use a synchronous function."
    )
    if inspect.iscoroutinefunction(function) or inspect.iscoroutinefunction(
        getattr(function, "__call__", None)
    ):
        raise TypeError(message)
    result = function(*arguments)
    if inspect.isawaitable(result):
        if inspect.iscoroutine(result):
            result.close()
        raise TypeError(message)
    return result


def _resolve_eval_run() -> Callable[..., list[EvalResult]]:
    facade = sys.modules.get("looplet.evals")
    if facade is not None and hasattr(facade, "eval_run"):
        return facade.eval_run
    return eval_run


def eval_run(
    evaluators: list[Callable],
    ctx: EvalContext,
    *,
    judge_llm: "LLMBackend | None" = None,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> list[EvalResult]:
    """Run evaluators against an :class:`EvalContext`."""
    collector_errors = _recorded_collector_errors(ctx)
    filtered = _filter_evals(evaluators, include, exclude)
    results: list[EvalResult] = []
    for fn in filtered:
        name = fn.__name__
        t0 = time.time()
        try:
            sig = inspect.signature(fn)
            if "llm" in sig.parameters:
                if judge_llm is None:
                    logger.warning(
                        "Eval %s requires llm but no judge_llm provided; skipping",
                        name,
                    )
                    results.append(
                        EvalResult(
                            name=name,
                            label="skipped",
                            explanation="requires judge_llm",
                        )
                    )
                    continue
                raw = _call_sync_eval(fn, ctx, judge_llm, role="grader")
            else:
                raw = _call_sync_eval(fn, ctx, role="grader")
            result = EvalResult.from_return(raw, name=name)
        except Exception as e:  # noqa: BLE001
            logger.warning("Eval %s raised: %s", name, e, exc_info=True)
            result = EvalResult(name=name, label="error", explanation=str(e))
        result.duration_ms = (time.time() - t0) * 1000
        results.append(result)
    results.extend(collector_errors)
    return results


def eval_assess(
    evaluators: list[Callable],
    ctx: EvalContext,
    *,
    judge_llm: "LLMBackend | None" = None,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    expected_graders: Sequence[str | dict[str, Any]] | str | Path | None = None,
    threshold: float = 0.5,
    version: int = 2,
    case: EvalCase | None = None,
) -> EvalReport:
    """Grade an observed outcome and assess it without running an agent or collector."""
    _validate_eval_policy(threshold=threshold, version=version)
    records, manifest = _rescore_eval_records(
        [EvalRunRecord(case, ctx, [], Path("run"))],
        evaluators,
        judge_llm=judge_llm,
        include=include,
        exclude=exclude,
    )
    return EvalReport.from_records(
        records,
        grader_manifest=manifest,
        expected_graders=expected_graders,
        threshold=threshold,
        version=version,
    )


def _rescore_eval_records(
    records: list[EvalRunRecord],
    evaluators: list[Callable],
    *,
    judge_llm: "LLMBackend | None" = None,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> tuple[list[EvalRunRecord], list[dict[str, Any]]]:
    selected = _filter_evals(evaluators, include, exclude)
    selected_names = {fn.__name__ for fn in selected}
    manifest = _eval_grader_manifest(
        [
            fn
            for fn in evaluators
            if fn.__name__ in selected_names or _REQUIRED_EVAL_MARK in _get_marks(fn)
        ]
    )
    run_fn = _resolve_eval_run()
    graded = []
    for record in records:
        results = run_fn(selected, record.context, judge_llm=judge_llm)
        record.context.metadata["eval_grader_manifest"] = fast_clone(manifest)
        graded.append(record._replace(results=results))
    return graded, manifest


def _format_summary(results: list[EvalResult]) -> str:
    """One-line summary of eval results."""
    scored = [r for r in results if r.score is not None]
    labeled = [r for r in results if r.label and r.score is None]
    parts = []
    if scored:
        avg = sum(r.score or 0.0 for r in scored) / len(scored)
        parts.append(f"{len(scored)} scored (avg {avg:.2f})")
    if labeled:
        parts.append(f"{len(labeled)} labeled")
    errors = [r for r in results if r.label == "error"]
    if errors:
        parts.append(f"{len(errors)} errors")
    return ", ".join(parts) if parts else "no results"


class EvalHook:
    """LoopHook that runs evaluators at the end of each agent run."""

    def __init__(
        self,
        evaluators: list[Callable],
        *,
        judge_llm: "LLMBackend | None" = None,
        collectors: list[Callable[[Any], dict[str, Any]]] | None = None,
        expected: dict[str, Any] | None = None,
        expected_graders: Sequence[str | dict[str, Any]] | str | Path | None = None,
        verbose: bool = False,
    ) -> None:
        self.evaluators = evaluators
        self.judge_llm = judge_llm
        self.collectors = list(collectors) if collectors else []
        self.expected = dict(expected) if expected is not None else None
        self.expected_graders = expected_graders
        self.verbose = verbose
        self._results: list[EvalResult] = []
        self._task: dict[str, Any] = {}
        self._artifacts: dict[str, Any] = {}
        self._context: EvalContext | None = None
        self._grader_manifest: list[dict[str, Any]] = []

    def to_config(self) -> dict:
        from looplet.refs import resource_ref_for  # noqa: PLC0415

        ev_ref = resource_ref_for(self.evaluators)
        cfg: dict[str, Any] = {"evaluators": ev_ref or "@evaluators"}
        if self.collectors:
            co_ref = resource_ref_for(self.collectors)
            cfg["collectors"] = co_ref or "@collectors"
        if self.verbose:
            cfg["verbose"] = True
        return cfg

    @property
    def results(self) -> list[EvalResult]:
        return list(self._results)

    @property
    def artifacts(self) -> dict[str, Any]:
        return dict(self._artifacts)

    @property
    def context(self) -> EvalContext | None:
        return self._context

    def summary(self) -> str:
        return _format_summary(self._results)

    def assessment(
        self,
        *,
        threshold: float = 0.5,
        version: int = 2,
        expected_graders: Sequence[str | dict[str, Any]] | str | Path | None = None,
    ) -> EvalReport:
        records = (
            [EvalRunRecord(None, self._context, list(self._results), Path("run"))]
            if self._context is not None
            else []
        )
        return EvalReport.from_records(
            records,
            grader_manifest=self._grader_manifest,
            threshold=threshold,
            version=version,
            expected_graders=(
                expected_graders if expected_graders is not None else self.expected_graders
            ),
        )

    def report(self) -> str:
        if not self._results:
            return "No eval results."
        lines = [r.pretty() for r in self._results]
        lines.append(f"\n{'overall':40s} {_format_summary(self._results)}")
        return "\n".join(lines)

    def save(self, path: str | Path) -> None:
        warnings.warn(
            "EvalHook.save() writes a deprecated standalone report; "
            "use save_eval_run(directory, eval_hook=hook) for durable evidence.",
            DeprecationWarning,
            stacklevel=2,
        )
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        task = dict(self._task)
        if self.expected is not None:
            task.pop("expected", None)
        data: dict[str, Any] = {
            "task": task,
            "results": [r.to_dict() for r in self._results],
            "summary": _format_summary(self._results),
        }
        if self.expected is not None:
            data["expected"] = dict(self.expected)
        if self._artifacts:
            data["artifacts"] = self._artifacts
        p.write_text(json.dumps(data, indent=2, default=str))

    def on_loop_end(
        self,
        state: "AgentState",
        session_log: "SessionLog",
        context: Any,
        llm: "LLMBackend",
    ) -> int:
        self._grader_manifest = _eval_grader_manifest(self.evaluators)
        steps = getattr(state, "steps", [])

        state_task = getattr(state, "task", None)
        if isinstance(state_task, dict):
            self._task = dict(state_task)
        elif state_task is not None:
            self._task = {"description": str(state_task)}
        else:
            self._task = {}
        if self.expected is not None:
            self._task["expected"] = dict(self.expected)

        stop_reason = getattr(state, "_stop_reason", None)
        final_output: dict[str, Any] = {}
        terminal_steps = steps[-1:] if stop_reason == "done" else []
        if stop_reason is None:
            terminal_steps = [
                step
                for step in reversed(steps)
                if getattr(getattr(step, "tool_call", None), "tool", "") == "done"
            ][:1]
        if terminal_steps:
            raw_output = getattr(getattr(terminal_steps[0], "tool_call", None), "args", {})
            if isinstance(raw_output, dict):
                final_output = raw_output

        log_text = ""
        if session_log is not None and hasattr(session_log, "render"):
            try:
                log_text = str(session_log.render() or "")
            except Exception:  # noqa: BLE001
                pass

        artifacts: dict[str, Any] = {}
        collector_failures: list[EvalResult] = []
        for collector in self.collectors:
            collector_name = getattr(
                collector,
                "__name__",
                getattr(getattr(collector, "func", None), "__name__", type(collector).__name__),
            )
            try:
                produced = _call_sync_eval(collector, state, role="collector")
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Eval collector %s raised; skipping",
                    collector_name,
                    exc_info=True,
                )
                collector_failures.append(
                    EvalResult(
                        name=f"collector:{collector_name}",
                        label="error",
                        explanation=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue
            if isinstance(produced, dict):
                artifacts.update(produced)
            else:
                logger.warning(
                    "Eval collector %s returned %s; expected dict - ignored",
                    collector_name,
                    type(produced).__name__,
                )
                collector_failures.append(
                    EvalResult(
                        name=f"collector:{collector_name}",
                        label="error",
                        explanation=f"expected dict, got {type(produced).__name__}",
                    )
                )
        self._artifacts = artifacts

        state_metadata = getattr(state, "metadata", {}) or {}
        if not isinstance(state_metadata, dict):
            state_metadata = {}
        context_metadata = dict(state_metadata)
        stats = getattr(state, "_looplet_run_stats", None)
        if isinstance(stats, dict):
            context_metadata["looplet_run_stats"] = dict(stats)
        envelope = getattr(state, "run_envelope", None)
        if envelope is not None:
            context_metadata["run_envelope"] = envelope.to_dict()
        if stop_reason is not None:
            context_metadata["termination_reason"] = stop_reason
        context_metadata.pop("eval_collector_errors", None)
        if collector_failures:
            context_metadata["eval_collector_errors"] = [
                result.to_dict() for result in collector_failures
            ]

        ctx = EvalContext(
            steps=list(steps),
            task=self._task,
            final_output=final_output,
            session_log_text=log_text,
            metadata=context_metadata,
            artifacts=artifacts,
            stop_reason=stop_reason,
        )
        self._context = ctx

        self._results = _resolve_eval_run()(self.evaluators, ctx, judge_llm=self.judge_llm)
        ctx.metadata["eval_grader_manifest"] = fast_clone(self._grader_manifest)

        if self.verbose:
            print(f"\n{'─' * 50}")
            print("Eval results:")
            for r in self._results:
                print(f"  {r.pretty()}")
            print(f"  {'overall':38s} {_format_summary(self._results)}")
            print(f"{'─' * 50}")

        return 0

    def pre_loop(self, state: "AgentState", session_log: "SessionLog", context: Any) -> None:
        return None


def eval_run_batch(
    evaluators: list[Callable],
    contexts: list[EvalContext],
    *,
    judge_llm: "LLMBackend | None" = None,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Run evaluators across multiple trajectories."""
    grader_names = [fn.__name__ for fn in _filter_evals(evaluators, include, exclude)]
    records, _manifest = _rescore_eval_records(
        [EvalRunRecord(None, ctx, [], Path(f"run_{index}")) for index, ctx in enumerate(contexts)],
        evaluators,
        judge_llm=judge_llm,
        include=include,
        exclude=exclude,
    )
    return _eval_batch_table(records, grader_names)


def _eval_batch_table(
    records: list[EvalRunRecord], grader_names: list[str]
) -> list[dict[str, Any]]:
    indexed_runs = [{result.name: result for result in record.results} for record in records]
    summary: list[dict[str, Any]] = []
    grader_set = set(grader_names)
    names = grader_names + sorted(
        {name for run_map in indexed_runs for name in run_map} - grader_set
    )
    for name in names:
        default_missing = EvalResult(
            name=name,
            label="error" if name in grader_set else "skipped",
            explanation="grader missing from run result" if name in grader_set else "",
        )
        per_run = [run_map.get(name, default_missing) for run_map in indexed_runs]
        scores = [result.score for result in per_run if result.score is not None]
        entry: dict[str, Any] = {
            "name": name,
            "scores": scores,
            "runs": len(records),
        }
        if scores:
            entry["avg_score"] = round(sum(scores) / len(scores), 3)
            entry["min_score"] = round(min(scores), 3)
            entry["max_score"] = round(max(scores), 3)
        entry["per_run"] = [result.to_dict() for result in per_run]
        summary.append(entry)

    return summary
