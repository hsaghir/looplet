"""Verdict policy, summary classification, and assessment integrity checks."""

from __future__ import annotations

import math
from typing import Any, Callable

from looplet._eval.types import (
    _EVAL_RESULT_STATES,
    _EVAL_SUMMARY_SCHEMA,
    _REQUIRED_EVAL_MARK,
    EvalContext,
    EvalResult,
    EvalRunRecord,
    _get_marks,
)
from looplet.backend_contract import fast_clone


def _recorded_collector_errors(ctx: EvalContext) -> list[EvalResult]:
    """Restore host observation failures before a grader can mutate context."""
    raw = ctx.metadata.get("eval_collector_errors", [])
    if not isinstance(raw, list):
        return [
            EvalResult(
                name="collector:recorded_errors",
                label="error",
                explanation="recorded collector errors must be a list",
            )
        ]
    failures: list[EvalResult] = []
    for item in raw:
        try:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("name"), str)
                or not item["name"].startswith("collector:")
                or item.get("label") != "error"
            ):
                raise ValueError("expected a named collector error")
            failures.append(
                EvalResult(
                    **{
                        key: value
                        for key, value in item.items()
                        if key in EvalResult.__dataclass_fields__
                    }
                )
            )
        except (TypeError, ValueError) as exc:
            failures.append(
                EvalResult(
                    name="collector:recorded_errors",
                    label="error",
                    explanation=f"invalid recorded collector failure: {exc}",
                )
            )
    return failures


def _result_is_integrity_failure(
    result: EvalResult | dict[str, Any],
    *,
    required: bool = False,
) -> bool:
    """Whether a non-numeric result makes a CLI run untrustworthy."""
    return _eval_state_fails(
        _eval_result_state(result, required=required, threshold=0.0),
        required=required,
    )


def _eval_result_state(
    result: EvalResult | dict[str, Any] | None,
    *,
    required: bool,
    threshold: float,
    collector: bool = False,
) -> str:
    """Classify one result using the stable eval-summary v1 vocabulary."""
    if result is None:
        return "missing"
    if isinstance(result, EvalResult):
        score, raw_label, metrics = result.score, result.label, result.metrics
    else:
        score, raw_label, metrics = result.get("score"), result.get("label"), result.get("metrics")
    label = str(raw_label).lower() if raw_label is not None else ""
    if collector and label == "error":
        return "collector_error"
    if label == "error":
        return "grader_error"
    if label == "skipped":
        return "skipped"
    if label in {"fail", "wrong", "no"}:
        return "explicit_fail"
    if score is not None:
        try:
            numeric_score = float(score)
        except (TypeError, ValueError, OverflowError):
            return "grader_error"
        if not math.isfinite(numeric_score) or not 0.0 <= numeric_score <= 1.0:
            return "grader_error"
        if required and numeric_score < 0.5:
            return "explicit_fail"
        if numeric_score < threshold:
            return "threshold_fail"
        return "pass"
    if metrics and not label:
        return "metric_only"
    if label in {"pass", "correct", "yes"}:
        return "pass"
    return "explicit_fail"


def _required_status(state: str, *, required: bool) -> str:
    if not required:
        return "not_required"
    if state in {"pass", "threshold_fail"}:
        return "satisfied"
    return "failed"


def _eval_state_fails(state: str, *, required: bool) -> bool:
    if state in {"pass", "metric_only", "skipped"}:
        return required and state != "pass"
    return True


def _eval_summary_result(
    result: EvalResult | None,
    *,
    name: str,
    marks: set[str],
    threshold: float,
    collector: bool = False,
) -> dict[str, Any]:
    required = _REQUIRED_EVAL_MARK in marks
    state = _eval_result_state(
        result,
        required=required,
        threshold=threshold,
        collector=collector,
    )
    payload: dict[str, Any] = {
        "name": name,
        "marks": sorted(marks),
        "required": required,
        "required_status": _required_status(state, required=required),
        "state": state,
    }
    if result is not None:
        payload.update(result.to_dict())
        if state in {"collector_error", "grader_error"}:
            payload["error"] = result.explanation or result.label or "unknown error"
    return payload


def _eval_grader_manifest(graders: list[Callable]) -> list[dict[str, Any]]:
    """Freeze grader identity and marks before candidate execution begins."""
    return [
        {
            "name": grader.__name__,
            "marks": sorted(_get_marks(grader)),
            "required": _REQUIRED_EVAL_MARK in _get_marks(grader),
        }
        for grader in sorted(graders, key=lambda item: item.__name__)
    ]


def _validate_eval_policy(*, threshold: float, version: int) -> None:
    if version not in (1, 2):
        raise ValueError("Eval report version must be 1 or 2")
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Eval threshold must be finite and between 0 and 1")


def _assess_eval_records(
    *,
    records: list[EvalRunRecord],
    grader_manifest: list[dict[str, Any]],
    threshold: float,
    output_dir: str | None,
    version: int,
    integrity_failures: list[str] | None = None,
) -> dict[str, Any]:
    """Apply one verdict policy to trusted results and a frozen grader inventory."""
    _validate_eval_policy(threshold=threshold, version=version)
    manifest = fast_clone(grader_manifest)
    if version == 2 and any(
        not isinstance(item, dict)
        or not isinstance(item.get("name"), str)
        or not item["name"]
        or item["name"].startswith("collector:")
        or not isinstance(item.get("marks"), list)
        or not all(isinstance(mark, str) for mark in item["marks"])
        or not isinstance(item.get("required"), bool)
        or item["required"] != (_REQUIRED_EVAL_MARK in item["marks"])
        for item in manifest
    ):
        raise ValueError(
            "Invalid grader manifest: expected named graders with consistent required marks"
        )
    manifest_names = {item["name"] for item in manifest}
    integrity_failures = list(integrity_failures or [])
    case_reports: list[dict[str, Any]] = []
    failed = bool(integrity_failures)
    if version == 2:
        if not records:
            integrity_failures.append("No evaluation cases")
        if not manifest:
            integrity_failures.append("No graders selected")
        if len(manifest_names) != len(manifest):
            integrity_failures.append("Duplicate grader names")
        failed = bool(integrity_failures)

    inventory_invalid = version == 2 and (not manifest or len(manifest_names) != len(manifest))
    for record in records:
        before_case = len(integrity_failures)
        case_id = record.case.id if record.case is not None else record.directory.name or "run"
        case_marks = sorted(record.case.marks) if record.case is not None else []
        observed_results = list(record.results)
        for error in _recorded_collector_errors(record.context):
            if not any(result.to_dict() == error.to_dict() for result in observed_results):
                observed_results.append(error)
        by_name = {result.name: result for result in observed_results}
        if version == 2 and len(by_name) != len(observed_results):
            integrity_failures.append(f"{case_id}: duplicate grader results")
            failed = True
        results: list[dict[str, Any]] = []
        for expected in manifest:
            result = by_name.get(expected["name"])
            item = _eval_summary_result(
                result,
                name=expected["name"],
                marks=set(expected["marks"]),
                threshold=threshold,
            )
            results.append(item)
            if _eval_state_fails(item["state"], required=item["required"]):
                failed = True
            if item["state"] == "missing":
                integrity_failures.append(
                    f"{case_id}/{item['name']}: grader missing from run result"
                )
            elif item["required_status"] == "failed" and (
                version == 1 or item["state"] in {"skipped", "metric_only", "grader_error"}
            ):
                integrity_failures.append(
                    f"{case_id}/{item['name']}: required grader {item['state']}"
                )
            elif item["state"] == "grader_error":
                integrity_failures.append(f"{case_id}/{item['name']}: grader error")

        for result in observed_results:
            if result.name in manifest_names:
                continue
            collector = result.name.startswith("collector:")
            item = _eval_summary_result(
                result,
                name=result.name,
                marks=set(),
                threshold=threshold,
                collector=collector,
            )
            results.append(item)
            if _eval_state_fails(item["state"], required=False):
                failed = True
            if item["state"] == "collector_error":
                integrity_failures.append(f"{case_id}/{item['name']}: collector error")
            elif item["state"] == "grader_error":
                integrity_failures.append(f"{case_id}/{item['name']}: unexpected grader error")
            elif version == 2 and not collector:
                integrity_failures.append(f"{case_id}/{item['name']}: unexpected grader result")
                failed = True

        if version == 2 and not any(
            item["state"] in {"pass", "explicit_fail", "threshold_fail"}
            for item in results
            if item["name"] in manifest_names
        ):
            integrity_failures.append(f"{case_id}: no verdict-producing grader ran")
            failed = True

        case_valid = not inventory_invalid and len(integrity_failures) == before_case
        case_failed = any(
            _eval_state_fails(item["state"], required=item["required"]) for item in results
        ) or (version == 2 and not case_valid)
        case_report = {
            "id": case_id,
            "marks": case_marks,
            "completed": record.context.completed,
            "state": "fail" if case_failed else "pass",
            "results": results,
        }
        if version == 2:
            case_report["valid"] = case_valid
        case_reports.append(case_report)

    report = {
        "schema": _EVAL_SUMMARY_SCHEMA,
        "version": version,
        "state": "fail" if failed else "pass",
        "passed": not failed,
        "threshold": threshold,
        "grader_manifest": manifest,
        "cases": case_reports,
        "integrity_failures": integrity_failures,
        "output_dir": output_dir,
    }
    if version == 2:
        report["valid"] = not integrity_failures
    assert {item["state"] for case in case_reports for item in case["results"]} <= (
        _EVAL_RESULT_STATES
    )
    return report
