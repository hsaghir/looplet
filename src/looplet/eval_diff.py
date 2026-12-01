"""Deterministic, redaction-preserving diff for two persisted eval runs.

Compares observed eval outcomes (stop reason, collected artifact keys only,
grader outcomes, required status, scores/labels, and bounded collector/grader
failure categories) without re-executing agents, collectors, or graders.

Each side is assessed independently through :meth:`EvalReport.from_records`
against its own recorded ``eval_grader_manifest``. Legacy records without a
trustworthy inventory, malformed/incomplete inputs, case mismatches, collector
errors, and removed required graders all fail closed with a nonzero exit code.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from looplet.artifact_compat import ARTIFACT_DESCRIPTOR, ARTIFACT_PENDING
from looplet.backend_contract import fast_clone
from looplet.evals import (
    _REQUIRED_EVAL_MARK,
    EvalReport,
    EvalRunRecord,
    load_eval_run,
)

__all__ = [
    "EVAL_DIFF_SCHEMA",
    "EVAL_DIFF_VERSION",
    "EvalRunDiff",
    "diff_eval_runs",
    "eval_diff_cli",
]

EVAL_DIFF_SCHEMA = "looplet.eval-diff"
EVAL_DIFF_VERSION = 1

_ERROR_STATES = frozenset({"collector_error", "grader_error"})
_SINGLE_RUN_MARKERS = (
    ARTIFACT_PENDING,
    ARTIFACT_DESCRIPTOR,
    "trajectory.json",
    "evals.json",
    "artifacts.json",
)


def _escape_terminal_controls(text: str) -> str:
    """Escape C0/C1 control characters (including ANSI ESC) for safe display."""
    if not any(ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in text):
        return text
    return "".join(
        f"\\x{ord(ch):02x}" if (ord(ch) < 32 or 127 <= ord(ch) <= 159) else ch for ch in text
    )


def _sanitize_label(raw: Any) -> str | None:
    if raw is None:
        return None
    text = _escape_terminal_controls(" ".join(str(raw).split()))
    if not text:
        return None
    if len(text) > 64:
        return text[:61] + "..."
    return text


def _safe_score(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(value):
        return None
    return round(value, 6)


def _safe_load_error_reason(exc: BaseException, *, side: str) -> str:
    """Map load exceptions to bounded, redaction-safe categories."""
    msg = str(exc)
    lower = msg.lower()
    if isinstance(exc, FileNotFoundError):
        if "trajectory.json" in lower:
            return f"{side}: incomplete input (missing trajectory.json)"
        if "evals.json" in lower:
            return f"{side}: incomplete input (missing evals.json)"
        if "artifacts.json" in lower:
            return f"{side}: incomplete input (missing artifacts.json)"
        return f"{side}: input directory or required artifact file not found"
    if "pending" in lower:
        return f"{side}: incomplete input (pending artifact write marker present)"
    if "unsupported" in lower and "version" in lower:
        return f"{side}: unsupported saved-artifact version"
    if "unknown" in lower and ("schema" in lower or "kind" in lower or "component" in lower):
        return f"{side}: unsupported saved-artifact descriptor"
    if "artifact.json" in lower:
        return f"{side}: malformed artifact.json descriptor"
    if "evals.json" in lower:
        return f"{side}: malformed evals.json"
    if "case.json" in lower:
        return f"{side}: malformed case.json"
    if "artifacts.json" in lower:
        return f"{side}: malformed artifacts.json"
    if "trajectory.json" in lower:
        return f"{side}: malformed trajectory.json"
    if "conflicting grader expectations" in lower:
        return f"{side}: conflicting grader expectations between trajectory and case.json"
    if "escaping or broken link" in lower or "outside" in lower and "link" in lower:
        return f"{side}: escaping or broken link in saved eval directory"
    if "no saved eval runs" in lower:
        return f"{side}: directory contains no saved eval runs"
    if "not a directory" in lower:
        return f"{side}: input path is not a directory"
    if "empty" in lower:
        return f"{side}: empty eval run input"
    return f"{side}: malformed or incomplete eval run input"


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("threshold must be a finite number between 0 and 1")
    value = float(threshold)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("threshold must be a finite number between 0 and 1")
    return value


def _is_valid_manifest_entry(entry: Any) -> bool:
    return (
        isinstance(entry, dict)
        and isinstance(entry.get("name"), str)
        and bool(entry["name"])
        and not entry["name"].startswith("collector:")
        and isinstance(entry.get("marks"), list)
        and all(isinstance(mark, str) for mark in entry["marks"])
        and isinstance(entry.get("required"), bool)
        and entry["required"] == (_REQUIRED_EVAL_MARK in entry["marks"])
    )


def _inspect_manifest(
    records: list[EvalRunRecord],
) -> tuple[str, list[dict[str, Any]] | None]:
    """Return ``(inventory_status, manifest_or_none)`` without guessing marks."""
    if not records:
        return "missing", None
    raw_manifests = [record.context.metadata.get("eval_grader_manifest") for record in records]
    if any(item is None for item in raw_manifests):
        return "missing", None
    first = raw_manifests[0]
    if not isinstance(first, list) or not first:
        return "malformed", None
    if any(not _is_valid_manifest_entry(entry) for entry in first):
        return "malformed", None
    names = [entry["name"] for entry in first]
    if len(set(names)) != len(names):
        return "malformed", None
    if any(item != first for item in raw_manifests[1:]):
        return "inconsistent", None
    return "present", fast_clone(first)


def _load_side(
    source: str | Path | EvalRunRecord | Sequence[EvalRunRecord],
    *,
    side: str,
) -> tuple[list[EvalRunRecord], str]:
    if isinstance(source, EvalRunRecord):
        return [source], "single"
    if isinstance(source, (str, Path)):
        root = Path(source)
        if not root.exists():
            raise FileNotFoundError(f"{side} path does not exist")
        if not root.is_dir():
            raise ValueError(f"{side} path is not a directory")
        if any(
            (root / marker).exists() or (root / marker).is_symlink()
            for marker in _SINGLE_RUN_MARKERS
        ):
            return [load_eval_run(root)], "single"
        resolved_root = root.resolve()
        children: list[Path] = []
        for child in sorted(root.iterdir(), key=lambda item: item.name):
            if child.name.startswith("."):
                continue
            if child.is_symlink():
                if not child.exists():
                    raise ValueError(f"{side} batch directory contains escaping or broken link")
                try:
                    child.resolve().relative_to(resolved_root)
                except ValueError as exc:
                    raise ValueError(
                        f"{side} batch directory contains escaping or broken link"
                    ) from exc
            if child.is_dir():
                children.append(child)
        if not children:
            raise ValueError(f"{side} directory contains no saved eval runs")
        return [load_eval_run(child) for child in children], "batch"
    if isinstance(source, Sequence):
        records = list(source)
        if not records:
            raise ValueError(f"{side} sequence is empty")
        if not all(isinstance(item, EvalRunRecord) for item in records):
            raise ValueError(f"{side} sequence must contain EvalRunRecord instances")
        return records, "batch"
    raise ValueError(f"{side} must be a path, EvalRunRecord, or sequence of EvalRunRecord")


def _record_case_id(record: EvalRunRecord) -> str:
    if record.case is not None:
        return record.case.id
    return record.directory.name or "run"


def _index_records(
    records: list[EvalRunRecord],
) -> tuple[dict[str, EvalRunRecord], list[str]]:
    indexed: dict[str, EvalRunRecord] = {}
    duplicates: list[str] = []
    for record in records:
        case_id = _record_case_id(record)
        if case_id in indexed:
            duplicates.append(case_id)
        else:
            indexed[case_id] = record
    return indexed, sorted(set(duplicates))


def _assess_side(
    records: list[EvalRunRecord],
    *,
    side: str,
    threshold: float,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[dict[str, Any]] | None]:
    inventory_status, manifest = _inspect_manifest(records)
    if inventory_status != "present" or manifest is None:
        reason = (
            f"{side}: legacy record missing recorded eval_grader_manifest "
            "(cannot verify grader inventory or required marks)"
            if inventory_status == "missing"
            else f"{side}: {inventory_status} recorded eval_grader_manifest"
        )
        summary = {
            "state": "invalid",
            "passed": False,
            "valid": False,
            "inventory_status": inventory_status,
            "case_count": len(records),
            "grader_count": 0,
            "integrity_failures": [reason],
        }
        return summary, {}, None

    report = EvalReport.from_records(
        records,
        threshold=threshold,
        version=2,
    ).to_dict()
    summary = {
        "state": report["state"],
        "passed": bool(report["passed"]),
        "valid": bool(report["valid"]),
        "inventory_status": "present",
        "case_count": len(report["cases"]),
        "grader_count": len(manifest),
        "integrity_failures": [f"{side}: {msg}" for msg in report["integrity_failures"]],
    }
    cases_by_id = {case["id"]: case for case in report["cases"]}
    return summary, cases_by_id, manifest


def _extract_grader_snapshot(item: dict[str, Any] | None) -> dict[str, Any] | None:
    if item is None:
        return None
    state = str(item["state"])
    required = bool(item["required"])
    required_status = str(item["required_status"])
    if state in _ERROR_STATES:
        score = None
        label = None
    else:
        score = _safe_score(item.get("score"))
        label = _sanitize_label(item.get("label"))
    return {
        "state": state,
        "required": required,
        "required_status": required_status,
        "score": score,
        "label": label,
    }


def _format_snapshot(snap: dict[str, Any]) -> str:
    state = snap["state"]
    if state in _ERROR_STATES:
        return state
    extras: list[str] = []
    if snap["score"] is not None:
        extras.append(f"score={snap['score']:.2f}")
    if snap["label"] is not None:
        extras.append(f"label={snap['label']}")
    if extras:
        return f"{state} ({', '.join(extras)})"
    return state


def _compare_case(
    case_id: str,
    before_rec: EvalRunRecord,
    after_rec: EvalRunRecord,
    before_case: dict[str, Any],
    after_case: dict[str, Any],
) -> dict[str, Any]:
    before_stop = before_rec.context.stop_reason or "unknown"
    after_stop = after_rec.context.stop_reason or "unknown"
    stop_changed = before_stop != after_stop

    before_keys = sorted(str(k) for k in before_rec.context.artifacts.keys())
    after_keys = sorted(str(k) for k in after_rec.context.artifacts.keys())
    added_keys = sorted(set(after_keys) - set(before_keys))
    removed_keys = sorted(set(before_keys) - set(after_keys))
    artifact_keys_changed = bool(added_keys or removed_keys)

    before_results = {item["name"]: item for item in before_case.get("results", [])}
    after_results = {item["name"]: item for item in after_case.get("results", [])}

    collector_names = sorted(
        name for name in set(before_results) | set(after_results) if name.startswith("collector:")
    )
    collectors: list[dict[str, Any]] = []
    for name in collector_names:
        b_item = before_results.get(name)
        a_item = after_results.get(name)
        b_state = (
            "collector_error"
            if b_item is not None and b_item.get("state") == "collector_error"
            else "ok"
        )
        a_state = (
            "collector_error"
            if a_item is not None and a_item.get("state") == "collector_error"
            else "ok"
        )
        collectors.append(
            {
                "name": name,
                "before_status": b_state,
                "after_status": a_state,
                "changed": b_state != a_state,
            }
        )

    grader_names = sorted(
        name
        for name in set(before_results) | set(after_results)
        if not name.startswith("collector:")
    )
    graders: list[dict[str, Any]] = []
    for name in grader_names:
        b_snap = _extract_grader_snapshot(before_results.get(name))
        a_snap = _extract_grader_snapshot(after_results.get(name))
        if b_snap is None and a_snap is not None:
            change = "added"
        elif b_snap is not None and a_snap is None:
            change = "removed"
        elif b_snap != a_snap:
            change = "changed"
        else:
            change = "unchanged"
        graders.append(
            {
                "name": name,
                "change": change,
                "before": b_snap,
                "after": a_snap,
            }
        )

    has_changes = (
        stop_changed
        or artifact_keys_changed
        or any(entry["changed"] for entry in collectors)
        or any(entry["change"] != "unchanged" for entry in graders)
    )
    return {
        "id": case_id,
        "changed": has_changes,
        "stop_reason": {
            "before": before_stop,
            "after": after_stop,
            "changed": stop_changed,
        },
        "artifact_keys": {
            "added": added_keys,
            "removed": removed_keys,
            "changed": artifact_keys_changed,
        },
        "collectors": collectors,
        "graders": graders,
    }


def _build_error_payload(
    *,
    threshold: float,
    errors: list[str],
    status: str = "invalid",
) -> dict[str, Any]:
    return {
        "schema": EVAL_DIFF_SCHEMA,
        "version": EVAL_DIFF_VERSION,
        "status": status,
        "valid": False,
        "has_differences": False,
        "exit_code": 2,
        "threshold": threshold,
        "before": None,
        "after": None,
        "case_mismatch": {"only_in_before": [], "only_in_after": []},
        "manifest_diff": {
            "added": [],
            "removed": [],
            "removed_required": [],
            "downgraded_required": [],
            "promoted_required": [],
        },
        "cases": [],
        "integrity_failures": list(errors),
    }


@dataclass(frozen=True)
class EvalRunDiff:
    """Deterministic, redaction-preserving outcome diff between two saved eval runs."""

    _data: dict[str, Any] = field(repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_data", fast_clone(self._data))

    @property
    def schema(self) -> str:
        return self._data["schema"]

    @property
    def version(self) -> int:
        return self._data["version"]

    @property
    def status(self) -> str:
        return self._data["status"]

    @property
    def valid(self) -> bool:
        return bool(self._data["valid"])

    @property
    def has_differences(self) -> bool:
        return bool(self._data["has_differences"])

    @property
    def exit_code(self) -> int:
        return int(self._data["exit_code"])

    @property
    def integrity_failures(self) -> list[str]:
        return list(self._data["integrity_failures"])

    @property
    def cases(self) -> list[dict[str, Any]]:
        return fast_clone(self._data["cases"])

    def to_dict(self) -> dict[str, Any]:
        """Return an independent JSON-safe snapshot of this comparison."""
        return fast_clone(self._data)

    def format_text(self, *, include_unchanged: bool = False) -> str:
        """Render deterministic, PR-comment-friendly text without ANSI codes."""
        d = self._data
        lines: list[str] = ["Eval run diff"]

        before_state = d["before"]["state"] if d["before"] is not None else "error"
        after_state = d["after"]["state"] if d["after"] is not None else "error"
        valid_str = "true" if d["valid"] else "false"
        lines.append(
            f"Status: {d['status'].upper()} "
            f"(valid={valid_str}, before={before_state}, after={after_state}, "
            f"exit_code={d['exit_code']})"
        )
        lines.append(
            f"Policy: threshold={d['threshold']:.2f} "
            "(each side assessed against its own recorded grader inventory)"
        )
        lines.append(
            "Scope: outcome diff only; inspect cartridge/source diff separately. "
            "Differences do not imply promotion or equivalence."
        )

        if d["before"] is not None and d["after"] is not None:
            b = d["before"]
            a = d["after"]
            lines.append("")
            lines.append("Summary:")
            lines.append(
                f"  before: state={b['state']} valid={'true' if b['valid'] else 'false'} "
                f"cases={b['case_count']} graders={b['grader_count']} "
                f"inventory={b['inventory_status']}"
            )
            lines.append(
                f"  after:  state={a['state']} valid={'true' if a['valid'] else 'false'} "
                f"cases={a['case_count']} graders={a['grader_count']} "
                f"inventory={a['inventory_status']}"
            )

        mismatch = d["case_mismatch"]
        if mismatch["only_in_before"] or mismatch["only_in_after"]:
            lines.append("")
            lines.append("Case mismatch:")
            if mismatch["only_in_before"]:
                safe_before = [_escape_terminal_controls(c) for c in mismatch["only_in_before"]]
                lines.append(f"  only in before: {', '.join(safe_before)}")
            if mismatch["only_in_after"]:
                safe_after = [_escape_terminal_controls(c) for c in mismatch["only_in_after"]]
                lines.append(f"  only in after:  {', '.join(safe_after)}")

        md = d["manifest_diff"]
        if any(md.values()):
            lines.append("")
            lines.append("Grader inventory changes:")
            for name in md["added"]:
                lines.append(f"  + {_escape_terminal_controls(name)}")
            for name in md["removed"]:
                tag = " [REMOVED REQUIRED]" if name in md["removed_required"] else ""
                lines.append(f"  - {_escape_terminal_controls(name)}{tag}")
            for name in md["downgraded_required"]:
                lines.append(
                    f"  ~ {_escape_terminal_controls(name)} [DOWNGRADED: required -> optional]"
                )
            for name in md["promoted_required"]:
                lines.append(
                    f"  ~ {_escape_terminal_controls(name)} [PROMOTED: optional -> required]"
                )

        if d["integrity_failures"]:
            lines.append("")
            lines.append("Integrity / validity failures:")
            for failure in d["integrity_failures"]:
                lines.append(f"  ! {_escape_terminal_controls(failure)}")

        cases = d["cases"]
        if cases:
            visible_cases = (
                cases if include_unchanged else [case for case in cases if case["changed"]]
            )
            suppressed = len(cases) - len(visible_cases)
            lines.append("")
            if not visible_cases:
                lines.append("Cases:")
                lines.append("  (no outcome differences)")
            else:
                lines.append("Cases:")
                for case in visible_cases:
                    lines.append(f"  case {_escape_terminal_controls(case['id'])}:")
                    sr = case["stop_reason"]
                    if sr["changed"] or include_unchanged:
                        if sr["changed"]:
                            lines.append(
                                f"    stop_reason: {_escape_terminal_controls(sr['before'])} "
                                f"-> {_escape_terminal_controls(sr['after'])}"
                            )
                        else:
                            lines.append(
                                f"    stop_reason: {_escape_terminal_controls(sr['after'])} "
                                "(unchanged)"
                            )

                    ak = case["artifact_keys"]
                    if ak["changed"]:
                        parts: list[str] = []
                        if ak["added"]:
                            safe_added = [_escape_terminal_controls(k) for k in ak["added"]]
                            parts.append(f"added=[{', '.join(safe_added)}]")
                        if ak["removed"]:
                            safe_removed = [_escape_terminal_controls(k) for k in ak["removed"]]
                            parts.append(f"removed=[{', '.join(safe_removed)}]")
                        lines.append(f"    artifact_keys: {'; '.join(parts)}")

                    visible_collectors = [
                        col
                        for col in case["collectors"]
                        if include_unchanged
                        or col["changed"]
                        or col["before_status"] != "ok"
                        or col["after_status"] != "ok"
                    ]
                    if visible_collectors:
                        lines.append("    collectors:")
                        for col in visible_collectors:
                            col_name = _escape_terminal_controls(col["name"])
                            if col["changed"]:
                                lines.append(
                                    f"      ~ {col_name}: "
                                    f"{col['before_status']} -> {col['after_status']}"
                                )
                            else:
                                lines.append(f"      = {col_name}: {col['after_status']}")

                    visible_graders = [
                        g
                        for g in case["graders"]
                        if include_unchanged or g["change"] != "unchanged"
                    ]
                    suppressed_graders = len(case["graders"]) - len(visible_graders)
                    if visible_graders:
                        lines.append("    graders:")
                        for grader in visible_graders:
                            change = grader["change"]
                            b_snap = grader["before"]
                            a_snap = grader["after"]
                            g_name = _escape_terminal_controls(grader["name"])
                            if change == "added" and a_snap is not None:
                                req = " [required]" if a_snap["required"] else ""
                                lines.append(f"      + {g_name}{req}: {_format_snapshot(a_snap)}")
                            elif change == "removed" and b_snap is not None:
                                req = " [was required]" if b_snap["required"] else ""
                                lines.append(
                                    f"      - {g_name}{req}: was {_format_snapshot(b_snap)}"
                                )
                            elif change == "changed" and b_snap is not None and a_snap is not None:
                                if b_snap["required"] != a_snap["required"]:
                                    b_req = "required" if b_snap["required"] else "optional"
                                    a_req = "required" if a_snap["required"] else "optional"
                                    req = f" [{b_req} -> {a_req}]"
                                elif a_snap["required"]:
                                    req = " [required]"
                                else:
                                    req = ""
                                lines.append(
                                    f"      ~ {g_name}{req}: "
                                    f"{_format_snapshot(b_snap)} -> {_format_snapshot(a_snap)}"
                                )
                            elif a_snap is not None:
                                req = " [required]" if a_snap["required"] else ""
                                lines.append(
                                    f"      = {g_name}{req}: {_format_snapshot(a_snap)} (unchanged)"
                                )
                    if suppressed_graders > 0:
                        lines.append(f"    ({suppressed_graders} unchanged grader(s) suppressed)")
            if suppressed > 0:
                lines.append(f"  ({suppressed} unchanged case(s) suppressed)")

        return "\n".join(lines) + "\n"


def diff_eval_runs(
    before: str | Path | EvalRunRecord | Sequence[EvalRunRecord],
    after: str | Path | EvalRunRecord | Sequence[EvalRunRecord],
    *,
    threshold: float = 0.5,
) -> EvalRunDiff:
    """Compare two persisted eval runs without re-executing agents or graders.

    Args:
        before: Baseline eval-run directory, batch directory of case runs,
            :class:`EvalRunRecord`, or sequence of records.
        after: Candidate eval-run directory, batch directory of case runs,
            :class:`EvalRunRecord`, or sequence of records.
        threshold: Score threshold in ``[0, 1]`` passed to
            :meth:`EvalReport.from_records` for both sides.

    Returns:
        An :class:`EvalRunDiff` carrying structured diff data, PR-friendly
        text rendering, validity flags, and CLI exit code (``0``, ``1``, or ``2``).
    """
    validated_threshold = _validate_threshold(threshold)

    load_errors: list[str] = []
    before_loaded: tuple[list[EvalRunRecord], str] | None = None
    after_loaded: tuple[list[EvalRunRecord], str] | None = None

    try:
        before_loaded = _load_side(before, side="before")
    except (OSError, ValueError) as exc:
        load_errors.append(_safe_load_error_reason(exc, side="before"))

    try:
        after_loaded = _load_side(after, side="after")
    except (OSError, ValueError) as exc:
        load_errors.append(_safe_load_error_reason(exc, side="after"))

    if load_errors or before_loaded is None or after_loaded is None:
        return EvalRunDiff(
            _build_error_payload(
                threshold=validated_threshold,
                errors=load_errors,
                status="invalid",
            )
        )

    before_records, before_mode = before_loaded
    after_records, after_mode = after_loaded

    if before_mode != after_mode:
        return EvalRunDiff(
            _build_error_payload(
                threshold=validated_threshold,
                errors=[
                    f"incompatible input shapes: before is {before_mode}, after is {after_mode}"
                ],
                status="incompatible",
            )
        )

    before_by_id, before_dups = _index_records(before_records)
    after_by_id, after_dups = _index_records(after_records)

    integrity_failures: list[str] = []
    if before_dups:
        integrity_failures.append(f"before: duplicate case id(s): {', '.join(before_dups)}")
    if after_dups:
        integrity_failures.append(f"after: duplicate case id(s): {', '.join(after_dups)}")

    before_summary, before_cases, before_manifest = _assess_side(
        before_records,
        side="before",
        threshold=validated_threshold,
    )
    after_summary, after_cases, after_manifest = _assess_side(
        after_records,
        side="after",
        threshold=validated_threshold,
    )

    integrity_failures.extend(before_summary["integrity_failures"])
    integrity_failures.extend(after_summary["integrity_failures"])

    only_in_before = sorted(set(before_by_id) - set(after_by_id))
    only_in_after = sorted(set(after_by_id) - set(before_by_id))
    has_case_mismatch = bool(only_in_before or only_in_after)
    if has_case_mismatch:
        integrity_failures.append("case sets do not match between before and after runs")

    manifest_diff: dict[str, list[str]] = {
        "added": [],
        "removed": [],
        "removed_required": [],
        "downgraded_required": [],
        "promoted_required": [],
    }
    if before_manifest is not None and after_manifest is not None:
        b_map = {item["name"]: item for item in before_manifest}
        a_map = {item["name"]: item for item in after_manifest}
        added = sorted(set(a_map) - set(b_map))
        removed = sorted(set(b_map) - set(a_map))
        removed_req = sorted(name for name in removed if b_map[name]["required"])
        downgraded_req = sorted(
            name
            for name in set(b_map) & set(a_map)
            if b_map[name]["required"] and not a_map[name]["required"]
        )
        promoted_req = sorted(
            name
            for name in set(b_map) & set(a_map)
            if not b_map[name]["required"] and a_map[name]["required"]
        )
        manifest_diff = {
            "added": added,
            "removed": removed,
            "removed_required": removed_req,
            "downgraded_required": downgraded_req,
            "promoted_required": promoted_req,
        }
        for name in removed_req:
            integrity_failures.append(f"required grader removed in after run: {name}")
        for name in downgraded_req:
            integrity_failures.append(f"required grader downgraded to optional: {name}")

    case_diffs: list[dict[str, Any]] = []
    if (
        not before_dups
        and not after_dups
        and not has_case_mismatch
        and before_manifest is not None
        and after_manifest is not None
    ):
        for case_id in sorted(before_by_id):
            case_diffs.append(
                _compare_case(
                    case_id,
                    before_by_id[case_id],
                    after_by_id[case_id],
                    before_cases[case_id],
                    after_cases[case_id],
                )
            )

    deduped_failures = list(dict.fromkeys(integrity_failures))
    valid = not deduped_failures and bool(before_summary["valid"]) and bool(after_summary["valid"])
    has_differences = (
        has_case_mismatch
        or any(manifest_diff.values())
        or any(case["changed"] for case in case_diffs)
    )

    if has_case_mismatch:
        status = "incompatible"
        exit_code = 2
    elif not valid:
        status = "invalid"
        exit_code = 2
    else:
        status = "changed" if has_differences else "unchanged"
        exit_code = 0 if after_summary["passed"] else 1

    return EvalRunDiff(
        {
            "schema": EVAL_DIFF_SCHEMA,
            "version": EVAL_DIFF_VERSION,
            "status": status,
            "valid": valid,
            "has_differences": has_differences,
            "exit_code": exit_code,
            "threshold": validated_threshold,
            "before": before_summary,
            "after": after_summary,
            "case_mismatch": {
                "only_in_before": only_in_before,
                "only_in_after": only_in_after,
            },
            "manifest_diff": manifest_diff,
            "cases": case_diffs,
            "integrity_failures": deduped_failures,
        }
    )


def eval_diff_cli(args: list[str]) -> int:
    """``looplet eval diff <before> <after> [--threshold 0.5] [--all] [--json]``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="looplet eval diff",
        description=(
            "Compare two persisted eval runs (single case or batch directories) "
            "without re-running agents, collectors, or graders."
        ),
    )
    parser.add_argument("before", help="Baseline saved eval-run or batch directory.")
    parser.add_argument("after", help="Candidate saved eval-run or batch directory.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Score threshold in [0, 1] used when assessing both sides (default: 0.5).",
    )
    parser.add_argument(
        "--all",
        dest="include_unchanged",
        action="store_true",
        help="Include unchanged cases and graders in text output.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit machine-readable looplet.eval-diff v1 JSON.",
    )
    parsed = parser.parse_args(args)
    if not math.isfinite(parsed.threshold) or not 0.0 <= parsed.threshold <= 1.0:
        print("error: --threshold must be finite and between 0 and 1", file=sys.stderr)
        return 2

    diff = diff_eval_runs(parsed.before, parsed.after, threshold=parsed.threshold)
    if parsed.json_output:
        print(json.dumps(diff.to_dict(), indent=2, sort_keys=True))
    else:
        sys.stdout.write(diff.format_text(include_unchanged=parsed.include_unchanged))
    return diff.exit_code
