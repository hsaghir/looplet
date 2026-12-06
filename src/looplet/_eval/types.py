"""Core evaluation data models, case definitions, and marks."""

from __future__ import annotations

import json
import math
import os
import shutil
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import get_close_matches
from pathlib import Path
from typing import Any, Callable, NamedTuple

from looplet.artifact_compat import _artifact_path, read_artifact_descriptor
from looplet.backend_contract import fast_clone

_REQUIRED_EVAL_MARK = "required"
_EVAL_SUMMARY_SCHEMA = "looplet.eval-summary"
_EVAL_SUMMARY_VERSION = 1
_EVAL_RESULT_STATES = {
    "pass",
    "explicit_fail",
    "threshold_fail",
    "skipped",
    "missing",
    "collector_error",
    "grader_error",
    "metric_only",
}


def eval_mark(*tags: str) -> Callable:
    """Tag an eval function with category marks for filtering."""

    def decorator(fn: Callable) -> Callable:
        fn._eval_marks = set(tags)  # type: ignore[attr-defined]
        return fn

    return decorator


def _get_marks(fn: Callable) -> set[str]:
    """Get eval marks from a function (empty set if unmarked)."""
    return getattr(fn, "_eval_marks", set())


def _validate_case_id(case_id: str) -> str:
    """Return a safe case id or raise before it reaches a filesystem path."""
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("EvalCase id must be a non-empty string")
    has_control = any(ord(char) < 32 or ord(char) == 127 for char in case_id)
    if case_id in {".", ".."} or "/" in case_id or "\\" in case_id or has_control:
        raise ValueError(f"EvalCase id must be one path-safe component, got {case_id!r}")
    return case_id


def _contained_child(root: Path, relative: str, *, label: str) -> Path:
    """Join ``relative`` beneath ``root`` and reject traversal/symlink escapes."""
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"{label} must be a non-empty relative path")
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts or "\\" in relative or "\x00" in relative:
        raise ValueError(f"{label} {relative!r} escapes its root")
    target = root / rel
    resolved_root = root.resolve()
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"{label} {relative!r} escapes its root") from exc
    if resolved_target == resolved_root:
        raise ValueError(f"{label} {relative!r} must name a file or child directory")
    return target


class CartridgeEvals(NamedTuple):
    """The complete eval bundle discovered inside a cartridge's ``evals/``."""

    cases: list["EvalCase"]
    graders: list[Callable]
    collectors: list[Callable]


class EvalRunRecord(NamedTuple):
    """One persisted eval-case run: case + trajectory/artifacts + scores."""

    case: "EvalCase | None"
    context: "EvalContext"
    results: list["EvalResult"]
    directory: Path
    cleanup_directory: Path | None = None

    def diagnostics(self) -> dict[str, Any]:
        """Inspect execution only; protected case data and scores stay separate."""
        return self.context.diagnostics()

    def cleanup(self) -> None:
        """Remove an owned no-output sandbox, if one exists."""
        if self.cleanup_directory is None:
            return
        shutil.rmtree(self.cleanup_directory, ignore_errors=True)

    def __enter__(self) -> "EvalRunRecord":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.cleanup()


def _resolve_expected_graders(
    expected_graders: Sequence[str | dict[str, Any]] | str | Path | None,
) -> list[str]:
    if expected_graders is None:
        return []
    raw: Any = expected_graders
    if isinstance(expected_graders, (str, Path)):
        path = Path(expected_graders)
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = raw.get("required_graders", raw.get("graders", []))
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError(
            "expected_graders must be a sequence of grader names or a JSON manifest path"
        )
    names: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            names.append(item.strip())
        elif (
            isinstance(item, dict)
            and isinstance(item.get("name"), str)
            and item.get("required", True)
        ):
            names.append(item["name"].strip())
        elif not isinstance(item, dict):
            raise ValueError(f"Invalid expected_graders entry: {item!r}")
    return list(dict.fromkeys(names))


@dataclass(frozen=True)
class EvalReport:
    """A versioned assessment, without agent inputs or collected artifacts."""

    _data: dict[str, Any] = field(repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_data", fast_clone(self._data))

    @property
    def passed(self) -> bool:
        return self._data["passed"]

    @property
    def valid(self) -> bool:
        return not self._data["integrity_failures"]

    @property
    def version(self) -> int:
        return self._data["version"]

    @property
    def grader_manifest(self) -> list[dict[str, Any]]:
        return fast_clone(self._data["grader_manifest"])

    @property
    def cases(self) -> list[dict[str, Any]]:
        return fast_clone(self._data["cases"])

    @property
    def integrity_failures(self) -> list[str]:
        return list(self._data["integrity_failures"])

    def to_dict(self) -> dict[str, Any]:
        """Return an independent JSON-safe assessment snapshot."""
        return fast_clone(self._data)

    def save(self, path: str | Path, *, evidence: dict[str, str | Path] | None = None) -> Path:
        """Save a separate assessment without replacing reports or saved evidence."""
        target = Path(path)
        references = {}
        for case_id, directory in (evidence or {}).items():
            directory = Path(directory).resolve()
            if target.resolve().is_relative_to(directory):
                raise ValueError("Assessment output must be outside saved evidence directories")
            references[case_id] = os.path.relpath(directory, target.parent.resolve())
        payload = {
            "schema": "looplet.eval-assessment",
            "version": 1,
            "assessed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "assessment": self.to_dict(),
            "evidence": references,
        }
        text = json.dumps(payload, indent=2) + "\n"
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
        return target

    def assert_passed(self) -> None:
        """Raise with failed checks or invalid assessment inputs."""
        from looplet._eval.policy import _eval_state_fails  # noqa: PLC0415

        messages = list(self.integrity_failures)
        for case in self._data["cases"]:
            for result in case["results"]:
                if _eval_state_fails(result["state"], required=result["required"]):
                    if result["state"] == "missing":
                        kind = "required grader" if result["required"] else "grader"
                        detail = f"{kind} missing from run result"
                    else:
                        detail = result.get("explanation") or result.get("label") or result["state"]
                    messages.append(f"{case['id']}/{result['name']}: {detail}")
        assert self.passed, "\n".join(dict.fromkeys(messages)) or "Evaluation did not pass"

    @classmethod
    def from_records(
        cls,
        records: list[EvalRunRecord],
        *,
        grader_manifest: list[dict[str, Any]] | None = None,
        expected_graders: Sequence[str | dict[str, Any]] | str | Path | None = None,
        threshold: float = 0.5,
        output_dir: str | None = None,
        version: int = 2,
        integrity_failures: list[str] | None = None,
    ) -> "EvalReport":
        """Assess existing observations without executing agents or collectors."""
        from looplet._eval.policy import _assess_eval_records  # noqa: PLC0415

        integrity_failures = list(integrity_failures or [])
        if grader_manifest is None:
            manifests = [record.context.metadata.get("eval_grader_manifest") for record in records]
            grader_manifest = (
                fast_clone(manifests[0]) if manifests and isinstance(manifests[0], list) else []
            )
            if not grader_manifest or any(item != grader_manifest for item in manifests):
                integrity_failures.append("Missing or inconsistent recorded grader inventory")
        else:
            grader_manifest = fast_clone(grader_manifest)

        expected_names = _resolve_expected_graders(expected_graders)
        if expected_names:
            manifest_by_name = {
                entry.get("name"): entry
                for entry in grader_manifest
                if isinstance(entry, dict) and isinstance(entry.get("name"), str)
            }
            for exp_name in expected_names:
                existing = manifest_by_name.get(exp_name)
                if existing is None:
                    integrity_failures.append(
                        f"Expected required grader missing from discovery: {exp_name}"
                    )
                    grader_manifest.append(
                        {"name": exp_name, "required": True, "marks": ["required"]}
                    )
                elif not existing.get("required", False):
                    integrity_failures.append(
                        f"Expected required grader is not marked required: {exp_name}"
                    )
        return cls(
            _assess_eval_records(
                records=records,
                grader_manifest=grader_manifest,
                threshold=threshold,
                output_dir=output_dir,
                version=version,
                integrity_failures=integrity_failures,
            )
        )


@dataclass
class EvalContext:
    """Everything an evaluator sees - the same data you see when debugging."""

    steps: list[Any]
    task: dict[str, Any] = field(default_factory=dict)
    final_output: dict[str, Any] = field(default_factory=dict)
    session_log_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None

    @property
    def expected(self) -> dict[str, Any]:
        """Grader-only expectations, with the existing task view kept compatible."""
        expected = self.task.get("expected", {})
        if not isinstance(expected, dict):
            raise ValueError("Expected grader data must be an object")
        return expected

    @property
    def completed(self) -> bool:
        """True when the agent called ``done()`` itself (not stopped by a hook)."""
        return self.stop_reason == "done"

    def diagnostics(self) -> dict[str, Any]:
        """Return the shared redacted view without artifacts or grader inputs."""
        from looplet.run_records import run_diagnostics

        return run_diagnostics(
            {
                "status": self.metadata.get("run_status"),
                "phase": self.metadata.get("run_phase"),
                "termination_reason": self.stop_reason,
                "steps": self.steps,
                "metadata": self.metadata,
                "run_envelope": self.metadata.get("run_envelope"),
            }
        )

    @property
    def tool_sequence(self) -> list[str]:
        """Ordered list of tool names called during the run."""
        return [
            getattr(s.tool_call, "tool", "?")
            for s in self.steps
            if hasattr(s, "tool_call") and s.tool_call
        ]

    @property
    def errors(self) -> list[Any]:
        """Steps where the tool returned an error."""
        return [
            s
            for s in self.steps
            if hasattr(s, "tool_result") and s.tool_result and getattr(s.tool_result, "error", None)
        ]

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @classmethod
    def from_trajectory_dir(cls, path: str | Path) -> "EvalContext":
        """Load an EvalContext from a saved trajectory directory."""
        root = Path(path)
        read_artifact_descriptor(
            root,
            expected_kinds=("eval_run", "provenance"),
        )
        traj_path = _artifact_path(root, "trajectory.json")
        if not traj_path.exists():
            raise FileNotFoundError(f"No trajectory.json in {root}")

        try:
            data = json.loads(traj_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid trajectory.json in {root}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(
                f"Invalid trajectory.json in {root}: expected object, got {type(data).__name__}"
            )
        from looplet.provenance import _rehydrate_trajectory_doc

        _rehydrate_trajectory_doc(root, data)
        steps = data.get("steps", [])
        if not isinstance(steps, list) or any(not isinstance(step, dict) for step in steps):
            raise ValueError(f"Invalid trajectory.json in {root}: steps must be a list of objects")
        raw_task = data.get("task", {})
        task: dict[str, Any]
        if not isinstance(raw_task, dict):
            task = {"description": str(raw_task)} if raw_task else {}
        else:
            task = dict(raw_task)
        expected = data.get("expected")
        expected_path = _artifact_path(root, "expected.json")
        if expected_path.exists():
            try:
                persisted_expected = json.loads(expected_path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid expected.json in {root}: {exc}") from exc
            if not isinstance(persisted_expected, dict):
                raise ValueError(
                    f"Invalid expected.json in {root}: expected object, "
                    f"got {type(persisted_expected).__name__}"
                )
            if expected is not None and expected != persisted_expected:
                raise ValueError(f"Conflicting grader expectations in {root}")
            expected = persisted_expected
        if expected is not None:
            if not isinstance(expected, dict):
                raise ValueError(
                    f"Invalid trajectory.json in {root}: expected must be an object, "
                    f"got {type(expected).__name__}"
                )
            if "expected" in task and task["expected"] != expected:
                raise ValueError(f"Conflicting grader expectations in {root}")
            task["expected"] = expected
        traj_metadata = data.get("metadata") or {}
        if not isinstance(traj_metadata, dict):
            traj_metadata = {}
        metadata: dict[str, Any] = dict(traj_metadata)
        top_level_metadata = {
            "run_id": data.get("run_id"),
            "started_at": data.get("started_at"),
            "ended_at": data.get("ended_at"),
            "termination_reason": data.get("termination_reason"),
        }
        metadata.update(
            {key: value for key, value in top_level_metadata.items() if value is not None}
        )

        stop_reason = data.get("termination_reason") or metadata.get("termination_reason")

        final_output: dict[str, Any] = {}
        terminal_steps = steps[-1:] if stop_reason == "done" else []
        if stop_reason is None:
            terminal_steps = [
                s
                for s in reversed(steps)
                if (s.get("tool_call", {}).get("tool") or s.get("tool", "")) == "done"
            ][:1]
        if terminal_steps:
            raw_output = terminal_steps[0].get("tool_call", {}).get("args", {})
            if isinstance(raw_output, dict):
                final_output = raw_output

        metrics_path = _artifact_path(root, "metrics.json")
        if metrics_path.exists():
            try:
                metrics_data = json.loads(metrics_path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid metrics.json in {root}: {exc}") from exc
            if not isinstance(metrics_data, dict):
                raise ValueError(
                    f"Invalid metrics.json in {root}: expected object, "
                    f"got {type(metrics_data).__name__}"
                )
            for key, value in metrics_data.items():
                if key.startswith("expected_") and key not in task:
                    task[key] = value
            if not final_output and isinstance(metrics_data.get("output"), dict):
                final_output = metrics_data["output"]

        artifacts: dict[str, Any] = {}
        artifacts_path = _artifact_path(root, "artifacts.json")
        if artifacts_path.exists():
            try:
                loaded = json.loads(artifacts_path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid artifacts.json in {root}: {exc}") from exc
            if not isinstance(loaded, dict):
                raise ValueError(
                    f"Invalid artifacts.json in {root}: expected object, "
                    f"got {type(loaded).__name__}"
                )
            artifacts = loaded

        return cls(
            steps=[_DictStep(s) for s in steps],
            task=task if isinstance(task, dict) else {"description": str(task)},
            final_output=final_output,
            session_log_text=str(data.get("session_log_text") or ""),
            metadata=metadata,
            artifacts=artifacts,
            stop_reason=stop_reason,
        )


@dataclass
class _DictStep:
    """Lightweight step wrapper for trajectories loaded from JSON."""

    _data: dict[str, Any]

    @property
    def tool_call(self) -> Any:
        tc = self._data.get("tool_call", {})
        if not tc and "tool" in self._data:
            tc = {"tool": self._data["tool"], "args": self._data.get("args", {})}
        return _DictView(tc)

    @property
    def tool_result(self) -> Any:
        tr = self._data.get("tool_result", {})
        if not tr and "error" in self._data:
            tr = {"error": self._data.get("error"), "data": self._data.get("data", {})}
        return _DictView(tr)

    @property
    def metadata(self) -> dict[str, Any]:
        metadata = self._data.get("metadata", {})
        return dict(metadata) if isinstance(metadata, dict) else {}


class _DictView:
    """Attribute-access wrapper for dicts."""

    def __init__(self, d: dict[str, Any]) -> None:
        self._d = d

    def __getattr__(self, name: str) -> Any:
        return self._d.get(name)

    def get(self, key: str, default: Any = None) -> Any:
        return self._d.get(key, default)


@dataclass
class EvalResult:
    """Result of one evaluator function."""

    name: str = ""
    score: float | None = None
    label: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    details: list[str] = field(default_factory=list)
    explanation: str = ""
    duration_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.score is not None and (
            not isinstance(self.score, (int, float))
            or not math.isfinite(self.score)
            or not 0.0 <= self.score <= 1.0
        ):
            raise ValueError(f"score must be finite and between 0 and 1, got {self.score!r}")
        if self.label is not None and not isinstance(self.label, str):
            raise ValueError(f"label must be a string, got {type(self.label).__name__}")
        for key, metric in self.metrics.items():
            if not isinstance(metric, (int, float)) or not math.isfinite(metric):
                raise ValueError(f"metric {key!r} must be finite, got {metric!r}")

    @property
    def passed(self) -> bool:
        from looplet._eval.policy import _eval_result_state  # noqa: PLC0415

        return _eval_result_state(self, required=False, threshold=0.5) == "pass"

    @classmethod
    def from_return(cls, value: Any, *, name: str = "") -> "EvalResult":
        """Normalize any return type into an EvalResult."""
        if isinstance(value, EvalResult):
            if not value.name:
                value.name = name
            return value
        if isinstance(value, bool):
            return cls(name=name, score=1.0 if value else 0.0, label="pass" if value else "fail")
        if isinstance(value, (int, float)):
            score = float(value)
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                return cls(
                    name=name,
                    label="error",
                    explanation=f"score must be finite and between 0 and 1, got {score!r}",
                )
            return cls(name=name, score=score)
        if isinstance(value, str):
            return cls(name=name, label=value)
        if isinstance(value, dict):
            metrics = {k: float(v) for k, v in value.items() if isinstance(v, (int, float))}
            details = [f"{k}: {v}" for k, v in value.items() if not isinstance(v, (int, float))]
            invalid_metric = next(
                ((key, metric) for key, metric in metrics.items() if not math.isfinite(metric)),
                None,
            )
            if invalid_metric is not None:
                key, metric = invalid_metric
                return cls(
                    name=name,
                    label="error",
                    details=details,
                    explanation=f"metric {key!r} must be finite, got {metric!r}",
                )
            score_key = next(
                (key for key in ("score", "f1", "accuracy", "overall") if key in metrics),
                None,
            )
            score = metrics[score_key] if score_key is not None else None
            if score_key is not None and score_key != "score":
                warnings.warn(
                    f"Inferring an eval gate score from {score_key!r} is deprecated; "
                    "return EvalResult(metrics=...) for passive metrics or set score explicitly.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            if score is not None and (not math.isfinite(score) or not 0.0 <= score <= 1.0):
                return cls(
                    name=name,
                    label="error",
                    metrics=metrics,
                    details=details,
                    explanation=f"primary score must be finite and between 0 and 1, got {score!r}",
                )
            return cls(name=name, score=score, metrics=metrics, details=details)
        return cls(
            name=name,
            label="error",
            explanation=f"unsupported evaluator return type: {type(value).__name__}",
        )

    def pretty(self) -> str:
        """One-line formatted output for terminal display."""
        parts = [f"{self.name:40s}"]
        if self.score is not None:
            parts.append(f"{self.score:.2f}")
        if self.label:
            parts.append(self.label)
        if self.metrics:
            metric_strs = [
                f"{k}={v:.2f}"
                for k, v in self.metrics.items()
                if k != "score" or self.score is None
            ]
            if metric_strs:
                parts.append(" ".join(metric_strs))
        if self.explanation:
            parts.append(self.explanation)
        result = " ".join(parts)
        if self.details:
            result += "\n" + "\n".join(f"  {d}" for d in self.details[:5])
        return result

    def to_dict(self) -> dict[str, Any]:
        """Serialize for JSON output."""
        d: dict[str, Any] = {"name": self.name}
        if self.score is not None:
            d["score"] = self.score
        if self.label:
            d["label"] = self.label
        if self.metrics:
            d["metrics"] = self.metrics
        if self.details:
            d["details"] = self.details
        if self.explanation:
            d["explanation"] = self.explanation
        if self.duration_ms:
            d["duration_ms"] = round(self.duration_ms, 1)
        return d


@dataclass
class EvalCase:
    """A single eval case - task + expected outcomes + tags."""

    id: str
    task: dict[str, Any] = field(default_factory=dict)
    expected: dict[str, Any] = field(default_factory=dict)
    marks: list[str] = field(default_factory=list)
    notes: str = ""

    def __post_init__(self) -> None:
        _validate_case_id(self.id)
        if not isinstance(self.task, dict):
            raise ValueError(f"EvalCase task must be an object, got {type(self.task).__name__}")
        if not isinstance(self.expected, dict):
            raise ValueError(
                f"EvalCase expected must be an object, got {type(self.expected).__name__}"
            )
        if not isinstance(self.marks, list) or any(
            not isinstance(mark, str) for mark in self.marks
        ):
            raise ValueError("EvalCase marks must be a list of strings")
        if not isinstance(self.notes, str):
            raise ValueError(f"EvalCase notes must be a string, got {type(self.notes).__name__}")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "task": self.task}
        for key in ("expected", "marks", "notes"):
            if value := getattr(self, key):
                d[key] = value
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalCase":
        if not isinstance(data, dict):
            raise ValueError(f"EvalCase must be an object, got {type(data).__name__}")
        if "id" not in data:
            raise ValueError("EvalCase requires 'id'")
        for name in data:
            if name not in cls.__dataclass_fields__:
                message = f"Unknown EvalCase field {name!r}"
                matches = get_close_matches(name, cls.__dataclass_fields__, n=1)
                if matches:
                    message += f"; did you mean {matches[0]!r}?"
                raise ValueError(message)
        return cls(**data)
