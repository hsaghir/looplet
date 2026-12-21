"""Case, definition, and eval-run artifact persistence."""

from __future__ import annotations

import functools
import inspect
import json
import sys
from pathlib import Path
from typing import Any, Callable

from looplet._eval.scoring import _discover_functions, eval_discover
from looplet._eval.types import (
    CartridgeEvals,
    EvalCase,
    EvalContext,
    EvalResult,
    EvalRunRecord,
    _contained_child,
    _validate_case_id,
)
from looplet.artifact_compat import (
    _artifact_path,
    begin_artifact_write,
    read_artifact_descriptor,
    write_artifact_descriptor,
)

CARTRIDGE_CASES_SUBPATH = "evals/cases"
CARTRIDGE_EVALS_SUBPATH = "evals"


def load_cases(path: str | Path) -> list[EvalCase]:
    """Load eval cases from a file or directory."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"No such case path: {root}")

    if root.is_dir() and (root / "cases").is_dir():
        root = root / "cases"
    if root.is_file():
        files = [root]
    else:
        files = sorted(
            (p for p in root.iterdir() if p.suffix in (".json", ".jsonl")),
            key=lambda p: p.name,
        )

    cases: list[EvalCase] = []
    seen: dict[str, Path] = {}
    for fpath in files:
        for location, raw in _iter_case_dicts(fpath):
            try:
                case = EvalCase.from_dict(raw)
            except ValueError as exc:
                raise ValueError(f"{location}: {exc}") from exc
            if case.id in seen:
                raise ValueError(f"Duplicate case id {case.id!r} (in {fpath})")
            seen[case.id] = fpath
            cases.append(case)
    return cases


def _iter_case_dicts(fpath: Path):
    text = fpath.read_text()
    if fpath.suffix == ".jsonl":
        for ln, line in enumerate(text.split("\n"), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                yield f"{fpath}:{ln}", json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{fpath}:{ln}: invalid JSON ({e})") from e
        return
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"{fpath}: invalid JSON ({e})") from e
    if isinstance(loaded, list):
        for index, raw in enumerate(loaded, 1):
            yield f"{fpath}: entry {index}", raw
    elif isinstance(loaded, dict):
        yield str(fpath), loaded
    else:
        raise ValueError(f"{fpath}: expected dict or list, got {type(loaded).__name__}")


def save_case(case: EvalCase, path: str | Path) -> Path:
    """Write one case to ``path`` as pretty-printed JSON."""
    raw = str(path)
    target = Path(path)
    treat_as_dir = (target.exists() and target.is_dir()) or raw.endswith(("/", "\\"))
    if treat_as_dir:
        case_id = _validate_case_id(case.id)
        target = _contained_child(target, f"{case_id}.json", label="case file")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(case.to_dict(), indent=2, sort_keys=True))
    return target


def save_cases(cases: list[EvalCase], directory: str | Path) -> list[Path]:
    """Write a list of cases into ``directory`` as ``<id>.json`` files."""
    seen: set[str] = set()
    duplicates: set[str] = set()
    for c in cases:
        if c.id in seen:
            duplicates.add(c.id)
        seen.add(c.id)
    if duplicates:
        raise ValueError(f"duplicate case ids would overwrite each other: {sorted(duplicates)}")
    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    return [save_case(c, target_dir) for c in cases]


def load_cartridge_cases(cartridge_dir: str | Path) -> list[EvalCase]:
    """Load the eval corpus shipped inside a cartridge directory."""
    cases_dir = Path(cartridge_dir) / CARTRIDGE_CASES_SUBPATH
    if not cases_dir.is_dir():
        return []
    return load_cases(cases_dir)


def save_cartridge_cases(cartridge_dir: str | Path, cases: list[EvalCase]) -> list[Path]:
    """Write an eval corpus into a cartridge directory's eval slot."""
    return save_cases(cases, Path(cartridge_dir) / CARTRIDGE_CASES_SUBPATH)


def discover_collectors(
    path: str | Path,
    *,
    runtime: dict[str, Any] | None = None,
    strict: bool = False,
) -> list[Callable]:
    """Discover outcome collectors (``collect_*`` functions) under ``path``."""
    facade = sys.modules.get("looplet.evals")
    discover_fn = (
        getattr(facade, "eval_discover", eval_discover) if facade is not None else eval_discover
    )
    raw = discover_fn(
        path,
        pattern="collect_*.py",
        prefix="collect_",
        strict=strict,
    )
    return _bind_collectors(raw, runtime)


def _bind_collectors(collectors: list[Callable], runtime: dict[str, Any] | None) -> list[Callable]:
    bound: list[Callable] = []
    for fn in collectors:
        try:
            needs_runtime = "runtime" in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            needs_runtime = False
        if needs_runtime:
            bound.append(functools.partial(fn, runtime=dict(runtime or {})))
        else:
            bound.append(fn)
    return bound


def load_evals(
    path: str | Path,
    *,
    runtime: dict[str, Any] | None = None,
    strict: bool = True,
) -> CartridgeEvals:
    """Load ordinary eval functions from a Python file or directory."""
    root = Path(path)
    if not root.is_dir() and not root.is_file():
        if strict:
            raise ValueError(f"Eval definitions not found: {root}")
        return CartridgeEvals(cases=[], graders=[], collectors=[])
    cases_dir = root / "cases"
    cases = load_cases(cases_dir) if cases_dir.is_dir() else []
    definitions = _discover_functions(
        root, patterns=("eval_*.py", "collect_*.py"), prefixes=("eval_", "collect_"), strict=strict
    )
    return CartridgeEvals(
        cases=cases,
        graders=definitions["eval_"],
        collectors=_bind_collectors(definitions["collect_"], runtime),
    )


def load_cartridge_evals(
    cartridge_dir: str | Path,
    *,
    runtime: dict[str, Any] | None = None,
    strict: bool = False,
) -> CartridgeEvals:
    """Discover the full eval bundle shipped inside a cartridge."""
    evals_root = Path(cartridge_dir) / CARTRIDGE_EVALS_SUBPATH
    if not evals_root.is_dir():
        return CartridgeEvals(cases=[], graders=[], collectors=[])
    facade = sys.modules.get("looplet.evals")
    loader = getattr(facade, "load_evals", load_evals) if facade is not None else load_evals
    return loader(evals_root, runtime=runtime, strict=strict)


def _eval_context_to_trajectory(
    ctx: EvalContext,
    *,
    expected: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialise an :class:`EvalContext` into ``trajectory.json`` shape."""
    steps_out: list[dict[str, Any]] = []
    for i, s in enumerate(ctx.steps):
        tc = getattr(s, "tool_call", None)
        tr = getattr(s, "tool_result", None)
        tool = getattr(tc, "tool", None) if tc is not None else None
        args = (getattr(tc, "args", None) if tc is not None else None) or {}
        data = getattr(tr, "data", None) if tr is not None else None
        error = getattr(tr, "error", None) if tr is not None else None
        steps_out.append(
            {
                "step_num": getattr(s, "number", i),
                "tool_call": {"tool": tool, "args": args},
                "tool_result": {"data": data, "error": error},
            }
        )
    task = dict(ctx.task)
    if expected is not None:
        task.pop("expected", None)
    return {
        "run_id": (ctx.metadata or {}).get("run_id"),
        "task": task,
        "termination_reason": ctx.stop_reason,
        "session_log_text": ctx.session_log_text,
        "metadata": dict(ctx.metadata or {}),
        "step_count": len(ctx.steps),
        "steps": steps_out,
    }


def _write_json(
    path: Path,
    value: Any,
    *,
    redact: Callable[[str], str] | None = None,
) -> None:
    """Write one JSON eval artifact through the recorder's redactor."""
    text = json.dumps(value, indent=2, default=str)
    if redact is not None:
        text = redact(text)
    path.write_text(text, encoding="utf-8")


def _merged_context_fields(
    ctx: EvalContext,
    *,
    current_metadata: Any,
    has_task: bool,
    current_termination_reason: Any,
    expected: dict[str, Any] | None,
) -> tuple[str, dict[str, Any], dict[str, Any] | None, str | None]:
    context_metadata = dict(ctx.metadata or {})
    if isinstance(current_metadata, dict):
        context_metadata.update(current_metadata)
    task_out: dict[str, Any] | None = None
    if not has_task and ctx.task:
        task_out = dict(ctx.task)
        if expected is not None:
            task_out.pop("expected", None)
    reason_out: str | None = None
    if current_termination_reason in (None, "", "unknown") and ctx.stop_reason:
        reason_out = ctx.stop_reason
    return ctx.session_log_text, context_metadata, task_out, reason_out


def _merge_context_into_recorder(
    recorder: Any,
    ctx: EvalContext,
    *,
    expected: dict[str, Any] | None = None,
) -> bool:
    """Merge context before a recorder's own serialization/redaction."""
    trajectory = getattr(recorder, "trajectory", None)
    if trajectory is None:
        return False
    required = ("session_log_text", "metadata", "task", "termination_reason")
    if not all(hasattr(trajectory, field_name) for field_name in required):
        return False
    session_log_text, merged_meta, task_out, reason_out = _merged_context_fields(
        ctx,
        current_metadata=getattr(trajectory, "metadata", {}) or {},
        has_task=bool(getattr(trajectory, "task", None)),
        current_termination_reason=getattr(trajectory, "termination_reason", None),
        expected=expected,
    )
    trajectory.session_log_text = session_log_text
    trajectory.metadata = merged_meta
    if task_out is not None:
        trajectory.task = task_out
    if reason_out is not None:
        trajectory.termination_reason = reason_out
    return True


def _merge_context_into_saved_trajectory(
    root: Path,
    ctx: EvalContext | None,
    *,
    expected: dict[str, Any] | None = None,
    redact: Callable[[str], str] | None = None,
) -> None:
    """Add eval-only context fields without replacing recorder fidelity."""
    trajectory_path = root / "trajectory.json"
    try:
        trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid trajectory.json in {root}: {exc}") from exc
    if not isinstance(trajectory, dict):
        raise ValueError(
            f"Invalid trajectory.json in {root}: expected object, got {type(trajectory).__name__}"
        )

    if ctx is not None:
        session_log_text, merged_meta, task_out, reason_out = _merged_context_fields(
            ctx,
            current_metadata=trajectory.get("metadata") or {},
            has_task=bool(trajectory.get("task")),
            current_termination_reason=trajectory.get("termination_reason"),
            expected=expected,
        )
        trajectory["session_log_text"] = session_log_text
        trajectory["metadata"] = merged_meta
        if task_out is not None:
            trajectory["task"] = task_out
        if reason_out is not None:
            trajectory["termination_reason"] = reason_out

    _write_json(trajectory_path, trajectory, redact=redact)


def save_eval_run(
    directory: str | Path,
    *,
    recorder: Any = None,
    context: EvalContext | None = None,
    eval_hook: Any = None,
    case: EvalCase | None = None,
    results: list[EvalResult] | None = None,
    redact: Callable[[str], str] | None = None,
    enabled: bool | None = None,
) -> Path:
    """Persist one eval case's run into the canonical directory layout."""
    if enabled is None:
        from looplet.harness import is_persistence_disabled  # noqa: PLC0415

        enabled = not is_persistence_disabled()
    root = Path(directory)
    if not enabled:
        return root
    root.mkdir(parents=True, exist_ok=True)

    src_context = context
    if src_context is None and eval_hook is not None:
        src_context = getattr(eval_hook, "context", None)
    if recorder is None and src_context is None:
        raise ValueError(
            "save_eval_run needs a trajectory source: pass recorder=, context=, "
            "or an eval_hook with a captured .context (run the loop first)."
        )
    begin_artifact_write(root)
    grader_expected: dict[str, Any] | None = None
    if case is not None:
        grader_expected = dict(case.expected)
    elif eval_hook is not None and getattr(eval_hook, "expected", None) is not None:
        grader_expected = dict(eval_hook.expected)

    raw_recorder_redact = getattr(recorder, "_redact", None) if recorder is not None else None
    recorder_redact = redact or (raw_recorder_redact if callable(raw_recorder_redact) else None)
    has_model_calls = False

    if recorder is not None:
        merged_before_save = src_context is not None and _merge_context_into_recorder(
            recorder,
            src_context,
            expected=grader_expected,
        )
        save_parameters = inspect.signature(recorder.save).parameters
        if "publish_descriptor" in save_parameters:
            recorder.save(root, publish_descriptor=False)
        else:
            recorder.save(root)
        has_model_calls = (root / "manifest.jsonl").is_file()
        if src_context is not None and not merged_before_save:
            _merge_context_into_saved_trajectory(
                root,
                src_context,
                expected=grader_expected,
                redact=recorder_redact,  # type: ignore[arg-type]
            )
    elif src_context is not None:
        traj = _eval_context_to_trajectory(src_context, expected=grader_expected)
        _write_json(root / "trajectory.json", traj, redact=recorder_redact)  # type: ignore[arg-type]
        steps_dir = root / "steps"
        steps_dir.mkdir(exist_ok=True)
        for old_step in steps_dir.glob("step_*.json"):
            old_step.unlink()
        for i, step in enumerate(traj["steps"]):
            _write_json(steps_dir / f"step_{i:02d}.json", step, redact=recorder_redact)  # type: ignore[arg-type]
    else:  # pragma: no cover
        raise AssertionError("trajectory source disappeared during save")

    if eval_hook is not None:
        artifacts = dict(getattr(eval_hook, "artifacts", {}) or {})
    elif src_context is not None:
        artifacts = dict(src_context.artifacts or {})
    else:
        artifacts = {}
    _write_json(root / "artifacts.json", artifacts, redact=recorder_redact)  # type: ignore[arg-type]

    score_objs: list[Any] = (
        results
        if results is not None
        else (list(getattr(eval_hook, "results", []) or []) if eval_hook is not None else [])
    )
    _write_json(
        root / "evals.json",
        [r.to_dict() for r in score_objs],
        redact=recorder_redact,  # type: ignore[arg-type]
    )

    if grader_expected is not None:
        _write_json(root / "expected.json", grader_expected, redact=recorder_redact)  # type: ignore[arg-type]
    else:
        (root / "expected.json").unlink(missing_ok=True)

    if case is not None:
        _validate_case_id(case.id)
        _write_json(root / "case.json", case.to_dict(), redact=recorder_redact)  # type: ignore[arg-type]
    else:
        (root / "case.json").unlink(missing_ok=True)

    components = ["artifacts", "eval_results", "trajectory"]
    if has_model_calls:
        components.append("model_calls")
    write_artifact_descriptor(root, kind="eval_run", components=components)
    return root


def promote_to_offline(
    directory: str | Path,
    *,
    eval_hook: Any,
    case: EvalCase | None = None,
    results: list[EvalResult] | None = None,
) -> Path:
    """Save a live eval as an offline fixture through the canonical writer."""
    if getattr(eval_hook, "context", None) is None:
        raise ValueError(
            "eval_hook has no captured context to promote; run the loop with this "
            "EvalHook attached before calling promote_to_offline()."
        )
    return save_eval_run(directory, eval_hook=eval_hook, case=case, results=results)


def _case_seed_targets(
    case: EvalCase, root: Path, *, files_key: str = "files"
) -> list[tuple[Path, Any]]:
    files = (getattr(case, "task", {}) or {}).get(files_key) or {}
    if not isinstance(files, dict):
        raise ValueError(
            f"case {getattr(case, 'id', '?')!r}: task[{files_key!r}] must be a "
            f"{{path: contents}} dict, got {type(files).__name__}"
        )
    return [
        (_contained_child(root, relative, label=f"case {case.id!r} seed path").resolve(), contents)
        for relative, contents in files.items()
    ]


def seed_case_workspace(
    case: EvalCase,
    directory: str | Path,
    *,
    files_key: str = "files",
) -> Path:
    """Materialise a case's seed files into a workspace directory."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    for target, contents in _case_seed_targets(case, root, files_key=files_key):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contents if isinstance(contents, str) else str(contents))
    return root


def load_eval_run(directory: str | Path) -> EvalRunRecord:
    """Read back one persisted eval-case run - trajectory + artifacts + scores."""
    root = Path(directory)
    read_artifact_descriptor(root, expected_kinds=("eval_run",))
    context = EvalContext.from_trajectory_dir(root)

    results: list[EvalResult] = []
    evals_path = _artifact_path(root, "evals.json")
    if evals_path.exists():
        try:
            raw = json.loads(evals_path.read_text())
        except (ValueError, OSError) as exc:
            raise ValueError(f"Invalid evals.json in {root}: {exc}") from exc
        if not isinstance(raw, list):
            raise ValueError(
                f"Invalid evals.json in {root}: expected list, got {type(raw).__name__}"
            )
        for index, item in enumerate(raw):
            if not isinstance(item, dict):
                raise ValueError(f"Invalid evals.json in {root}: result {index} must be an object")
            fields = {
                key: value for key, value in item.items() if key in EvalResult.__dataclass_fields__
            }
            try:
                results.append(EvalResult(**fields))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid evals.json in {root}: result {index}: {exc}") from exc

    collector_errors = [
        result.to_dict()
        for result in results
        if result.name.startswith("collector:") and result.label == "error"
    ]
    if collector_errors:
        context.metadata["eval_collector_errors"] = collector_errors

    case: EvalCase | None = None
    case_path = _artifact_path(root, "case.json")
    if case_path.exists():
        try:
            cd = json.loads(case_path.read_text())
        except (ValueError, OSError) as exc:
            raise ValueError(f"Invalid case.json in {root}: {exc}") from exc
        if not isinstance(cd, dict):
            raise ValueError(
                f"Invalid case.json in {root}: expected object, got {type(cd).__name__}"
            )
        case = EvalCase.from_dict(
            {key: value for key, value in cd.items() if key in EvalCase.__dataclass_fields__}
        )
        context_expected = context.task.get("expected")
        if case.expected and context_expected is not None and context_expected != case.expected:
            raise ValueError(f"Conflicting grader expectations in {root}")
        if case.expected and context_expected is None:
            context.task["expected"] = dict(case.expected)

    return EvalRunRecord(case=case, context=context, results=results, directory=root)
