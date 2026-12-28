"""Trace, assessment, experiment, factory, and bundle inspection commands."""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
from pathlib import Path
from typing import Any, TextIO, cast

from looplet.artifact_compat import _artifact_path, read_artifact_descriptor
from looplet.cli import execution_output
from looplet.cli.bundle_commands import _render_blueprint

_TERMINAL_CONTROL_ESCAPES = {
    code: ascii(chr(code))[1:-1] for code in (*range(32), *range(127, 160)) if code not in (9, 10)
}


def _print_terminal(*values: object, file: TextIO | None = None) -> None:
    print(*(str(value).translate(_TERMINAL_CONTROL_ESCAPES) for value in values), file=file)


def _fmt_ms(ms: float | int | None) -> str:
    if ms is None:
        return "   -  "
    return f"{int(ms):>5}ms"


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _trace_shape_error(
    trajectory: dict[str, Any],
    calls: list[dict[str, Any]],
) -> str | None:
    for field in ("run_id", "termination_reason"):
        value = trajectory.get(field)
        if value is not None and not isinstance(value, str):
            return f"trajectory.{field} must be a string"
    for field in ("step_count", "llm_call_count"):
        value = trajectory.get(field)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            return f"trajectory.{field} must be a non-negative integer"
    steps = trajectory.get("steps", [])
    if not isinstance(steps, list):
        return "trajectory.steps must be an array"
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            return f"trajectory.steps[{index}] must be an object"
        for field in ("tool_call", "tool_result"):
            value = step.get(field)
            if value is not None and not isinstance(value, dict):
                return f"trajectory.steps[{index}].{field} must be an object"
        linked = step.get("llm_call_indices")
        if linked is not None and not isinstance(linked, list):
            return f"trajectory.steps[{index}].llm_call_indices must be an array"
        duration = step.get("duration_ms")
        if duration is not None and not _is_finite_number(duration):
            return f"trajectory.steps[{index}].duration_ms must be a finite number"
    failure_modes = trajectory.get("failure_modes")
    if failure_modes is not None and not isinstance(failure_modes, list):
        return "trajectory.failure_modes must be an array"
    spans = trajectory.get("spans")
    if spans is not None and not isinstance(spans, list):
        return "trajectory.spans must be an array"
    for index, call in enumerate(calls):
        for field in ("duration_ms", "prompt_chars", "response_chars"):
            value = call.get(field)
            if value is not None and not _is_finite_number(value):
                return f"manifest[{index}].{field} must be a finite number"
    return None


def _render_show(trace_dir: Path, *, json_output: bool = False) -> int:
    if not trace_dir.exists():
        _print_terminal(f"error: {trace_dir} does not exist", file=sys.stderr)
        return 1
    try:
        descriptor = read_artifact_descriptor(
            trace_dir,
            expected_kinds=("eval_run", "provenance"),
        )
        declared = set(descriptor["components"]) if descriptor is not None else None
        traj_path = (
            _artifact_path(trace_dir, "trajectory.json")
            if declared is None or "trajectory" in declared
            else None
        )
        manifest_path = (
            _artifact_path(trace_dir, "manifest.jsonl")
            if declared is None or "model_calls" in declared
            else None
        )
    except ValueError as exc:
        _print_terminal(f"error: {exc}", file=sys.stderr)
        return 1

    traj: dict[str, Any] = {}
    if traj_path is not None and traj_path.exists():
        try:
            parsed_traj = json.loads(traj_path.read_text(encoding="utf-8"))
        except Exception as exc:
            _print_terminal(f"error: could not parse {traj_path}: {exc}", file=sys.stderr)
            return 1
        if not isinstance(parsed_traj, dict):
            _print_terminal(f"error: expected a JSON object in {traj_path}", file=sys.stderr)
            return 1
        traj = parsed_traj

    calls: list[dict[str, Any]] = []
    if manifest_path is not None and manifest_path.exists():
        try:
            manifest_lines = manifest_path.read_text(encoding="utf-8").splitlines()
        except Exception as exc:
            _print_terminal(f"error: could not read {manifest_path}: {exc}", file=sys.stderr)
            return 1
        for line_number, line in enumerate(manifest_lines, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                call = json.loads(line)
            except Exception as exc:
                _print_terminal(
                    f"error: could not parse {manifest_path} line {line_number}: {exc}",
                    file=sys.stderr,
                )
                return 1
            if not isinstance(call, dict):
                _print_terminal(
                    f"error: expected a JSON object in {manifest_path} line {line_number}",
                    file=sys.stderr,
                )
                return 1
            calls.append(call)

    if not traj and not calls:
        trace_jsonl_path = _artifact_path(trace_dir, "trace.jsonl")
        if trace_jsonl_path.is_file():
            try:
                from looplet.provenance import load_trajectory

                traj = load_trajectory(trace_dir, rehydrate=True)
                calls = list(traj.get("llm_calls") or [])
            except Exception as exc:
                _print_terminal(
                    f"error: could not parse {trace_jsonl_path}: {exc}", file=sys.stderr
                )
                return 1
        else:
            _print_terminal(
                f"error: {trace_dir} contains no trajectory.json or "
                "manifest.jsonl - not a trace directory",
                file=sys.stderr,
            )
            return 1

    shape_error = _trace_shape_error(traj, calls)
    if shape_error is not None:
        _print_terminal(f"error: invalid trace shape: {shape_error}", file=sys.stderr)
        return 1

    eval_record = None
    saved_evals = None
    try:
        if (descriptor is not None and descriptor["kind"] == "eval_run") or (
            descriptor is None
            and any(
                _artifact_path(trace_dir, name).exists()
                for name in ("evals.json", "artifacts.json")
            )
        ):
            from looplet.evals import load_eval_run

            eval_record = load_eval_run(trace_dir)
            evals_path = _artifact_path(trace_dir, "evals.json")
            saved_evals = (
                json.loads(evals_path.read_text(encoding="utf-8")) if evals_path.exists() else []
            )
    except Exception as exc:
        _print_terminal(
            f"error: could not read saved eval evidence in {trace_dir}: {exc}", file=sys.stderr
        )
        return 1

    if json_output:
        payload = {"trajectory": traj or None, "manifest": calls}
        if eval_record is not None:
            payload["evals"] = saved_evals
            payload["artifacts"] = eval_record.context.artifacts
        print(json.dumps(payload, indent=2))
        return 0

    run_id = traj.get("run_id") or trace_dir.name
    term = traj.get("termination_reason", "?")
    term_glyph = {"done": "✓", "error": "✗"}.get(term, "·")
    step_count = traj.get("step_count", len(traj.get("steps", [])))
    llm_count = traj.get("llm_call_count", len(calls))
    total_ms = 0.0
    started_at = traj.get("started_at")
    finished_at = traj.get("finished_at") or traj.get("ended_at")
    if (
        isinstance(started_at, (int, float))
        and isinstance(finished_at, (int, float))
        and finished_at >= started_at
    ):
        total_ms = (finished_at - started_at) * 1000.0
    else:
        steps = traj.get("steps", [])
        spans: list[tuple[float, float]] = []
        for s in steps:
            ts = s.get("timestamp")
            dur = s.get("duration_ms")
            if isinstance(ts, (int, float)) and isinstance(dur, (int, float)) and dur >= 0:
                spans.append((float(ts), float(ts) + float(dur) / 1000.0))
        if spans:
            total_ms = (max(end for _, end in spans) - min(start for start, _ in spans)) * 1000.0
        else:
            total_ms = sum(s.get("duration_ms") or 0 for s in steps)
    if total_ms == 0 and calls:
        total_ms = sum(c.get("duration_ms") or 0 for c in calls)

    _print_terminal(
        f"{run_id}  {term_glyph} {term}  "
        f"{step_count} steps  {llm_count} LLM calls  {int(total_ms)}ms"
    )
    print()

    for s in traj.get("steps", []):
        num = s.get("step_num", "?")
        tc = s.get("tool_call", {}) or {}
        tr = s.get("tool_result", {}) or {}
        tool = tc.get("tool") or tc.get("action") or "?"
        args = s.get("args_summary") or tr.get("args") or ""
        err = tr.get("error") or s.get("error")
        ok = "✗" if err else "✓"
        data = tr.get("data")
        if err:
            tail = f"ERROR: {str(err)[:40]}"
        elif isinstance(data, list):
            tail = f"{len(data)} items"
        elif isinstance(data, dict):
            tail = f"{tr.get('total_items') or len(data)} keys"
        elif data is None:
            tail = ""
        else:
            snippet = str(data)
            tail = snippet if len(snippet) <= 30 else snippet[:27] + "..."
        dur = _fmt_ms(s.get("duration_ms"))
        linked = s.get("llm_call_indices") or []
        link_str = f"call {linked[0]}" if linked else ""
        _print_terminal(
            f"#{num}  {ok} {tool}({str(args)[:30]:<30}) → {tail:<20} [{dur}] {link_str}"
        )

    if calls:
        total_prompt = sum(c.get("prompt_chars") or 0 for c in calls)
        total_resp = sum(c.get("response_chars") or 0 for c in calls)
        total_blocks = sum(c.get("response_blocks") or 0 for c in calls)
        errors = sum(1 for c in calls if c.get("error"))
        print()
        if total_resp == 0 and total_blocks > 0:
            print(
                f"LLM: {len(calls)} calls, "
                f"{total_prompt:,} in chars / {total_blocks} out blocks, "
                f"{errors} errors"
            )
        else:
            print(
                f"LLM: {len(calls)} calls, "
                f"{total_prompt:,} in / {total_resp:,} out chars, "
                f"{errors} errors"
            )

    modes = traj.get("failure_modes") or []
    if modes:
        print()
        for fm in modes:
            _print_terminal(f"!! {fm}")

    if term == "done" and traj.get("steps"):
        terminal_step = traj["steps"][-1]
        terminal_result = terminal_step.get("tool_result") or {}
        final_output = terminal_result.get("data")
        rejected = isinstance(final_output, dict) and final_output.get("rejected")
        if (
            final_output is not None
            and not terminal_step.get("error")
            and not terminal_result.get("error")
            and not rejected
        ):
            print("\nresult:")
            _print_terminal(
                final_output
                if isinstance(final_output, str)
                else json.dumps(final_output, indent=2)
            )

    if eval_record is not None:
        print("\nsaved evals: (capture-time; current graders not rerun)")
        for result in eval_record.results:
            _print_terminal(f"  {result.pretty()}")
        if not eval_record.results:
            print("  (none)")
        print("\nartifacts:")
        print(json.dumps(eval_record.context.artifacts, indent=2))
        print(
            "\nCompletion is separate from correctness. Apply your gate threshold to these saved scores."
        )

    return 0


def _render_factory_inspect(
    reference: str,
    *,
    json_output: bool,
    mode: str,
    workspace: Path | None,
    max_steps: int,
) -> int:
    report: dict[str, Any] = {
        "factory": reference,
        "mode": "declaration-only",
        "runtime_validated": False,
    }
    if mode == "runtime":
        from looplet.blueprints import SourceBlueprint, blueprint_from_preset  # noqa: PLC0415
        from looplet.cli.factory_commands import (  # noqa: PLC0415
            _build_factory_preset,
            _factory_imports,
        )

        with execution_output(json_output):
            try:
                root = (workspace or Path.cwd()).resolve()
                if not root.is_dir():
                    raise ValueError("runtime inspection requires an existing --workspace")
                if max_steps < 1:
                    raise ValueError("--max-steps must be positive")
                with (
                    _factory_imports(reference),
                    _build_factory_preset(reference, root, max_steps) as preset,
                ):
                    report.update(
                        blueprint_from_preset(
                            preset,
                            name=reference,
                            source=SourceBlueprint(kind="python-factory", entrypoint=reference),
                        ).to_dict(),
                        mode="runtime",
                        runtime_validated=True,
                    )
            except Exception as exc:  # noqa: BLE001
                print(f"error: could not inspect Python factory {reference!r}", file=sys.stderr)
                print(f"  - {type(exc).__name__}: {exc}", file=sys.stderr)
                return 1
    if json_output:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"Python factory: {reference}")
        if report["runtime_validated"]:
            print("  runtime wiring validated; behavior has not been graded")
            print("  tools: " + (", ".join(tool["name"] for tool in report["tools"]) or "(none)"))
            print(f"  completion tool: {report['config']['done_tool']}")
            print(f"  step limit: {report['config']['max_steps']}")
            protocol = "native" if report["config"]["use_native_tools"] else "JSON-text"
            print(f"  tool protocol: {protocol}")
            print(f"  hooks: {len(report['hooks'])}")
            arguments = [
                "looplet",
                "inspect",
                reference,
                "--mode",
                "runtime",
                "--json",
                "--max-steps",
                str(max_steps),
            ]
            if workspace is not None:
                arguments.extend(["--workspace", str(workspace)])
            print(f"  full blueprint: {shlex.join(arguments)}")
        else:
            print("  declaration-only; executable wiring has not been validated")
            print(f"  check wiring: looplet inspect {reference} --mode runtime")
    return 0


def _render_eval_assessment(report_path: Path, *, json_output: bool) -> int:
    try:
        report = json.loads(
            _artifact_path(report_path.parent, report_path.name).read_text(encoding="utf-8")
        )
        if not isinstance(report, dict) or report.get("schema") != "looplet.eval-assessment":
            raise ValueError("expected a looplet.eval-assessment object")
        if type(report.get("version")) is not int or report["version"] != 1:
            raise ValueError("unsupported saved assessment version")
        if not isinstance(report.get("assessed_at"), str):
            raise ValueError("assessed_at must be a timestamp string")
        assessment = report.get("assessment")
        if not isinstance(assessment, dict) or assessment.get("schema") != "looplet.eval-summary":
            raise ValueError("assessment must contain a looplet.eval-summary")
        if type(assessment.get("version")) is not int or assessment["version"] not in (1, 2):
            raise ValueError("unsupported summary version")
        if not isinstance(assessment.get("passed"), bool) or assessment.get("state") != (
            "pass" if assessment["passed"] else "fail"
        ):
            raise ValueError("assessment requires consistent passed and state fields")
        threshold = assessment.get("threshold")
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError("threshold must be finite and between 0 and 1")
        cases = assessment.get("cases")
        if not isinstance(cases, list) or any(
            not isinstance(case, dict)
            or not isinstance(case.get("id"), str)
            or not isinstance(case.get("results"), list)
            or any(
                not isinstance(result, dict)
                or not isinstance(result.get("name"), str)
                or not isinstance(result.get("state"), str)
                for result in case["results"]
            )
            for case in cases
        ):
            raise ValueError("cases must contain named grader results")
        failures = assessment.get("integrity_failures")
        if not isinstance(failures, list) or any(not isinstance(error, str) for error in failures):
            raise ValueError("integrity_failures must contain strings")
        evidence = report.get("evidence")
        if not isinstance(evidence, dict) or any(
            not isinstance(name, str) or not isinstance(trace, str) or not trace
            for name, trace in evidence.items()
        ):
            raise ValueError("evidence must map names to trace paths")
    except (OSError, ValueError) as error:
        _print_terminal(f"error: invalid saved assessment {report_path}: {error}", file=sys.stderr)
        return 1
    if json_output:
        print(json.dumps(report, indent=2))
        return 0
    _print_terminal(f"Saved assessment: {report_path}")
    _print_terminal(f"  assessed at: {report['assessed_at']}")
    print(
        f"  {'passed' if assessment['passed'] else 'failed'}; threshold: {assessment.get('threshold')}"
    )
    print("  Separate from capture-time grades; inspection does not rerun graders.")
    for case in cases:
        _print_terminal(f"\n  {case['id']}:")
        for result in case["results"]:
            details = []
            if result.get("score") is not None:
                details.append(f"score={result['score']}")
            if result.get("label"):
                details.append(f"label={result['label']}")
            suffix = f" ({', '.join(details)})" if details else ""
            _print_terminal(f"    {result['name']}: {result['state']}{suffix}")
            if result.get("explanation"):
                _print_terminal(f"      {result['explanation']}")
    for error in failures:
        _print_terminal(f"  integrity failure: {error}")
    for name, trace in evidence.items():
        trace_dir = report_path.parent / trace
        if trace_dir.is_dir():
            _print_terminal(f"  {name}: looplet inspect {shlex.quote(str(trace_dir))}")
        else:
            _print_terminal(f"  {name}: missing trace: {trace_dir}")
    return 0


def _read_experiment_report(
    report_path: Path,
    *,
    root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, str] | None]:
    stage_names: tuple[str, ...] = ("capture", "rescore", "replay")
    root = report_path.parent if root is None else root
    report_file = _artifact_path(root, report_path.relative_to(root).as_posix())
    report = json.loads(report_file.read_text(encoding="utf-8"))
    if isinstance(report, dict) and report.get("schema") == "looplet.eval-assessment":
        return report, None
    if not isinstance(report, dict) or not isinstance(report.get("passed"), bool):
        raise ValueError("expected an experiment object with a boolean passed field")
    for key in ("capture_dir", "replay_dir"):
        if key not in report or (report[key] is not None and not isinstance(report[key], str)):
            raise ValueError(f"{key} must be a trace path or null")
    stages = report.get("stages")
    if stages is None:
        stages = dict.fromkeys(stage_names, "passed" if report["passed"] else "unknown")
    elif not isinstance(stages, dict) or any(
        stages.get(name) not in ("passed", "failed", "not_run") for name in stage_names
    ):
        raise ValueError("stages must give capture, rescore and replay status")
    return report, cast(dict[str, str], stages)


def _render_experiment(report_path: Path, *, json_output: bool) -> int:
    try:
        report, stages = _read_experiment_report(report_path)
    except (OSError, ValueError) as error:
        _print_terminal(f"error: invalid experiment report {report_path}: {error}", file=sys.stderr)
        return 1
    if stages is None:
        return _render_eval_assessment(report_path, json_output=json_output)
    if json_output:
        print(json.dumps(report, indent=2))
        return 0
    _print_terminal(f"Experiment: {report_path.parent}")
    _print_terminal(
        f"  {'passed' if report['passed'] else 'failed'}; stage: {report.get('stage', 'unknown')}"
    )
    for name in ("capture", "rescore", "replay"):
        print(f"  {name}: {stages[name]}")
        trace = report.get(f"{name}_dir")
        if trace:
            trace_dir = Path(trace)
            if not trace_dir.is_absolute():
                trace_dir = report_path.parent / trace_dir
            elif trace_dir.name == name and (report_path.parent / name).is_dir():
                trace_dir = report_path.parent / name
            if trace_dir.is_dir():
                _print_terminal(f"    inspect: looplet inspect {shlex.quote(str(trace_dir))}")
            else:
                _print_terminal(f"    missing trace: {trace_dir}")
    if report.get("error"):
        _print_terminal(f"\nfailure: {report['error']}")
    return 0


def _render_experiment_history(path: Path, *, json_output: bool) -> int | None:
    try:
        children = sorted(
            child
            for child in path.iterdir()
            if child.is_dir() and (child / "experiment.json").is_file()
        )
    except OSError as error:
        _print_terminal(
            f"error: could not list experiment history {path}: {error}", file=sys.stderr
        )
        return 1
    if not children:
        return None
    experiments: list[dict[str, Any]] = []
    for child in children:
        entry = {
            "id": child.name,
            "experiment_dir": child.name,
            "passed": None,
            "stage": "unknown",
            "stages": None,
            "error": None,
        }
        try:
            report, stages = _read_experiment_report(child / "experiment.json", root=path)
            if stages is None:
                raise ValueError("expected an experiment report, not a saved assessment")
            entry.update(
                passed=report["passed"], stage=report.get("stage", "unknown"), stages=stages
            )
        except (OSError, ValueError) as error:
            entry["error"] = str(error)
        experiments.append(entry)
    report = {
        "schema": "looplet.experiment-history",
        "version": 1,
        "kind": "experiment_history",
        "experiments": experiments,
    }
    if json_output:
        print(json.dumps(report, indent=2))
    else:
        _print_terminal(f"Saved experiment history: {path}")
        print("  Read-only summaries; inspection does not rerun agents, tools, or graders.")
        for entry in experiments:
            status = (
                "unreadable"
                if entry["error"] is not None
                else ("passed" if entry["passed"] else "failed")
            )
            _print_terminal(f"\n  {entry['id']}: {status}; stage: {entry['stage']}")
            if entry["error"] is not None:
                _print_terminal(f"    error: {entry['error']}")
            _print_terminal(
                f"    inspect: looplet inspect {shlex.quote(str(path / entry['experiment_dir']))}"
            )
    return 1 if any(entry["error"] is not None for entry in experiments) else 0


def _render_eval_suite(path: Path, *, json_output: bool) -> int | None:
    from looplet.evals import load_eval_run  # noqa: PLC0415

    try:
        children = sorted(
            child
            for child in path.iterdir()
            if child.is_dir()
            and any((child / name).is_file() for name in ("evals.json", ".artifact.json.pending"))
        )
    except OSError as error:
        print(f"error: could not list saved eval suite {path}: {error}", file=sys.stderr)
        return 1
    if not children:
        return None
    cases: list[dict[str, Any]] = []
    for child in children:
        case = {"id": child.name, "trace_dir": child.name, "results": [], "error": None}
        try:
            saved = load_eval_run(child)
            case.update(
                id=saved.case.id if saved.case is not None else child.name,
                completed=saved.context.completed,
                stop_reason=saved.context.stop_reason,
                results=[result.to_dict() for result in saved.results],
            )
        except (OSError, ValueError) as error:
            case["error"] = str(error)
        cases.append(case)
    report = {
        "schema": "looplet.eval-suite",
        "version": 1,
        "kind": "eval_suite",
        "grading_source": "saved",
        "cases": cases,
    }
    if json_output:
        print(json.dumps(report, indent=2))
    else:
        print(f"Saved eval suite: {path}")
        print("  Capture-time grades; inspection does not run graders or apply a new threshold.")
        for case in cases:
            print(f"\n  {case['id']}:")
            if case["error"] is not None:
                print(f"    error: {case['error']}")
            else:
                print(f"    completed: {case['completed']}; stop reason: {case['stop_reason']}")
                for result in case["results"]:
                    print(f"    {result['name']}: score={result['score']} {result['label']}")
            print(f"    inspect: looplet inspect {shlex.quote(str(path / case['trace_dir']))}")
    return 1 if any(case["error"] is not None for case in cases) else 0


def _render_inspect(
    path: Path,
    *,
    json_output: bool,
    mode: str = "declaration",
    workspace: Path | None = None,
    max_steps: int = 20,
    include_sensitive: bool = False,
) -> int:
    from looplet.cli.factory_commands import _is_factory_reference  # noqa: PLC0415

    reference = str(path)
    if _is_factory_reference(reference):
        return _render_factory_inspect(
            reference,
            json_output=json_output,
            mode=mode,
            workspace=workspace,
            max_steps=max_steps,
        )
    if path.suffix == ".py" and path.is_file():
        print(
            "error: inspect Python agents as module:factory, "
            "for example: looplet inspect my_agent:build --mode runtime",
            file=sys.stderr,
        )
        return 1
    if path.name == "looplet.toml" and path.is_file():
        import tomllib  # noqa: PLC0415

        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            print(f"error: invalid looplet.toml at {path}: {exc}", file=sys.stderr)
            return 1
        raw_agent = data.get("agent")
        agent_cfg: dict[str, Any] = raw_agent if isinstance(raw_agent, dict) else {}
        drift: list[dict[str, Any]] = []
        derived_from: str | None = None
        src_rel = agent_cfg.get("source")
        if isinstance(src_rel, str) and src_rel.strip():
            nested_manifest = path.parent / src_rel / "cartridge.json"
            if nested_manifest.is_file():
                try:
                    nested = json.loads(nested_manifest.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    drift.append({"field": "cartridge.json", "error": str(exc)})
                else:
                    if isinstance(nested, dict):
                        derived_from = str(nested_manifest)
                        for field in ("name", "version", "description"):
                            tv = agent_cfg.get(field)
                            jv = nested.get(field)
                            if tv is None and jv is not None:
                                agent_cfg[field] = jv
                            elif (
                                field in {"name", "version"}
                                and tv is not None
                                and jv is not None
                                and tv != jv
                            ):
                                drift.append({"field": field, "toml": tv, "cartridge_json": jv})
                        if agent_cfg:
                            data["agent"] = agent_cfg
                        hooks_dir = path.parent / src_rel / "hooks"
                        req_hooks = agent_cfg.get("required_hooks")
                        if hooks_dir.is_dir() and isinstance(req_hooks, list):
                            actual_hooks = sorted(p.name for p in hooks_dir.iterdir() if p.is_dir())
                            if sorted(str(h) for h in req_hooks) != actual_hooks:
                                drift.append(
                                    {
                                        "field": "hooks",
                                        "toml": sorted(str(h) for h in req_hooks),
                                        "cartridge_dir": actual_hooks,
                                    }
                                )
        if json_output:
            print(
                json.dumps(
                    {
                        "manifest": str(path),
                        "format": "looplet.toml",
                        "identity_source": derived_from or str(path),
                        "data": data,
                        "drift": drift,
                    },
                    indent=2,
                )
            )
        else:
            name = agent_cfg.get("name", data.get("name", path.parent.name))
            version = agent_cfg.get("version", data.get("version", "0.0.0"))
            print(f"{name} v{version} (looplet.toml)")
            for field in (
                "model",
                "wire_api",
                "reasoning_effort",
                "source",
                "timeout_s",
                "max_steps",
                "max_model_calls",
            ):
                if agent_cfg.get(field) is not None:
                    print(f"  {field}: {agent_cfg[field]}")
            req_tools = agent_cfg.get("required_tools")
            if isinstance(req_tools, list) and req_tools:
                print(f"  tools ({len(req_tools)}): {', '.join(str(t) for t in req_tools)}")
            req_hooks = agent_cfg.get("required_hooks")
            if isinstance(req_hooks, list) and req_hooks:
                print(f"  hooks ({len(req_hooks)}): {', '.join(str(h) for h in req_hooks)}")
            endpoints = data.get("endpoints")
            if isinstance(endpoints, dict) and endpoints:
                print(f"  endpoints ({len(endpoints)}):")
                for ep_name, ep in endpoints.items():
                    if isinstance(ep, dict):
                        bits = [
                            f"{k}={ep[k]}"
                            for k in ("model", "wire_api", "reasoning_effort", "base_url")
                            if ep.get(k) is not None
                        ]
                        print(f"    - {ep_name}: {', '.join(bits)}")
            policy = data.get("policy")
            if isinstance(policy, dict) and policy:
                eff = policy.get("default_effect", "?")
                rules = policy.get("rules")
                rc = len(rules) if isinstance(rules, list) else 0
                print(f"  policy: default_effect={eff} ({rc} rules)")
            if drift:
                print(f"  drift ({len(drift)}):")
                for item in drift:
                    print(f"    ! {item}")
        return 0
    if path.name in {"cartridge.json", "workspace.json"}:
        path = path.parent
    if (path / "cartridge.json").is_file():
        from looplet.cli.spec_commands import cmd_describe  # noqa: PLC0415

        return cmd_describe(
            argparse.Namespace(
                cartridge=path,
                json=json_output,
                instantiate=mode == "runtime",
                include_sensitive=include_sensitive,
            )
        )
    if (path / "SKILL.md").is_file() or path.name == "SKILL.md":
        if mode == "runtime":
            return _render_blueprint(
                bundle_path=path,
                workspace=workspace or Path.cwd(),
                max_steps=max_steps,
                instantiate=True,
                report_mode=mode,
            )
        from looplet.bundles import discover_skill_bundles  # noqa: PLC0415

        try:
            skill_file = path if path.name == "SKILL.md" else path / "SKILL.md"
            cards = discover_skill_bundles(skill_file, include_invalid=True)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if not cards:
            print(f"error: no skill bundle found at {path}", file=sys.stderr)
            return 1
        card = cards[0]
        if json_output:
            print(
                json.dumps(
                    {**card.to_dict(), "mode": "declaration-only", "runtime_validated": False},
                    indent=2,
                )
            )
        else:
            print(f"{card.name}\t{'ok' if card.ok else 'invalid'}\t{card.description}")
            print("  declaration-only; executable wiring has not been validated")
            for error in card.errors:
                print(f"  - {error}")
        return 0 if card.ok else 1
    if mode == "runtime":
        print("error: runtime inspection requires a cartridge or bundle", file=sys.stderr)
        return 1
    if path.is_file() and path.name != "experiment.json":
        return _render_eval_assessment(path, json_output=json_output)
    report_path = (
        path if path.is_file() and path.name == "experiment.json" else path / "experiment.json"
    )
    if report_path.is_file() and not any(
        (path / name).is_file() for name in ("trajectory.json", "manifest.jsonl")
    ):
        return _render_experiment(report_path, json_output=json_output)
    if path.is_dir() and not any(
        (path / name).is_file() for name in ("trajectory.json", "manifest.jsonl")
    ):
        suite_status = _render_eval_suite(path, json_output=json_output)
        if suite_status is not None:
            return suite_status
        history_status = _render_experiment_history(path, json_output=json_output)
        if history_status is not None:
            return history_status
    return _render_show(path, json_output=json_output)
