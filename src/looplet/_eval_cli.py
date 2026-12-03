"""CLI runner for ``looplet eval`` (init, check, run, diff, cases, and saved traces)."""

from __future__ import annotations

import inspect
import json
import math
import shlex
import sys
import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from looplet.artifact_compat import (
    ARTIFACT_DESCRIPTOR,
    ARTIFACT_PENDING,
    read_artifact_descriptor,
)

if TYPE_CHECKING:
    from argparse import Namespace


def _init_eval_definitions(path: Path, *, python_test: bool = False) -> list[Path]:
    import looplet.evals as _evals  # noqa: PLC0415

    if path.exists() and not path.is_dir():
        raise ValueError(f"Eval directory is not a directory: {path}")
    sources = {
        "cases/hello.json": json.dumps(
            _evals.EvalCase(
                id="hello",
                task={"goal": "Write hello to result.txt in the project directory."},
                expected={"content": "hello"},
            ).to_dict(),
            indent=2,
        )
        + "\n",
        "eval_outcome.py": (
            '"""Check independently collected output against the case contract."""\n\n'
            "from pathlib import Path\n\n"
            "from looplet import eval_mark\n"
            "from looplet.cartridge.runtime_helpers import resolve_project_root\n\n\n"
            '@eval_mark("required")\n'
            "def eval_content(ctx):\n"
            '    return ctx.artifacts["content"] == ctx.expected["content"]\n'
            "\n\n"
            "def collect_content(state, runtime):\n"
            '    target = Path(resolve_project_root(runtime)) / "result.txt"\n'
            "    try:\n"
            '        content = target.read_text(encoding="utf-8").strip()\n'
            "    except FileNotFoundError:\n"
            "        content = None\n"
            '    return {"content": content}\n'
        ),
    }
    if python_test:
        existing_tests = sorted(path.glob("test_agent*.py"))
        if existing_tests:
            raise ValueError(f"Refusing to overwrite eval definition: {existing_tests[0]}")
        if (path / "cases").is_dir() and any(path.glob("eval_*.py")):
            sources = {}
        sources[f"test_agent_{uuid.uuid4().hex[:12]}.py"] = (
            '"""Run a Python agent and check its independently collected output."""\n\n'
            "import json\n"
            "from pathlib import Path\n\n"
            "import pytest\n\n"
            "from looplet import (\n"
            "    EvalHook,\n"
            "    MockLLMBackend,\n"
            "    load_evals,\n"
            "    minimal_preset,\n"
            "    pytest_param_cases,\n"
            "    seed_case_workspace,\n"
            "    tool,\n"
            ")\n\n\n"
            "@pytest.mark.parametrize(\n"
            '    "case", pytest_param_cases(load_evals(Path(__file__).parent).cases)\n'
            ")\n"
            "def test_agent(case, tmp_path):\n"
            "    definitions = load_evals(\n"
            '        Path(__file__).parent, runtime={"project_root": str(tmp_path)}\n'
            "    )\n"
            "    seed_case_workspace(case, tmp_path)\n\n"
            '    @tool(description="Write the result in the project directory.")\n'
            "    def write_result(content: str) -> dict:\n"
            '        (tmp_path / "result.txt").write_text(content, encoding="utf-8")\n'
            '        return {"written": True}\n\n'
            '    @tool(description="Finish the task.")\n'
            "    def done() -> dict:\n"
            "        return {}\n\n"
            "    grading = EvalHook(\n"
            "        evaluators=definitions.graders,\n"
            "        collectors=definitions.collectors,\n"
            "        expected=case.expected,\n"
            "    )\n"
            "    backend = MockLLMBackend([\n"
            '        json.dumps({"tool": "write_result", "args": {"content": "hello"}}),\n'
            '        json.dumps({"tool": "done", "args": {}}),\n'
            "    ])\n"
            "    task = {\n"
            '        key: value for key, value in case.task.items() if key not in {"files", "expected"}\n'
            "    }\n"
            "    with minimal_preset(tools=[write_result, done], max_steps=2, validate=True) as agent:\n"
            "        agent.hooks.append(grading)\n"
            "        result = agent.run_result(backend, task=task)\n"
            "    assert result.completed\n"
            "    grading.assessment().assert_passed()\n"
        )
    targets = {
        _evals._contained_child(path, relative, label="eval starter file"): content
        for relative, content in sources.items()
    }
    for target in targets:
        if target.exists() or target.is_symlink():
            raise ValueError(f"Refusing to overwrite eval definition: {target}")
        parent = target.parent
        while parent != path:
            if parent.exists() and not parent.is_dir():
                raise ValueError(f"Eval definition parent is not a directory: {parent}")
            parent = parent.parent
    for target, content in targets.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as stream:
            stream.write(content)
    return list(targets)


def _check_eval_definitions(path: Path) -> dict[str, Any]:
    import looplet.evals as _evals  # noqa: PLC0415

    errors: list[str] = []
    bundle = _evals.CartridgeEvals([], [], [])
    manifest: list[dict[str, Any]] = []
    try:
        bundle = _evals.load_evals(path)
        if not bundle.graders:
            errors.append("No graders selected")
        manifest = _evals._eval_grader_manifest(bundle.graders)
        if not all(isinstance(mark, str) for item in manifest for mark in item["marks"]):
            errors.append("Grader marks must be strings")
        if any(item["name"].startswith("collector:") for item in manifest):
            errors.append("Grader names cannot use the collector: namespace")
        for case in bundle.cases:
            if "expected" in case.task:
                errors.append(f"{case.id}: put grader data in the top-level expected field")
        with tempfile.TemporaryDirectory(prefix="eval-definition-check-") as workspace:
            for case in bundle.cases:
                _evals._case_seed_targets(case, Path(workspace))
        for role, functions in (("grader", bundle.graders), ("collector", bundle.collectors)):
            for function in functions:
                target = getattr(function, "func", function)
                name = target.__name__
                if inspect.iscoroutinefunction(function):
                    errors.append(f"{name}: async {role}s are not supported")
                signature = inspect.signature(function)
                arguments = (
                    (object(), object())
                    if role == "grader" and "llm" in signature.parameters
                    else (object(),)
                )
                try:
                    signature.bind(*arguments)
                except TypeError as exc:
                    errors.append(f"{name}: unsupported {role} signature: {exc}")
    except Exception as exc:  # noqa: BLE001
        errors.append(str(exc))
    return {
        "schema": "looplet.eval-definitions",
        "version": 1,
        "valid": not errors,
        "behavior_run": False,
        "grading_status": "not_graded",
        "path": str(path),
        "cases": [case.id for case in bundle.cases],
        "graders": manifest,
        "collectors": [
            getattr(function, "__name__", getattr(function, "func", function).__name__)
            for function in bundle.collectors
        ],
        "errors": errors,
    }


def _eval_definitions_cli(args: list[str]) -> int:
    import argparse

    action = args[0]
    parser = argparse.ArgumentParser(
        prog=f"looplet eval {action}",
        description=(
            "Create plain Python eval definitions without replacing existing files."
            if action == "init"
            else "Import trusted definitions and check their shape without running an agent."
        ),
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("evals"),
        help=(
            "Eval directory (default: evals)"
            if action == "init"
            else "Python file or eval directory (default: evals)"
        ),
    )
    if action == "init":
        parser.add_argument(
            "--python",
            dest="python_test",
            action="store_true",
            help="Add a runnable pytest example without replacing existing definitions or tests.",
        )
    else:
        parser.add_argument("--json", action="store_true", help="Emit one definition check report")
    parsed = parser.parse_args(args[1:])
    if action == "init":
        try:
            files = _init_eval_definitions(parsed.path, python_test=parsed.python_test)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        for path in files:
            print(f"created {path}")
        print(f"Check: looplet eval check {shlex.quote(str(parsed.path))}")
        if parsed.python_test:
            print("Install test dependency: python -m pip install pytest")
            print(f"Test: python -m pytest {shlex.quote(str(parsed.path))}")
        return 0

    from looplet.cli import execution_output  # noqa: PLC0415

    output = sys.stdout
    with execution_output(parsed.json):
        report = _check_eval_definitions(parsed.path)
    if parsed.json:
        print(json.dumps(report, indent=2), file=output)
    else:
        print(
            f"{'VALID' if report['valid'] else 'INVALID'} eval definitions: {parsed.path}; "
            "behavior not run"
        )
        print(
            f"  {len(report['cases'])} cases, {len(report['graders'])} graders, {len(report['collectors'])} collectors"
        )
        for error in report["errors"]:
            print(f"  - {error}")
    return 0 if report["valid"] else 1


def eval_cli(args: list[str] | None = None) -> int:
    """CLI entry point for running evals.

    Usage::

        looplet eval traces/                          # score all runs
        looplet eval traces/ --evals eval_agent.py    # specific eval file
        looplet eval traces/ --threshold 0.7          # fail if any score < 0.7
        looplet eval traces/ --include accuracy       # only accuracy evals
        looplet eval traces/ --exclude slow           # skip slow evals

        looplet eval run <cartridge>                  # run a cartridge's shipped evals
        looplet eval run <cartridge> --out runs/      # …and persist each run
        looplet eval run <cartridge> --judge          # …with LLM-as-judge graders

        looplet eval cases ls evals/cases/            # list cases
        looplet eval cases show evals/cases/foo.json  # full case dump

    Returns 0 if all evals pass threshold, 1 otherwise.
    """
    import argparse

    # Lightweight subcommand dispatch - keep the existing flat surface
    # working when the first arg isn't a recognized subcommand.
    raw = list(args) if args is not None else sys.argv[1:]
    if raw and raw[0] in {"init", "check"}:
        return _eval_definitions_cli(raw)
    if raw and raw[0] == "cases":
        return _cases_cli(raw[1:])
    if raw and raw[0] == "run":
        return _run_cartridge_cli(raw[1:])
    if raw and raw[0] == "diff":
        from looplet.eval_diff import eval_diff_cli

        return eval_diff_cli(raw[1:])

    parser = argparse.ArgumentParser(
        prog="looplet eval",
        description=(
            "Define, check, run, and diff evals.\n\n"
            "Start with `looplet eval init evals/`, then `looplet eval check evals/`.\n"
            "Run Python agents with `looplet eval run --factory my_agent:build "
            "--evals my_agent.py --cases cases/`.\n"
            "Compare saved eval runs with `looplet eval diff <before> <after>`.\n"
            "Pass a traces directory below to grade saved agent trajectories."
        ),
        epilog=(
            "subcommands:\n"
            "  init [path]              create a plain Python eval starter\n"
            "  check [path]             validate trusted eval definitions\n"
            "  run --factory REF       evaluate a Python factory with --evals and --cases\n"
            "  run <cartridge>          run a cartridge against its shipped eval cases\n"
            "  diff <before> <after>    compare two persisted eval runs (outcome diff)\n"
            "  cases ls <path>          list eval cases (one line per case)\n"
            "  cases show <path>        show a single case in full\n"
            "\n"
            "Run `looplet eval run -h` / `looplet eval diff -h` / `looplet eval cases -h` for their flags."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("traces", help="Directory containing trajectory dirs")
    parser.add_argument(
        "--evals", default=None, help="Eval file or directory (default: discover in cwd)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Fail if any scored result < threshold (default: 0.5)",
    )
    parser.add_argument(
        "--include", nargs="*", default=None, help="Only run evals with these marks"
    )
    parser.add_argument("--exclude", nargs="*", default=None, help="Skip evals with these marks")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show per-run details")
    parser.add_argument("--json", action="store_true", help="Emit one machine-readable assessment")
    parser.add_argument("--out", type=Path, help="Save a separate assessment to a new JSON file")
    parser.add_argument(
        "--assessment-version",
        "--summary-version",
        dest="summary_version",
        type=int,
        choices=(1, 2),
        default=2,
        help="Gate policy and JSON schema version (default: 2; use 1 for legacy behavior)",
    )

    parsed = parser.parse_args(args)
    if not math.isfinite(parsed.threshold) or not 0.0 <= parsed.threshold <= 1.0:
        print("error: --threshold must be finite and between 0 and 1")
        return 1

    from looplet.cli import execution_output  # noqa: PLC0415

    output = sys.stdout
    with execution_output(parsed.json):
        return _run_saved_evaluation(parsed, output=output)


def _run_saved_evaluation(parsed: Namespace, *, output: TextIO) -> int:
    """Rescore saved observations through the shared assessment policy."""
    import looplet.evals as _evals  # noqa: PLC0415

    # Discover evals
    eval_path = parsed.evals or "."
    try:
        evaluators = _evals.eval_discover(eval_path, strict=True)
    except RuntimeError as exc:
        print(f"error: {exc}")
        return 1
    if not evaluators:
        print(f"No eval_* functions found in {eval_path}")
        return 1

    # Discover trajectories
    traces_root = Path(parsed.traces)
    if not traces_root.is_dir():
        print(f"Traces directory not found: {traces_root}")
        return 1

    records: list[_evals.EvalRunRecord] = []
    names: list[str] = []
    load_failures: list[str] = []

    def is_saved_run(directory: Path) -> bool:
        return directory.is_dir() and any(
            (directory / marker).exists()
            for marker in ("trajectory.json", "evals.json", ARTIFACT_DESCRIPTOR, ARTIFACT_PENDING)
        )

    trace_dirs = (
        [traces_root]
        if is_saved_run(traces_root)
        else [directory for directory in sorted(traces_root.iterdir()) if is_saved_run(directory)]
    )
    for d in trace_dirs:
        try:
            descriptor = read_artifact_descriptor(d, expected_kinds=("eval_run", "provenance"))
            is_eval_run = (
                descriptor["kind"] == "eval_run"
                if descriptor is not None
                else (d / "evals.json").is_file()
            )
            records.append(
                _evals.load_eval_run(d)
                if is_eval_run
                else _evals.EvalRunRecord(None, _evals.EvalContext.from_trajectory_dir(d), [], d)
            )
            names.append(d.name)
        except Exception as e:  # noqa: BLE001
            failure = f"{d.name}: {e}"
            load_failures.append(failure)
            print(f"  ERROR {failure}")

    if not records:
        print(f"No trajectories found in {traces_root}")
        if parsed.out is None:
            return 1

    if not parsed.json:
        print(f"Found {len(evaluators)} evals, {len(records)} trajectories\n")

    selected_names = [
        fn.__name__ for fn in _evals._filter_evals(evaluators, parsed.include, parsed.exclude)
    ]
    records, manifest = _evals._rescore_eval_records(
        records,
        evaluators,
        include=parsed.include,
        exclude=parsed.exclude,
    )
    if not selected_names and not manifest:
        print("No evals selected after applying include/exclude filters")
        if not parsed.json and parsed.out is None:
            return 1

    assessment = _evals.EvalReport.from_records(
        records,
        grader_manifest=manifest,
        threshold=parsed.threshold,
        version=parsed.summary_version,
        integrity_failures=[f"trajectory load failed: {failure}" for failure in load_failures]
        + ([] if manifest else ["No graders selected"]),
    )
    report = assessment.to_dict()
    if parsed.out is not None:
        try:
            assessment.save(
                parsed.out, evidence={directory.name: directory for directory in trace_dirs}
            )
        except (OSError, ValueError) as error:
            print(f"error: could not save assessment to {parsed.out}: {error}", file=sys.stderr)
            return 1
    if parsed.json:
        print(json.dumps(report, indent=2), file=output)
        return 0 if assessment.passed else 1

    print("New assessment using current graders; capture-time grades are unchanged.", file=output)
    if parsed.out is not None:
        print(f"Assessment saved: {parsed.out}", file=output)
        print(f"Inspect: looplet inspect {shlex.quote(str(parsed.out))}", file=output)
    else:
        print("Not saved; use --out NEW_REPORT.json to retain this assessment.", file=output)
    table = _evals._eval_batch_table(records, selected_names)
    by_name: dict[str, list[dict[str, Any]]] = {}
    for case in report["cases"]:
        for result in case["results"]:
            by_name.setdefault(result["name"], []).append(result)
    for row in table:
        results = by_name[row["name"]]
        avg = row.get("avg_score")
        if avg is not None:
            marker = (
                "✗"
                if any(
                    _evals._eval_state_fails(item["state"], required=item["required"])
                    for item in results
                )
                else "✓"
            )
            print(
                f"  {marker} {row['name']:40s} avg={avg:.2f}  "
                f"min={row.get('min_score', 0):.2f}  "
                f"max={row.get('max_score', 0):.2f}  "
                f"({row['runs']} runs)"
            )
        else:
            print(f"  - {row['name']:40s} (no scores)")

        if parsed.verbose:
            for j, run in enumerate(row.get("per_run", [])):
                label = names[j] if j < len(names) else f"run_{j}"
                score = run.get("score", " - ")
                details = run.get("details", [])
                print(f"      {label}: {score}")
                for d in details[:3]:
                    print(f"        {d}")

    scored = [r for r in table if r.get("avg_score") is not None]
    if scored:
        overall = sum(r["avg_score"] for r in scored) / len(scored)
        print(f"\n  overall: {overall:.2f}")
    print(f"  threshold: {parsed.threshold:.2f}  → {'PASS' if assessment.passed else 'FAIL'}")

    if assessment.integrity_failures:
        print("\n  integrity failures:")
        for failure in assessment.integrity_failures:
            print(f"    - {failure}")
    failed_checks = [
        f"{case['id']}/{item['name']}: {item.get('label') or item['state']}"
        f"{': ' + item['explanation'] if item.get('explanation') else ''}"
        for case in report["cases"]
        for item in case["results"]
        if _evals._eval_state_fails(item["state"], required=item["required"])
    ]
    if failed_checks:
        print("\n  failed checks:")
        for failure in failed_checks:
            print(f"    - {failure}")

    if load_failures:
        print("\n  trajectory load failures:")
        for failure in load_failures:
            print(f"    - {failure}")

    return 0 if assessment.passed else 1


def _run_cartridge_cli(args: list[str]) -> int:
    """``looplet eval run <cartridge> [--out DIR] [--model M] ...``.

    Run a cartridge against its own shipped eval cases (seed → run →
    grade), printing a cases × graders matrix and optionally persisting
    each run for offline inspection.
    """
    import argparse

    from looplet.cli import add_backend_options, execution_output

    parser = argparse.ArgumentParser(
        prog="looplet eval run",
        description="Run a Python factory or cartridge against eval cases.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("cartridge", nargs="?", help="Cartridge directory (must contain evals/).")
    source.add_argument("--factory", help="Trusted module:factory returning a fresh AgentPreset.")
    parser.add_argument("--evals", help="Trusted Python eval file or directory for --factory.")
    parser.add_argument("--cases", help="Case JSON file or directory (default: <evals>/cases/).")
    persistence = parser.add_mutually_exclusive_group()
    persistence.add_argument(
        "--out",
        default=None,
        help="Save cases under <out>/<case_id>/ (default: a unique .looplet/evals/<cartridge>-<id>/ directory).",
    )
    persistence.add_argument(
        "--no-save",
        action="store_true",
        help="Run without saving eval evidence or captured model calls.",
    )
    add_backend_options(parser)
    parser.add_argument(
        "--scripted-response",
        action="append",
        help="Use one captured model response; repeat in call order.",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps per case.")
    parser.add_argument(
        "--no-capture",
        action="store_true",
        help="Persist grades/outcomes without agent model prompts/responses or captured-response replay.",
    )
    parser.add_argument(
        "--case", action="append", default=None, help="Run only this case id (repeatable)."
    )
    parser.add_argument(
        "--case-mark",
        action="append",
        default=None,
        help="Run cases matching any selected mark (repeatable; intersects with --case).",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Enable LLM-as-judge graders (those with an ``llm`` parameter). "
        "Reuses the agent backend unless --judge-model is given.",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Model for LLM-as-judge graders (implies --judge; else the agent model).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Fail (exit 1) if any scored grader is below this on any case (default: 0.5).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit one machine-readable eval report",
    )
    parser.add_argument(
        "--assessment-version",
        "--summary-version",
        dest="summary_version",
        type=int,
        choices=(1, 2),
        default=2,
        help="Gate policy and JSON schema version (default: 2; use 1 for legacy behavior)",
    )
    parsed = parser.parse_args(args)
    if not math.isfinite(parsed.threshold) or not 0.0 <= parsed.threshold <= 1.0:
        print("error: --threshold must be finite and between 0 and 1", file=sys.stderr)
        return 1
    if parsed.max_steps is not None and parsed.max_steps < 1:
        print("error: --max-steps must be positive", file=sys.stderr)
        return 1

    from looplet.cli.factory_commands import _factory_imports

    output = sys.stdout
    with execution_output(parsed.json), _factory_imports(parsed.factory):
        return _run_cartridge_evaluation(parsed, output=output)


def _run_cartridge_evaluation(parsed: Namespace, *, output: TextIO) -> int:
    import looplet.evals as _evals  # noqa: PLC0415
    from looplet.cli import build_cli_backend
    from looplet.cli.factory_commands import _build_factory_preset, _is_factory_reference

    factory_ref = parsed.factory
    cdir = Path(factory_ref if factory_ref is not None else parsed.cartridge)
    if factory_ref is not None and not _is_factory_reference(factory_ref):
        print("error: --factory must use module:factory syntax", file=sys.stderr)
        return 1
    if factory_ref is not None and parsed.evals is None:
        print("error: --factory requires --evals with trusted Python definitions", file=sys.stderr)
        return 1
    if factory_ref is None and (parsed.evals is not None or parsed.cases is not None):
        print(
            "error: --evals and --cases require --factory; cartridges supply evals/",
            file=sys.stderr,
        )
        return 1
    if factory_ref is None and (
        (cdir.is_file() and cdir.suffix == ".py")
        or (not (cdir / "cartridge.json").is_file() and (cdir / "cases").is_dir())
    ):
        print(
            "error: `eval run` expects a cartridge, not a standalone Python eval directory or file.\n"
            "For Python agents, use --factory module:factory --evals <path>, or run your pytest tests.\n"
            "Use `looplet eval check <path>` to validate definitions without running them.",
            file=sys.stderr,
        )
        return 1
    if factory_ref is None and not cdir.is_dir():
        print(f"error: cartridge not found: {cdir}", file=sys.stderr)
        return 1

    def load_definitions(case_runtime: dict[str, Any]) -> Any:
        definitions = _evals.load_evals(parsed.evals, runtime=case_runtime, strict=True)
        return _evals.CartridgeEvals(
            cases=(
                _evals.load_cases(parsed.cases) if parsed.cases is not None else definitions.cases
            ),
            graders=definitions.graders,
            collectors=definitions.collectors,
        )

    try:
        overview = (
            load_definitions({})
            if factory_ref is not None
            else _evals.load_cartridge_evals(cdir, strict=True)
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not overview.cases:
        case_source = (
            Path(parsed.cases)
            if parsed.cases is not None
            else Path(parsed.evals) / "cases"
            if parsed.evals is not None
            else cdir / _evals.CARTRIDGE_CASES_SUBPATH
        )
        print(f"error: no eval cases under {case_source}", file=sys.stderr)
        if factory_ref is not None:
            print(
                "Use --cases <JSON file or directory> with a standalone eval file.", file=sys.stderr
            )
        return 1
    if not overview.graders:
        definitions_source = parsed.evals if factory_ref is not None else cdir / "evals"
        print(f"error: no graders (evals/eval_*.py) under {definitions_source}", file=sys.stderr)
        return 1
    try:
        selected_cases = _evals._select_eval_cases(
            overview.cases, parsed.case, case_marks=parsed.case_mark
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    grader_manifest = _evals._eval_grader_manifest(overview.graders)

    try:
        if parsed.scripted_response:
            from looplet.testing import MockLLMBackend

            if any(not response.strip() for response in parsed.scripted_response):
                raise ValueError("--scripted-response must not be empty")
            llm = MockLLMBackend(responses=parsed.scripted_response)
        else:
            llm = build_cli_backend(model=parsed.model, base_url=parsed.base_url)
        judge_llm = None
        if parsed.judge_model:
            judge_llm = build_cli_backend(model=parsed.judge_model, base_url=parsed.base_url)
        elif parsed.judge:
            judge_llm = llm
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    output_dir = None
    if not parsed.no_save:
        output_dir = (
            Path(parsed.out)
            if parsed.out is not None
            else Path.cwd()
            / ".looplet"
            / "evals"
            / f"{cdir.name.removesuffix('.cartridge')}-{uuid.uuid4().hex[:12]}"
        )

    if not parsed.json:
        print(
            f"running {cdir.name}: {len(selected_cases)} case(s), "
            f"{len(overview.graders)} grader(s), {len(overview.collectors)} collector(s)"
            f"{'  [judge on]' if judge_llm is not None else ''}\n"
        )
    try:
        run_options: dict[str, Any] = dict(
            llm=llm,
            output_dir=output_dir,
            max_steps=parsed.max_steps,
            cases=parsed.case,
            case_marks=parsed.case_mark,
            judge_llm=judge_llm,
            capture=not parsed.no_capture,
        )
        if factory_ref is not None:
            records = _evals._run_case_evals(
                overview,
                load_definitions=load_definitions,
                build_preset=lambda case_runtime: _build_factory_preset(
                    factory_ref, Path(case_runtime["project_root"]), parsed.max_steps
                ),
                **run_options,
            )
        else:
            records = _evals.run_cartridge_evals(cdir, **run_options)
    except (ValueError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(
            f"error: eval workspace or evidence output failed: {exc}\n"
            "Choose a writable --out directory or use --no-save to disable evidence persistence.",
            file=sys.stderr,
        )
        return 1

    try:
        report = _evals.EvalReport.from_records(
            records,
            grader_manifest=grader_manifest,
            threshold=parsed.threshold,
            output_dir=str(output_dir) if output_dir is not None else None,
            version=parsed.summary_version,
        ).to_dict()
    finally:
        for record in records:
            record.cleanup()
    grader_names = [item["name"] for item in report["grader_manifest"]]
    if not parsed.json:
        rows = [["case", *grader_names]]
        for record in records:
            scores = {result.name: result for result in record.results}
            cells = [record.case.id if record.case is not None else "?"]
            for grader_name in grader_names:
                result = scores.get(grader_name)
                if result is None:
                    cells.append("-")
                elif result.score is not None:
                    cells.append(f"{result.score:.2f}")
                elif result.metrics:
                    cells.append(
                        "; ".join(
                            f"{metric_name}={metric_value:g}"
                            for metric_name, metric_value in result.metrics.items()
                        )
                    )
                else:
                    cells.append(result.label or "-")
            rows.append(cells)
        widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
        for row_number, row in enumerate(rows):
            print(" | ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)))
            if row_number == 0:
                print("-+-".join("-" * width for width in widths))

        required_names = {
            item["name"]
            for item in report["grader_manifest"]
            if "required" in item.get("marks", [])
        }
        printed_failure_details = False
        for record in records:
            for result in record.results:
                required = result.name in required_names
                state = _evals._eval_result_state(
                    result, required=required, threshold=parsed.threshold
                )
                if not _evals._eval_state_fails(state, required=required):
                    continue
                if not printed_failure_details:
                    print("\nfailure details:")
                    printed_failure_details = True
                case_id = record.case.id if record.case is not None else "?"
                print(f"  {case_id} / {result.name}: {state}")
                if result.explanation:
                    print(f"    {result.explanation}")
                for detail in result.details:
                    print(f"    {detail}")

    failed = not report["passed"]
    if parsed.json:
        print(json.dumps(report, indent=2), file=output)
    elif output_dir is not None:
        print(f"\npersisted {len(records)} run(s) under {output_dir}/")
        for record in records:
            print(f"Inspect: looplet inspect {shlex.quote(str(record.directory))}")
    else:
        print("\nevidence not saved (--no-save); model calls cannot be replayed")
    if report["integrity_failures"] and not parsed.json:
        print("\nintegrity failures:")
        for failure in report["integrity_failures"]:
            print(f"  - {failure}")
    if parsed.threshold > 0 and not parsed.json:
        print(f"threshold {parsed.threshold:.2f} → {'FAIL' if failed else 'PASS'}")
    return 1 if failed else 0


def _cases_cli(args: list[str]) -> int:
    """``looplet eval cases ls|show <path>`` - read-only case browser."""
    import argparse

    import looplet.evals as _evals  # noqa: PLC0415

    parser = argparse.ArgumentParser(
        prog="looplet eval cases",
        description="List or show eval cases.",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    p_ls = sub.add_parser("ls", help="List cases (one line per case).")
    p_ls.add_argument("path", help="Eval root, case directory, or case file.")
    p_ls.add_argument(
        "--case-mark",
        action="append",
        default=None,
        help="List cases matching any selected mark (repeatable).",
    )
    p_show = sub.add_parser("show", help="Show a case in full.")
    p_show.add_argument("path", help="Eval root, case directory, or case file.")
    p_show.add_argument(
        "case_id",
        nargs="?",
        default=None,
        help="Case id to show (required when path is a directory of multiple cases).",
    )

    parsed = parser.parse_args(args)

    try:
        cases = _evals.load_cases(parsed.path)
        if parsed.action == "ls" and parsed.case_mark is not None:
            cases = _evals._select_eval_cases(cases, None, case_marks=parsed.case_mark)
    except FileNotFoundError as e:
        print(str(e))
        return 1
    except ValueError as e:
        print(f"  error: {e}")
        return 1

    if not cases:
        print(f"No cases found in {parsed.path}")
        return 1

    if parsed.action == "ls":
        import textwrap

        for c in cases:
            marks = ",".join(c.marks) or "-"
            desc = textwrap.shorten(
                str(c.task.get("description") or c.task.get("goal") or c.notes or "").replace(
                    "\n", " "
                ),
                width=60,
                placeholder="...",
            )
            print(f"  {c.id:30s} [{marks:20s}] {desc}")
        print(f"\n  {len(cases)} case(s)")
        return 0

    # show
    by_id = {c.id: c for c in cases}
    if parsed.case_id is not None:
        selected = by_id.get(parsed.case_id)
        if selected is None:
            print(f"  no case with id {parsed.case_id!r} (have: {', '.join(by_id)})")
            return 1
    elif len(cases) == 1:
        selected = cases[0]
    else:
        print(f"  multiple cases found ({len(cases)}); pass a case_id")
        return 1

    print(json.dumps(selected.to_dict(), indent=2, sort_keys=True))
    return 0
