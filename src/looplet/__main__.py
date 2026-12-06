"""``python -m looplet`` - CLI entry point.

Subcommands:
    show <trace-dir>              One-page summary of a captured trace directory.
    replay <trace-dir>            Replay captured responses with a trusted cartridge.
    doctor                        Check local looplet/backend configuration.
    run <bundle> <task>           Run a runnable skill bundle.
    blueprint <bundle>            Print a bundle blueprint as JSON.
    export-code <bundle> <file>   Export a bundle as Python wrapper code.
    package <factory> <dir>       Package an importable factory as a bundle.
    wrap-claude-skill <src> <dir> Wrap a Claude Skill as a looplet bundle.
    list-bundles <roots...>       List runnable bundles under one or more roots.
    eval <args...>                Run evals or browse cases (see `looplet eval -h`).
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from looplet import __version__
from looplet.cli import add_run_options
from looplet.cli.bundle_commands import (  # noqa: F401
    _render_blueprint,
    _render_export_code,
    _render_list_bundles,
    _render_package,
    _render_run,
    _render_wrap_claude_skill,
    _run_bundle,
)
from looplet.cli.doctor_commands import (  # noqa: F401
    _build_check,
    _doctor_checks,
    _endpoint_check,
    _render_doctor,
    _status_line,
)
from looplet.cli.inspect_commands import (  # noqa: F401
    _fmt_ms,
    _is_finite_number,
    _print_terminal,
    _read_experiment_report,
    _render_eval_assessment,
    _render_eval_suite,
    _render_experiment,
    _render_experiment_history,
    _render_factory_inspect,
    _render_inspect,
    _render_show,
    _trace_shape_error,
)


def main(argv: list[str] | None = None) -> int:
    # Short-circuit "eval" to its own CLI so flags like --help/-h reach
    # the eval parser instead of being captured by the top-level parser.
    # argparse.REMAINDER on a subparser does not protect option-like
    # tokens from the parent parser, so we route eval before parsing.
    raw = list(argv) if argv is not None else sys.argv[1:]
    if raw and raw[0] == "eval":
        from looplet.evals import eval_cli  # noqa: PLC0415

        return eval_cli(raw[1:])

    parser = argparse.ArgumentParser(
        prog="python -m looplet",
        description="Looplet - build, run, inspect, and test Python agents.",
    )
    version = f"looplet {__version__}"
    if "--version" in raw:
        version += f" ({_build_check(Path(__file__).parent)['detail']})"
    parser.add_argument("--version", action="version", version=version)
    parser.add_argument(
        "--help-all", action="help", help="Show advanced commands and compatibility aliases"
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    if raw in (["--help"], ["-h"]):
        print(parser.format_usage().rstrip())
        print(f"\n{parser.description}\n\nWorkflow:")
        print("  Start here: python -m looplet.examples.quickstart")
        print("  Python: run your agent with `python your_agent.py`; packaging is optional.\n")
        print("  Shell: run a Python module:factory; eval and replay also accept --factory.\n")
        for command, description in (
            ("new", "Create an agent cartridge"),
            ("run", "Run a Python factory, cartridge, or skill bundle"),
            ("inspect", "Inspect declarations, live wiring, or captured traces"),
            ("eval", "Test agent behavior against cases"),
            ("replay", "Replay captured responses in a fresh workspace"),
        ):
            print(f"  {command:10s} {description}")
        print("\nSkill bundles are advanced packaging, not a Quickstart requirement.")
        print("\nUse COMMAND --help for options; --help-all lists every command and alias.")
        parser.exit()

    inspect = sub.add_parser(
        "inspect", help="Inspect declarations or trace evidence; explicitly opt in to live wiring"
    )
    inspect.add_argument(
        "path", type=Path, help="Python module:factory, cartridge, bundle, or trace"
    )
    inspect.add_argument("--json", action="store_true", help="Emit machine-readable inspection")
    inspect.add_argument(
        "--mode",
        choices=["declaration", "runtime"],
        default="declaration",
        help="Declaration mode never imports authored code; runtime mode builds and closes it",
    )
    inspect.add_argument("--workspace", type=Path, help="Existing workspace for runtime inspection")
    inspect.add_argument("--max-steps", type=int, default=20, help="Live bundle step budget")
    inspect.add_argument(
        "--include-sensitive", action="store_true", help="Include authored content"
    )

    show = sub.add_parser(
        "show",
        help="Show a one-page summary of a captured trace directory",
    )
    show.add_argument("trace_dir", type=Path, help="Path to a trace directory")
    show.add_argument("--json", action="store_true", help="Emit the parsed trace artifacts as JSON")

    doctor = sub.add_parser(
        "doctor",
        help="Check local looplet configuration and optional backend tool protocol",
    )
    doctor.add_argument(
        "--no-backend",
        action="store_true",
        help="Skip network/backend probing and only check local configuration",
    )
    doctor.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    doctor.add_argument(
        "--strict",
        action="store_true",
        help="Return non-zero for warnings as well as errors",
    )

    run = sub.add_parser(
        "run",
        aliases=["run-bundle"],
        help="Run a Python factory, cartridge, or runnable skill bundle",
    )
    run.add_argument(
        "bundle",
        type=Path,
        metavar="AGENT",
        help="Python module:factory reference, cartridge, or skill-bundle path",
    )
    run.add_argument("task", help="Task description, or '-' to read it from stdin")
    run.add_argument(
        "--project-root",
        "--workspace",
        "-w",
        dest="workspace",
        type=Path,
        help="Existing directory the agent operates on (defaults to the current project)",
    )
    run.add_argument(
        "--max-steps",
        type=int,
        help="Charged-step budget; successful free calls do not count (bundle default: 20)",
    )
    bundle_options = run.add_argument_group("Skill-bundle-only options")
    bundle_options.add_argument(
        "--scripted",
        action="store_true",
        help="Use bundle-provided deterministic scripted responses",
    )
    bundle_options.add_argument(
        "--no-tests",
        action="store_true",
        help="Pass require_tests=False to bundles that support it",
    )
    add_run_options(run)

    blueprint = sub.add_parser(
        "blueprint",
        help="Print a runnable skill bundle blueprint as JSON",
    )
    blueprint.add_argument("bundle", type=Path, help="Path to a runnable skill bundle")
    blueprint.add_argument(
        "--workspace",
        "-w",
        type=Path,
        default=Path.cwd(),
        help="Directory supplied to the live factory",
    )
    blueprint.add_argument(
        "--max-steps",
        type=int,
        default=20,
        help="Charged-step budget; successful free calls do not count",
    )
    blueprint_mode = blueprint.add_mutually_exclusive_group()
    blueprint_mode.add_argument(
        "--instantiate", action="store_true", help="Build and close live resources (the default)"
    )
    blueprint_mode.add_argument(
        "--declaration-only",
        dest="instantiate",
        action="store_false",
        help="Inspect declarations without importing or building authored code",
    )
    blueprint.set_defaults(instantiate=None)
    blueprint.add_argument(
        "--mode", choices=["declaration", "runtime"], help="Explicit inspection mode"
    )

    export_code = sub.add_parser(
        "export-code",
        help="Export a bundle as exact Python library wrapper code",
    )
    export_code.add_argument("bundle", type=Path, help="Path to a runnable skill bundle")
    export_code.add_argument("out_file", type=Path, help="Python file to write")
    export_code.add_argument(
        "--function-name",
        default="build",
        help="Generated factory function name",
    )

    package = sub.add_parser(
        "package",
        help="Package an importable AgentPreset factory as a runnable skill bundle",
    )
    package.add_argument("factory_ref", help="Factory reference, e.g. my_agent:build")
    package.add_argument("out_dir", type=Path, help="Bundle directory to write")
    package.add_argument("--name", required=True, help="Skill name")
    package.add_argument("--description", required=True, help="Skill description")
    package.add_argument(
        "--tag",
        action="append",
        default=[],
        help="Skill tag; pass multiple times for multiple tags",
    )

    wrap_claude = sub.add_parser(
        "wrap-claude-skill",
        help="Wrap a Claude/Agent Skills folder as a runnable looplet bundle",
    )
    wrap_claude.add_argument("skill", type=Path, help="Claude Skill directory or SKILL.md")
    wrap_claude.add_argument("out_dir", type=Path, help="Bundle directory to write")

    list_bundles = sub.add_parser(
        "list-bundles",
        help="List runnable skill bundles under one or more roots",
    )
    list_bundles.add_argument("roots", nargs="+", type=Path, help="Bundle roots to scan")
    list_bundles.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    list_bundles.add_argument(
        "--include-invalid",
        action="store_true",
        help="Include bundle-like folders with missing or invalid entrypoints",
    )

    eval_cmd = sub.add_parser(
        "eval",
        help="Run evals or browse cases (see `looplet eval -h`).",
        add_help=False,
    )
    # Pre-routed in main() so --help/-h reach eval_cli; this argument is
    # only declared so help output mentions a positional payload.
    eval_cmd.add_argument(
        "eval_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to looplet.evals.eval_cli",
    )

    # ── factory subcommands (``new``, ``run-cartridge``) ──
    # Lives in a dedicated module so the two factory-facing commands
    # can evolve independently of the bundle / trace / eval CLI.
    from looplet.cli.factory_commands import add_subparsers as _add_factory  # noqa: PLC0415

    _add_factory(sub)

    # ── spec subcommands (``conform``, ``describe``, ``diff``) ──
    # Cartridge Spec v2.0 tooling. Operationalises the conformance,
    # legibility, and semantic-diff promises into runnable commands.
    from looplet.cli.spec_commands import add_subparsers as _add_spec  # noqa: PLC0415

    _add_spec(sub)

    args = parser.parse_args(argv)

    if args.command in {"describe", "blueprint"}:
        args.report_mode = args.mode
        default_mode = "runtime" if args.command == "blueprint" else "declaration"
        legacy_mode = (
            ("runtime" if args.instantiate else "declaration")
            if args.instantiate is not None
            else None
        )
        if args.mode is not None and legacy_mode is not None and args.mode != legacy_mode:
            parser.error("--mode conflicts with the legacy inspection flag")
        args.mode = args.mode or legacy_mode or default_mode
        args.instantiate = args.mode == "runtime"

    if args.command == "inspect":
        return _render_inspect(
            args.path,
            json_output=args.json,
            mode=args.mode,
            workspace=args.workspace,
            max_steps=args.max_steps,
            include_sensitive=args.include_sensitive,
        )
    if args.command == "show":
        return _render_show(args.trace_dir, json_output=args.json)
    if args.command == "doctor":
        return _render_doctor(
            probe_backend=not args.no_backend,
            json_output=args.json,
            strict=args.strict,
        )
    if args.command in {"run", "run-bundle"}:
        if args.command == "run" and args.bundle.suffix == ".py" and not args.bundle.is_dir():
            print(
                f"error: run Python agents with `python {shlex.quote(str(args.bundle))}`. "
                "`looplet run` accepts cartridge or skill-bundle directories.",
                file=sys.stderr,
            )
            return 1
        from looplet.cartridge.runtime_helpers import resolve_project_root  # noqa: PLC0415
        from looplet.cli.factory_commands import (  # noqa: PLC0415
            _is_factory_reference,
            cmd_run_workspace,
        )

        runtime = {"project_root": str(args.workspace)} if args.workspace is not None else None
        project_root = Path(resolve_project_root(runtime))
        is_cartridge = (args.bundle / "cartridge.json").is_file()
        is_bundle = (args.bundle / "SKILL.md").is_file() or args.bundle.name == "SKILL.md"
        is_factory = _is_factory_reference(str(args.bundle)) and not args.bundle.exists()
        if args.command == "run" and (is_cartridge or is_factory):
            if is_bundle:
                print(
                    "error: both cartridge.json and SKILL.md are present; "
                    "use run-cartridge or run-bundle explicitly",
                    file=sys.stderr,
                )
                return 1
            if args.scripted:
                print(
                    "error: use --scripted-response for cartridges or Python factories",
                    file=sys.stderr,
                )
                return 1
            if args.no_tests:
                print("error: --no-tests is only for skill bundles", file=sys.stderr)
                return 1
            return cmd_run_workspace(
                argparse.Namespace(
                    workspace=project_root if is_factory else args.bundle,
                    factory=str(args.bundle) if is_factory else None,
                    task=args.task,
                    project_root=project_root,
                    max_steps=args.max_steps,
                    trace_dir=args.trace_dir,
                    no_trace=args.no_trace,
                    json=args.json,
                    require_completed=args.require_completed,
                    quiet=args.quiet,
                    pretty=args.pretty,
                    parent_trace=args.parent_trace,
                    scripted_response=args.scripted_response,
                    model=args.model,
                    base_url=args.base_url,
                )
            )
        for flag, enabled in (
            ("--quiet", args.quiet),
            ("--pretty", args.pretty),
            ("--parent-trace", args.parent_trace is not None),
        ):
            if enabled:
                print(f"error: {flag} is only for cartridges or Python factories", file=sys.stderr)
                return 1
        return _render_run(
            bundle_path=args.bundle,
            task=args.task,
            workspace=project_root,
            max_steps=args.max_steps if args.max_steps is not None else 20,
            scripted=args.scripted,
            scripted_responses=args.scripted_response,
            require_tests=not args.no_tests,
            trace_dir=args.trace_dir,
            no_trace=args.no_trace,
            json_output=args.json,
            require_completed=args.require_completed,
            model=args.model,
            base_url=args.base_url,
        )
    if args.command == "blueprint":
        return _render_blueprint(
            bundle_path=args.bundle,
            workspace=args.workspace,
            max_steps=args.max_steps,
            instantiate=args.instantiate,
            report_mode=args.report_mode,
        )
    if args.command == "export-code":
        return _render_export_code(
            bundle_path=args.bundle,
            out_file=args.out_file,
            function_name=args.function_name,
        )
    if args.command == "package":
        return _render_package(
            factory_ref=args.factory_ref,
            out_dir=args.out_dir,
            name=args.name,
            description=args.description,
            tags=args.tag,
        )
    if args.command == "wrap-claude-skill":
        return _render_wrap_claude_skill(skill_path=args.skill, out_dir=args.out_dir)
    if args.command == "list-bundles":
        return _render_list_bundles(
            roots=args.roots,
            json_output=args.json,
            include_invalid=args.include_invalid,
        )
    if args.command == "eval":
        # Pre-routed in main(); kept here only as a defensive fallback.
        from looplet.evals import eval_cli  # noqa: PLC0415

        return eval_cli(args.eval_args)
    # Factory subcommands (``new``, ``run-cartridge``) attach their
    # handler via ``set_defaults(_handler=...)`` so we dispatch
    # generically here. Keeps ``__main__`` from growing per-command
    # branches as more factory commands land.
    handler = getattr(args, "_handler", None)
    if handler is not None:
        return int(handler(args))
    # Unreachable - argparse rejects unknown commands.
    return 2


if __name__ == "__main__":
    sys.exit(main())
