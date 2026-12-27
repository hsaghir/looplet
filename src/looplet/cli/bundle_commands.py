"""Bundle, blueprint, and skill packaging CLI commands."""

from __future__ import annotations

import json
import sys
import time
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TextIO, cast

from looplet.cli import completion_exit_code, completion_payload, execution_output


def _render_run(
    *,
    bundle_path: Path,
    task: str,
    workspace: Path,
    max_steps: int,
    scripted: bool,
    scripted_responses: list[str],
    require_tests: bool,
    trace_dir: Path | None,
    no_trace: bool,
    json_output: bool = False,
    require_completed: bool = False,
    model: str | None = None,
    base_url: str | None = None,
) -> int:
    output = sys.stdout
    with execution_output(json_output):
        return _run_bundle(
            bundle_path=bundle_path,
            task=task,
            workspace=workspace,
            max_steps=max_steps,
            scripted=scripted,
            scripted_responses=scripted_responses,
            require_tests=require_tests,
            trace_dir=trace_dir,
            no_trace=no_trace,
            json_output=json_output,
            output=output,
            require_completed=require_completed,
            model=model,
            base_url=base_url,
        )


def _run_bundle(
    *,
    bundle_path: Path,
    task: str,
    workspace: Path,
    max_steps: int,
    scripted: bool,
    scripted_responses: list[str],
    require_tests: bool,
    trace_dir: Path | None,
    no_trace: bool,
    json_output: bool,
    output: TextIO,
    require_completed: bool = False,
    model: str | None = None,
    base_url: str | None = None,
) -> int:
    from looplet.bundles import (  # noqa: PLC0415
        BundleValidation,
        SkillRuntime,
        load_skill_bundle,
        run_skill_bundle,
        validate_skill_bundle,
    )
    from looplet.cli import build_cli_backend  # noqa: PLC0415
    from looplet.resilient import ResilientBackend  # noqa: PLC0415
    from looplet.testing import MockLLMBackend  # noqa: PLC0415
    from looplet.types import RunResult  # noqa: PLC0415

    workspace = workspace.expanduser().resolve()
    if not workspace.is_dir():
        print(f"error: project root is not a directory: {workspace}", file=sys.stderr)
        return 1
    if task == "-":
        task = sys.stdin.read()
        if not task.strip():
            print("error: task read from stdin is empty", file=sys.stderr)
            return 1
    if max_steps < 1:
        print("error: --max-steps must be positive", file=sys.stderr)
        return 1

    def _close_validation_preset(validation: BundleValidation | None) -> None:
        if validation is not None and validation.preset is not None:
            validation.preset.close()

    try:
        bundle = load_skill_bundle(bundle_path)
    except Exception as exc:  # noqa: BLE001
        print(f"error: invalid bundle {bundle_path}", file=sys.stderr)
        print(f"  - load failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    effective_trace_dir = None
    if not no_trace:
        effective_trace_dir = trace_dir or (
            workspace.resolve()
            / ".looplet"
            / "traces"
            / f"{bundle.skill.name}-{uuid.uuid4().hex[:12]}"
        )

    def _validation_runtime(output_dir: Path | None) -> SkillRuntime:
        return SkillRuntime(
            workspace=workspace,
            max_steps=max_steps,
            options={"require_tests": require_tests, "use_native_tools": True},
            output_dir=output_dir,
        )

    def _report_invalid_bundle(validation: BundleValidation) -> None:
        print(f"error: invalid bundle {bundle_path}", file=sys.stderr)
        for error in validation.errors:
            print(f"  - {error}", file=sys.stderr)

    bundle_run = getattr(bundle.module, "run", None)
    legacy_run = (
        callable(bundle_run)
        and not json_output
        and not require_completed
        and model is None
        and base_url is None
    )
    scripted_mode = scripted or bool(scripted_responses)
    for index, response in enumerate(scripted_responses, start=1):
        if not response.strip():
            print(
                f"error: --scripted-response {index} must not be empty",
                file=sys.stderr,
            )
            return 1
    provider_validation: BundleValidation | None = None
    if scripted and not scripted_responses:
        provider = getattr(bundle.module, "scripted_responses", None)
        if callable(provider):
            provider_validation = validate_skill_bundle(
                bundle,
                _validation_runtime(
                    (None if no_trace else trace_dir) if legacy_run else effective_trace_dir,
                ),
            )
            if not provider_validation.ok:
                _report_invalid_bundle(provider_validation)
                _close_validation_preset(provider_validation)
                return 1
            provider = cast(Callable[[], Iterable[str]], provider)
            provider_returned_string = False
            try:
                with bundle.import_context():
                    provided_responses = provider()
                    if isinstance(provided_responses, str):
                        provider_returned_string = True
                    else:
                        scripted_responses = list(provided_responses)
            except Exception as exc:  # noqa: BLE001
                print(
                    f"error: bundle {bundle.skill.name!r} failed while loading scripted responses",
                    file=sys.stderr,
                )
                print(f"  - {type(exc).__name__}: {exc}", file=sys.stderr)
                _close_validation_preset(provider_validation)
                return 1
            if provider_returned_string:
                print(
                    f"error: bundle {bundle.skill.name!r} scripted_responses() must return "
                    "an iterable of response strings, got str",
                    file=sys.stderr,
                )
                _close_validation_preset(provider_validation)
                return 1
            if not scripted_responses:
                print(
                    f"error: bundle {bundle.skill.name!r} scripted_responses() returned no responses",
                    file=sys.stderr,
                )
                _close_validation_preset(provider_validation)
                return 1
            for index, response in enumerate(scripted_responses, start=1):
                if not isinstance(response, str):
                    print(
                        f"error: bundle {bundle.skill.name!r} scripted_responses() item "
                        f"{index} must be str, got {type(response).__name__}",
                        file=sys.stderr,
                    )
                    _close_validation_preset(provider_validation)
                    return 1
                if not response.strip():
                    print(
                        f"error: bundle {bundle.skill.name!r} scripted_responses() item "
                        f"{index} must not be empty",
                        file=sys.stderr,
                    )
                    _close_validation_preset(provider_validation)
                    return 1
        elif not legacy_run:
            print(
                f"error: bundle {bundle.skill.name!r} does not provide scripted_responses()",
                file=sys.stderr,
            )
            return 1

    if legacy_run:
        validation = provider_validation or validate_skill_bundle(
            bundle,
            _validation_runtime(None if no_trace else trace_dir),
        )
        if not validation.ok:
            _report_invalid_bundle(validation)
            _close_validation_preset(validation)
            return 1
        for warning in validation.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        bundle_run = cast(Callable[..., int], bundle_run)
        try:
            with bundle.import_context():
                result = bundle_run(
                    task=task,
                    workspace=workspace,
                    max_steps=max_steps,
                    scripted=scripted_mode,
                    scripted_responses=scripted_responses,
                    require_tests=require_tests,
                    trace_dir=trace_dir,
                    provenance=not no_trace,
                )
        except Exception as exc:  # noqa: BLE001
            print(f"error: bundle {bundle.skill.name!r} failed while running", file=sys.stderr)
            print(f"  - {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        finally:
            _close_validation_preset(validation)
        if isinstance(result, bool) or not isinstance(result, int):
            print(f"error: bundle {bundle.skill.name!r} returned invalid status", file=sys.stderr)
            print(f"  - expected int exit code, got {type(result).__name__}", file=sys.stderr)
            return 1
        return result

    runtime = SkillRuntime(
        workspace=workspace,
        max_steps=max_steps,
        options={"require_tests": require_tests, "use_native_tools": True},
        output_dir=effective_trace_dir,
    )
    validation = provider_validation or validate_skill_bundle(bundle, runtime)
    if not validation.ok:
        _report_invalid_bundle(validation)
        _close_validation_preset(validation)
        return 1

    preset = validation.preset
    if preset is None:
        print("error: bundle did not build an AgentPreset", file=sys.stderr)
        return 1
    preset.config.max_steps = max_steps
    preset.state.max_steps = max_steps

    if scripted_mode:
        llm = MockLLMBackend(responses=scripted_responses)
        model_label = "scripted MockLLMBackend"
    else:
        try:
            backend = build_cli_backend(model=model, base_url=base_url)
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            _close_validation_preset(validation)
            return 1
        llm = ResilientBackend(backend, retries=2, timeout_s=120)
        model_label = str(getattr(backend, "_model", type(backend).__name__))

    for warning in validation.warnings:
        print(f"warning: {warning}", file=sys.stderr)

    uses_native_protocol = bool(
        validation.preset is not None and validation.preset.config.use_native_tools
    )

    if not json_output:
        print(f"looplet run {bundle.skill.name}")
        print(f"  Task: {task}")
        print(f"  Workspace: {workspace}")
        print(f"  Model: {model_label} | Budget: {max_steps} steps")
        print(
            "  Tool protocol: native (use_native_tools=False for JSON-text)"
            if uses_native_protocol
            else "  Tool protocol: json-text"
        )
        print()

    render_step = getattr(bundle.module, "render_step", None)
    started = time.perf_counter()
    n_steps = 0
    try:
        try:
            for step in run_skill_bundle(
                bundle,
                llm=llm,
                task=task,
                runtime=runtime,
                provenance=not no_trace,
                trace_dir=effective_trace_dir,
                preset=preset,
            ):
                n_steps += 1
                if json_output:
                    continue
                if callable(render_step):
                    with bundle.import_context():
                        rendered = render_step(step)
                    if rendered:
                        print(rendered)
                else:
                    status = "ERROR" if step.tool_result.error else "ok"
                    print(f"#{step.number} {step.tool_call.tool} {status}")
        except Exception as exc:  # noqa: BLE001
            print(f"error: bundle {bundle.skill.name!r} failed while running", file=sys.stderr)
            print(f"  - {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
    finally:
        _close_validation_preset(validation)
    result = RunResult.from_state(preset.state)
    payload = completion_payload(
        result,
        steps=n_steps,
        duration_ms=(time.perf_counter() - started) * 1000,
        trace_dir=effective_trace_dir,
        hooks=preset.hooks,
    )
    if json_output:
        print(
            json.dumps(
                payload,
                indent=2,
                default=str,
            ),
            file=output,
        )
    else:
        reason = result.termination_reason or "unknown"
        grading_label = (
            "not graded"
            if payload["grading_status"] == "not_graded"
            else f"grading {payload['grading_status']}"
        )
        status = f"completed; {grading_label}" if result.completed else f"stopped ({reason})"
        if result.failed:
            status = f"failed ({reason})"
        print(f"\n  {status} - {n_steps} steps")
        if payload["error"] is not None:
            print(f"  error: {payload['error']['message']}")
        if effective_trace_dir is not None:
            if effective_trace_dir.exists():
                print(f"  Trace: {effective_trace_dir}")
            else:
                print("  Trace: (local persistence disabled; captured by host/LoopOS)")
    return completion_exit_code(result, require_completed=require_completed)


def _render_blueprint(
    *,
    bundle_path: Path,
    workspace: Path,
    max_steps: int,
    instantiate: bool = True,
    report_mode: str | None = None,
) -> int:
    from looplet.blueprints import blueprint_from_bundle  # noqa: PLC0415
    from looplet.bundles import SkillRuntime  # noqa: PLC0415

    with execution_output(True):
        try:
            blueprint = blueprint_from_bundle(
                bundle_path,
                SkillRuntime(workspace=workspace, max_steps=max_steps),
                instantiate=instantiate,
                validate=instantiate and report_mode is not None,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"error: could not inspect bundle {bundle_path}", file=sys.stderr)
            print(f"  - {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
    report = blueprint.to_dict()
    validated = bool(blueprint.metadata.get("runtime_validated", False))
    if report_mode is not None:
        report.update(
            mode="runtime" if instantiate else "declaration-only", runtime_validated=validated
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 1 if report_mode is not None and instantiate and not validated else 0


def _render_export_code(*, bundle_path: Path, out_file: Path, function_name: str) -> int:
    from looplet.blueprints import export_bundle_to_library_code  # noqa: PLC0415

    try:
        written = export_bundle_to_library_code(
            bundle_path,
            out_file,
            function_name=function_name,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: could not export bundle {bundle_path}", file=sys.stderr)
        print(f"  - {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"exported {bundle_path} -> {written}")
    return 0


def _render_package(
    *,
    factory_ref: str,
    out_dir: Path,
    name: str,
    description: str,
    tags: list[str],
) -> int:
    from looplet.blueprints import package_agent_factory_as_bundle  # noqa: PLC0415

    try:
        written = package_agent_factory_as_bundle(
            factory_ref,
            out_dir,
            name=name,
            description=description,
            tags=tags,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: could not package factory {factory_ref!r}", file=sys.stderr)
        print(f"  - {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"packaged {factory_ref} -> {written}")
    return 0


def _render_wrap_claude_skill(*, skill_path: Path, out_dir: Path) -> int:
    from looplet.blueprints import (  # noqa: PLC0415
        claude_skill_compatibility,
        wrap_claude_skill_as_bundle,
    )

    try:
        report = claude_skill_compatibility(skill_path)
        written = wrap_claude_skill_as_bundle(skill_path, out_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"error: could not wrap Claude Skill {skill_path}", file=sys.stderr)
        print(f"  - {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"wrapped {skill_path} -> {written}")
    print(f"compatibility: {report.level}")
    if report.warnings:
        for warning in report.warnings:
            print(f"warning: {warning}")
    return 0


def _render_list_bundles(
    *,
    roots: list[Path],
    json_output: bool,
    include_invalid: bool,
) -> int:
    from looplet.bundles import discover_skill_bundles  # noqa: PLC0415

    try:
        cards = discover_skill_bundles(
            roots,
            include_invalid=include_invalid,
            on_duplicate="warn",
        )
    except Exception as exc:  # noqa: BLE001
        print("error: could not list bundles", file=sys.stderr)
        print(f"  - {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if json_output:
        print(json.dumps([card.to_dict() for card in cards], indent=2, sort_keys=True))
        return 0
    for card in cards:
        status = "ok" if card.ok else "invalid"
        print(f"{card.name}\t{status}\t{card.path}\t{card.description}")
        for error in card.errors:
            print(f"  - {error}")
    return 0
