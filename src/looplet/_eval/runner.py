"""Cartridge eval execution (sync + async) and pytest parametrization."""

from __future__ import annotations

import inspect
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from looplet._eval.io import (
    _bind_collectors,
    load_cartridge_evals,
    load_cases,
    save_eval_run,
    seed_case_workspace,
)
from looplet._eval.scoring import EvalHook
from looplet._eval.types import (
    CartridgeEvals,
    EvalCase,
    EvalContext,
    EvalRunRecord,
    _contained_child,
    _validate_case_id,
)
from looplet.artifact_compat import begin_artifact_write

if TYPE_CHECKING:
    from looplet.types import LLMBackend


def _select_eval_cases(
    available_cases: list[EvalCase],
    case_ids: list[str] | None,
    *,
    case_marks: list[str] | None = None,
) -> list[EvalCase]:
    wanted = set(case_ids) if case_ids is not None else None
    if wanted is not None:
        available = {case.id for case in available_cases}
        unknown = sorted(wanted - available)
        if unknown:
            raise ValueError(
                f"Unknown eval case id(s): {', '.join(unknown)}; "
                f"available: {', '.join(sorted(available)) or '(none)'}"
            )
    wanted_marks = set(case_marks) if case_marks is not None else None
    if wanted_marks is not None:
        available_marks = {mark for case in available_cases for mark in case.marks}
        unknown_marks = sorted(wanted_marks - available_marks)
        if unknown_marks:
            raise ValueError(
                f"Unknown eval case mark(s): {', '.join(unknown_marks)}; "
                f"available: {', '.join(sorted(available_marks)) or '(none)'}"
            )
    selected = [
        case
        for case in available_cases
        if (wanted is None or case.id in wanted)
        and (wanted_marks is None or wanted_marks.intersection(case.marks))
    ]
    if not selected:
        raise ValueError("No eval cases selected")
    return selected


def _rebind_eval_bundle(overview: CartridgeEvals, case_runtime: dict[str, Any]) -> CartridgeEvals:
    raw_collectors = [getattr(fn, "func", fn) for fn in overview.collectors]
    return CartridgeEvals(
        cases=overview.cases,
        graders=overview.graders,
        collectors=_bind_collectors(raw_collectors, case_runtime),
    )


def _try_build_forkable_eval_preset(cdir: Path, base_runtime: dict[str, Any]) -> Any | None:
    """Build a reusable parent preset when cartridge state has no per-case runtime wiring."""
    from looplet.cartridge import cartridge_to_preset  # noqa: PLC0415
    from looplet.cartridge._load import _resolve_extends  # noqa: PLC0415
    from looplet.cartridge._yaml import _load_yaml  # noqa: PLC0415

    try:
        resolved = _resolve_extends(cdir)
    except Exception:  # noqa: BLE001
        return None
    res_dir = resolved / "resources"
    if res_dir.is_dir() and any(
        p.is_file() and p.suffix == ".py" and not p.name.startswith("_") for p in res_dir.iterdir()
    ):
        return None
    hooks_dir = resolved / "hooks"
    if hooks_dir.is_dir() and any(p.name != "__pycache__" for p in hooks_dir.iterdir()):
        return None
    mem_dir = resolved / "memory"
    if mem_dir.is_dir() and any(p.suffix == ".py" for p in mem_dir.iterdir()):
        return None
    skills_dir = resolved / "skills"
    if skills_dir.is_dir() and any(p.name != "__pycache__" for p in skills_dir.iterdir()):
        return None
    cfg_yaml = resolved / "config.yaml"
    if cfg_yaml.is_file():
        try:
            cfg_data = _load_yaml(cfg_yaml.read_text(encoding="utf-8"), source_path=cfg_yaml) or {}
        except Exception:  # noqa: BLE001
            return None
        if isinstance(cfg_data, dict) and any(
            key in cfg_data for key in ("mcp_servers", "state_services", "llm_gateway")
        ):
            return None
    for ypath in resolved.rglob("*"):
        if ypath.is_file() and ypath.suffix.lower() in {".yaml", ".yml"}:
            if "evals" in ypath.relative_to(resolved).parts:
                continue
            try:
                if "${runtime." in ypath.read_text(encoding="utf-8"):
                    return None
            except OSError:
                return None
    try:
        template = cartridge_to_preset(cdir, runtime=base_runtime)
    except Exception:  # noqa: BLE001
        return None
    from looplet.lep import LEPHookAdapter  # noqa: PLC0415

    if (
        template.mcp_adapters
        or any(isinstance(h, LEPHookAdapter) for h in template.hooks)
        or template.state_service_handles
        or template.model_gateway is not None
        or template.llm_gateway_enabled
        or getattr(template, "owned_resources", None)
    ):
        template.close()
        return None
    try:
        probe = template.fork()
        probe.close()
    except Exception:  # noqa: BLE001
        template.close()
        return None
    return template


def _validate_eval_run_inputs(
    overview: CartridgeEvals,
    llm: Any,
    *,
    output_dir: str | Path | None,
    cases: list[str] | None,
    case_marks: list[str] | None,
    max_concurrency: int,
) -> tuple[bool, list[EvalCase], dict[str, Path]]:
    if type(max_concurrency) is not int or max_concurrency < 1:
        raise ValueError("max_concurrency must be an integer >= 1")
    is_llm_factory = isinstance(llm, type) or (
        callable(llm) and not callable(getattr(llm, "generate", None))
    )
    if (
        max_concurrency > 1
        and not is_llm_factory
        and (
            getattr(llm, "conversation_mode", "text") == "stateful"
            or getattr(llm, "_use_previous_response_id", False) is True
        )
    ):
        raise ValueError(
            "max_concurrency > 1 cannot share a stateful backend instance; "
            "disable previous_response_id or pass a per-case backend factory callable"
        )
    selected = _select_eval_cases(overview.cases, cases, case_marks=case_marks)
    if not overview.graders:
        raise ValueError("No graders selected")
    for case in selected:
        if "expected" in case.task:
            raise ValueError(
                f"Eval case {case.id!r} puts reserved grader data in task['expected']; "
                "use the top-level case expected field"
            )
    run_dirs: dict[str, Path] = {}
    if output_dir is not None:
        output_root = Path(output_dir)
        for case in selected:
            run_dir = _contained_child(
                output_root,
                _validate_case_id(case.id),
                label="eval run directory",
            )
            if run_dir.exists() or run_dir.is_symlink():
                raise FileExistsError(
                    f"Eval output already exists: {run_dir}. "
                    "Choose a new output_dir (CLI: --out) to preserve saved runs."
                )
            run_dirs[case.id] = run_dir
    return is_llm_factory, selected, run_dirs


def _prepare_eval_case_workspace(
    case: EvalCase,
    *,
    output_dir: str | Path | None,
    run_dirs: dict[str, Path],
    base_runtime: dict[str, Any],
    workspace_key: str,
    load_definitions: Callable[[dict[str, Any]], CartridgeEvals],
    build_preset: Callable[[dict[str, Any]], Any],
) -> tuple[Path | None, Path, CartridgeEvals, Any]:
    if output_dir is not None:
        run_dir: Path | None = run_dirs[case.id]
        run_dir.mkdir(parents=True, mode=0o700)
        begin_artifact_write(run_dir)
        sandbox = run_dir / "workspace"
    else:
        run_dir = None
        facade = sys.modules.get("looplet.evals")
        tf_mod = getattr(facade, "tempfile", tempfile) if facade is not None else tempfile
        sandbox = Path(tf_mod.mkdtemp(prefix=f"evalcase_{case.id}_"))
    try:
        seed_case_workspace(case, sandbox)
        case_runtime = dict(base_runtime)
        case_runtime[workspace_key] = str(sandbox)
        bundle = load_definitions(case_runtime)
        preset = build_preset(case_runtime)
        return run_dir, sandbox, bundle, preset
    except BaseException:
        if run_dir is None:
            shutil.rmtree(sandbox, ignore_errors=True)
        raise


def _bind_eval_case_execution(
    preset: Any,
    bundle: CartridgeEvals,
    case: EvalCase,
    *,
    run_dir: Path | None,
    max_steps: int | None,
    judge_llm: "LLMBackend | None",
    llm: Any,
    is_llm_factory: bool,
    capture: bool,
    redact: Callable[[str], str] | None,
    redact_upstream: bool,
) -> tuple[EvalHook, dict[str, Any], Any, Any, Any]:
    if max_steps is not None:
        preset.config.max_steps = max_steps
        if hasattr(preset.state, "max_steps"):
            preset.state.max_steps = max_steps
    if run_dir is None and "persistence" not in preset.config.disabled_defaults:
        preset.config.disabled_defaults = [*preset.config.disabled_defaults, "persistence"]

    hook = EvalHook(
        evaluators=bundle.graders,
        collectors=bundle.collectors,
        judge_llm=judge_llm,
        expected=case.expected,
    )
    preset.hooks = [existing for existing in preset.hooks if not isinstance(existing, EvalHook)]
    preset.hooks.append(hook)

    task = {k: v for k, v in (case.task or {}).items() if k != "files"}
    case_llm = llm() if is_llm_factory else llm
    recorder = None
    run_llm = case_llm
    if capture and run_dir is not None:
        from looplet.provenance import ProvenanceSink  # noqa: PLC0415

        sink = ProvenanceSink(dir=run_dir, redact=redact, redact_upstream=redact_upstream)
        run_llm = sink.wrap_llm(case_llm)
        recorder = sink.trajectory_hook()
    elif redact is not None:
        from looplet.provenance import (  # noqa: PLC0415
            AsyncRecordingLLMBackend,
            RecordingLLMBackend,
        )

        use_async_rec = any(
            inspect.iscoroutinefunction(getattr(case_llm, m, None))
            for m in ("generate", "generate_with_tools")
        )
        rec_cls = AsyncRecordingLLMBackend if use_async_rec else RecordingLLMBackend
        run_llm = rec_cls(case_llm, redact=redact, redact_upstream=redact_upstream)
    return hook, task, case_llm, run_llm, recorder


def _finalize_eval_context_metadata(
    final_context: EvalContext | None,
    preset: Any,
    *,
    failed: bool,
) -> None:
    if final_context is None:
        return
    state_metadata = getattr(preset.state, "metadata", {})
    if isinstance(state_metadata, dict):
        for key in (
            "run_status",
            "run_phase",
            "termination_reason",
            "llm_calls",
            "usage_total",
            "replay",
            "looplet_run_stats",
        ):
            if key in state_metadata:
                final_context.metadata[key] = state_metadata[key]
    envelope = getattr(preset.state, "run_envelope", None)
    if envelope is not None:
        final_context.metadata["run_envelope"] = envelope.to_dict()
    stats = getattr(preset.state, "_looplet_run_stats", None)
    if isinstance(stats, dict):
        final_context.metadata["looplet_run_stats"] = dict(stats)
    if failed:
        final_context.metadata.update(run_status="failed", run_phase="terminal")


def _record_case_exception(
    hook: EvalHook | None,
    preset: Any,
    task: dict[str, Any],
    exc: BaseException,
) -> EvalContext:
    interrupted_context = (hook.context if hook is not None else None) or EvalContext(
        steps=list(preset.state.steps), task=task, stop_reason="error"
    )
    interrupted_context.metadata["eval_run_error"] = {
        "type": type(exc).__name__,
        "message": str(exc),
    }
    return interrupted_context


def _make_eval_run_record(
    case: EvalCase,
    hook: EvalHook,
    run_dir: Path | None,
    sandbox: Path,
) -> EvalRunRecord:
    directory = run_dir if run_dir is not None else sandbox
    ctx = hook.context if hook.context is not None else EvalContext(steps=[])
    return EvalRunRecord(
        case=case,
        context=ctx,
        results=list(hook.results),
        directory=directory,
        cleanup_directory=None if run_dir is not None else sandbox,
    )


def _evals_facade_attr(name: str, default: Any) -> Any:
    facade = sys.modules.get("looplet.evals")
    return getattr(facade, name, default) if facade is not None else default


def run_cartridge_evals(
    cartridge_dir: str | Path,
    *,
    llm: Any,
    output_dir: str | Path | None = None,
    runtime: dict[str, Any] | None = None,
    max_steps: int | None = None,
    judge_llm: "LLMBackend | None" = None,
    workspace_key: str = "project_root",
    cases: list[str] | None = None,
    case_marks: list[str] | None = None,
    capture: bool = True,
    redact: Callable[[str], str] | None = None,
    redact_upstream: bool = True,
    max_concurrency: int = 1,
) -> list[EvalRunRecord]:
    """Run a cartridge against its shipped eval cases, end to end."""
    from looplet.cartridge import cartridge_to_preset  # noqa: PLC0415

    cdir = Path(cartridge_dir)
    base_runtime = dict(runtime or {})
    loader = _evals_facade_attr("load_cartridge_evals", load_cartridge_evals)
    overview = loader(cdir, runtime=base_runtime, strict=True)
    template_preset = _try_build_forkable_eval_preset(cdir, base_runtime)
    try:
        return _run_case_evals(
            overview,
            load_definitions=lambda case_runtime: _rebind_eval_bundle(overview, case_runtime),
            build_preset=(
                (
                    lambda case_runtime: template_preset.fork(
                        resources={
                            "runtime": {
                                **(template_preset.resources.get("runtime") or {}),
                                **case_runtime,
                            }
                        }
                    )
                )
                if template_preset is not None
                else (lambda case_runtime: cartridge_to_preset(cdir, runtime=case_runtime))
            ),
            llm=llm,
            output_dir=output_dir,
            runtime=base_runtime,
            max_steps=max_steps,
            judge_llm=judge_llm,
            workspace_key=workspace_key,
            cases=cases,
            case_marks=case_marks,
            capture=capture,
            redact=redact,
            redact_upstream=redact_upstream,
            max_concurrency=max_concurrency,
        )
    finally:
        if template_preset is not None:
            template_preset.close()


async def run_cartridge_evals_async(
    cartridge_dir: str | Path,
    *,
    llm: Any,
    output_dir: str | Path | None = None,
    runtime: dict[str, Any] | None = None,
    max_steps: int | None = None,
    judge_llm: "LLMBackend | None" = None,
    workspace_key: str = "project_root",
    cases: list[str] | None = None,
    case_marks: list[str] | None = None,
    capture: bool = True,
    redact: Callable[[str], str] | None = None,
    redact_upstream: bool = True,
    max_concurrency: int = 1,
) -> list[EvalRunRecord]:
    """Native async counterpart to :func:`run_cartridge_evals`."""
    import asyncio  # noqa: PLC0415

    from looplet.cartridge import cartridge_to_preset  # noqa: PLC0415
    from looplet.checkpoint import _run_persistence  # noqa: PLC0415

    cdir = Path(cartridge_dir)
    base_runtime = dict(runtime or {})
    loader = _evals_facade_attr("load_cartridge_evals", load_cartridge_evals)
    overview = await _run_persistence(lambda: loader(cdir, runtime=base_runtime, strict=True))
    is_llm_factory, selected, run_dirs = _validate_eval_run_inputs(
        overview,
        llm,
        output_dir=output_dir,
        cases=cases,
        case_marks=case_marks,
        max_concurrency=max_concurrency,
    )

    template_preset = await _run_persistence(_try_build_forkable_eval_preset, cdir, base_runtime)

    async def _execute_one_case_async(case: EvalCase) -> EvalRunRecord:
        run_dir, sandbox, bundle, preset = await _run_persistence(
            lambda: _prepare_eval_case_workspace(
                case,
                output_dir=output_dir,
                run_dirs=run_dirs,
                base_runtime=base_runtime,
                workspace_key=workspace_key,
                load_definitions=lambda case_rt: _rebind_eval_bundle(overview, case_rt),
                build_preset=(
                    (
                        lambda case_rt: template_preset.fork(
                            resources={
                                "runtime": {
                                    **(template_preset.resources.get("runtime") or {}),
                                    **case_rt,
                                }
                            }
                        )
                    )
                    if template_preset is not None
                    else (lambda case_rt: cartridge_to_preset(cdir, runtime=case_rt))
                ),
            )
        )
        hook: EvalHook | None = None
        task = {k: v for k, v in (case.task or {}).items() if k != "files"}
        case_llm: Any = None
        recorder: Any = None
        failed = False
        interrupted_context = None
        try:
            hook, task, case_llm, run_llm, recorder = _bind_eval_case_execution(
                preset,
                bundle,
                case,
                run_dir=run_dir,
                max_steps=max_steps,
                judge_llm=judge_llm,
                llm=llm,
                is_llm_factory=is_llm_factory,
                capture=capture,
                redact=redact,
                redact_upstream=redact_upstream,
            )
            async for _ in preset.run_async(
                run_llm, task=task, extra_hooks=[recorder] if recorder is not None else []
            ):
                pass
        except BaseException as exc:
            failed = True
            interrupted_context = _record_case_exception(hook, preset, task, exc)
            raise
        finally:
            try:
                _finalize_eval_context_metadata(
                    interrupted_context or (hook.context if hook is not None else None),
                    preset,
                    failed=failed,
                )
                if run_dir is not None and (
                    recorder is not None
                    or interrupted_context is not None
                    or (hook is not None and hook.context is not None)
                ):
                    saver = _evals_facade_attr("save_eval_run", save_eval_run)
                    await _run_persistence(
                        lambda: saver(
                            run_dir,
                            recorder=recorder,
                            context=interrupted_context,
                            eval_hook=hook,
                            case=case,
                            redact=redact,
                        )
                    )
            finally:
                preset.close()
                if is_llm_factory and case_llm is not None:
                    aclose = getattr(case_llm, "aclose", None)
                    close_llm = getattr(case_llm, "close", None)
                    if callable(aclose):
                        res_close = aclose()
                        if inspect.isawaitable(res_close):
                            await res_close
                    elif callable(close_llm):
                        res_close = close_llm()
                        if inspect.isawaitable(res_close):
                            await res_close
                if failed and run_dir is None:
                    shutil.rmtree(sandbox, ignore_errors=True)

        assert hook is not None
        return _make_eval_run_record(case, hook, run_dir, sandbox)

    try:
        if max_concurrency == 1 or len(selected) <= 1:
            records: list[EvalRunRecord] = []
            try:
                for case in selected:
                    records.append(await _execute_one_case_async(case))
            except BaseException:
                if output_dir is None:
                    for previous in records:
                        previous.cleanup()
                raise
            return records

        workers = min(max_concurrency, len(selected))
        ordered: list[EvalRunRecord | None] = [None] * len(selected)
        pending_cases = iter(enumerate(selected))
        in_flight: dict[asyncio.Task[EvalRunRecord], int] = {}
        first_error: BaseException | None = None
        try:
            for _, (idx, case) in zip(range(workers), pending_cases, strict=False):
                in_flight[asyncio.create_task(_execute_one_case_async(case))] = idx
            while in_flight:
                done_tasks, _ = await asyncio.wait(in_flight, return_when=asyncio.FIRST_COMPLETED)
                for tsk in done_tasks:
                    idx = in_flight.pop(tsk)
                    try:
                        ordered[idx] = tsk.result()
                    except BaseException as exc:
                        if first_error is None:
                            first_error = exc
                    else:
                        if first_error is None:
                            next_item = next(pending_cases, None)
                            if next_item is not None:
                                next_idx, next_case = next_item
                                in_flight[
                                    asyncio.create_task(_execute_one_case_async(next_case))
                                ] = next_idx
        except BaseException as exc:
            if first_error is None:
                first_error = exc
        finally:
            if in_flight:
                for pending_task in in_flight:
                    pending_task.cancel()
                remaining = list(in_flight)
                while remaining:
                    try:
                        settled = await asyncio.gather(*remaining, return_exceptions=True)
                    except asyncio.CancelledError:
                        remaining = [t for t in remaining if not t.done()]
                        continue
                    for item in settled:
                        if isinstance(item, EvalRunRecord) and output_dir is None:
                            item.cleanup()
                    break
        if first_error is not None:
            if output_dir is None:
                for item in ordered:
                    if item is not None:
                        item.cleanup()
            raise first_error
        return [item for item in ordered if item is not None]
    finally:
        if template_preset is not None:
            template_preset.close()


def _run_case_evals(
    overview: CartridgeEvals,
    *,
    load_definitions: Callable[[dict[str, Any]], CartridgeEvals],
    build_preset: Callable[[dict[str, Any]], Any],
    llm: Any,
    output_dir: str | Path | None = None,
    runtime: dict[str, Any] | None = None,
    max_steps: int | None = None,
    judge_llm: "LLMBackend | None" = None,
    workspace_key: str = "project_root",
    cases: list[str] | None = None,
    case_marks: list[str] | None = None,
    capture: bool = True,
    redact: Callable[[str], str] | None = None,
    redact_upstream: bool = True,
    max_concurrency: int = 1,
) -> list[EvalRunRecord]:
    base_runtime = dict(runtime or {})
    is_llm_factory, selected, run_dirs = _validate_eval_run_inputs(
        overview,
        llm,
        output_dir=output_dir,
        cases=cases,
        case_marks=case_marks,
        max_concurrency=max_concurrency,
    )

    def _execute_one_case(case: EvalCase) -> EvalRunRecord:
        run_dir, sandbox, bundle, preset = _prepare_eval_case_workspace(
            case,
            output_dir=output_dir,
            run_dirs=run_dirs,
            base_runtime=base_runtime,
            workspace_key=workspace_key,
            load_definitions=load_definitions,
            build_preset=build_preset,
        )
        hook: EvalHook | None = None
        task = {k: v for k, v in (case.task or {}).items() if k != "files"}
        case_llm: Any = None
        recorder: Any = None
        failed = False
        interrupted_context = None
        try:
            hook, task, case_llm, run_llm, recorder = _bind_eval_case_execution(
                preset,
                bundle,
                case,
                run_dir=run_dir,
                max_steps=max_steps,
                judge_llm=judge_llm,
                llm=llm,
                is_llm_factory=is_llm_factory,
                capture=capture,
                redact=redact,
                redact_upstream=redact_upstream,
            )
            for _ in preset.run(
                run_llm, task=task, extra_hooks=[recorder] if recorder is not None else []
            ):
                pass
        except BaseException as exc:
            failed = True
            interrupted_context = _record_case_exception(hook, preset, task, exc)
            raise
        finally:
            try:
                _finalize_eval_context_metadata(
                    interrupted_context or (hook.context if hook is not None else None),
                    preset,
                    failed=failed,
                )
                if run_dir is not None and (
                    recorder is not None
                    or interrupted_context is not None
                    or (hook is not None and hook.context is not None)
                ):
                    saver = _evals_facade_attr("save_eval_run", save_eval_run)
                    saver(
                        run_dir,
                        recorder=recorder,
                        context=interrupted_context,
                        eval_hook=hook,
                        case=case,
                        redact=redact,
                    )
            finally:
                preset.close()
                close_llm = getattr(case_llm, "close", None)
                if is_llm_factory and case_llm is not None and callable(close_llm):
                    close_llm()
                if failed and run_dir is None:
                    shutil.rmtree(sandbox, ignore_errors=True)

        assert hook is not None
        return _make_eval_run_record(case, hook, run_dir, sandbox)

    if max_concurrency == 1 or len(selected) <= 1:
        records: list[EvalRunRecord] = []
        try:
            for case in selected:
                records.append(_execute_one_case(case))
        except BaseException:
            if output_dir is None:
                for previous in records:
                    previous.cleanup()
            raise
        return records

    from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait

    workers = min(max_concurrency, len(selected))
    ordered: list[EvalRunRecord | None] = [None] * len(selected)
    pending_cases = iter(enumerate(selected))
    in_flight: dict[Future[EvalRunRecord], int] = {}
    first_error: BaseException | None = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _, (idx, case) in zip(range(workers), pending_cases, strict=False):
            in_flight[pool.submit(_execute_one_case, case)] = idx
        while in_flight:
            done_futs, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done_futs:
                idx = in_flight.pop(fut)
                try:
                    ordered[idx] = fut.result()
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
                else:
                    if first_error is None:
                        next_item = next(pending_cases, None)
                        if next_item is not None:
                            next_idx, next_case = next_item
                            in_flight[pool.submit(_execute_one_case, next_case)] = next_idx
    if first_error is not None:
        if output_dir is None:
            for item in ordered:
                if item is not None:
                    item.cleanup()
        raise first_error
    return [item for item in ordered if item is not None]


def pytest_param_cases(cases: list[EvalCase]) -> list[Any]:
    """Wrap cases for ``@pytest.mark.parametrize``."""
    try:
        import pytest  # type: ignore
    except ImportError:
        return list(cases)
    return [
        pytest.param(c, id=c.id, marks=[getattr(pytest.mark, m) for m in c.marks]) for c in cases
    ]


def parametrize_cases(
    path: str | Path,
    *,
    argname: str = "case",
) -> Callable:
    """Pytest decorator: load cases from ``path`` and parametrize over them."""
    import pytest  # type: ignore

    loader = _evals_facade_attr("load_cases", load_cases)
    return pytest.mark.parametrize(argname, pytest_param_cases(loader(path)))
