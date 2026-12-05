"""Effect algebra and sync/async drivers for the Sans-I/O turn engine."""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator, Generator
from dataclasses import dataclass
from typing import Any, Callable

# ── Sans-I/O Effect Algebra ──────────────────────────────────────


@dataclass(slots=True)
class _CallHook:
    hook: Any
    slot: str
    args: tuple[Any, ...]
    optional_kwargs: dict[str, Any] | None = None


@dataclass(slots=True)
class _CallDirect:
    fn: Callable[..., Any]
    args: tuple[Any, ...]


@dataclass(slots=True)
class _CallPropose:
    turns: Any
    text: str
    step_num: int


@dataclass(slots=True)
class _RunCompact:
    service: Any
    hooks: list[Any]
    state: Any
    session_log: Any
    llm: Any
    conversation: Any
    step_num: int
    reason: str


@dataclass(slots=True)
class _PreparePrompt:
    kwargs: dict[str, Any]


@dataclass(slots=True)
class _CallLLM:
    llm: Any
    prompt: str
    kwargs: dict[str, Any]


@dataclass(slots=True)
class _DrainStreamExecutor:
    executor: Any


@dataclass(slots=True)
class _SaveCheckpoint:
    fn: Callable[[], Any]


@dataclass(slots=True)
class _DispatchRegularBatch:
    tools: Any
    config: Any
    remaining_calls: list[Any]
    remaining_contexts: list[Any]
    remaining_indices: list[int]
    reused_by_pos: dict[int, Any]
    dispatch_items: list[tuple[int, Any]]
    offset: int
    record_settled_cb: Callable[[int, Any, Any], None]


@dataclass(slots=True)
class _DispatchSingleTool:
    tools: Any
    call: Any
    ctx: Any


@dataclass(slots=True)
class _AppendStep:
    state: Any
    step: Any


@dataclass(slots=True)
class _YieldStep:
    step: Any


# ── Sync & Async Effect Interpreters ─────────────────────────────


def execute_effect_sync(eff: Any) -> Any:
    """Execute one Sans-I/O loop effect synchronously."""
    from looplet.compact import run_compact
    from looplet.hook_decision import _invoke_hook
    from looplet.prompt_preparation import prepare_prompt
    from looplet.scaffolding import llm_call_with_retry
    from looplet.tools import BaseToolRegistry

    if isinstance(eff, _CallHook):
        return _invoke_hook(eff.hook, eff.slot, *eff.args, _optional_kwargs=eff.optional_kwargs)
    if isinstance(eff, _CallDirect):
        return eff.fn(*eff.args)
    if isinstance(eff, _CallPropose):
        decision = eff.turns.propose(eff.text, eff.step_num)
        if inspect.isawaitable(decision):
            if inspect.iscoroutine(decision):
                decision.close()
            raise TypeError("synchronous assistant policy cannot return an awaitable")
        return decision
    if isinstance(eff, _RunCompact):
        return run_compact(
            eff.service,
            hooks=eff.hooks,
            state=eff.state,
            session_log=eff.session_log,
            llm=eff.llm,
            conversation=eff.conversation,
            step_num=eff.step_num,
            reason=eff.reason,
        )
    if isinstance(eff, _PreparePrompt):
        return prepare_prompt(**eff.kwargs)
    if isinstance(eff, _CallLLM):
        return llm_call_with_retry(eff.llm, eff.prompt, **eff.kwargs)
    if isinstance(eff, _DrainStreamExecutor):
        return eff.executor.results()
    if isinstance(eff, _SaveCheckpoint):
        return eff.fn()
    if isinstance(eff, _DispatchRegularBatch):
        total = len(eff.dispatch_items)
        if eff.config.concurrent_dispatch:
            if type(eff.tools).dispatch_batch is BaseToolRegistry.dispatch_batch:
                fresh = eff.tools.dispatch_batch(
                    eff.remaining_calls,
                    ctx=eff.remaining_contexts,
                    max_workers=eff.config.max_parallel_calls,
                )
            else:
                fresh = eff.tools.dispatch_batch(eff.remaining_calls, ctx=eff.remaining_contexts)
        else:
            fresh = [
                eff.tools.dispatch(c, ctx=c_ctx)
                for c, c_ctx in zip(eff.remaining_calls, eff.remaining_contexts)
            ]
        fresh_iter = iter(fresh)
        return [
            eff.reused_by_pos[p] if p in eff.reused_by_pos else next(fresh_iter)
            for p in range(total)
        ]
    if isinstance(eff, _DispatchSingleTool):
        return eff.tools.dispatch(eff.call, ctx=eff.ctx)
    if isinstance(eff, _AppendStep):
        eff.state.steps.append(eff.step)
        return None
    raise TypeError(f"Unsupported sync effect: {type(eff)!r}")


async def execute_effect_async(eff: Any) -> Any:
    """Execute one Sans-I/O loop effect asynchronously without blocking the event loop."""
    import asyncio

    from looplet._storage import DiskBackedList
    from looplet.async_loop import async_llm_call
    from looplet.checkpoint import _run_persistence
    from looplet.compact import run_compact_async
    from looplet.hook_decision import _invoke_hook_async
    from looplet.prompt_preparation import prepare_prompt_async
    from looplet.tools import BaseToolRegistry

    if isinstance(eff, _CallHook):
        return await _invoke_hook_async(
            eff.hook, eff.slot, *eff.args, _optional_kwargs=eff.optional_kwargs
        )
    if isinstance(eff, _CallDirect):
        raw = eff.fn(*eff.args)
        return (await raw) if inspect.isawaitable(raw) else raw
    if isinstance(eff, _CallPropose):
        raw = eff.turns.propose(eff.text, eff.step_num)
        return (await raw) if inspect.isawaitable(raw) else raw
    if isinstance(eff, _RunCompact):
        return await run_compact_async(
            eff.service,
            hooks=eff.hooks,
            state=eff.state,
            session_log=eff.session_log,
            llm=eff.llm,
            conversation=eff.conversation,
            step_num=eff.step_num,
            reason=eff.reason,
        )
    if isinstance(eff, _PreparePrompt):
        return await prepare_prompt_async(**eff.kwargs)
    if isinstance(eff, _CallLLM):
        return await async_llm_call(eff.llm, eff.prompt, **eff.kwargs)
    if isinstance(eff, _DrainStreamExecutor):
        return await eff.executor.results()
    if isinstance(eff, _SaveCheckpoint):
        return await _run_persistence(eff.fn)
    if isinstance(eff, _DispatchRegularBatch):
        total = len(eff.dispatch_items)
        if eff.config.concurrent_dispatch:
            settled_by_rem_idx: dict[int, Any] = {}
            try:
                if (
                    type(eff.tools).dispatch_batch is not BaseToolRegistry.dispatch_batch
                    and type(eff.tools).async_dispatch_batch
                    is BaseToolRegistry.async_dispatch_batch
                ):
                    fresh = await asyncio.to_thread(
                        eff.tools.dispatch_batch,
                        eff.remaining_calls,
                        ctx=eff.remaining_contexts,
                    )
                elif type(eff.tools).async_dispatch_batch is BaseToolRegistry.async_dispatch_batch:
                    fresh = await eff.tools.async_dispatch_batch(
                        eff.remaining_calls,
                        ctx=eff.remaining_contexts,
                        max_concurrent=eff.config.max_parallel_calls,
                        settled_out=settled_by_rem_idx,
                    )
                else:
                    fresh = await eff.tools.async_dispatch_batch(
                        eff.remaining_calls, ctx=eff.remaining_contexts
                    )
            except asyncio.CancelledError:
                for pos, (index, call) in enumerate(eff.dispatch_items):
                    if pos in eff.reused_by_pos:
                        eff.record_settled_cb(eff.offset + index, call, eff.reused_by_pos[pos])
                for rem_pos, rem_res in sorted(settled_by_rem_idx.items()):
                    eff.record_settled_cb(
                        eff.offset + eff.remaining_indices[rem_pos],
                        eff.remaining_calls[rem_pos],
                        rem_res,
                    )
                raise
        else:
            fresh = []
            try:
                for call, t_ctx in zip(eff.remaining_calls, eff.remaining_contexts):
                    fresh.append(await eff.tools.async_dispatch(call, ctx=t_ctx))
            except asyncio.CancelledError:
                for pos, (index, call) in enumerate(eff.dispatch_items):
                    if pos in eff.reused_by_pos:
                        eff.record_settled_cb(eff.offset + index, call, eff.reused_by_pos[pos])
                for rem_pos, rem_res in enumerate(fresh):
                    eff.record_settled_cb(
                        eff.offset + eff.remaining_indices[rem_pos],
                        eff.remaining_calls[rem_pos],
                        rem_res,
                    )
                raise
        fresh_iter = iter(fresh)
        return [
            eff.reused_by_pos[p] if p in eff.reused_by_pos else next(fresh_iter)
            for p in range(total)
        ]
    if isinstance(eff, _DispatchSingleTool):
        return await eff.tools.async_dispatch(eff.call, ctx=eff.ctx)
    if isinstance(eff, _AppendStep):
        steps = eff.state.steps
        if isinstance(steps, DiskBackedList) and steps._mem is None:
            await _run_persistence(steps.append, eff.step)
        else:
            steps.append(eff.step)
        return None
    raise TypeError(f"Unsupported async effect: {type(eff)!r}")


def run_sync_gen(gen: Generator[Any, Any, Any]) -> Any:
    """Run a non-yielding Sans-I/O helper generator synchronously to completion."""
    sent: Any = None
    throwing: BaseException | None = None
    while True:
        try:
            eff = gen.throw(throwing) if throwing is not None else gen.send(sent)
        except StopIteration as stop:
            return stop.value
        throwing = None
        sent = None
        try:
            sent = execute_effect_sync(eff)
        except BaseException as exc:
            throwing = exc


async def run_async_gen(gen: Generator[Any, Any, Any]) -> Any:
    """Run a non-yielding Sans-I/O helper generator asynchronously to completion."""
    sent: Any = None
    throwing: BaseException | None = None
    while True:
        try:
            eff = gen.throw(throwing) if throwing is not None else gen.send(sent)
        except StopIteration as stop:
            return stop.value
        throwing = None
        sent = None
        try:
            sent = await execute_effect_async(eff)
        except BaseException as exc:
            throwing = exc


def _record_aborted_stream_receipts(state: Any, raw_res: list[Any]) -> None:
    receipts = [
        r.to_dict() for r in raw_res if r.metadata.get("execution_status") != "not_executed"
    ]
    s_meta = getattr(state, "metadata", None)
    if receipts and isinstance(s_meta, dict):
        s_meta.setdefault("speculative_tool_receipts", []).extend(receipts)


def drive_turn_machine_sync(
    gen: Generator[Any, Any, Any],
    *,
    active_stream_box: list[Any] | None = None,
) -> Generator[Any, Any, Any]:
    """PEP 380-faithful synchronous generator driver for ``run_turn_machine``."""
    sent: Any = None
    throwing: BaseException | None = None
    try:
        while True:
            try:
                eff = gen.throw(throwing) if throwing is not None else gen.send(sent)
            except StopIteration as stop:
                return stop.value
            throwing = None
            sent = None
            try:
                if isinstance(eff, _YieldStep):
                    sent = yield eff.step
                else:
                    sent = execute_effect_sync(eff)
            except GeneratorExit:
                gen.close()
                raise
            except BaseException as exc:
                throwing = exc
    finally:
        if active_stream_box and active_stream_box[0] is not None:
            ex, st = active_stream_box[0]
            active_stream_box[0] = None
            ex.discard()
            _record_aborted_stream_receipts(st, ex.results())


async def drive_turn_machine_async(
    gen: Generator[Any, Any, Any],
    *,
    active_stream_box: list[Any] | None = None,
) -> AsyncIterator[Any]:
    """PEP 380-faithful asynchronous generator driver for ``run_turn_machine``."""
    sent: Any = None
    throwing: BaseException | None = None
    try:
        while True:
            try:
                eff = gen.throw(throwing) if throwing is not None else gen.send(sent)
            except StopIteration:
                return
            throwing = None
            sent = None
            try:
                if isinstance(eff, _YieldStep):
                    sent = yield eff.step
                else:
                    sent = await execute_effect_async(eff)
            except GeneratorExit:
                gen.close()
                raise
            except BaseException as exc:
                throwing = exc
    finally:
        if active_stream_box and active_stream_box[0] is not None:
            ex, st = active_stream_box[0]
            active_stream_box[0] = None
            ex.discard()
            _record_aborted_stream_receipts(st, await ex.results())
