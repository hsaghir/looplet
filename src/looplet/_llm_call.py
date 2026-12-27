"""Shared Sans-I/O LLM call, retry, streaming, and continuation state machine."""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass
from typing import Any, Callable, Generator

from looplet.backend_contract import TerminalLLMError
from looplet.backend_contract import attempt_limit as _attempt_limit
from looplet.native_tools import NativeToolPolicy, NativeToolUnsupportedError

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _InvokeModel:
    method_name: str
    prompt: str
    kwargs: dict[str, Any]


@dataclass(slots=True)
class _StreamText:
    prompt: str
    kwargs: dict[str, Any]
    on_chunk: Callable[[str, int], None]


@dataclass(slots=True)
class _SleepBackoff:
    wait_s: float


def _build_call_kwargs(
    fn: Any,
    *,
    base_kwargs: dict[str, Any],
    generate_kwargs: dict[str, Any] | None,
    llm: Any,
    method_name: str,
    cancel_token: Any | None,
    cache_breakpoints: list[Any] | None,
    on_chunk: Callable[[str, int], None] | None = None,
    on_tool_call: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    from looplet.scaffolding import _accepts_kwarg, _backend_accepts_cancel_token

    kwargs = dict(base_kwargs)
    if generate_kwargs and fn is not None:
        for key, value in generate_kwargs.items():
            if _accepts_kwarg(fn, key):
                kwargs[key] = value
    if cancel_token is not None and _backend_accepts_cancel_token(llm, method_name):
        kwargs["cancel_token"] = cancel_token
    if cache_breakpoints and fn is not None and _accepts_kwarg(fn, "cache_breakpoints"):
        kwargs["cache_breakpoints"] = cache_breakpoints
    if on_chunk is not None and fn is not None and _accepts_kwarg(fn, "on_chunk"):
        kwargs["on_chunk"] = on_chunk
    if on_tool_call is not None and fn is not None and _accepts_kwarg(fn, "on_tool_call"):
        kwargs["on_tool_call"] = on_tool_call
    return kwargs


def _add_numeric_usage(target: dict[str, Any], raw_usage: Any) -> dict[str, Any]:
    usage_copy = dict(raw_usage) if isinstance(raw_usage, dict) else {}
    for key, value in usage_copy.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            target[key] = target.get(key, 0) + value
    return usage_copy


def run_llm_call_machine(
    llm: Any,
    prompt: str,
    *,
    max_tokens: int | None = None,
    system_prompt: str = "",
    temperature: float | None = None,
    max_retries: int = 2,
    tools: list[dict[str, Any]] | None = None,
    native_policy: NativeToolPolicy | None = None,
    cancel_token: Any | None = None,
    max_continuations: int = 0,
    cache_breakpoints: list[Any] | None = None,
    generate_kwargs: dict[str, Any] | None = None,
    should_continue: Callable[[], bool] | None = None,
    on_chunk: Callable[[str, int], None] | None = None,
    on_tool_call: Callable[[dict[str, Any]], None] | None = None,
    on_stream_reset: Callable[[], bool | None] | None = None,
    retry_backoff_base: float = 1.0,
    mode_label: str = "LLM",
) -> Generator[Any, Any, Any]:
    """Unified Sans-I/O generator for sync and async LLM calls with retry/recovery."""
    from looplet.scaffolding import (
        LLMResult,
        _is_non_retryable_http_error,
        _is_prompt_too_long,
        _is_terminal_llm_error,
        _native_llm_result,
        _NativeTurnRecovery,
    )

    if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
        return LLMResult(None, RuntimeError("cancelled before LLM call"))

    policy = native_policy or NativeToolPolicy()
    if (
        tools is not None
        and policy.enabled
        and not policy.demoted
        and not policy.should_use(llm, tools)
    ):
        return LLMResult(
            None,
            NativeToolUnsupportedError(
                "Backend does not support native tool calls; set use_native_tools=False "
                "to explicitly use JSON-text tool calls"
            ),
            native_requested=True,
        )

    use_native = policy.should_use(llm, tools)
    attempt_limit = _attempt_limit(llm, max_retries)
    last_error: Exception | None = None
    native_attempted = False
    recovery: _NativeTurnRecovery | None = None
    text_attempts = 0
    failed_text_calls: list[dict[str, Any]] = []

    for attempt in range(attempt_limit):
        if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
            return LLMResult(
                None,
                RuntimeError("cancelled during retry backoff"),
                calls=text_attempts if recovery is None else recovery.calls,
                model_calls=failed_text_calls if recovery is None else list(recovery.model_calls),
            )
        if attempt > 0 and should_continue is not None and not should_continue():
            return LLMResult(
                None,
                RuntimeError("deadline exceeded during retry backoff"),
                calls=text_attempts if recovery is None else recovery.calls,
                model_calls=failed_text_calls if recovery is None else list(recovery.model_calls),
            )
        if attempt > 0 and on_stream_reset is not None:
            on_stream_reset()
        try:
            if use_native:
                native_attempted = True
                native_fn = getattr(llm, "generate_with_tools", None)
                call_kwargs = _build_call_kwargs(
                    native_fn,
                    base_kwargs={
                        "tools": tools,
                        "max_tokens": max_tokens,
                        "system_prompt": system_prompt,
                        "temperature": temperature,
                    },
                    generate_kwargs=generate_kwargs,
                    llm=llm,
                    method_name="generate_with_tools",
                    cancel_token=cancel_token,
                    cache_breakpoints=cache_breakpoints,
                    on_chunk=on_chunk,
                    on_tool_call=on_tool_call,
                )
                if recovery is None:
                    recovery = _NativeTurnRecovery(llm, max_continuations)
                recovery.begin_call(prompt)
                blocks = yield _InvokeModel("generate_with_tools", prompt, call_kwargs)
                recovery.observe_usage(llm, blocks)
                stop = getattr(llm, "last_stop_reason", None)
                while stop == "max_tokens":
                    if on_stream_reset is not None and on_stream_reset() is False:
                        break
                    if should_continue is not None and not should_continue():
                        break
                    if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                        raise TerminalLLMError(
                            "Native recovery cancelled", termination_reason="cancelled"
                        )
                    next_options = recovery.restart_options(call_kwargs)
                    if next_options is None:
                        break
                    call_kwargs = next_options
                    recovery.begin_call(prompt)
                    blocks = yield _InvokeModel("generate_with_tools", prompt, call_kwargs)
                    recovery.observe_usage(llm, blocks)
                    stop = getattr(llm, "last_stop_reason", None)
                return recovery.finish(_native_llm_result(blocks, stop, recovery.continuations))

            stream_fn: Any = (
                getattr(llm, "stream", None)
                if on_chunk is not None and getattr(llm, "stream_in_loop", True)
                else None
            )
            text_attempts += 1
            if callable(stream_fn) and on_chunk is not None:
                stream_kwargs = _build_call_kwargs(
                    stream_fn,
                    base_kwargs={
                        "max_tokens": max_tokens,
                        "system_prompt": system_prompt,
                        "temperature": temperature,
                    },
                    generate_kwargs=generate_kwargs,
                    llm=llm,
                    method_name="stream",
                    cancel_token=cancel_token,
                    cache_breakpoints=cache_breakpoints,
                )
                text = yield _StreamText(prompt, stream_kwargs, on_chunk)
                call_kwargs = stream_kwargs
            else:
                gen_fn = getattr(llm, "generate", None)
                call_kwargs = _build_call_kwargs(
                    gen_fn,
                    base_kwargs={
                        "max_tokens": max_tokens,
                        "system_prompt": system_prompt,
                        "temperature": temperature,
                    },
                    generate_kwargs=generate_kwargs,
                    llm=llm,
                    method_name="generate",
                    cancel_token=cancel_token,
                    cache_breakpoints=cache_breakpoints,
                )
                text = yield _InvokeModel("generate", prompt, call_kwargs)

            text_usage: dict[str, Any] = {}
            first_usage = _add_numeric_usage(text_usage, getattr(llm, "last_usage", None))
            text_calls = [*failed_text_calls, {"usage": first_usage}]
            stop = getattr(llm, "last_stop_reason", None)
            continuations = 0
            acc_text: str = text if isinstance(text, str) else ""
            while (
                max_continuations > 0
                and continuations < max_continuations
                and stop == "max_tokens"
                and isinstance(acc_text, str)
            ):
                if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                    break
                if should_continue is not None and not should_continue():
                    break
                cont_prompt = (
                    prompt
                    + "\n\n[assistant partial output so far]\n"
                    + acc_text
                    + "\n\n[continue from exactly where you left off; "
                    "do not repeat any prior text]"
                )
                more = yield _InvokeModel("generate", cont_prompt, dict(call_kwargs))
                if not isinstance(more, str):
                    break
                cont_usage = _add_numeric_usage(text_usage, getattr(llm, "last_usage", None))
                text_calls.append({"usage": cont_usage})
                acc_text = acc_text + more
                stop = getattr(llm, "last_stop_reason", None)
                continuations += 1
            final_text: Any = acc_text if continuations > 0 else text
            return LLMResult(
                final_text,
                calls=max(1, text_attempts),
                stop_reason=stop,
                continuations=continuations,
                native_requested=bool(tools is not None and policy.enabled),
                native_attempted=native_attempted,
                native_succeeded=False,
                usage=text_usage or None,
                model_calls=text_calls,
            )
        except Exception as exc:
            last_error = exc
            if getattr(exc, "request_started", None) is False:
                if recovery is not None:
                    recovery.calls -= 1
                    recovery.model_calls.pop()
                    return recovery.finish(LLMResult(None, exc))
                text_attempts = max(0, text_attempts - 1)
                return LLMResult(None, exc, calls=text_attempts, model_calls=failed_text_calls)
            if recovery is None:
                failed_text_calls.append({"usage": {}})
            if recovery is not None and (
                _is_terminal_llm_error(exc)
                or attempt >= attempt_limit - 1
                or (on_stream_reset is not None and on_stream_reset() is False)
            ):
                return recovery.finish(
                    LLMResult(None, exc, native_requested=True, native_attempted=True)
                )
            if (
                isinstance(exc, TerminalLLMError)
                or type(exc).__name__ == "ChildRunLimitExceeded"
                or _is_non_retryable_http_error(exc)
            ):
                logger.warning("Backend stopped (not retrying): %s", exc)
                return LLMResult(
                    None,
                    exc,
                    calls=max(1, text_attempts),
                    native_requested=bool(tools is not None and policy.enabled),
                    native_attempted=native_attempted,
                    model_calls=failed_text_calls,
                )
            if _is_prompt_too_long(exc):
                logger.warning("Prompt too long (not retrying): %s", exc)
                return LLMResult(
                    None, exc, calls=max(1, text_attempts), model_calls=failed_text_calls
                )
            if use_native and isinstance(exc, NativeToolUnsupportedError):
                logger.error("Native tool call unsupported; set use_native_tools=False: %s", exc)
                return LLMResult(None, exc, native_requested=True, native_attempted=True)
            if type(exc).__name__ == "LLMResponsesExhausted":
                logger.warning("Mock LLM exhausted (not retrying): %s", exc)
                return LLMResult(
                    None, exc, calls=max(1, text_attempts), model_calls=failed_text_calls
                )
            if use_native:
                if attempt < max_retries:
                    wait = retry_backoff_base * (2**attempt)
                    logger.warning(
                        "%s native LLM call failed (attempt %d/%d): %s - retrying in %.1fs",
                        mode_label,
                        attempt + 1,
                        max_retries + 1,
                        exc,
                        wait,
                    )
                    yield _SleepBackoff(wait)
                    continue
                return LLMResult(
                    None,
                    exc,
                    native_requested=bool(tools is not None and policy.enabled),
                    native_attempted=native_attempted,
                )
            if attempt < attempt_limit - 1:
                wait = retry_backoff_base * (2**attempt)
                logger.warning(
                    "%s LLM call failed (attempt %d/%d): %s - retrying in %.1fs",
                    mode_label,
                    attempt + 1,
                    max_retries + 1,
                    exc,
                    wait,
                )
                yield _SleepBackoff(wait)
            else:
                logger.error(
                    "%s LLM call failed after %d attempts: %s",
                    mode_label,
                    max_retries + 1,
                    last_error,
                )
                return LLMResult(
                    None,
                    last_error,
                    calls=max(1, text_attempts),
                    model_calls=failed_text_calls,
                )
    return LLMResult(
        None,
        last_error,
        calls=max(1, text_attempts) if text_attempts else 1,
        model_calls=failed_text_calls,
    )


def _exec_sync_effect(
    eff: Any,
    *,
    llm: Any,
    sleep_fn: Callable[[float], Any],
) -> Any:
    if isinstance(eff, _InvokeModel):
        return getattr(llm, eff.method_name)(eff.prompt, **eff.kwargs)
    if isinstance(eff, _StreamText):
        chunks: list[str] = []
        for idx, chunk in enumerate(llm.stream(eff.prompt, **eff.kwargs)):
            if isinstance(chunk, str) and chunk:
                eff.on_chunk(chunk, idx)
                chunks.append(chunk)
        return "".join(chunks)
    if isinstance(eff, _SleepBackoff):
        sleep_fn(eff.wait_s)
        return None
    raise TypeError(f"Unsupported LLM call effect: {type(eff).__name__}")


async def _exec_async_effect(
    eff: Any,
    *,
    llm: Any,
    sleep_fn: Callable[[float], Any],
) -> Any:
    if isinstance(eff, _InvokeModel):
        res = getattr(llm, eff.method_name)(eff.prompt, **eff.kwargs)
        if inspect.isawaitable(res):
            res = await res
        return res
    if isinstance(eff, _StreamText):
        stream_out: Any = llm.stream(eff.prompt, **eff.kwargs)
        if inspect.isawaitable(stream_out):
            stream_out = await stream_out
        chunks: list[str] = []
        if hasattr(stream_out, "__aiter__"):
            idx = 0
            async for chunk in stream_out:
                if isinstance(chunk, str) and chunk:
                    eff.on_chunk(chunk, idx)
                    chunks.append(chunk)
                    idx += 1
        else:
            for idx, chunk in enumerate(stream_out):
                if isinstance(chunk, str) and chunk:
                    eff.on_chunk(chunk, idx)
                    chunks.append(chunk)
        return "".join(chunks)
    if isinstance(eff, _SleepBackoff):
        await sleep_fn(eff.wait_s)
        return None
    raise TypeError(f"Unsupported LLM call effect: {type(eff).__name__}")


def drive_llm_call_sync(
    machine: Generator[Any, Any, Any],
    *,
    llm: Any,
    sleep_fn: Callable[[float], Any],
) -> Any:
    """Execute a ``run_llm_call_machine`` generator synchronously."""
    sent: Any = None
    pending_exc: BaseException | None = None
    while True:
        try:
            eff = machine.throw(pending_exc) if pending_exc is not None else machine.send(sent)
            pending_exc = None
        except StopIteration as stop:
            return stop.value
        try:
            sent = _exec_sync_effect(eff, llm=llm, sleep_fn=sleep_fn)
        except BaseException as exc:
            pending_exc = exc


async def drive_llm_call_async(
    machine: Generator[Any, Any, Any],
    *,
    llm: Any,
    sleep_fn: Callable[[float], Any],
) -> Any:
    """Execute a ``run_llm_call_machine`` generator asynchronously."""
    sent: Any = None
    pending_exc: BaseException | None = None
    while True:
        try:
            eff = machine.throw(pending_exc) if pending_exc is not None else machine.send(sent)
            pending_exc = None
        except StopIteration as stop:
            return stop.value
        try:
            sent = await _exec_async_effect(eff, llm=llm, sleep_fn=sleep_fn)
        except BaseException as exc:
            pending_exc = exc
