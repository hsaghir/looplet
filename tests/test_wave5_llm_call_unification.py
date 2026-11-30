"""Wave 5 tests & dogfooding for unified Sans-I/O LLM call engine."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from looplet.async_loop import async_llm_call
from looplet.backend_contract import TerminalLLMError
from looplet.native_tools import NativeToolPolicy
from looplet.scaffolding import llm_call_with_retry
from looplet.types import CancelToken


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("native", [False, True])
async def test_request_started_false_returns_zero_calls_without_sleep(
    asynchronous: bool, native: bool
) -> None:
    class UnstartedError(RuntimeError):
        request_started = False

    class Backend:
        attempts = 0

        def generate(self, prompt: str, **kwargs: Any) -> str:
            self.attempts += 1
            raise UnstartedError("budget blocked before send")

        generate_with_tools = generate

    backend = Backend()
    if asynchronous:
        sync_fn = backend.generate

        async def _async_gen(prompt: str, **kwargs: Any) -> Any:
            return sync_fn(prompt, **kwargs)

        backend.generate = _async_gen  # type: ignore[method-assign]
        backend.generate_with_tools = _async_gen  # type: ignore[method-assign]

    with (
        patch("looplet.scaffolding.time.sleep") as sync_sleep,
        patch("looplet.async_loop.asyncio.sleep", new_callable=AsyncMock) as async_sleep,
    ):
        kwargs: dict[str, Any] = {
            "max_retries": 3,
            "tools": [{"name": "done"}] if native else None,
        }
        result = (
            await async_llm_call(backend, "go", **kwargs)
            if asynchronous
            else llm_call_with_retry(backend, "go", **kwargs)
        )

    assert not result.ok
    assert isinstance(result.error, UnstartedError)
    assert result.calls == 0
    assert backend.attempts == 1
    assert sync_sleep.call_count == async_sleep.call_count == 0


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_stream_text_with_continuations_accumulates_usage_and_chunks(
    asynchronous: bool,
) -> None:
    class StreamContinueBackend:
        def __init__(self) -> None:
            self.calls = 0
            self.last_stop_reason: str | None = None
            self.last_usage: dict[str, int] = {}

        def stream(
            self,
            prompt: str,
            *,
            max_tokens: Any = None,
            system_prompt: str = "",
            temperature: Any = None,
            accepted_flag: str = "",
        ) -> Any:
            assert accepted_flag == "ok"
            self.calls += 1
            self.last_stop_reason = "max_tokens"
            self.last_usage = {"input": 10, "output": 5}
            if asynchronous:

                async def _agen() -> Any:
                    yield "part-1 "
                    yield "part-2 "

                return _agen()
            return iter(["part-1 ", "part-2 "])

        def generate(
            self,
            prompt: str,
            *,
            max_tokens: Any = None,
            system_prompt: str = "",
            temperature: Any = None,
            accepted_flag: str = "",
        ) -> Any:
            assert accepted_flag == "ok"
            self.calls += 1
            self.last_stop_reason = "stop"
            self.last_usage = {"input": 20, "output": 4}
            if asynchronous:

                async def _done() -> str:
                    return "part-3"

                return _done()
            return "part-3"

    backend = StreamContinueBackend()
    chunks: list[tuple[str, int]] = []
    kwargs: dict[str, Any] = {
        "max_continuations": 2,
        "generate_kwargs": {"accepted_flag": "ok", "ignored_flag": "nope"},
        "on_chunk": lambda c, i: chunks.append((c, i)),
        "native_policy": NativeToolPolicy(enabled=False),
    }
    result = (
        await async_llm_call(backend, "hello", **kwargs)
        if asynchronous
        else llm_call_with_retry(backend, "hello", **kwargs)
    )

    assert result.ok
    assert result.text == "part-1 part-2 part-3"
    assert result.continuations == 1
    assert result.stop_reason == "stop"
    assert result.usage == {"input": 30, "output": 9}
    assert chunks == [("part-1 ", 0), ("part-2 ", 1)]


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_on_stream_reset_veto_prevents_retry_after_partial_stream(
    asynchronous: bool,
) -> None:
    class FlakyNativeBackend:
        def __init__(self) -> None:
            self.attempts = 0

        def generate_with_tools(self, prompt: str, **kwargs: Any) -> Any:
            self.attempts += 1
            if asynchronous:

                async def _fail() -> Any:
                    raise ConnectionError("stream failed after side effect")

                return _fail()
            raise ConnectionError("stream failed after side effect")

    backend = FlakyNativeBackend()
    with (
        patch("looplet.scaffolding.time.sleep") as sync_sleep,
        patch("looplet.async_loop.asyncio.sleep", new_callable=AsyncMock) as async_sleep,
    ):
        result = (
            await async_llm_call(
                backend,
                "go",
                tools=[{"name": "done"}],
                max_retries=3,
                on_stream_reset=lambda: False,
            )
            if asynchronous
            else llm_call_with_retry(
                backend,
                "go",
                tools=[{"name": "done"}],
                max_retries=3,
                on_stream_reset=lambda: False,
            )
        )

    assert not result.ok
    assert isinstance(result.error, ConnectionError)
    assert backend.attempts == 1
    assert sync_sleep.call_count == async_sleep.call_count == 0


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_cancel_token_stops_between_retries_without_extra_call(
    asynchronous: bool,
) -> None:
    token = CancelToken()

    class CancellingBackend:
        attempts = 0

        def generate(self, prompt: str, **kwargs: Any) -> Any:
            self.attempts += 1
            token.cancel()
            if asynchronous:

                async def _fail() -> str:
                    raise ConnectionError("transient")

                return _fail()
            raise ConnectionError("transient")

    backend = CancellingBackend()
    with (
        patch("looplet.scaffolding.time.sleep"),
        patch("looplet.async_loop.asyncio.sleep", new_callable=AsyncMock),
    ):
        result = (
            await async_llm_call(backend, "go", max_retries=3, cancel_token=token)
            if asynchronous
            else llm_call_with_retry(backend, "go", max_retries=3, cancel_token=token)
        )

    assert not result.ok
    assert backend.attempts == 1
    assert "cancelled" in str(result.error).lower()


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_terminal_llm_error_never_retries(asynchronous: bool) -> None:
    class TerminalBackend:
        attempts = 0

        def generate(self, prompt: str, **kwargs: Any) -> Any:
            self.attempts += 1
            err = TerminalLLMError("hard stop", termination_reason="budget_exceeded")
            if asynchronous:

                async def _fail() -> str:
                    raise err

                return _fail()
            raise err

    backend = TerminalBackend()
    with (
        patch("looplet.scaffolding.time.sleep") as sync_sleep,
        patch("looplet.async_loop.asyncio.sleep", new_callable=AsyncMock) as async_sleep,
    ):
        result = (
            await async_llm_call(backend, "go", max_retries=3)
            if asynchronous
            else llm_call_with_retry(backend, "go", max_retries=3)
        )

    assert not result.ok
    assert result.failure_reason == "budget_exceeded"
    assert backend.attempts == 1
    assert sync_sleep.call_count == async_sleep.call_count == 0
