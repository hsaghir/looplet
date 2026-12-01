"""Sync, async, and streaming OpenAI Chat Completions backend adapters."""

from __future__ import annotations

import json
import os
from typing import Any, AsyncGenerator, Callable, Generator, Sequence

from looplet._backend_common import (
    _attach_stream_partial_state,
    _begin_request,
    _capture_response,
    _conversation_messages,
    _ConversationBackend,
    _resolve_backends_callable,
    _resolve_max_tokens,
)
from looplet.backend_contract import (
    BackendRequestPolicy,
    _record_response_capture,
)


def _chat_conversation_messages(
    backend: Any,
    prompt: str,
    *,
    native_blocks: bool,
    images: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    fn = _resolve_backends_callable("_conversation_messages", _conversation_messages)
    return fn(backend, prompt, native_blocks=native_blocks, images=images)


def _to_openai_tools(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Anthropic-style schemas to OpenAI function-tool format."""
    out: list[dict[str, Any]] = []
    for s in schemas:
        out.append(
            {
                "type": "function",
                "function": {
                    "name": s["name"],
                    "description": s.get("description", ""),
                    "parameters": s.get("input_schema", {"type": "object", "properties": {}}),
                },
            }
        )
    return out


def _openai_message_text(message: Any) -> str:
    """Extract visible text from string or multipart compatible responses."""
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        )
    return ""


def _openai_message_to_blocks(message: Any) -> list[dict[str, Any]]:
    """Normalise an OpenAI chat.completion message to Anthropic-style blocks.

    Builds a list containing an optional ``{"type":"text"}`` block followed by
    zero or more ``{"type":"tool_use"}`` blocks.  JSON-decodes the
    ``function.arguments`` string into an ``input`` dict; on malformed JSON,
    keeps the raw string under ``_raw_arguments`` for debugging.
    """
    blocks: list[dict[str, Any]] = []
    reasoning = getattr(message, "reasoning_content", None)
    if isinstance(reasoning, str) and reasoning:
        blocks.append({"type": "reasoning", "text": reasoning})
    refusal = getattr(message, "refusal", None)
    if isinstance(refusal, str) and refusal:
        blocks.append({"type": "refusal", "refusal": refusal})
    text = _openai_message_text(message)
    if text:
        blocks.append({"type": "text", "text": text})

    tool_calls = getattr(message, "tool_calls", None) or []
    for tc in tool_calls:
        fn = getattr(tc, "function", None)
        name = getattr(fn, "name", "") if fn is not None else ""
        raw_args = getattr(fn, "arguments", "") if fn is not None else ""
        try:
            input_args = json.loads(raw_args) if raw_args else {}
            if not isinstance(input_args, dict):
                input_args = {}
        except (ValueError, TypeError):
            input_args = {"_raw_arguments": raw_args}
        blocks.append(
            {
                "type": "tool_use",
                "id": getattr(tc, "id", "") or "",
                "name": name,
                "input": input_args,
            }
        )
    return blocks


def _openai_prompt_cache_key(cache_breakpoints: list[Any]) -> str:
    """Derive a stable OpenAI ``prompt_cache_key`` from looplet cache breakpoints.

    OpenAI caches prompt prefixes automatically; ``prompt_cache_key`` only steers
    routing so repeat requests that share the same stable prefix land on the same
    cache. The per-section fingerprints are already stable across turns, so we
    concatenate them into one deterministic key.
    """
    parts = [h for h in (getattr(bp, "hash", "") for bp in cache_breakpoints) if h]
    return "looplet-" + "-".join(parts)


class OpenAIBackend(_ConversationBackend):
    """Sync LLM backend for OpenAI-compatible APIs.

    Args:
        client: An ``openai.OpenAI`` client instance. Optional if
            ``base_url`` and ``api_key`` are provided instead.
        model: Model name (e.g. ``"gpt-4o"``, ``"gpt-4o-mini"``).
        default_max_tokens: Default max_tokens sent to the API.
            ``None`` (default) means "don't send max_tokens, let the
            provider decide." Set to an int to cap every call.
        base_url: Convenience shorthand - when provided without ``client``,
            an ``openai.OpenAI(base_url=..., api_key=...)`` client is
            created automatically. Most users hit this friction point
            immediately: ``OpenAIBackend(base_url="...", api_key="...")``
            is the natural first attempt but used to fail.
        api_key: API key for the auto-created client.

    Example (explicit client)::

        from openai import OpenAI
        llm = OpenAIBackend(OpenAI(), model="gpt-4o")

    Example (convenience)::

        llm = OpenAIBackend(base_url="http://localhost:8080/v1",
                            api_key="x", model="gpt-4o")
    """

    _provider = "openai"
    request_policy = BackendRequestPolicy(manages_retries=True, supports_single_model_request=True)

    def __init__(
        self,
        client: Any = None,
        *,
        model: str = "gpt-4o",
        default_max_tokens: int | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        tool_choice: str = "auto",
        use_prompt_cache_key: bool = False,
        request_options: dict[str, Any] | None = None,
    ) -> None:
        self.configure_request_options(request_options)
        if client is None:
            from openai import OpenAI  # noqa: PLC0415

            kwargs: dict[str, Any] = {}
            if base_url is not None:
                kwargs["base_url"] = base_url
            if api_key is not None:
                kwargs["api_key"] = api_key
            # ``OpenAI()`` itself reads ``OPENAI_API_KEY``/``OPENAI_BASE_URL``
            # from the environment when neither is supplied, so passing
            # only ``model=...`` is enough for the canonical cloud path.
            client = OpenAI(**kwargs)
        self._client = client
        self._model = model
        self._default_max_tokens = default_max_tokens
        self._tool_choice = tool_choice
        self._use_prompt_cache_key = use_prompt_cache_key

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        default_max_tokens: int | None = None,
        tool_choice: str = "auto",
    ) -> "OpenAIBackend":
        """Build an :class:`OpenAIBackend` from environment variables.

        Reads ``OPENAI_API_KEY``, ``OPENAI_BASE_URL`` (optional, e.g.
        for a local proxy), and ``OPENAI_MODEL`` (optional, falls back
        to ``"gpt-4o"`` or the explicit ``model=`` arg).  Equivalent to
        the manual two-step::

            from openai import OpenAI
            llm = OpenAIBackend(OpenAI(), model=os.environ["OPENAI_MODEL"])

        Raises ``RuntimeError`` upfront when neither ``OPENAI_API_KEY``
        nor ``OPENAI_BASE_URL`` is set, instead of letting the OpenAI
        SDK fail later with a less actionable error.
        """
        api_key = os.environ.get("OPENAI_API_KEY")
        base_url = os.environ.get("OPENAI_BASE_URL")
        if not api_key and not base_url:
            raise RuntimeError(
                "OpenAIBackend.from_env(): set OPENAI_API_KEY (cloud) "
                "or OPENAI_BASE_URL (local proxy / Ollama / vLLM). "
                "Both are missing in the environment."
            )
        # Local-server convention (Ollama / vLLM / llama.cpp): when
        # BASE_URL is set without a key, the SDK still requires a
        # non-empty string so default to a sentinel.
        if not api_key and base_url:
            api_key = "x"
        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model or os.environ.get("OPENAI_MODEL", "gpt-4o"),
            default_max_tokens=default_max_tokens,
            tool_choice=tool_choice,
        )

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
        cache_breakpoints: list[Any] | None = None,
    ) -> str:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(
            _chat_conversation_messages(self, prompt, native_blocks=False, images=images)
        )

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
        }
        _mt = _resolve_max_tokens(max_tokens, self._default_max_tokens)
        if _mt is not None:
            kwargs["max_tokens"] = _mt
        if self._use_prompt_cache_key and cache_breakpoints:
            kwargs["extra_body"] = {"prompt_cache_key": _openai_prompt_cache_key(cache_breakpoints)}

        _begin_request(self, kwargs)
        response = self._request_client().chat.completions.create(**kwargs)
        self._record_usage(response)
        return _openai_message_text(response.choices[0].message)

    def generate_with_tools(
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
        cache_breakpoints: list[Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Native tool calling via OpenAI ``tools`` parameter.

        Returns Anthropic-normalised content blocks so the loop can use
        ``parse_native_tool_use`` uniformly regardless of provider.
        """
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(
            _chat_conversation_messages(self, prompt, native_blocks=False, images=images)
        )

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "tools": _to_openai_tools(tools),
            "tool_choice": self._tool_choice,
        }
        _mt = _resolve_max_tokens(max_tokens, self._default_max_tokens)
        if _mt is not None:
            kwargs["max_tokens"] = _mt
        if self._use_prompt_cache_key and cache_breakpoints:
            kwargs["extra_body"] = {"prompt_cache_key": _openai_prompt_cache_key(cache_breakpoints)}

        _begin_request(self, kwargs)
        response = self._request_client().chat.completions.create(**kwargs)
        self._record_usage(response)
        return _openai_message_to_blocks(response.choices[0].message)

    def _record_usage(self, response: Any) -> None:
        """Stash usage on ``self.last_usage`` for cost tracking.

        Imports ``looplet.cost.extract_usage`` lazily to avoid a hard
        dependency from backends ↔ cost.
        """
        _capture_response(self, response)


class OpenAIStreamingBackend(OpenAIBackend):
    """OpenAI backend with token-level streaming support.

    Extends ``OpenAIBackend`` with a ``stream()`` method that yields
    text chunks as they arrive from the API.  The ``generate()`` method
    still works for non-streaming use.

    Usage::

        llm = OpenAIStreamingBackend(client, model="gpt-4o")

        # Streaming
        for chunk in llm.stream("prompt", system_prompt="..."):
            print(chunk, end="")

        # Non-streaming (inherited from OpenAIBackend)
        full = llm.generate("prompt")
    """

    stream_in_loop = True

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
    ) -> Generator[str, None, None]:
        """Yield text chunks as they arrive from the API."""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(
            _chat_conversation_messages(self, prompt, native_blocks=False, images=images)
        )

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        _mt = _resolve_max_tokens(max_tokens, self._default_max_tokens)
        if _mt is not None:
            kwargs["max_tokens"] = _mt

        _begin_request(self, kwargs)
        response = self._request_client().chat.completions.create(**kwargs)
        last_chunk: Any = None
        usage_chunk: Any = None
        stop_reason: str | None = None
        try:
            for chunk in response:
                last_chunk = chunk
                if getattr(chunk, "usage", None) is not None or (
                    isinstance(chunk, dict) and chunk.get("usage") is not None
                ):
                    usage_chunk = chunk
                choices = getattr(chunk, "choices", None) or []
                if choices:
                    fr = getattr(choices[0], "finish_reason", None)
                    if isinstance(fr, str) and fr:
                        stop_reason = fr
                delta = getattr(choices[0], "delta", None) if choices else None
                text = _openai_message_text(delta)
                if text:
                    yield text
            captured_chunk = usage_chunk if usage_chunk is not None else last_chunk
            if captured_chunk is not None:
                _capture_response(self, captured_chunk)
            if stop_reason is not None:
                self.last_stop_reason = {
                    "length": "max_tokens",
                    "end_turn": "stop",
                    "content_filter": "refusal",
                }.get(stop_reason, stop_reason)
        finally:
            close = getattr(response, "close", None)
            if close is not None:
                close()

    def stream_with_tools(
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
        cache_breakpoints: list[Any] | None = None,
        on_chunk: Callable[[str, int], None] | None = None,
        on_tool_call: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Stream text chunks and completed native calls.

        Callbacks include each call's index after the provider completion marker.
        """
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(
            _chat_conversation_messages(self, prompt, native_blocks=False, images=images)
        )

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "tools": _to_openai_tools(tools),
            "tool_choice": self._tool_choice,
            "stream": True,
        }
        _mt = _resolve_max_tokens(max_tokens, self._default_max_tokens)
        if _mt is not None:
            kwargs["max_tokens"] = _mt
        if self._use_prompt_cache_key and cache_breakpoints:
            kwargs["extra_body"] = {"prompt_cache_key": _openai_prompt_cache_key(cache_breakpoints)}

        _begin_request(self, kwargs)
        stream_resp = self._request_client().chat.completions.create(**kwargs)
        try:
            blocks, stop_reason, last_chunk = _consume_openai_tool_stream(
                stream_resp, on_chunk=on_chunk, on_tool_call=on_tool_call
            )
        except BaseException as exc:
            partial_chunk = getattr(exc, "_looplet_partial_chunk", None)
            partial_blocks = getattr(exc, "_looplet_partial_blocks", None)
            if partial_chunk is not None:
                _capture_response(self, partial_chunk)
            if partial_chunk is not None or partial_blocks:
                self.last_stop_reason = "stream_error"
                _record_response_capture(self.last_response, "stream_error", self.last_usage)
            raise
        finally:
            close = getattr(stream_resp, "close", None)
            if close is not None:
                close()
        if last_chunk is not None:
            _capture_response(self, last_chunk)
        if stop_reason is not None:
            self.last_stop_reason = {
                "length": "max_tokens",
                "end_turn": "stop",
                "tool_calls": "tool_use",
                "content_filter": "refusal",
            }.get(stop_reason, stop_reason)
        return blocks

    def generate_with_tools(
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
        cache_breakpoints: list[Any] | None = None,
        on_chunk: Callable[[str, int], None] | None = None,
        on_tool_call: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        if on_chunk is not None or on_tool_call is not None:
            return self.stream_with_tools(
                prompt,
                tools=tools,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
                temperature=temperature,
                images=images,
                cache_breakpoints=cache_breakpoints,
                on_chunk=on_chunk,
                on_tool_call=on_tool_call,
            )
        return super().generate_with_tools(
            prompt,
            tools=tools,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
            cache_breakpoints=cache_breakpoints,
        )


def _finalize_streamed_tool_entry(entry: dict[str, Any]) -> dict[str, Any]:
    raw_args = "".join(entry["arg_parts"])
    try:
        input_args = json.loads(raw_args) if raw_args else {}
        if not isinstance(input_args, dict):
            input_args = {}
    except (ValueError, TypeError):
        input_args = {"_raw_arguments": raw_args}
    return {
        "type": "tool_use",
        "id": entry["id"],
        "name": entry["name"],
        "input": input_args,
    }


class _OpenAIToolStreamAssembler:
    """Sans-I/O chunk accumulator shared by sync and async OpenAI tool streams."""

    def __init__(
        self,
        *,
        on_chunk: Callable[[str, int], None] | None = None,
        on_tool_call: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._on_chunk = on_chunk
        self._on_tool_call = on_tool_call
        self._text_parts: list[str] = []
        self._chunk_index = 0
        self._tool_entries: dict[int, dict[str, Any]] = {}
        self._emitted_indices: set[int] = set()
        self._ordered_tool_blocks: list[dict[str, Any]] = []
        self.stop_reason: str | None = None
        self.last_chunk: Any = None
        self.usage_chunk: Any = None

    def _emit_tool_index(self, idx: int) -> None:
        if idx in self._emitted_indices:
            return
        self._emitted_indices.add(idx)
        block = _finalize_streamed_tool_entry(self._tool_entries[idx])
        self._ordered_tool_blocks.append(block)
        if self._on_tool_call is not None:
            self._on_tool_call({**block, "index": idx})

    def feed(self, chunk: Any) -> None:
        self.last_chunk = chunk
        if getattr(chunk, "usage", None) is not None or (
            isinstance(chunk, dict) and chunk.get("usage") is not None
        ):
            self.usage_chunk = chunk
        choices = getattr(chunk, "choices", None) or []
        if not choices:
            return
        choice = choices[0]
        fr = getattr(choice, "finish_reason", None)
        if isinstance(fr, str) and fr:
            self.stop_reason = fr
        delta = getattr(choice, "delta", None)
        if delta is not None:
            text = _openai_message_text(delta)
            if text:
                if self._on_chunk is not None:
                    self._on_chunk(text, self._chunk_index)
                self._chunk_index += 1
                self._text_parts.append(text)
            tc_deltas = getattr(delta, "tool_calls", None) or []
            for tc_delta in tc_deltas:
                idx = getattr(tc_delta, "index", None)
                if not isinstance(idx, int):
                    idx = 0
                entry = self._tool_entries.setdefault(idx, {"id": "", "name": "", "arg_parts": []})
                tc_id = getattr(tc_delta, "id", None)
                if isinstance(tc_id, str) and tc_id:
                    entry["id"] = tc_id
                fn = getattr(tc_delta, "function", None)
                if fn is not None:
                    fn_name = getattr(fn, "name", None)
                    if isinstance(fn_name, str) and fn_name:
                        entry["name"] += fn_name
                    fn_args = getattr(fn, "arguments", None)
                    if isinstance(fn_args, str) and fn_args:
                        entry["arg_parts"].append(fn_args)

        if fr == "tool_calls":
            for idx in sorted(self._tool_entries):
                self._emit_tool_index(idx)

    def finish(self) -> tuple[list[dict[str, Any]], str | None, Any]:
        if (
            self._tool_entries
            and len(self._emitted_indices) < len(self._tool_entries)
            and self.stop_reason is None
        ):
            self.stop_reason = "incomplete"
        blocks: list[dict[str, Any]] = []
        full_text = "".join(self._text_parts)
        if full_text:
            blocks.append({"type": "text", "text": full_text})
        blocks.extend(self._ordered_tool_blocks)
        captured_chunk = self.usage_chunk if self.usage_chunk is not None else self.last_chunk
        return blocks, self.stop_reason, captured_chunk

    def partial_snapshot(self) -> tuple[list[dict[str, Any]], Any]:
        blocks: list[dict[str, Any]] = []
        full_text = "".join(self._text_parts)
        if full_text:
            blocks.append({"type": "text", "text": full_text})
        blocks.extend(self._ordered_tool_blocks)
        for idx in sorted(self._tool_entries):
            if idx in self._emitted_indices:
                continue
            entry = self._tool_entries[idx]
            blocks.append(
                {
                    "type": "incomplete_tool_use",
                    "id": entry["id"],
                    "name": entry["name"],
                    "partial_arguments": "".join(entry["arg_parts"]),
                }
            )
        captured_chunk = self.usage_chunk if self.usage_chunk is not None else self.last_chunk
        return blocks, captured_chunk


def _consume_openai_tool_stream(
    stream_resp: Any,
    *,
    on_chunk: Callable[[str, int], None] | None = None,
    on_tool_call: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], str | None, Any]:
    assembler = _OpenAIToolStreamAssembler(on_chunk=on_chunk, on_tool_call=on_tool_call)
    try:
        for chunk in stream_resp:
            assembler.feed(chunk)
    except BaseException as exc:
        partial_blocks, partial_chunk = assembler.partial_snapshot()
        _attach_stream_partial_state(exc, partial_blocks, partial_chunk)
        raise
    return assembler.finish()


async def _consume_openai_tool_stream_async(
    stream_resp: Any,
    *,
    on_chunk: Callable[[str, int], None] | None = None,
    on_tool_call: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], str | None, Any]:
    assembler = _OpenAIToolStreamAssembler(on_chunk=on_chunk, on_tool_call=on_tool_call)
    try:
        async for chunk in stream_resp:
            assembler.feed(chunk)
    except BaseException as exc:
        partial_blocks, partial_chunk = assembler.partial_snapshot()
        _attach_stream_partial_state(exc, partial_blocks, partial_chunk)
        raise
    return assembler.finish()


class AsyncOpenAIBackend(_ConversationBackend):
    """Async LLM backend for OpenAI-compatible APIs.

    Args:
        client: An ``openai.AsyncOpenAI`` client instance. Optional if
            ``base_url`` and ``api_key`` are provided instead.
        model: Model name (e.g. ``"gpt-4o"``).
        base_url: Convenience shorthand - auto-creates an AsyncOpenAI client.
        api_key: API key for the auto-created client.
    """

    _provider = "openai"
    stream_in_loop = False

    def __init__(
        self,
        client: Any = None,
        *,
        model: str = "gpt-4o",
        default_max_tokens: int | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        tool_choice: str = "auto",
        use_prompt_cache_key: bool = False,
        request_options: dict[str, Any] | None = None,
    ) -> None:
        self.configure_request_options(request_options)
        if client is None:
            from openai import AsyncOpenAI  # noqa: PLC0415

            kwargs: dict[str, Any] = {}
            if base_url is not None:
                kwargs["base_url"] = base_url
            if api_key is not None:
                kwargs["api_key"] = api_key
            client = AsyncOpenAI(**kwargs)
        self._client = client
        self._model = model
        self._default_max_tokens = default_max_tokens
        self._tool_choice = tool_choice
        self._use_prompt_cache_key = use_prompt_cache_key
        # See ``OpenAIBackend.last_usage``; same contract.
        self.last_usage: dict[str, int] = {}

    def _record_usage(self, response: Any) -> None:
        _capture_response(self, response)

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        default_max_tokens: int | None = None,
        tool_choice: str = "auto",
    ) -> "AsyncOpenAIBackend":
        """Async sibling of :meth:`OpenAIBackend.from_env`.

        Raises ``RuntimeError`` upfront when neither ``OPENAI_API_KEY``
        nor ``OPENAI_BASE_URL`` is set.
        """
        api_key = os.environ.get("OPENAI_API_KEY")
        base_url = os.environ.get("OPENAI_BASE_URL")
        if not api_key and not base_url:
            raise RuntimeError(
                "AsyncOpenAIBackend.from_env(): set OPENAI_API_KEY "
                "(cloud) or OPENAI_BASE_URL (local proxy / Ollama / "
                "vLLM). Both are missing in the environment."
            )
        if not api_key and base_url:
            api_key = "x"
        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model or os.environ.get("OPENAI_MODEL", "gpt-4o"),
            default_max_tokens=default_max_tokens,
            tool_choice=tool_choice,
        )

    async def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
        cache_breakpoints: list[Any] | None = None,
    ) -> str:
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(
            _chat_conversation_messages(self, prompt, native_blocks=False, images=images)
        )

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
        }
        _mt = _resolve_max_tokens(max_tokens, self._default_max_tokens)
        if _mt is not None:
            kwargs["max_tokens"] = _mt
        if self._use_prompt_cache_key and cache_breakpoints:
            kwargs["extra_body"] = {"prompt_cache_key": _openai_prompt_cache_key(cache_breakpoints)}

        _begin_request(self, kwargs)
        response = await self._request_client().chat.completions.create(**kwargs)
        self._record_usage(response)
        return _openai_message_text(response.choices[0].message)

    async def generate_with_tools(
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
        cache_breakpoints: list[Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Async native tool calling via OpenAI ``tools`` parameter."""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(
            _chat_conversation_messages(self, prompt, native_blocks=False, images=images)
        )

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "tools": _to_openai_tools(tools),
            "tool_choice": self._tool_choice,
        }
        _mt = _resolve_max_tokens(max_tokens, self._default_max_tokens)
        if _mt is not None:
            kwargs["max_tokens"] = _mt
        if self._use_prompt_cache_key and cache_breakpoints:
            kwargs["extra_body"] = {"prompt_cache_key": _openai_prompt_cache_key(cache_breakpoints)}

        _begin_request(self, kwargs)
        response = await self._request_client().chat.completions.create(**kwargs)
        self._record_usage(response)
        return _openai_message_to_blocks(response.choices[0].message)

    async def stream(
        self,
        prompt: str,
        *,
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Yield text chunks asynchronously."""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(
            _chat_conversation_messages(self, prompt, native_blocks=False, images=images)
        )

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        _mt = _resolve_max_tokens(max_tokens, self._default_max_tokens)
        if _mt is not None:
            kwargs["max_tokens"] = _mt

        _begin_request(self, kwargs)
        response = await self._request_client().chat.completions.create(**kwargs)
        last_chunk: Any = None
        usage_chunk: Any = None
        stop_reason: str | None = None
        try:
            async for chunk in response:
                last_chunk = chunk
                if getattr(chunk, "usage", None) is not None or (
                    isinstance(chunk, dict) and chunk.get("usage") is not None
                ):
                    usage_chunk = chunk
                choices = getattr(chunk, "choices", None) or []
                if choices:
                    fr = getattr(choices[0], "finish_reason", None)
                    if isinstance(fr, str) and fr:
                        stop_reason = fr
                delta = getattr(choices[0], "delta", None) if choices else None
                text = _openai_message_text(delta)
                if text:
                    yield text
            captured_chunk = usage_chunk if usage_chunk is not None else last_chunk
            if captured_chunk is not None:
                _capture_response(self, captured_chunk)
            if stop_reason is not None:
                self.last_stop_reason = {
                    "length": "max_tokens",
                    "end_turn": "stop",
                    "content_filter": "refusal",
                }.get(stop_reason, stop_reason)
        finally:
            close = getattr(response, "aclose", None) or getattr(response, "close", None)
            if close is not None:
                await close()


class AsyncOpenAIStreamingBackend(AsyncOpenAIBackend):
    """Async OpenAI backend with token-level streaming enabled in the loop."""

    stream_in_loop = True

    async def stream_with_tools(
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
        cache_breakpoints: list[Any] | None = None,
        on_chunk: Callable[[str, int], None] | None = None,
        on_tool_call: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Stream text chunks and completed native calls asynchronously.

        Callbacks include each call's index after the provider completion marker.
        """
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(
            _chat_conversation_messages(self, prompt, native_blocks=False, images=images)
        )

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "tools": _to_openai_tools(tools),
            "tool_choice": self._tool_choice,
            "stream": True,
        }
        _mt = _resolve_max_tokens(max_tokens, self._default_max_tokens)
        if _mt is not None:
            kwargs["max_tokens"] = _mt
        if self._use_prompt_cache_key and cache_breakpoints:
            kwargs["extra_body"] = {"prompt_cache_key": _openai_prompt_cache_key(cache_breakpoints)}

        _begin_request(self, kwargs)
        stream_resp = await self._request_client().chat.completions.create(**kwargs)
        try:
            blocks, stop_reason, last_chunk = await _consume_openai_tool_stream_async(
                stream_resp, on_chunk=on_chunk, on_tool_call=on_tool_call
            )
        except BaseException as exc:
            partial_chunk = getattr(exc, "_looplet_partial_chunk", None)
            partial_blocks = getattr(exc, "_looplet_partial_blocks", None)
            if partial_chunk is not None:
                _capture_response(self, partial_chunk)
            if partial_chunk is not None or partial_blocks:
                self.last_stop_reason = "stream_error"
                _record_response_capture(self.last_response, "stream_error", self.last_usage)
            raise
        finally:
            close = getattr(stream_resp, "aclose", None) or getattr(stream_resp, "close", None)
            if close is not None:
                await close()
        if last_chunk is not None:
            _capture_response(self, last_chunk)
        if stop_reason is not None:
            self.last_stop_reason = {
                "length": "max_tokens",
                "end_turn": "stop",
                "tool_calls": "tool_use",
                "content_filter": "refusal",
            }.get(stop_reason, stop_reason)
        return blocks

    async def generate_with_tools(
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
        cache_breakpoints: list[Any] | None = None,
        on_chunk: Callable[[str, int], None] | None = None,
        on_tool_call: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        if on_chunk is not None or on_tool_call is not None:
            return await self.stream_with_tools(
                prompt,
                tools=tools,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
                temperature=temperature,
                images=images,
                cache_breakpoints=cache_breakpoints,
                on_chunk=on_chunk,
                on_tool_call=on_tool_call,
            )
        return await super().generate_with_tools(
            prompt,
            tools=tools,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
            cache_breakpoints=cache_breakpoints,
        )
