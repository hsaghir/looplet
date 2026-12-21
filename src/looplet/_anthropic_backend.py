"""Sync, streaming, and async Anthropic Messages API backend adapters."""

from __future__ import annotations

import copy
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
from looplet.backend_contract import _record_response_capture

DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-6"


def _anthropic_conversation_messages(
    backend: Any,
    prompt: str,
    *,
    native_blocks: bool,
    images: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    fn = _resolve_backends_callable("_conversation_messages", _conversation_messages)
    return fn(backend, prompt, native_blocks=native_blocks, images=images)


def _anthropic_response_to_blocks(response: Any) -> list[dict[str, Any]]:
    """Normalise an Anthropic messages.create response to plain-dict blocks."""
    blocks: list[dict[str, Any]] = []
    for block in getattr(response, "content", []) or []:
        if isinstance(block, dict):
            blocks.append(copy.deepcopy(block))
            continue
        dump = getattr(block, "model_dump", None)
        if callable(dump):
            serialized = dump(mode="json")
            if isinstance(serialized, dict):
                blocks.append(copy.deepcopy(serialized))
                continue
        btype = getattr(block, "type", None)
        if btype == "text":
            blocks.append({"type": "text", "text": getattr(block, "text", "")})
        elif btype == "tool_use":
            blocks.append(
                {
                    "type": "tool_use",
                    "id": getattr(block, "id", "") or "",
                    "name": getattr(block, "name", "") or "",
                    "input": dict(getattr(block, "input", {}) or {}),
                }
            )
        elif btype == "thinking":
            blocks.append(
                {
                    "type": "thinking",
                    "thinking": getattr(block, "thinking", ""),
                    "signature": getattr(block, "signature", ""),
                }
            )
        elif btype == "redacted_thinking":
            blocks.append({"type": "redacted_thinking", "data": getattr(block, "data", "")})
    return blocks


def _anthropic_cache_control(ttl: str) -> dict[str, Any]:
    """Map a looplet ``CacheControl.ttl`` onto an Anthropic ``cache_control`` block.

    Anthropic marks a cacheable prefix with ``{"type": "ephemeral"}`` (5-min) or
    ``{"type": "ephemeral", "ttl": "1h"}`` (1-hour). Unknown ttl values fall back
    to the 5-min default.
    """
    block: dict[str, Any] = {"type": "ephemeral"}
    if ttl == "1h":
        block["ttl"] = "1h"
    return block


def _apply_anthropic_cache(
    kwargs: dict[str, Any],
    *,
    prompt: str,
    tools: list[dict[str, Any]] | None,
    cache_breakpoints: list[Any] | None,
) -> None:
    """Translate looplet cache breakpoints into Anthropic ``cache_control`` markers.

    Mutates ``kwargs`` in place, marking whichever stable sections the policy
    enabled:

    * ``system_prompt`` -> the ``system`` field becomes a single text block
      carrying ``cache_control`` (caches the tools + system prefix).
    * ``tool_schemas`` -> the **last** tool gains ``cache_control`` (Anthropic
      caches the whole tools array up to that marker).
    * ``memory`` -> the persistent memory prefix of the user message is split
      into its own ``cache_control``-marked text block.

    Sections absent from the policy, empty, or not locatable in the prompt are
    skipped so the request still succeeds -- caching is strictly additive.
    """
    if not cache_breakpoints:
        return
    by_label = {getattr(bp, "label", None): bp for bp in cache_breakpoints}

    def _ttl(label: str) -> str:
        return getattr(getattr(by_label.get(label), "control", None), "ttl", "ephemeral")

    # system_prompt -> cache_control on the system block
    system = kwargs.get("system")
    if "system_prompt" in by_label and isinstance(system, str) and system:
        kwargs["system"] = [
            {
                "type": "text",
                "text": system,
                "cache_control": _anthropic_cache_control(_ttl("system_prompt")),
            }
        ]

    # tool_schemas -> cache_control on the last tool (caches the whole array)
    if "tool_schemas" in by_label and tools:
        marked = [dict(t) for t in tools]
        marked[-1] = {
            **marked[-1],
            "cache_control": _anthropic_cache_control(_ttl("tool_schemas")),
        }
        kwargs["tools"] = marked

    # memory -> split the user message so its persistent prefix is cached
    mem_bp = by_label.get("memory")
    mem_content = getattr(mem_bp, "content", "") if mem_bp is not None else ""
    messages = kwargs.get("messages", [])
    if mem_content and messages and messages[0].get("role") == "user":
        first = messages[0]["content"]
        blocks = [{"type": "text", "text": first}] if isinstance(first, str) else list(first)
        for index, block in enumerate(blocks):
            text = block.get("text", "") if block.get("type") == "text" else ""
            split_at = text.find(mem_content)
            if split_at == -1:
                continue
            end = split_at + len(mem_content)
            replacements = [
                {
                    "type": "text",
                    "text": text[:end],
                    "cache_control": _anthropic_cache_control(_ttl("memory")),
                }
            ]
            if text[end:]:
                replacements.append({"type": "text", "text": text[end:]})
            kwargs["messages"] = [
                {**messages[0], "content": blocks[:index] + replacements + blocks[index + 1 :]},
                *messages[1:],
            ]
            break


class AnthropicBackend(_ConversationBackend):
    """Sync LLM backend for the Anthropic Messages API.

    Args:
        client: An ``anthropic.Anthropic`` client instance. Optional if
            ``api_key`` is provided instead.
        model: Model name (e.g. ``"claude-sonnet-4-6"``).
        default_max_tokens: Default max_tokens when not overridden per call.
        api_key: Convenience shorthand - when provided without ``client``,
            an ``anthropic.Anthropic(api_key=...)`` client is created.

    Example (explicit client)::

        from anthropic import Anthropic
        llm = AnthropicBackend(Anthropic(), model="claude-sonnet-4-6")

    Example (convenience)::

        llm = AnthropicBackend(api_key="sk-ant-...", model="claude-sonnet-4-6")
    """

    _native_blocks = True
    _provider = "anthropic"

    def __init__(
        self,
        client: Any = None,
        *,
        model: str = "claude-sonnet-4-6",
        default_max_tokens: int | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        request_options: dict[str, Any] | None = None,
    ) -> None:
        self.configure_request_options(request_options)
        if client is None:
            if api_key is None and base_url is None:
                raise TypeError(
                    "AnthropicBackend requires either a client instance as the "
                    "first argument or api_key=... to auto-create one. Example:\n"
                    '  AnthropicBackend(api_key="sk-ant-...")\n'
                    '  AnthropicBackend(Anthropic(), model="claude-sonnet-4-6")'
                )
            from anthropic import Anthropic  # noqa: PLC0415

            kwargs: dict[str, Any] = {"api_key": api_key or "proxy-managed"}
            if base_url:
                kwargs["base_url"] = base_url
            client = Anthropic(**kwargs)
        self._client = client
        self._model = model
        self._default_max_tokens = default_max_tokens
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
    ) -> "AnthropicBackend":
        """Build an :class:`AnthropicBackend` from environment variables.

        Reads ``ANTHROPIC_API_KEY`` (required) and ``ANTHROPIC_MODEL``
        (optional, falls back to the default model or the explicit
        ``model=`` arg).

        Raises ``RuntimeError`` upfront when ``ANTHROPIC_API_KEY`` is
        missing, instead of failing later inside the constructor with
        a ``TypeError``.
        """
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        base_url = os.environ.get("ANTHROPIC_BASE_URL")
        if not api_key and not base_url:
            raise RuntimeError(
                "AnthropicBackend.from_env(): ANTHROPIC_API_KEY (or ANTHROPIC_BASE_URL) is not set in the environment."
            )
        return cls(
            api_key=api_key or "proxy-managed",
            base_url=base_url,
            model=model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
            default_max_tokens=default_max_tokens,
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
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": _anthropic_conversation_messages(
                self, prompt, native_blocks=True, images=images
            ),
            "max_tokens": _resolve_max_tokens(max_tokens, self._default_max_tokens) or 4096,
            "temperature": temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        _apply_anthropic_cache(
            kwargs, prompt=prompt, tools=None, cache_breakpoints=cache_breakpoints
        )

        _begin_request(self, kwargs)
        response = self._request_client().messages.create(**kwargs)
        self._record_usage(response)
        # Anthropic returns a list of content blocks
        parts = []
        for block in response.content:
            if hasattr(block, "text"):
                parts.append(block.text)
        return "".join(parts)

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
        """Native tool calling via Anthropic ``tools`` parameter."""
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": _anthropic_conversation_messages(
                self, prompt, native_blocks=True, images=images
            ),
            "max_tokens": _resolve_max_tokens(max_tokens, self._default_max_tokens) or 4096,
            "temperature": temperature,
            "tools": tools,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        _apply_anthropic_cache(
            kwargs, prompt=prompt, tools=tools, cache_breakpoints=cache_breakpoints
        )

        _begin_request(self, kwargs)
        response = self._request_client().messages.create(**kwargs)
        self._record_usage(response)
        return _anthropic_response_to_blocks(response)


class AnthropicStreamingBackend(AnthropicBackend):
    """Anthropic backend with token-level streaming support.

    Usage::

        llm = AnthropicStreamingBackend(client, model="claude-sonnet-4-6")
        for chunk in llm.stream("prompt"):
            print(chunk, end="")
    """

    stream_in_loop = True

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
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": _anthropic_conversation_messages(
                self, prompt, native_blocks=True, images=images
            ),
            "max_tokens": _resolve_max_tokens(max_tokens, self._default_max_tokens) or 4096,
            "temperature": temperature,
            "tools": tools,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        _apply_anthropic_cache(
            kwargs, prompt=prompt, tools=tools, cache_breakpoints=cache_breakpoints
        )

        _begin_request(self, kwargs)
        text_parts: list[str] = []
        completed_tools: list[dict[str, Any]] = []
        active_tool: dict[str, Any] | None = None
        try:
            with self._request_client().messages.stream(**kwargs) as stream:
                chunk_idx = 0
                emitted_tool_idx = 0
                for event in stream:
                    ev_type = getattr(event, "type", None)
                    if ev_type == "content_block_start":
                        cb = getattr(event, "content_block", None)
                        if getattr(cb, "type", None) == "tool_use":
                            active_tool = {
                                "id": getattr(cb, "id", "") or "",
                                "name": getattr(cb, "name", "") or "",
                                "arg_parts": [],
                            }
                    elif ev_type == "content_block_delta":
                        delta = getattr(event, "delta", None)
                        dtype = getattr(delta, "type", None)
                        if dtype == "text_delta":
                            text = getattr(delta, "text", "")
                            if text:
                                text_parts.append(text)
                                if on_chunk is not None:
                                    on_chunk(text, chunk_idx)
                                    chunk_idx += 1
                        elif dtype == "input_json_delta" and active_tool is not None:
                            pjson = getattr(delta, "partial_json", "")
                            if isinstance(pjson, str) and pjson:
                                active_tool["arg_parts"].append(pjson)
                    elif ev_type == "content_block_stop":
                        cb = getattr(event, "content_block", None)
                        if getattr(cb, "type", None) == "tool_use":
                            tool_block = {
                                "type": "tool_use",
                                "id": getattr(cb, "id", "") or "",
                                "name": getattr(cb, "name", "") or "",
                                "input": dict(getattr(cb, "input", {}) or {}),
                            }
                            completed_tools.append(tool_block)
                            active_tool = None
                            if on_tool_call is not None:
                                on_tool_call({**tool_block, "index": emitted_tool_idx})
                                emitted_tool_idx += 1
                final_msg = stream.get_final_message()
                _capture_response(self, final_msg)
                return _anthropic_response_to_blocks(final_msg)
        except BaseException as exc:
            pblocks: list[dict[str, Any]] = []
            if text_parts:
                pblocks.append({"type": "text", "text": "".join(text_parts)})
            pblocks.extend(completed_tools)
            if active_tool is not None:
                pblocks.append(
                    {
                        "type": "incomplete_tool_use",
                        "id": active_tool["id"],
                        "name": active_tool["name"],
                        "partial_arguments": "".join(active_tool["arg_parts"]),
                    }
                )
            if pblocks:
                self.last_stop_reason = "stream_error"
                _record_response_capture(self.last_response, "stream_error", self.last_usage)
            _attach_stream_partial_state(exc, pblocks)
            raise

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
        if (on_chunk is not None or on_tool_call is not None) and hasattr(
            self._client.messages, "stream"
        ):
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
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": _anthropic_conversation_messages(
                self, prompt, native_blocks=True, images=images
            ),
            "max_tokens": _resolve_max_tokens(max_tokens, self._default_max_tokens) or 4096,
            "temperature": temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        _begin_request(self, kwargs)
        with self._request_client().messages.stream(**kwargs) as stream:
            for text in stream.text_stream:
                yield text
            get_final = getattr(stream, "get_final_message", None)
            if callable(get_final):
                try:
                    _capture_response(self, get_final())
                except Exception:  # noqa: BLE001
                    pass


class AsyncAnthropicBackend(_ConversationBackend):
    """Async LLM backend for the Anthropic Messages API.

    Args:
        client: An ``anthropic.AsyncAnthropic`` client instance.
        model: Model name (e.g. ``"claude-sonnet-4-6"``).
    """

    _native_blocks = True
    _provider = "anthropic"
    stream_in_loop = False

    def __init__(
        self,
        client: Any,
        *,
        model: str = "claude-sonnet-4-6",
        default_max_tokens: int | None = None,
        request_options: dict[str, Any] | None = None,
    ) -> None:
        self.configure_request_options(request_options)
        self._client = client
        self._model = model
        self._default_max_tokens = default_max_tokens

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
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": _anthropic_conversation_messages(
                self, prompt, native_blocks=True, images=images
            ),
            "max_tokens": _resolve_max_tokens(max_tokens, self._default_max_tokens) or 4096,
            "temperature": temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        _apply_anthropic_cache(
            kwargs, prompt=prompt, tools=None, cache_breakpoints=cache_breakpoints
        )

        _begin_request(self, kwargs)
        response = await self._request_client().messages.create(**kwargs)
        _capture_response(self, response)
        parts = []
        for block in response.content:
            if hasattr(block, "text"):
                parts.append(block.text)
        return "".join(parts)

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
        """Async native tool calling via Anthropic ``tools`` parameter."""
        if (
            getattr(self, "stream_in_loop", False)
            and (on_chunk is not None or on_tool_call is not None)
            and hasattr(self._client.messages, "stream")
        ):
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
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": _anthropic_conversation_messages(
                self, prompt, native_blocks=True, images=images
            ),
            "max_tokens": _resolve_max_tokens(max_tokens, self._default_max_tokens) or 4096,
            "temperature": temperature,
            "tools": tools,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        _apply_anthropic_cache(
            kwargs, prompt=prompt, tools=tools, cache_breakpoints=cache_breakpoints
        )

        _begin_request(self, kwargs)
        response = await self._request_client().messages.create(**kwargs)
        _capture_response(self, response)
        return _anthropic_response_to_blocks(response)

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
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": _anthropic_conversation_messages(
                self, prompt, native_blocks=True, images=images
            ),
            "max_tokens": _resolve_max_tokens(max_tokens, self._default_max_tokens) or 4096,
            "temperature": temperature,
            "tools": tools,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        _apply_anthropic_cache(
            kwargs, prompt=prompt, tools=tools, cache_breakpoints=cache_breakpoints
        )

        _begin_request(self, kwargs)
        text_parts: list[str] = []
        completed_tools: list[dict[str, Any]] = []
        active_tool: dict[str, Any] | None = None
        try:
            async with self._request_client().messages.stream(**kwargs) as stream:
                chunk_idx = 0
                emitted_tool_idx = 0
                async for event in stream:
                    ev_type = getattr(event, "type", None)
                    if ev_type == "content_block_start":
                        cb = getattr(event, "content_block", None)
                        if getattr(cb, "type", None) == "tool_use":
                            active_tool = {
                                "id": getattr(cb, "id", "") or "",
                                "name": getattr(cb, "name", "") or "",
                                "arg_parts": [],
                            }
                    elif ev_type == "content_block_delta":
                        delta = getattr(event, "delta", None)
                        dtype = getattr(delta, "type", None)
                        if dtype == "text_delta":
                            text = getattr(delta, "text", "")
                            if text:
                                text_parts.append(text)
                                if on_chunk is not None:
                                    on_chunk(text, chunk_idx)
                                    chunk_idx += 1
                        elif dtype == "input_json_delta" and active_tool is not None:
                            pjson = getattr(delta, "partial_json", "")
                            if isinstance(pjson, str) and pjson:
                                active_tool["arg_parts"].append(pjson)
                    elif ev_type == "content_block_stop":
                        cb = getattr(event, "content_block", None)
                        if getattr(cb, "type", None) == "tool_use":
                            tool_block = {
                                "type": "tool_use",
                                "id": getattr(cb, "id", "") or "",
                                "name": getattr(cb, "name", "") or "",
                                "input": dict(getattr(cb, "input", {}) or {}),
                            }
                            completed_tools.append(tool_block)
                            active_tool = None
                            if on_tool_call is not None:
                                on_tool_call({**tool_block, "index": emitted_tool_idx})
                                emitted_tool_idx += 1
                import inspect as _inspect

                final_msg = stream.get_final_message()
                if _inspect.isawaitable(final_msg):
                    final_msg = await final_msg
                _capture_response(self, final_msg)
                return _anthropic_response_to_blocks(final_msg)
        except BaseException as exc:
            pblocks: list[dict[str, Any]] = []
            if text_parts:
                pblocks.append({"type": "text", "text": "".join(text_parts)})
            pblocks.extend(completed_tools)
            if active_tool is not None:
                pblocks.append(
                    {
                        "type": "incomplete_tool_use",
                        "id": active_tool["id"],
                        "name": active_tool["name"],
                        "partial_arguments": "".join(active_tool["arg_parts"]),
                    }
                )
            if pblocks:
                self.last_stop_reason = "stream_error"
                _record_response_capture(self.last_response, "stream_error", self.last_usage)
            _attach_stream_partial_state(exc, pblocks)
            raise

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
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": _anthropic_conversation_messages(
                self, prompt, native_blocks=True, images=images
            ),
            "max_tokens": _resolve_max_tokens(max_tokens, self._default_max_tokens) or 4096,
            "temperature": temperature,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        _begin_request(self, kwargs)
        async with self._request_client().messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                yield text
            get_final = getattr(stream, "get_final_message", None)
            if callable(get_final):
                try:
                    import inspect as _inspect

                    final_msg = get_final()
                    if _inspect.isawaitable(final_msg):
                        final_msg = await final_msg
                    _capture_response(self, final_msg)
                except Exception:  # noqa: BLE001
                    pass
