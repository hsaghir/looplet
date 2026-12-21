"""LLM backend adapters for popular API providers.

Ready-to-use adapters that satisfy the ``LLMBackend`` and ``AsyncLLMBackend``
protocols for OpenAI-compatible and Anthropic APIs.  Each adapter accepts
convenience ``base_url`` / ``api_key`` kwargs for quick setup, or a
pre-built provider client object for full control.

Typical usage::

    # OpenAI (convenience - auto-creates client)
    from looplet.backends import OpenAIBackend

    llm = OpenAIBackend(base_url="https://api.openai.com/v1",
                        api_key="sk-...", model="gpt-4o")

    # OpenAI (explicit client - full control)
    from openai import OpenAI
    llm = OpenAIBackend(OpenAI(), model="gpt-4o")

    # Anthropic
    from looplet.backends import AnthropicBackend

    llm = AnthropicBackend(api_key="sk-ant-...", model="claude-sonnet-4-6")

    # Async
    from looplet.backends import AsyncOpenAIBackend

    llm = AsyncOpenAIBackend(base_url="https://api.openai.com/v1",
                             api_key="sk-...", model="gpt-4o")

    # Streaming (token-level)
    from looplet.backends import OpenAIStreamingBackend
    from openai import OpenAI

    llm = OpenAIStreamingBackend(OpenAI(), model="gpt-4o")
    for chunk in llm.stream("What is 2+2?"):
        print(chunk, end="", flush=True)

    # Native tool calling (selected automatically by LoopConfig)
    schemas = [
        {"name": "get_weather",
         "description": "Get current weather",
         "input_schema": {"type": "object",
                          "properties": {"city": {"type": "string"}}}},
    ]
    blocks = llm.generate_with_tools("Weather in Paris?", tools=schemas)
    # → [{"type": "tool_use", "id": "...", "name": "get_weather",
    #     "input": {"city": "Paris"}}]
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from looplet._anthropic_backend import (
    DEFAULT_ANTHROPIC_MODEL,
    AnthropicBackend,
    AnthropicStreamingBackend,
    AsyncAnthropicBackend,
    _anthropic_cache_control,  # noqa: F401
    _anthropic_response_to_blocks,  # noqa: F401
    _apply_anthropic_cache,  # noqa: F401
)
from looplet._backend_common import (
    _CALL_ATTR_UNSET,  # noqa: F401
    ProviderSelectionWarning,
    _attach_prompt_images,  # noqa: F401
    _attach_stream_partial_state,  # noqa: F401
    _begin_request,  # noqa: F401
    _CallLocalAttr,  # noqa: F401
    _capture_response,  # noqa: F401
    _close_async_stream,  # noqa: F401
    _conversation_messages,  # noqa: F401
    _ConversationBackend,  # noqa: F401
    _finalize_translated_messages,  # noqa: F401
    _resolve_image_url,  # noqa: F401
    _resolve_max_tokens,  # noqa: F401
    _to_anthropic_image_block,  # noqa: F401
    _translate_conversation_slice,  # noqa: F401
    logger,  # noqa: F401
)
from looplet._openai_chat import (
    AsyncOpenAIBackend,
    AsyncOpenAIStreamingBackend,
    OpenAIBackend,
    OpenAIStreamingBackend,
    _consume_openai_tool_stream,  # noqa: F401
    _consume_openai_tool_stream_async,  # noqa: F401
    _finalize_streamed_tool_entry,  # noqa: F401
    _openai_message_text,  # noqa: F401
    _openai_message_to_blocks,  # noqa: F401
    _openai_prompt_cache_key,  # noqa: F401
    _OpenAIToolStreamAssembler,  # noqa: F401
    _to_openai_tools,  # noqa: F401
)
from looplet._openai_responses import (
    _WS_TERMINAL_EVENTS,  # noqa: F401
    AsyncOpenAIResponsesBackend,
    OpenAIResponsesBackend,
    _AsyncWebSocketTurnStream,  # noqa: F401
    _consume_responses_stream,  # noqa: F401
    _consume_responses_stream_async,  # noqa: F401
    _event_field,  # noqa: F401
    _is_lost_previous_response_error,  # noqa: F401
    _responses_conversation_items,  # noqa: F401
    _responses_error_message,  # noqa: F401
    _responses_output_text,  # noqa: F401
    _responses_output_to_blocks,  # noqa: F401
    _responses_user_content,  # noqa: F401
    _ResponsesStreamAssembler,  # noqa: F401
    _SyncWebSocketTurnStream,  # noqa: F401
    _to_responses_tools,  # noqa: F401
    _translate_responses_slice,  # noqa: F401
)

if TYPE_CHECKING:
    from looplet.gemini_backend import AsyncGeminiBackend, GeminiBackend

__all__ = [
    "DEFAULT_ANTHROPIC_MODEL",
    "OpenAIBackend",
    "OpenAIStreamingBackend",
    "AsyncOpenAIBackend",
    "AsyncOpenAIStreamingBackend",
    "OpenAIResponsesBackend",
    "AsyncOpenAIResponsesBackend",
    "AnthropicBackend",
    "AnthropicStreamingBackend",
    "AsyncAnthropicBackend",
    "ProviderSelectionWarning",
    "make_backend",
    "GeminiBackend",
    "AsyncGeminiBackend",
]


def make_backend(
    *,
    provider: str | None = None,
    model: str | None = None,
    request_options: dict[str, Any] | None = None,
) -> Any:
    """Build an :class:`LLMBackend` from the environment.

    A module-level factory so a non-Python orchestrator can wire a real
    backend over the RPC ``set_backend`` command without writing glue::

        {"cmd": "set_backend", "factory": "looplet.backends:make_backend",
         "kwargs": {"model": "claude-sonnet-4-6"}}

    ``provider`` selects the adapter; when omitted it is read from
    ``LOOPLET_PROVIDER`` and finally auto-detected from whichever API key is
    present (``ANTHROPIC_API_KEY`` → anthropic, ``OPENAI_API_KEY`` → openai).
    ``model`` overrides the provider's env/default model.
    ``request_options`` explicitly binds adapter-specific SDK fields. Cartridge
    model metadata remains nonbinding unless the host supplies these options.

    Raises ``ValueError`` with an actionable message when no provider can be
    resolved, so the orchestrator gets a clear ``error`` frame instead of an
    opaque import failure.
    """
    import os

    def configured(backend: Any) -> Any:
        if request_options is not None:
            configure = getattr(backend, "configure_request_options", None)
            if not callable(configure):
                raise ValueError("Selected backend does not support explicit request_options")
            configure(request_options)
        return backend

    has_anthropic = bool(
        os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_BASE_URL")
    )
    has_openai = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_BASE_URL"))
    has_gemini = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    if (
        not (provider or os.environ.get("LOOPLET_PROVIDER"))
        and (int(has_anthropic) + int(has_openai) + int(has_gemini)) > 1
    ):
        import warnings

        warnings.warn(
            "Multiple providers are configured. Selecting the first configured provider by default. "
            "Set LOOPLET_PROVIDER=openai, anthropic, or gemini to choose explicitly.",
            ProviderSelectionWarning,
            stacklevel=2,
        )

    prov = (
        provider
        or os.environ.get("LOOPLET_PROVIDER")
        or ("anthropic" if has_anthropic else "")
        or ("openai" if has_openai else "")
        or ("gemini" if has_gemini else "")
    ).lower()
    if prov in ("anthropic", "claude"):
        return configured(AnthropicBackend.from_env(model=model))
    if prov in ("openai", "oai"):
        return configured(OpenAIBackend.from_env(model=model))
    if prov in ("gemini", "google"):
        from looplet.gemini_backend import GeminiBackend  # noqa: PLC0415

        return configured(GeminiBackend.from_env(model=model))
    # OpenAI-compatible proxy (Copilot proxy / local endpoint)
    # Any host with these set drives over RPC
    # with no glue, no provider= needed.
    base = os.environ.get("COPILOT_PROXY_URL") or os.environ.get("LOOPLET_TAX_LLM_BASE_URL")
    key = os.environ.get("COPILOT_PROXY_KEY") or os.environ.get("LOOPLET_TAX_LLM_API_KEY")
    if prov in ("copilot", "proxy") or base or key:
        return configured(
            OpenAIBackend(
                base_url=base,
                api_key=key,
                model=model or os.environ.get("LOOPLET_TAX_LLM_MODEL") or "gpt-4o",
            )
        )
    # Keyless fallback (opt-in): a deterministic mock so the RPC path is runnable
    # on ANY repo/CI without secrets. Off by default so prod fails loud.
    if os.environ.get("LOOPLET_ALLOW_MOCK", "").lower() in ("1", "true", "yes"):
        import json  # noqa: PLC0415

        from looplet.testing import MockLLMBackend  # noqa: PLC0415

        return configured(
            MockLLMBackend(
                responses=[
                    json.dumps(
                        {"tool": "done", "args": {"summary": "keyless mock"}, "reasoning": "mock"}
                    )
                ],
                cycle=True,
            )
        )
    raise ValueError(
        "make_backend(): could not resolve a provider. Pass provider='anthropic'|'openai'|'gemini' "
        "(or kwargs.provider over RPC), set LOOPLET_PROVIDER, export ANTHROPIC_API_KEY / "
        "OPENAI_API_KEY / GEMINI_API_KEY (or OPENAI_BASE_URL / COPILOT_PROXY_URL for a proxy), "
        "or set LOOPLET_ALLOW_MOCK=1 for a keyless deterministic mock."
    )


def __getattr__(name: str) -> Any:
    if name in {
        "GeminiBackend",
        "GeminiStreamingBackend",
        "AsyncGeminiBackend",
        "AsyncGeminiStreamingBackend",
    }:
        from looplet import gemini_backend  # noqa: PLC0415

        return getattr(gemini_backend, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
