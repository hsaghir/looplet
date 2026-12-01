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

    llm = AnthropicBackend(api_key="sk-ant-...", model="claude-sonnet-4-20250514")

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

import copy
import inspect
import json
import logging
import os
import threading
from contextvars import ContextVar
from typing import Any, AsyncGenerator, Callable, Generator, Literal, Sequence

from looplet.backend_contract import (
    BackendRequestPolicy,
    TerminalLLMError,
    _record_request_capture,
    _record_response_capture,
    fast_clone,
    json_snapshot,
    single_model_request_active,
)

logger = logging.getLogger(__name__)


# ── max_tokens helper ────────────────────────────────────────────


def _resolve_max_tokens(
    per_call: int | None,
    default: int | None,
) -> int | None:
    """Resolve effective max_tokens for an API call.

    Priority: per-call value > backend default > None (let API decide).
    The loop passes max_tokens from LoopConfig; if a user never set it,
    it arrives as the LoopConfig default (2000). To preserve "let API
    decide" semantics, backends that set default_max_tokens=None will
    only send max_tokens when explicitly provided.
    """
    if per_call is not None and per_call > 0:
        return per_call
    return default


# ── Tool-schema translation helpers ──────────────────────────────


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


def _begin_request(backend: Any, request: dict[str, Any]) -> None:
    options = json_snapshot(getattr(backend, "_request_options", {}))
    request.update(options)
    if request.get("temperature") is None:
        request.pop("temperature", None)
    backend._applied_request_options = options
    request_snapshot = json_snapshot(request)
    backend.last_request = request_snapshot
    backend.last_response = None
    backend.last_model = None
    backend.last_stop_reason = None
    backend.last_usage = {}
    _record_request_capture(request_snapshot)
    admission = getattr(backend, "request_admission", None)
    if admission is not None:
        from inspect import isawaitable

        decision = admission(json_snapshot(request))
        if isawaitable(decision):
            close = getattr(decision, "close", None)
            if callable(close):
                close()
            raise TerminalLLMError(
                "Request admission must be synchronous", termination_reason="unsupported_context"
            )


def _capture_response(backend: Any, response: Any) -> None:
    response_snapshot = json_snapshot(response)
    backend.last_response = response_snapshot
    model_id = (
        response.get("model") if isinstance(response, dict) else getattr(response, "model", None)
    )
    backend.last_model = (
        str(model_id)
        if isinstance(model_id, str) and model_id
        else getattr(backend, "_model", None)
    )
    choices = getattr(response, "choices", None) or []
    reason = getattr(response, "stop_reason", None)
    if reason is None and choices:
        reason = getattr(choices[0], "finish_reason", None)
    if reason is None:
        status = getattr(response, "status", None)
        if status == "incomplete":
            details = getattr(response, "incomplete_details", None)
            inc_reason = (
                details.get("reason")
                if isinstance(details, dict)
                else getattr(details, "reason", None)
            )
            reason = (
                "max_tokens"
                if inc_reason == "max_output_tokens"
                else "refusal"
                if inc_reason == "content_filter"
                else "incomplete"
            )
        elif status == "completed":
            output_items = getattr(response, "output", None) or []
            has_fn = any(
                (item.get("type") if isinstance(item, dict) else getattr(item, "type", None))
                == "function_call"
                for item in output_items
            )
            reason = "tool_use" if has_fn else "stop"
    stop_reason = (
        {
            "length": "max_tokens",
            "end_turn": "stop",
            "tool_calls": "tool_use",
            "content_filter": "refusal",
        }.get(reason, reason)
        if isinstance(reason, str)
        else None
    )
    backend.last_stop_reason = stop_reason
    try:
        from looplet.cost import extract_usage

        usage = extract_usage(response)
    except Exception:
        usage = {}
    backend.last_usage = usage
    _record_response_capture(response_snapshot, stop_reason, usage)


# ── Prompt-cache translation ─────────────────────────────────────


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


def _openai_prompt_cache_key(cache_breakpoints: list[Any]) -> str:
    """Derive a stable OpenAI ``prompt_cache_key`` from looplet cache breakpoints.

    OpenAI caches prompt prefixes automatically; ``prompt_cache_key`` only steers
    routing so repeat requests that share the same stable prefix land on the same
    cache. The per-section fingerprints are already stable across turns, so we
    concatenate them into one deterministic key.
    """
    parts = [h for h in (getattr(bp, "hash", "") for bp in cache_breakpoints) if h]
    return "looplet-" + "-".join(parts)


# ── Multimodal & Conversation Helpers ───────────────────────────


def _resolve_image_url(block: dict[str, Any]) -> str:
    url = block.get("url")
    if url is None:
        img_url = block.get("image_url")
        url = img_url.get("url") if isinstance(img_url, dict) else img_url
    if url is None and isinstance(block.get("data"), str) and block["data"]:
        media_type = block.get("media_type", "image/png")
        url = f"data:{media_type};base64,{block['data']}"
    if not isinstance(url, str) or not url:
        raise TerminalLLMError("Invalid image block", termination_reason="unsupported_context")
    return url


def _to_anthropic_image_block(block: dict[str, Any]) -> dict[str, Any]:
    if isinstance(block.get("source"), dict):
        return {"type": "image", "source": dict(block["source"])}
    url = _resolve_image_url(block)
    if url.startswith("data:") and ";base64," in url:
        header, b64 = url.split(";base64,", 1)
        media_type = header.removeprefix("data:") or "image/png"
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": b64},
        }
    return {"type": "image", "source": {"type": "url", "url": url}}


# ── OpenAI Backend ───────────────────────────────────────────────


def _translate_conversation_slice(
    raw_messages: list[Any],
    messages: list[dict[str, Any]],
    pending: set[str],
    *,
    native_blocks: bool,
) -> None:
    from looplet.result_projection import model_result_payload

    for message in raw_messages:
        content = message.get("content", "")
        metadata = message.get("metadata", {})
        role = message["role"]
        result = message.get("tool_result")
        if result is not None:
            call_id = result.get("call_id") or metadata.get("tool_call_id")
            res_meta = result.get("metadata", {}) or {}
            exec_status = res_meta.get("execution_status")
            payload = model_result_payload(
                result.get("data"),
                error=result.get("error"),
                error_kind=result.get("error_kind"),
                error_retriable=result.get("error_retriable"),
                execution_status=(
                    exec_status if isinstance(exec_status, str) and exec_status else None
                ),
                result_key=result.get("result_key"),
                warnings=result.get("warnings"),
                delivery=res_meta.get("model_projection", {}).get("delivery"),
            )
            rendered = json.dumps(payload, ensure_ascii=False)
            if call_id in pending:
                pending.remove(call_id)
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": call_id, "content": rendered}
                        ],
                    }
                    if native_blocks
                    else {"role": "tool", "tool_call_id": call_id, "content": rendered}
                )
            else:
                if pending:
                    raise TerminalLLMError(
                        "Unpaired provider tool result", termination_reason="unsupported_context"
                    )
                messages.append(
                    {"role": "user", "content": f"[TOOL RESULT {result['tool']}] {rendered}"}
                )
            continue
        if metadata.get("kind") == "compaction_boundary" or role == "system":
            messages.append(
                {"role": "user", "content": "[PRIOR CONTEXT, NOT VERIFIED FACTS] " + str(content)}
            )
            continue
        if role != "user" and metadata.get("origin") not in {"model", "host"}:
            continue
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        blocks = [{"type": block["kind"], **block["data"]} for block in content]
        calls = [block for block in blocks if block.get("type") == "tool_use"]
        for call in calls:
            identifier = call.get("id")
            if not isinstance(identifier, str) or not identifier or identifier in pending:
                raise TerminalLLMError(
                    "Invalid provider tool identifier", termination_reason="unsupported_context"
                )
            pending.add(identifier)
        if native_blocks:
            normalized_blocks = [
                _to_anthropic_image_block(b) if b.get("type") == "image" else b for b in blocks
            ]
            messages.append({"role": role, "content": normalized_blocks})
        else:
            if (
                role == "user"
                and not calls
                and all(b.get("type") in {"text", "image"} for b in blocks)
                and any(b.get("type") == "image" for b in blocks)
            ):
                user_parts: list[dict[str, Any]] = []
                for b in blocks:
                    if b.get("type") == "text":
                        user_parts.append({"type": "text", "text": str(b.get("text", ""))})
                    else:
                        user_parts.append(
                            {"type": "image_url", "image_url": {"url": _resolve_image_url(b)}}
                        )
                messages.append({"role": "user", "content": user_parts})
                continue
            if any(block.get("type") not in {"text", "tool_use"} for block in blocks):
                raise TerminalLLMError(
                    "Provider content cannot be replayed by this adapter",
                    termination_reason="unsupported_context",
                )
            translated: dict[str, Any] = {
                "role": role,
                "content": "".join(
                    block.get("text", "") for block in blocks if block.get("type") == "text"
                )
                or None,
            }
            if calls:
                translated["tool_calls"] = [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": call["name"], "arguments": json.dumps(call["input"])},
                    }
                    for call in calls
                ]
            messages.append(translated)


def _finalize_translated_messages(
    messages: list[dict[str, Any]],
    *,
    turn_update: Any,
    native_blocks: bool,
) -> list[dict[str, Any]]:
    out = list(messages)
    if isinstance(turn_update, str) and turn_update:
        out.append({"role": "user", "content": turn_update})
    if out[-1]["role"] not in ({"user"} if native_blocks else {"user", "tool"}):
        out.append({"role": "user", "content": "Continue the task."})
    if native_blocks:
        merged: list[dict[str, Any]] = []
        for message in out:
            if merged and message["role"] == merged[-1]["role"]:
                previous = merged[-1]["content"]
                following = message["content"]
                merged.append(
                    {
                        "role": merged.pop()["role"],
                        "content": (
                            list(previous)
                            if isinstance(previous, list)
                            else [{"type": "text", "text": previous}]
                        )
                        + (
                            list(following)
                            if isinstance(following, list)
                            else [{"type": "text", "text": following}]
                        ),
                    }
                )
            else:
                merged.append(dict(message))
        return merged
    return out


def _attach_prompt_images(
    messages: list[dict[str, Any]],
    images: Sequence[str] | None,
    *,
    native_blocks: bool,
) -> list[dict[str, Any]]:
    if not images:
        return messages
    img_blocks = [
        _to_anthropic_image_block({"url": img})
        if native_blocks
        else {"type": "image_url", "image_url": {"url": _resolve_image_url({"url": img})}}
        for img in images
    ]
    if messages and messages[-1].get("role") == "user":
        content = messages[-1].get("content", "")
        if isinstance(content, str):
            parts: list[dict[str, Any]] = [{"type": "text", "text": content}] if content else []
        elif isinstance(content, list):
            parts = list(content)
        else:
            parts = [{"type": "text", "text": str(content)}]
        parts.extend(img_blocks)
        messages[-1] = {**messages[-1], "content": parts}
    else:
        messages.append({"role": "user", "content": img_blocks})
    return messages


def _conversation_messages(
    backend: Any,
    prompt: str,
    *,
    native_blocks: bool,
    images: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    snapshot = getattr(backend, "_conversation_input", None)
    if snapshot is None:
        return _attach_prompt_images(
            [{"role": "user", "content": prompt}], images, native_blocks=native_blocks
        )
    cached = getattr(backend, "_translated_conversation_messages", None)
    if cached is not None and getattr(backend, "_translated_native_blocks", None) is native_blocks:
        return _attach_prompt_images(fast_clone(cached), images, native_blocks=native_blocks)
    messages: list[dict[str, Any]] = [{"role": "user", "content": snapshot["prompt"]}]
    pending: set[str] = set()
    _translate_conversation_slice(
        snapshot["conversation"].get("messages", []),
        messages,
        pending,
        native_blocks=native_blocks,
    )
    if pending:
        raise TerminalLLMError(
            "Provider tool calls lack results", termination_reason="unsupported_context"
        )
    finalized = _finalize_translated_messages(
        messages,
        turn_update=snapshot.get("turn_update"),
        native_blocks=native_blocks,
    )
    return _attach_prompt_images(finalized, images, native_blocks=native_blocks)


_CALL_ATTR_UNSET = object()


class _CallLocalAttr:
    """ContextVar-backed per-call attribute with latest-value instance fallback."""

    def __init__(self, name: str, *, default_factory: Callable[[], Any] | None = None) -> None:
        self._name = name
        self._var_key = f"_cv_{name}"
        self._fallback_key = f"_fb_{name}"
        self._default_factory = default_factory

    def _get_var(self, instance: Any) -> ContextVar[Any]:
        var = instance.__dict__.get(self._var_key)
        if var is None:
            var = ContextVar(
                f"looplet_backend_{self._name}_{id(instance)}", default=_CALL_ATTR_UNSET
            )
            instance.__dict__[self._var_key] = var
        return var

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        val = self._get_var(instance).get()
        if val is not _CALL_ATTR_UNSET:
            return val
        if self._fallback_key in instance.__dict__:
            return instance.__dict__[self._fallback_key]
        return self._default_factory() if self._default_factory is not None else None

    def __set__(self, instance: Any, value: Any) -> None:
        self._get_var(instance).set(value)
        instance.__dict__[self._fallback_key] = value


class _ConversationBackend:
    _client: Any
    _model: str
    _provider: str
    conversation_mode = "messages"
    _native_blocks = False
    request_policy = BackendRequestPolicy(supports_single_model_request=True)
    request_admission: Callable[[dict[str, Any]], None] | None = None
    last_usage = _CallLocalAttr("last_usage", default_factory=dict)
    last_request = _CallLocalAttr("last_request")
    last_response = _CallLocalAttr("last_response")
    last_model = _CallLocalAttr("last_model")
    last_stop_reason = _CallLocalAttr("last_stop_reason")

    def configure_request_admission(
        self, admission: Callable[[dict[str, Any]], None] | None
    ) -> None:
        """Install an optional synchronous host policy before provider transmission."""
        if admission is not None and not callable(admission):
            raise ValueError("request admission must be callable or None")
        self.request_admission = admission

    def close(self) -> Any:
        """Close the underlying provider client if it exposes ``close()``."""
        close_fn = getattr(getattr(self, "_client", None), "close", None)
        return close_fn() if callable(close_fn) else None

    @property
    def supported_request_options(self) -> frozenset[str]:
        """Adapter fields, not a claim of support by every model or endpoint."""
        if self._provider == "openai":
            return frozenset(
                {
                    "reasoning_effort",
                    "top_p",
                    "seed",
                    "service_tier",
                    "verbosity",
                    "response_format",
                }
            )
        return frozenset({"thinking", "top_p", "top_k", "output_config"})

    def configure_request_options(self, options: dict[str, Any] | None) -> None:
        """Explicitly bind provider-specific fields without overriding loop controls."""
        if options is None:
            options = {}
        if not isinstance(options, dict):
            raise ValueError("request_options must be an object")
        if any(not isinstance(name, str) for name in options):
            raise ValueError("request_options must use string field names")
        unsupported = set(options) - self.supported_request_options
        if unsupported:
            raise ValueError(f"Unsupported {self._provider} request options: {sorted(unsupported)}")
        try:
            detached = json.loads(json.dumps(options, allow_nan=False))
        except (TypeError, ValueError) as error:
            raise ValueError("request_options must contain finite JSON values") from error
        if detached != options:
            raise ValueError("request_options must contain lossless JSON values")
        for name in ("reasoning_effort", "service_tier", "verbosity"):
            if name in detached and (
                not isinstance(detached[name], str) or not detached[name].strip()
            ):
                raise ValueError(f"{name} must be a nonempty provider-specific string")
        if "top_p" in detached and (
            type(detached["top_p"]) not in (int, float) or not 0 <= detached["top_p"] <= 1
        ):
            raise ValueError("top_p must be a number between 0 and 1")
        for name in ("seed", "top_k"):
            if name in detached and (
                type(detached[name]) is not int or (name == "top_k" and detached[name] < 1)
            ):
                raise ValueError(
                    f"{name} must be an integer" + (" greater than 0" if name == "top_k" else "")
                )
        for name in ("response_format", "output_config", "thinking"):
            if name in detached and not isinstance(detached[name], dict):
                raise ValueError(f"{name} must be an object")
        thinking = detached.get("thinking")
        if thinking is not None:
            mode = thinking.get("type")
            if not isinstance(mode, str) or mode not in {"enabled", "disabled", "adaptive"}:
                raise ValueError("thinking.type must be enabled, disabled, or adaptive")
            if mode == "enabled" and (
                type(thinking.get("budget_tokens")) is not int or thinking["budget_tokens"] < 1024
            ):
                raise ValueError("enabled thinking requires an integer budget_tokens >= 1024")
        self._request_options = detached
        self._applied_request_options = None

    @property
    def request_configuration(self) -> dict[str, Any]:
        """Detached requested/submitted fields; provider-confirmed settings are unknown."""
        return json_snapshot(
            {
                "provider": self._provider,
                "model": self._model,
                "requested": self._request_options,
                "applied": self._applied_request_options,
                "reported": None,
            }
        )

    def _request_client(self) -> Any:
        with_options = getattr(self._client, "with_options", None)
        return (
            with_options(max_retries=0)
            if single_model_request_active() and callable(with_options)
            else self._client
        )

    _CONV_STATE_VAR_LOCK = threading.Lock()

    def _conv_state_var(
        self,
    ) -> ContextVar[tuple[dict[str, Any] | None, list[dict[str, Any]] | None, bool | None]]:
        var: (
            ContextVar[tuple[dict[str, Any] | None, list[dict[str, Any]] | None, bool | None]]
            | None
        ) = self.__dict__.get("_conversation_state_var")
        if var is None:
            with _ConversationBackend._CONV_STATE_VAR_LOCK:
                var = self.__dict__.get("_conversation_state_var")
                if var is None:
                    default_state: tuple[
                        dict[str, Any] | None, list[dict[str, Any]] | None, bool | None
                    ] = (
                        None,
                        None,
                        None,
                    )
                    var = ContextVar(f"looplet_backend_conv_{id(self)}", default=default_state)
                    self.__dict__["_conversation_state_var"] = var
        return var

    @property
    def _conversation_input(self) -> dict[str, Any] | None:
        return self._conv_state_var().get()[0]

    @_conversation_input.setter
    def _conversation_input(self, value: dict[str, Any] | None) -> None:
        self._conv_state_var().set((value, None, None))

    @property
    def _translated_conversation_messages(self) -> list[dict[str, Any]] | None:
        return self._conv_state_var().get()[1]

    @property
    def _translated_native_blocks(self) -> bool | None:
        return self._conv_state_var().get()[2]

    def set_conversation_input(self, snapshot: dict[str, Any] | None) -> None:
        self._set_detached_conversation_input(json_snapshot(snapshot))

    def _set_detached_conversation_input(self, detached: dict[str, Any] | None) -> None:
        translated = None
        if detached is not None:
            conv_obj = detached.get("conversation")
            raw_msgs = conv_obj.get("messages", []) if isinstance(conv_obj, dict) else []
            prompt_str = detached["prompt"]
            native = self._native_blocks
            memo = self.__dict__.get("_prefix_translation_memo")
            if (
                isinstance(memo, tuple)
                and len(memo) == 4
                and memo[0] == prompt_str
                and memo[3] is native
                and len(raw_msgs) >= len(memo[1])
                and raw_msgs[: len(memo[1])] == memo[1]
            ):
                base_messages = list(memo[2])
                delta_msgs = raw_msgs[len(memo[1]) :]
            else:
                base_messages = [{"role": "user", "content": prompt_str}]
                delta_msgs = raw_msgs
            pending: set[str] = set()
            if delta_msgs:
                _translate_conversation_slice(
                    delta_msgs,
                    base_messages,
                    pending,
                    native_blocks=native,
                )
                if pending:
                    raise TerminalLLMError(
                        "Provider tool calls lack results",
                        termination_reason="unsupported_context",
                    )
            self.__dict__["_prefix_translation_memo"] = (
                prompt_str,
                list(raw_msgs),
                list(base_messages),
                native,
            )
            translated = _finalize_translated_messages(
                base_messages,
                turn_update=detached.get("turn_update"),
                native_blocks=native,
            )
        self._conv_state_var().set((detached, translated, self._native_blocks))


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
        messages.extend(_conversation_messages(self, prompt, native_blocks=False, images=images))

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
        messages.extend(_conversation_messages(self, prompt, native_blocks=False, images=images))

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
        messages.extend(_conversation_messages(self, prompt, native_blocks=False, images=images))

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
        messages.extend(_conversation_messages(self, prompt, native_blocks=False, images=images))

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


def _attach_stream_partial_state(
    exc: BaseException,
    blocks: list[dict[str, Any]],
    chunk: Any = None,
) -> None:
    if blocks:
        try:
            setattr(exc, "_looplet_partial_blocks", blocks)  # noqa: B010
        except Exception:  # noqa: BLE001
            pass
    if chunk is not None:
        try:
            setattr(exc, "_looplet_partial_chunk", chunk)  # noqa: B010
        except Exception:  # noqa: BLE001
            pass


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


# ── Anthropic Backend ────────────────────────────────────────────


class AnthropicBackend(_ConversationBackend):
    """Sync LLM backend for the Anthropic Messages API.

    Args:
        client: An ``anthropic.Anthropic`` client instance. Optional if
            ``api_key`` is provided instead.
        model: Model name (e.g. ``"claude-sonnet-4-20250514"``).
        default_max_tokens: Default max_tokens when not overridden per call.
        api_key: Convenience shorthand - when provided without ``client``,
            an ``anthropic.Anthropic(api_key=...)`` client is created.

    Example (explicit client)::

        from anthropic import Anthropic
        llm = AnthropicBackend(Anthropic(), model="claude-sonnet-4-20250514")

    Example (convenience)::

        llm = AnthropicBackend(api_key="sk-ant-...", model="claude-sonnet-4-20250514")
    """

    _native_blocks = True
    _provider = "anthropic"

    def __init__(
        self,
        client: Any = None,
        *,
        model: str = "claude-sonnet-4-20250514",
        default_max_tokens: int | None = None,
        api_key: str | None = None,
        request_options: dict[str, Any] | None = None,
    ) -> None:
        self.configure_request_options(request_options)
        if client is None:
            if api_key is None:
                raise TypeError(
                    "AnthropicBackend requires either a client instance as the "
                    "first argument or api_key=... to auto-create one. Example:\n"
                    '  AnthropicBackend(api_key="sk-ant-...")\n'
                    '  AnthropicBackend(Anthropic(), model="claude-sonnet-4-20250514")'
                )
            from anthropic import Anthropic  # noqa: PLC0415

            client = Anthropic(api_key=api_key)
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
        if not api_key:
            raise RuntimeError(
                "AnthropicBackend.from_env(): ANTHROPIC_API_KEY is not set in the environment."
            )
        return cls(
            api_key=api_key,
            model=model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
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
            "messages": _conversation_messages(self, prompt, native_blocks=True, images=images),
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
            "messages": _conversation_messages(self, prompt, native_blocks=True, images=images),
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

        llm = AnthropicStreamingBackend(client, model="claude-sonnet-4-20250514")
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
            "messages": _conversation_messages(self, prompt, native_blocks=True, images=images),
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
            "messages": _conversation_messages(self, prompt, native_blocks=True, images=images),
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


# ── Async OpenAI Backend ─────────────────────────────────────────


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
        messages.extend(_conversation_messages(self, prompt, native_blocks=False, images=images))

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
        messages.extend(_conversation_messages(self, prompt, native_blocks=False, images=images))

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
        messages.extend(_conversation_messages(self, prompt, native_blocks=False, images=images))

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
        messages.extend(_conversation_messages(self, prompt, native_blocks=False, images=images))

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


# ── OpenAI Responses API Backend (/v1/responses) ─────────────────


def _to_responses_tools(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "name": s["name"],
            "description": s.get("description", ""),
            "parameters": s.get("input_schema", {"type": "object", "properties": {}}),
        }
        for s in schemas
    ]


def _responses_user_content(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[dict[str, Any]] = []
        for b in content:
            kind = b.get("kind") or b.get("type")
            data = b.get("data", b)
            if kind == "text":
                parts.append({"type": "input_text", "text": str(data.get("text", ""))})
            elif kind == "image":
                parts.append({"type": "input_image", "image_url": _resolve_image_url(data)})
            else:
                raise TerminalLLMError(
                    f"Unsupported Responses user block kind: {kind!r}",
                    termination_reason="unsupported_context",
                )
        return parts
    return str(content)


def _translate_responses_slice(
    messages: list[dict[str, Any]],
    items: list[dict[str, Any]],
    pending: set[str],
) -> None:
    from looplet.result_projection import model_result_payload

    for message in messages:
        content = message.get("content", "")
        metadata = message.get("metadata", {})
        role = message["role"]
        result = message.get("tool_result")
        if result is not None:
            call_id = result.get("call_id") or metadata.get("tool_call_id")
            res_meta = result.get("metadata", {}) or {}
            exec_status = res_meta.get("execution_status")
            payload = model_result_payload(
                result.get("data"),
                error=result.get("error"),
                error_kind=result.get("error_kind"),
                error_retriable=result.get("error_retriable"),
                execution_status=(
                    exec_status if isinstance(exec_status, str) and exec_status else None
                ),
                result_key=result.get("result_key"),
                warnings=result.get("warnings"),
                delivery=res_meta.get("model_projection", {}).get("delivery"),
            )
            rendered = json.dumps(payload, ensure_ascii=False)
            if call_id in pending:
                pending.remove(call_id)
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": rendered,
                    }
                )
            else:
                if pending:
                    raise TerminalLLMError(
                        "Unpaired provider tool result", termination_reason="unsupported_context"
                    )
                items.append(
                    {
                        "type": "message",
                        "role": "user",
                        "content": f"[TOOL RESULT {result['tool']}] {rendered}",
                    }
                )
            continue
        if metadata.get("kind") == "compaction_boundary" or role == "system":
            items.append(
                {
                    "type": "message",
                    "role": "user",
                    "content": "[PRIOR CONTEXT, NOT VERIFIED FACTS] " + str(content),
                }
            )
            continue
        if role != "user" and metadata.get("origin") not in {"model", "host"}:
            continue
        if role == "user":
            items.append(
                {"type": "message", "role": "user", "content": _responses_user_content(content)}
            )
            continue
        if isinstance(content, str):
            if content:
                items.append({"type": "message", "role": "assistant", "content": content})
            continue
        blocks = [{"type": block["kind"], **block["data"]} for block in content]
        for block in blocks:
            btype = block.get("type")
            if btype == "text" and block.get("text"):
                items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": str(block.get("text", "")),
                    }
                )
            elif btype == "tool_use":
                identifier = block.get("id")
                if not isinstance(identifier, str) or not identifier or identifier in pending:
                    raise TerminalLLMError(
                        "Invalid provider tool identifier", termination_reason="unsupported_context"
                    )
                pending.add(identifier)
                items.append(
                    {
                        "type": "function_call",
                        "call_id": identifier,
                        "name": block.get("name", ""),
                        "arguments": json.dumps(block.get("input", {})),
                    }
                )
            elif btype == "reasoning":
                continue
            else:
                raise TerminalLLMError(
                    "Provider content cannot be replayed by this adapter",
                    termination_reason="unsupported_context",
                )
    if pending:
        raise TerminalLLMError(
            "Provider tool calls lack results", termination_reason="unsupported_context"
        )


def _responses_conversation_items(
    snapshot: dict[str, Any] | None, prompt: str
) -> list[dict[str, Any]]:
    if snapshot is None:
        return [{"type": "message", "role": "user", "content": prompt}]
    items: list[dict[str, Any]] = [
        {"type": "message", "role": "user", "content": snapshot["prompt"]}
    ]
    _translate_responses_slice(snapshot["conversation"].get("messages", []), items, set())
    turn_update = snapshot.get("turn_update")
    if isinstance(turn_update, str) and turn_update:
        items.append({"type": "message", "role": "user", "content": turn_update})
    return items


def _responses_output_text(response: Any) -> str:
    out_text = getattr(response, "output_text", None)
    if isinstance(out_text, str) and out_text:
        return out_text
    parts: list[str] = []
    for item in getattr(response, "output", None) or []:
        itype = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
        if itype == "message":
            content_list = (
                item.get("content") if isinstance(item, dict) else getattr(item, "content", None)
            ) or []
            for part in content_list:
                ptype = part.get("type") if isinstance(part, dict) else getattr(part, "type", None)
                if ptype in {"output_text", "text"}:
                    text = (
                        part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
                    )
                    if isinstance(text, str):
                        parts.append(text)
    return "".join(parts)


def _responses_output_to_blocks(response: Any) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for item in getattr(response, "output", None) or []:
        itype = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
        if itype == "reasoning":
            summary = (
                item.get("summary") if isinstance(item, dict) else getattr(item, "summary", None)
            )
            if isinstance(summary, list):
                r_text = "".join(
                    (s.get("text", "") if isinstance(s, dict) else getattr(s, "text", "") or "")
                    for s in summary
                )
                if r_text:
                    blocks.append({"type": "reasoning", "text": r_text})
        elif itype == "message":
            content_list = (
                item.get("content") if isinstance(item, dict) else getattr(item, "content", None)
            ) or []
            for part in content_list:
                ptype = part.get("type") if isinstance(part, dict) else getattr(part, "type", None)
                if ptype in {"output_text", "text"}:
                    text = (
                        part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
                    )
                    if isinstance(text, str) and text:
                        blocks.append({"type": "text", "text": text})
                elif ptype == "refusal":
                    refusal = (
                        part.get("refusal")
                        if isinstance(part, dict)
                        else getattr(part, "refusal", None)
                    )
                    if isinstance(refusal, str) and refusal:
                        blocks.append({"type": "refusal", "refusal": refusal})
        elif itype == "function_call":
            call_id = (
                (item.get("call_id") or item.get("id"))
                if isinstance(item, dict)
                else (getattr(item, "call_id", None) or getattr(item, "id", None))
            ) or ""
            name = (
                item.get("name") if isinstance(item, dict) else getattr(item, "name", None)
            ) or ""
            raw_args = (
                item.get("arguments")
                if isinstance(item, dict)
                else getattr(item, "arguments", None)
            ) or ""
            try:
                input_args = json.loads(raw_args) if raw_args else {}
                if not isinstance(input_args, dict):
                    input_args = {}
            except (ValueError, TypeError):
                input_args = {"_raw_arguments": raw_args}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": str(call_id),
                    "name": str(name),
                    "input": input_args,
                }
            )
    return blocks


def _is_lost_previous_response_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return (
        "unknown previous_response_id" in text
        or "previous_response_not_found" in text
        or ("previous_response_id" in text and ("not found" in text or "404" in text))
        or ("no tool call found" in text and "output" in text)
    )


def _event_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class _ResponsesStreamAssembler:
    """Sans-I/O event accumulator shared by sync and async Responses API streams."""

    def __init__(
        self,
        *,
        on_chunk: Callable[[str, int], None] | None = None,
        on_tool_call: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._on_chunk = on_chunk
        self._on_tool_call = on_tool_call
        self._text_parts: list[str] = []
        self._reasoning_parts: list[str] = []
        self._refusal_parts: list[str] = []
        self._chunk_index = 0
        self._tool_entries: dict[int, dict[str, Any]] = {}
        self._id_to_index: dict[str, int] = {}
        self._emitted_indices: set[int] = set()
        self._ordered_tool_blocks: list[dict[str, Any]] = []
        self.final_response: Any = None
        self.stop_reason: str | None = None
        self.has_emitted = False

    def _emit_tool_index(self, idx: int) -> None:
        if idx in self._emitted_indices:
            return
        self._emitted_indices.add(idx)
        block = _finalize_streamed_tool_entry(self._tool_entries[idx])
        self._ordered_tool_blocks.append(block)
        self.has_emitted = True
        if self._on_tool_call is not None:
            self._on_tool_call({**block, "index": len(self._ordered_tool_blocks) - 1})

    def _resolve_tool_index(self, event: Any) -> int:
        out_idx = _event_field(event, "output_index")
        if isinstance(out_idx, int):
            return out_idx
        item_id = _event_field(event, "item_id")
        if isinstance(item_id, str) and item_id in self._id_to_index:
            return self._id_to_index[item_id]
        return 0

    def feed(self, event: Any) -> str | None:
        """Process one Responses SSE event and return any emitted text delta."""
        etype = _event_field(event, "type")
        if etype == "response.output_text.delta":
            delta = _event_field(event, "delta")
            if isinstance(delta, str) and delta:
                self._text_parts.append(delta)
                self.has_emitted = True
                if self._on_chunk is not None:
                    self._on_chunk(delta, self._chunk_index)
                self._chunk_index += 1
                return delta
            return None
        if etype == "response.refusal.delta":
            delta = _event_field(event, "delta")
            if isinstance(delta, str) and delta:
                self._refusal_parts.append(delta)
            return None
        if etype in {"response.reasoning_summary_text.delta", "response.reasoning_text.delta"}:
            delta = _event_field(event, "delta")
            if isinstance(delta, str) and delta:
                self._reasoning_parts.append(delta)
            return None
        if etype == "response.output_item.added":
            item = _event_field(event, "item")
            if _event_field(item, "type") == "function_call":
                out_idx = _event_field(event, "output_index")
                if not isinstance(out_idx, int):
                    out_idx = len(self._tool_entries)
                item_id = _event_field(item, "id") or ""
                call_id = _event_field(item, "call_id") or item_id or ""
                name = _event_field(item, "name") or ""
                args = _event_field(item, "arguments") or ""
                entry = self._tool_entries.setdefault(
                    out_idx, {"id": str(call_id), "name": str(name), "arg_parts": []}
                )
                if call_id:
                    entry["id"] = str(call_id)
                if name:
                    entry["name"] = str(name)
                if isinstance(args, str) and args:
                    entry["arg_parts"].append(args)
                if isinstance(item_id, str) and item_id:
                    self._id_to_index[item_id] = out_idx
            return None
        if etype == "response.function_call_arguments.delta":
            out_idx = self._resolve_tool_index(event)
            item_id = _event_field(event, "item_id")
            entry = self._tool_entries.setdefault(
                out_idx, {"id": str(item_id or ""), "name": "", "arg_parts": []}
            )
            delta = _event_field(event, "delta")
            if isinstance(delta, str) and delta:
                entry["arg_parts"].append(delta)
            return None
        if etype == "response.function_call_arguments.done":
            out_idx = self._resolve_tool_index(event)
            item_id = _event_field(event, "item_id")
            entry = self._tool_entries.setdefault(
                out_idx, {"id": str(item_id or ""), "name": "", "arg_parts": []}
            )
            name = _event_field(event, "name")
            if isinstance(name, str) and name and not entry["name"]:
                entry["name"] = name
            full_args = _event_field(event, "arguments")
            if isinstance(full_args, str) and full_args and not entry["arg_parts"]:
                entry["arg_parts"] = [full_args]
            return None
        if etype == "response.output_item.done":
            item = _event_field(event, "item")
            if _event_field(item, "type") == "function_call":
                out_idx = _event_field(event, "output_index")
                if not isinstance(out_idx, int):
                    out_idx = len(self._tool_entries)
                call_id = _event_field(item, "call_id") or _event_field(item, "id") or ""
                name = _event_field(item, "name") or ""
                raw_args = _event_field(item, "arguments")
                entry = self._tool_entries.setdefault(
                    out_idx, {"id": str(call_id), "name": str(name), "arg_parts": []}
                )
                if call_id:
                    entry["id"] = str(call_id)
                if name:
                    entry["name"] = str(name)
                if isinstance(raw_args, str) and raw_args:
                    entry["arg_parts"] = [raw_args]
                self._emit_tool_index(out_idx)
            return None
        if etype in {"response.completed", "response.incomplete", "response.failed"}:
            resp = _event_field(event, "response")
            if resp is not None:
                self.final_response = resp
            if etype == "response.incomplete":
                self.stop_reason = "incomplete"
            elif etype == "response.failed":
                err = _event_field(resp, "error")
                msg = _event_field(err, "message") or "Responses stream failed"
                raise RuntimeError(str(msg))
            return None
        if etype in {"response.error", "error"}:
            raise RuntimeError(_responses_error_message(event))
        return None

    def _accumulated_blocks(self) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        if self._reasoning_parts:
            blocks.append({"type": "reasoning", "text": "".join(self._reasoning_parts)})
        if self._refusal_parts:
            blocks.append({"type": "refusal", "refusal": "".join(self._refusal_parts)})
        if self._text_parts:
            blocks.append({"type": "text", "text": "".join(self._text_parts)})
        blocks.extend(self._ordered_tool_blocks)
        return blocks

    def finish(self) -> tuple[list[dict[str, Any]], str | None, Any]:
        if self.final_response is not None:
            blocks = _responses_output_to_blocks(self.final_response)
            if not blocks:
                blocks = self._accumulated_blocks()
            return blocks, self.stop_reason, self.final_response
        if (
            self._tool_entries
            and len(self._emitted_indices) < len(self._tool_entries)
            and self.stop_reason is None
        ):
            self.stop_reason = "incomplete"
        elif self.stop_reason is None:
            self.stop_reason = "tool_use" if self._ordered_tool_blocks else "stop"
        return self._accumulated_blocks(), self.stop_reason, None

    def partial_snapshot(self) -> tuple[list[dict[str, Any]], Any]:
        blocks = self._accumulated_blocks()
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
        return blocks, self.final_response


async def _close_async_stream(stream_resp: Any) -> None:
    if stream_resp is None:
        return
    import inspect

    close_fn: Any = getattr(stream_resp, "aclose", None) or getattr(stream_resp, "close", None)
    if callable(close_fn):
        res = close_fn()
        if inspect.isawaitable(res):
            await res


def _consume_responses_stream(
    stream_resp: Any,
    *,
    on_chunk: Callable[[str, int], None] | None = None,
    on_tool_call: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], str | None, Any, bool]:
    assembler = _ResponsesStreamAssembler(on_chunk=on_chunk, on_tool_call=on_tool_call)
    try:
        for event in stream_resp:
            assembler.feed(event)
    except BaseException as exc:
        partial_blocks, partial_resp = assembler.partial_snapshot()
        _attach_stream_partial_state(exc, partial_blocks, partial_resp)
        try:
            setattr(exc, "_looplet_stream_emitted", assembler.has_emitted)  # noqa: B010
        except Exception:  # noqa: BLE001
            pass
        raise
    blocks, stop_reason, final_response = assembler.finish()
    return blocks, stop_reason, final_response, assembler.has_emitted


async def _consume_responses_stream_async(
    stream_resp: Any,
    *,
    on_chunk: Callable[[str, int], None] | None = None,
    on_tool_call: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], str | None, Any, bool]:
    assembler = _ResponsesStreamAssembler(on_chunk=on_chunk, on_tool_call=on_tool_call)
    try:
        async for event in stream_resp:
            assembler.feed(event)
    except BaseException as exc:
        partial_blocks, partial_resp = assembler.partial_snapshot()
        _attach_stream_partial_state(exc, partial_blocks, partial_resp)
        try:
            setattr(exc, "_looplet_stream_emitted", assembler.has_emitted)  # noqa: B010
        except Exception:  # noqa: BLE001
            pass
        raise
    blocks, stop_reason, final_response = assembler.finish()
    return blocks, stop_reason, final_response, assembler.has_emitted


_WS_TERMINAL_EVENTS = frozenset(
    {"response.completed", "response.incomplete", "response.failed", "response.error", "error"}
)


def _responses_error_message(event: Any) -> str:
    err = _event_field(event, "error")
    msg = _event_field(err, "message") or _event_field(event, "message")
    code = _event_field(err, "code") or _event_field(event, "code")
    if msg and code and str(code) not in str(msg):
        return f"{code}: {msg}"
    return str(msg or code or "Responses stream error")


class _SyncWebSocketTurnStream:
    """Turn-scoped iterator over a pooled sync Responses WebSocket connection.

    Keeps the underlying WebSocket open for reuse when a turn reaches a clean
    terminal event, transparently reconnects once if a reused socket closed
    before yielding its first event, and closes it if interrupted mid-turn.
    """

    def __init__(
        self,
        backend: "OpenAIResponsesBackend",
        conn: Any,
        *,
        ws_kwargs: dict[str, Any],
        reused: bool,
    ) -> None:
        self._backend = backend
        self._conn = conn
        self._ws_kwargs = ws_kwargs
        self._reused = reused
        self._received_any = False
        self._iter = iter(conn)
        self._done = False
        self._clean_boundary = False
        self._closed = False

    def __iter__(self) -> "_SyncWebSocketTurnStream":
        return self

    def __next__(self) -> Any:
        if self._done or self._closed:
            raise StopIteration
        try:
            event = next(self._iter)
        except (StopIteration, Exception):
            if self._reused and not self._received_any:
                self._reused = False
                conn = self._backend._reconnect_ws_sync_locked(self._ws_kwargs)
                self._conn = conn
                self._iter = iter(conn)
                event = next(self._iter)
            else:
                raise
        self._received_any = True
        etype = _event_field(event, "type")
        if etype in _WS_TERMINAL_EVENTS:
            self._done = True
            self._clean_boundary = etype in {"response.completed", "response.incomplete"}
        return event

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if not self._clean_boundary:
                self._backend._close_ws_sync_locked()
        finally:
            self._backend._ws_lock.release()


class _AsyncWebSocketTurnStream:
    """Turn-scoped async iterator over a pooled async Responses WebSocket connection."""

    def __init__(
        self,
        backend: "AsyncOpenAIResponsesBackend",
        conn: Any,
        lock: Any,
        *,
        ws_kwargs: dict[str, Any],
        reused: bool,
        loop_id: int,
    ) -> None:
        self._backend = backend
        self._conn = conn
        self._lock = lock
        self._ws_kwargs = ws_kwargs
        self._reused = reused
        self._loop_id = loop_id
        self._received_any = False
        self._aiter = conn.__aiter__()
        self._done = False
        self._clean_boundary = False
        self._closed = False

    def __aiter__(self) -> "_AsyncWebSocketTurnStream":
        return self

    async def __anext__(self) -> Any:
        if self._done or self._closed:
            raise StopAsyncIteration
        try:
            event = await self._aiter.__anext__()
        except (StopAsyncIteration, Exception):
            if self._reused and not self._received_any:
                self._reused = False
                conn = await self._backend._reconnect_ws_async_locked(
                    self._ws_kwargs, self._loop_id
                )
                self._conn = conn
                self._aiter = conn.__aiter__()
                event = await self._aiter.__anext__()
            else:
                raise
        self._received_any = True
        etype = _event_field(event, "type")
        if etype in _WS_TERMINAL_EVENTS:
            self._done = True
            self._clean_boundary = etype in {"response.completed", "response.incomplete"}
        return event

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if not self._clean_boundary:
                await self._backend._close_ws_async_locked()
        finally:
            self._lock.release()


class OpenAIResponsesBackend(_ConversationBackend):
    """Sync LLM backend for the OpenAI Responses API (``/v1/responses``).

    Supports stateful server-side chaining via ``previous_response_id``,
    automatic stateless transcript replay fallback on expired server state,
    native function tool calling, token/tool streaming, multimodal
    ``input_image`` inputs, and optional persistent WebSocket transport
    (``transport="websocket"``).
    """

    _provider = "openai"
    stream_in_loop = True

    def __init__(
        self,
        client: Any = None,
        *,
        model: str = "gpt-4o",
        default_max_tokens: int | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        tool_choice: str = "auto",
        use_previous_response_id: bool = True,
        store: bool = True,
        transport: Literal["http", "websocket"] = "http",
        request_options: dict[str, Any] | None = None,
    ) -> None:
        if transport not in {"http", "websocket"}:
            raise ValueError(f"Unsupported Responses transport: {transport!r}")
        self.configure_request_options(request_options)
        if client is None:
            from openai import OpenAI  # noqa: PLC0415

            kwargs: dict[str, Any] = {}
            if base_url is not None:
                kwargs["base_url"] = base_url
            if api_key is not None:
                kwargs["api_key"] = api_key
            client = OpenAI(**kwargs)
        self._client = client
        self._model = model
        self._default_max_tokens = default_max_tokens
        self._tool_choice = tool_choice
        self._use_previous_response_id = use_previous_response_id
        self._store = store
        self._transport: Literal["http", "websocket"] = transport
        self._ws_lock = threading.RLock()
        self._ws_manager: Any = None
        self._ws_conn: Any = None
        self._cursor_lock = threading.RLock()
        self._previous_response_id: str | None = None
        self._synced_item_count: int = 0
        self._response_cursors: dict[str, list[dict[str, Any]]] = {}
        self._cached_resp_prompt: str | None = None
        self._cached_resp_msgs: list[dict[str, Any]] = []
        self._cached_resp_items: list[dict[str, Any]] = []
        self.last_usage: dict[str, int] = {}

    @property
    def transport(self) -> Literal["http", "websocket"]:
        return self._transport

    def _close_ws_sync_locked(self) -> None:
        mgr, conn = self._ws_manager, self._ws_conn
        self._ws_manager = None
        self._ws_conn = None
        if mgr is not None:
            try:
                mgr.__exit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass
        elif conn is not None:
            close_fn = getattr(conn, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:  # noqa: BLE001
                    pass

    def _reconnect_ws_sync_locked(self, ws_kwargs: dict[str, Any]) -> Any:
        self._close_ws_sync_locked()
        mgr = self._request_client().responses.connect()
        self._ws_conn = mgr.__enter__()
        self._ws_manager = mgr
        self._ws_conn.response.create(**ws_kwargs)
        return self._ws_conn

    def _open_responses_stream(self, kwargs: dict[str, Any]) -> Any:
        if self._transport != "websocket":
            return self._request_client().responses.create(**kwargs)
        ws_kwargs = {k: v for k, v in kwargs.items() if k != "stream"}
        self._ws_lock.acquire()
        try:
            reused = self._ws_conn is not None
            if self._ws_conn is None:
                mgr = self._request_client().responses.connect()
                self._ws_conn = mgr.__enter__()
                self._ws_manager = mgr
            try:
                self._ws_conn.response.create(**ws_kwargs)
            except Exception:
                if not reused:
                    self._close_ws_sync_locked()
                    raise
                reused = False
                self._reconnect_ws_sync_locked(ws_kwargs)
            return _SyncWebSocketTurnStream(self, self._ws_conn, ws_kwargs=ws_kwargs, reused=reused)
        except BaseException:
            self._close_ws_sync_locked()
            self._ws_lock.release()
            raise

    def close(self) -> Any:
        with self._ws_lock:
            self._close_ws_sync_locked()
        return super().close()

    @property
    def previous_response_id(self) -> str | None:
        with self._cursor_lock:
            return self._previous_response_id

    def _clear_responses_cursor_locked(self) -> None:
        self._previous_response_id = None
        self._synced_item_count = 0
        self._response_cursors.clear()
        self._cached_resp_prompt = None
        self._cached_resp_msgs = []
        self._cached_resp_items = []

    def reset_conversation(self) -> None:
        with self._cursor_lock:
            self._clear_responses_cursor_locked()
        with self._ws_lock:
            self._close_ws_sync_locked()
        self._conversation_input = None

    def _translate_responses_incremental(
        self, snapshot: dict[str, Any] | None, prompt: str
    ) -> list[dict[str, Any]]:
        if snapshot is None:
            return [{"type": "message", "role": "user", "content": prompt}]
        snap_prompt = snapshot["prompt"]
        msgs = snapshot["conversation"].get("messages", [])
        with self._cursor_lock:
            cached_len = len(self._cached_resp_msgs)
            can_reuse = (
                self._cached_resp_prompt == snap_prompt
                and 0 < cached_len <= len(msgs)
                and all(
                    msgs[i] is self._cached_resp_msgs[i] or msgs[i] == self._cached_resp_msgs[i]
                    for i in range(cached_len)
                )
            )
            if can_reuse:
                base_items = list(self._cached_resp_items)
                if len(msgs) > cached_len:
                    _translate_responses_slice(msgs[cached_len:], base_items, set())
                    self._cached_resp_msgs = list(msgs)
                    self._cached_resp_items = list(base_items)
            else:
                base_items = [{"type": "message", "role": "user", "content": snap_prompt}]
                _translate_responses_slice(msgs, base_items, set())
                self._cached_resp_prompt = snap_prompt
                self._cached_resp_msgs = list(msgs)
                self._cached_resp_items = list(base_items)
        turn_update = snapshot.get("turn_update")
        if isinstance(turn_update, str) and turn_update:
            base_items.append({"type": "message", "role": "user", "content": turn_update})
        return base_items

    def _set_detached_conversation_input(self, detached: dict[str, Any] | None) -> None:
        if detached is not None:
            self._translate_responses_incremental(detached, detached["prompt"])
        self._conversation_input = detached

    def set_conversation_input(self, snapshot: dict[str, Any] | None) -> None:
        self._set_detached_conversation_input(json_snapshot(snapshot))

    def apply_context_compaction(self, snapshot: dict[str, Any]) -> bool:
        with self._cursor_lock:
            self._clear_responses_cursor_locked()
        self.set_conversation_input(snapshot)
        return True

    def _build_responses_kwargs(
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]] | None,
        max_tokens: int | None,
        system_prompt: str,
        temperature: float | None,
        images: Sequence[str] | None = None,
        stateless: bool = False,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        snapshot = getattr(self, "_conversation_input", None)
        full_items = self._translate_responses_incremental(snapshot, prompt)
        has_transient_turn_update = bool(
            isinstance(snapshot, dict)
            and isinstance(snapshot.get("turn_update"), str)
            and snapshot["turn_update"]
        )
        persisted_len = len(full_items) - int(has_transient_turn_update)
        if images and persisted_len > 0:
            content_parts: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
            for img in images:
                content_parts.append({"type": "input_image", "image_url": img})
            last_persisted = full_items[persisted_len - 1]
            target_idx = (
                persisted_len - 1
                if last_persisted.get("type") == "message" and last_persisted.get("role") == "user"
                else 0
            )
            full_items[target_idx] = {"type": "message", "role": "user", "content": content_parts}

        persisted_prefix = full_items[:persisted_len]
        prev_id: str | None = None
        synced_count = 0
        if (
            self._use_previous_response_id
            and self._store
            and not stateless
            and snapshot is not None
        ):
            with self._cursor_lock:
                for cand_id, cand_synced in reversed(self._response_cursors.items()):
                    cand_len = len(cand_synced)
                    if (
                        cand_len > synced_count
                        and len(full_items) > cand_len > 0
                        and len(persisted_prefix) >= cand_len
                        and persisted_prefix[:cand_len] == cand_synced
                    ):
                        prev_id = cand_id
                        synced_count = cand_len
        use_prev = prev_id is not None and synced_count > 0
        if use_prev:
            delta_items = [
                item
                for item in full_items[synced_count:]
                if item.get("type") == "function_call_output"
                or (item.get("type") == "message" and item.get("role") == "user")
            ]
            input_payload = delta_items or [
                {"type": "message", "role": "user", "content": "Continue the task."}
            ]
        else:
            input_payload = full_items

        kwargs: dict[str, Any] = {
            "model": self._model,
            "input": input_payload,
            "temperature": temperature,
            "store": self._store,
        }
        if system_prompt:
            kwargs["instructions"] = system_prompt
        _mt = _resolve_max_tokens(max_tokens, self._default_max_tokens)
        if _mt is not None:
            kwargs["max_output_tokens"] = _mt
        if tools is not None:
            kwargs["tools"] = _to_responses_tools(tools)
            kwargs["tool_choice"] = self._tool_choice
        if use_prev and prev_id is not None:
            kwargs["previous_response_id"] = prev_id
        return kwargs, persisted_prefix

    def _commit_responses_cursor(
        self,
        persisted_prefix: list[dict[str, Any]],
        resp_id: Any,
        *,
        text: str | None = None,
        blocks: list[dict[str, Any]] | None = None,
    ) -> None:
        if not (isinstance(resp_id, str) and resp_id and self._use_previous_response_id):
            return
        synced = list(persisted_prefix)
        if text:
            synced.append({"type": "message", "role": "assistant", "content": text})
        elif blocks:
            for block in blocks:
                btype = block.get("type")
                if btype == "text" and block.get("text"):
                    synced.append(
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": str(block.get("text", "")),
                        }
                    )
                elif btype == "tool_use":
                    synced.append(
                        {
                            "type": "function_call",
                            "call_id": block.get("id", ""),
                            "name": block.get("name", ""),
                            "arguments": json.dumps(block.get("input", {})),
                        }
                    )
        with self._cursor_lock:
            self._previous_response_id = resp_id
            self._synced_item_count = len(synced)
            superseded = [
                rid
                for rid, prev_synced in self._response_cursors.items()
                if prev_synced == persisted_prefix
            ]
            for rid in superseded:
                self._response_cursors.pop(rid, None)
            self._response_cursors.pop(resp_id, None)
            self._response_cursors[resp_id] = synced
            while len(self._response_cursors) > 16:
                oldest_id = next(iter(self._response_cursors))
                self._response_cursors.pop(oldest_id, None)

    def _prepare_and_begin(self, kwargs: dict[str, Any]) -> None:
        _begin_request(self, kwargs)
        if "reasoning_effort" in kwargs:
            effort = kwargs.pop("reasoning_effort")
            kwargs["reasoning"] = {"effort": effort}

    def _recover_lost_previous_response(self, kwargs: dict[str, Any], error: BaseException) -> bool:
        """Clear expired state and replay only outside single-request admission."""
        if "previous_response_id" not in kwargs or not _is_lost_previous_response_error(error):
            return False
        failed_id = kwargs.get("previous_response_id")
        with self._cursor_lock:
            if self._previous_response_id == failed_id:
                self._previous_response_id = None
                self._synced_item_count = 0
            if isinstance(failed_id, str):
                self._response_cursors.pop(failed_id, None)
        return not single_model_request_active()

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
    ) -> str:
        if self._transport == "websocket":
            return "".join(
                self.stream(
                    prompt,
                    max_tokens=max_tokens,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    images=images,
                )
            )
        kwargs, cursor_state = self._build_responses_kwargs(
            prompt,
            tools=None,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        self._prepare_and_begin(kwargs)
        try:
            response = self._request_client().responses.create(**kwargs)
        except Exception as exc:
            if self._recover_lost_previous_response(kwargs, exc):
                kwargs, cursor_state = self._build_responses_kwargs(
                    prompt,
                    tools=None,
                    max_tokens=max_tokens,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    images=images,
                    stateless=True,
                )
                self._prepare_and_begin(kwargs)
                response = self._request_client().responses.create(**kwargs)
            else:
                raise
        _capture_response(self, response)
        text = _responses_output_text(response)
        self._commit_responses_cursor(cursor_state, getattr(response, "id", None), text=text)
        return text

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int | None = None,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
    ) -> Generator[str, None, None]:
        """Yield text deltas as they arrive from the Responses API."""
        kwargs, cursor_state = self._build_responses_kwargs(
            prompt,
            tools=None,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        kwargs["stream"] = True
        self._prepare_and_begin(kwargs)
        chunks: list[str] = []
        final_response: Any = None
        stop_reason: str | None = None

        def _iter_once(active_kwargs: dict[str, Any]) -> Generator[str, None, None]:
            nonlocal final_response, stop_reason
            stream_resp = self._open_responses_stream(active_kwargs)
            try:
                for event in stream_resp:
                    etype = _event_field(event, "type")
                    if etype == "response.output_text.delta":
                        delta = _event_field(event, "delta")
                        if isinstance(delta, str) and delta:
                            chunks.append(delta)
                            yield delta
                    elif etype in {"response.completed", "response.incomplete", "response.failed"}:
                        resp = _event_field(event, "response")
                        if resp is not None:
                            final_response = resp
                        if etype == "response.incomplete":
                            stop_reason = "incomplete"
                        elif etype == "response.failed":
                            err = _event_field(resp, "error")
                            msg = _event_field(err, "message") or "Responses stream failed"
                            raise RuntimeError(str(msg))
                    elif etype in {"response.error", "error"}:
                        raise RuntimeError(_responses_error_message(event))
            finally:
                close = getattr(stream_resp, "close", None)
                if close is not None:
                    close()

        try:
            yield from _iter_once(kwargs)
        except Exception as exc:
            if not chunks and self._recover_lost_previous_response(kwargs, exc):
                kwargs, cursor_state = self._build_responses_kwargs(
                    prompt,
                    tools=None,
                    max_tokens=max_tokens,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    images=images,
                    stateless=True,
                )
                kwargs["stream"] = True
                self._prepare_and_begin(kwargs)
                yield from _iter_once(kwargs)
            else:
                raise
        if final_response is not None:
            _capture_response(self, final_response)
        elif stop_reason is not None:
            self.last_stop_reason = stop_reason
        else:
            self.last_stop_reason = "stop"
        text = "".join(chunks)
        self._commit_responses_cursor(cursor_state, _event_field(final_response, "id"), text=text)

    def _record_responses_stream_error(self, exc: BaseException) -> None:
        partial_chunk = getattr(exc, "_looplet_partial_chunk", None)
        partial_blocks = getattr(exc, "_looplet_partial_blocks", None)
        if partial_chunk is not None:
            _capture_response(self, partial_chunk)
        if partial_chunk is not None or partial_blocks:
            self.last_stop_reason = "stream_error"
            _record_response_capture(self.last_response, "stream_error", self.last_usage)

    def stream_with_tools(
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        max_tokens: int | None = None,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
        cache_breakpoints: list[Any] | None = None,
        on_chunk: Callable[[str, int], None] | None = None,
        on_tool_call: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Stream text deltas and completed function_call items from Responses."""
        del cache_breakpoints
        kwargs, cursor_state = self._build_responses_kwargs(
            prompt,
            tools=tools,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        kwargs["stream"] = True
        self._prepare_and_begin(kwargs)
        stream_resp: Any = None
        try:
            stream_resp = self._open_responses_stream(kwargs)
            blocks, stop_reason, final_response, _ = _consume_responses_stream(
                stream_resp, on_chunk=on_chunk, on_tool_call=on_tool_call
            )
        except BaseException as exc:
            if (
                isinstance(exc, Exception)
                and not getattr(exc, "_looplet_stream_emitted", False)
                and self._recover_lost_previous_response(kwargs, exc)
            ):
                close = getattr(stream_resp, "close", None)
                if close is not None:
                    close()
                kwargs, cursor_state = self._build_responses_kwargs(
                    prompt,
                    tools=tools,
                    max_tokens=max_tokens,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    images=images,
                    stateless=True,
                )
                kwargs["stream"] = True
                self._prepare_and_begin(kwargs)
                stream_resp = self._open_responses_stream(kwargs)
                try:
                    blocks, stop_reason, final_response, _ = _consume_responses_stream(
                        stream_resp, on_chunk=on_chunk, on_tool_call=on_tool_call
                    )
                except BaseException as retry_exc:
                    self._record_responses_stream_error(retry_exc)
                    raise
                finally:
                    close = getattr(stream_resp, "close", None)
                    if close is not None:
                        close()
            else:
                self._record_responses_stream_error(exc)
                raise
        finally:
            close = getattr(stream_resp, "close", None)
            if close is not None:
                close()
        if final_response is not None:
            _capture_response(self, final_response)
        elif stop_reason is not None:
            self.last_stop_reason = stop_reason
        self._commit_responses_cursor(
            cursor_state, _event_field(final_response, "id"), blocks=blocks
        )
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
        if self._transport == "websocket" or on_chunk is not None or on_tool_call is not None:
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
        del cache_breakpoints
        kwargs, cursor_state = self._build_responses_kwargs(
            prompt,
            tools=tools,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        self._prepare_and_begin(kwargs)
        try:
            response = self._request_client().responses.create(**kwargs)
        except Exception as exc:
            if self._recover_lost_previous_response(kwargs, exc):
                kwargs, cursor_state = self._build_responses_kwargs(
                    prompt,
                    tools=tools,
                    max_tokens=max_tokens,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    images=images,
                    stateless=True,
                )
                self._prepare_and_begin(kwargs)
                response = self._request_client().responses.create(**kwargs)
            else:
                raise
        _capture_response(self, response)
        blocks = _responses_output_to_blocks(response)
        self._commit_responses_cursor(cursor_state, getattr(response, "id", None), blocks=blocks)
        return blocks


class AsyncOpenAIResponsesBackend(OpenAIResponsesBackend):
    """Async LLM backend for the OpenAI Responses API (``/v1/responses``)."""

    def __init__(
        self,
        client: Any = None,
        *,
        model: str = "gpt-4o",
        default_max_tokens: int | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        tool_choice: str = "auto",
        use_previous_response_id: bool = True,
        store: bool = True,
        transport: Literal["http", "websocket"] = "http",
        request_options: dict[str, Any] | None = None,
    ) -> None:
        if transport not in {"http", "websocket"}:
            raise ValueError(f"Unsupported Responses transport: {transport!r}")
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
        self._use_previous_response_id = use_previous_response_id
        self._store = store
        self._transport: Literal["http", "websocket"] = transport
        self._ws_lock = threading.RLock()
        self._ws_manager: Any = None
        self._ws_conn: Any = None
        self._retired_ws: list[tuple[Any, Any]] = []
        self._async_ws_lock: Any = None
        self._async_ws_loop_id: int | None = None
        self._cursor_lock = threading.RLock()
        self._previous_response_id: str | None = None
        self._synced_item_count: int = 0
        self._response_cursors: dict[str, list[dict[str, Any]]] = {}
        self._cached_resp_prompt: str | None = None
        self._cached_resp_msgs: list[dict[str, Any]] = []
        self._cached_resp_items: list[dict[str, Any]] = []
        self.last_usage: dict[str, int] = {}

    def _get_async_ws_lock(self) -> tuple[int, Any]:
        import asyncio  # noqa: PLC0415

        loop_id = id(asyncio.get_running_loop())
        if self._async_ws_lock is None or self._async_ws_loop_id != loop_id:
            self._async_ws_lock = asyncio.Lock()
            self._async_ws_loop_id = loop_id
        return loop_id, self._async_ws_lock

    def reset_conversation(self) -> None:
        with self._cursor_lock:
            self._clear_responses_cursor_locked()
        with self._ws_lock:
            if self._ws_manager is not None or self._ws_conn is not None:
                self._retired_ws.append((self._ws_manager, self._ws_conn))
                self._ws_manager = None
                self._ws_conn = None
        self._conversation_input = None

    @staticmethod
    async def _close_async_ws_pair(mgr: Any, conn: Any) -> None:
        if mgr is not None:
            aexit: Any = getattr(mgr, "__aexit__", None)
            if callable(aexit):
                try:
                    res: Any = aexit(None, None, None)
                    if inspect.isawaitable(res):
                        await res
                except Exception:  # noqa: BLE001
                    pass
                return
        if conn is not None:
            aclose: Any = getattr(conn, "close", None)
            if callable(aclose):
                try:
                    res = aclose()
                    if inspect.isawaitable(res):
                        await res
                except Exception:  # noqa: BLE001
                    pass

    async def _drain_retired_ws_async(self) -> None:
        with self._ws_lock:
            retired = list(self._retired_ws)
            self._retired_ws.clear()
        for mgr, conn in retired:
            await self._close_async_ws_pair(mgr, conn)

    async def _close_ws_async_locked(self) -> None:
        with self._ws_lock:
            mgr, conn = self._ws_manager, self._ws_conn
            self._ws_manager = None
            self._ws_conn = None
        await self._close_async_ws_pair(mgr, conn)
        await self._drain_retired_ws_async()

    async def _reconnect_ws_async_locked(self, ws_kwargs: dict[str, Any], loop_id: int) -> Any:
        await self._close_ws_async_locked()
        mgr = self._request_client().responses.connect()
        self._ws_conn = await mgr.__aenter__()
        self._ws_manager = mgr
        self._async_ws_loop_id = loop_id
        await self._ws_conn.response.create(**ws_kwargs)
        return self._ws_conn

    async def _open_responses_stream_async(self, kwargs: dict[str, Any]) -> Any:
        if self._transport != "websocket":
            return await self._request_client().responses.create(**kwargs)
        ws_kwargs = {k: v for k, v in kwargs.items() if k != "stream"}
        prev_loop_id = self._async_ws_loop_id
        loop_id, lock = self._get_async_ws_lock()
        await lock.acquire()
        try:
            await self._drain_retired_ws_async()
            if self._ws_conn is not None and prev_loop_id != loop_id:
                await self._close_ws_async_locked()
            reused = self._ws_conn is not None
            if self._ws_conn is None:
                mgr = self._request_client().responses.connect()
                self._ws_conn = await mgr.__aenter__()
                self._ws_manager = mgr
                self._async_ws_loop_id = loop_id
            try:
                await self._ws_conn.response.create(**ws_kwargs)
            except Exception:
                if not reused:
                    await self._close_ws_async_locked()
                    raise
                reused = False
                await self._reconnect_ws_async_locked(ws_kwargs, loop_id)
            return _AsyncWebSocketTurnStream(
                self,
                self._ws_conn,
                lock,
                ws_kwargs=ws_kwargs,
                reused=reused,
                loop_id=loop_id,
            )
        except BaseException:
            await self._close_ws_async_locked()
            lock.release()
            raise

    async def aclose(self) -> Any:
        await self._close_ws_async_locked()
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            res = close_fn()
            if inspect.isawaitable(res):
                return await res
            return res
        return None

    async def generate(  # type: ignore[override]
        self,
        prompt: str,
        *,
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
    ) -> str:
        if self._transport == "websocket":
            parts: list[str] = []
            async for chunk in self.stream(
                prompt,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
                temperature=temperature,
                images=images,
            ):
                parts.append(chunk)
            return "".join(parts)
        kwargs, cursor_state = self._build_responses_kwargs(
            prompt,
            tools=None,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        self._prepare_and_begin(kwargs)
        try:
            response = await self._request_client().responses.create(**kwargs)
        except Exception as exc:
            if self._recover_lost_previous_response(kwargs, exc):
                kwargs, cursor_state = self._build_responses_kwargs(
                    prompt,
                    tools=None,
                    max_tokens=max_tokens,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    images=images,
                    stateless=True,
                )
                self._prepare_and_begin(kwargs)
                response = await self._request_client().responses.create(**kwargs)
            else:
                raise
        _capture_response(self, response)
        text = _responses_output_text(response)
        self._commit_responses_cursor(cursor_state, getattr(response, "id", None), text=text)
        return text

    async def stream(  # type: ignore[override]
        self,
        prompt: str,
        *,
        max_tokens: int | None = None,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Yield text deltas asynchronously from the Responses API."""
        kwargs, cursor_state = self._build_responses_kwargs(
            prompt,
            tools=None,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        kwargs["stream"] = True
        self._prepare_and_begin(kwargs)
        chunks: list[str] = []
        final_response: Any = None
        stop_reason: str | None = None

        async def _iter_once(active_kwargs: dict[str, Any]) -> AsyncGenerator[str, None]:
            nonlocal final_response, stop_reason
            stream_resp = await self._open_responses_stream_async(active_kwargs)
            try:
                async for event in stream_resp:
                    etype = _event_field(event, "type")
                    if etype == "response.output_text.delta":
                        delta = _event_field(event, "delta")
                        if isinstance(delta, str) and delta:
                            chunks.append(delta)
                            yield delta
                    elif etype in {"response.completed", "response.incomplete", "response.failed"}:
                        resp = _event_field(event, "response")
                        if resp is not None:
                            final_response = resp
                        if etype == "response.incomplete":
                            stop_reason = "incomplete"
                        elif etype == "response.failed":
                            err = _event_field(resp, "error")
                            msg = _event_field(err, "message") or "Responses stream failed"
                            raise RuntimeError(str(msg))
                    elif etype in {"response.error", "error"}:
                        raise RuntimeError(_responses_error_message(event))
            finally:
                await _close_async_stream(stream_resp)

        try:
            async for delta in _iter_once(kwargs):
                yield delta
        except Exception as exc:
            if not chunks and self._recover_lost_previous_response(kwargs, exc):
                kwargs, cursor_state = self._build_responses_kwargs(
                    prompt,
                    tools=None,
                    max_tokens=max_tokens,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    images=images,
                    stateless=True,
                )
                kwargs["stream"] = True
                self._prepare_and_begin(kwargs)
                async for delta in _iter_once(kwargs):
                    yield delta
            else:
                raise
        if final_response is not None:
            _capture_response(self, final_response)
        elif stop_reason is not None:
            self.last_stop_reason = stop_reason
        else:
            self.last_stop_reason = "stop"
        text = "".join(chunks)
        self._commit_responses_cursor(cursor_state, _event_field(final_response, "id"), text=text)

    async def stream_with_tools(  # type: ignore[override]
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        max_tokens: int | None = None,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
        cache_breakpoints: list[Any] | None = None,
        on_chunk: Callable[[str, int], None] | None = None,
        on_tool_call: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Stream text deltas and completed function_call items asynchronously."""
        del cache_breakpoints
        kwargs, cursor_state = self._build_responses_kwargs(
            prompt,
            tools=tools,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        kwargs["stream"] = True
        self._prepare_and_begin(kwargs)
        stream_resp: Any = None
        try:
            stream_resp = await self._open_responses_stream_async(kwargs)
            blocks, stop_reason, final_response, _ = await _consume_responses_stream_async(
                stream_resp, on_chunk=on_chunk, on_tool_call=on_tool_call
            )
        except BaseException as exc:
            if (
                isinstance(exc, Exception)
                and not getattr(exc, "_looplet_stream_emitted", False)
                and self._recover_lost_previous_response(kwargs, exc)
            ):
                await _close_async_stream(stream_resp)
                kwargs, cursor_state = self._build_responses_kwargs(
                    prompt,
                    tools=tools,
                    max_tokens=max_tokens,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    images=images,
                    stateless=True,
                )
                kwargs["stream"] = True
                self._prepare_and_begin(kwargs)
                stream_resp = await self._open_responses_stream_async(kwargs)
                try:
                    blocks, stop_reason, final_response, _ = await _consume_responses_stream_async(
                        stream_resp, on_chunk=on_chunk, on_tool_call=on_tool_call
                    )
                except BaseException as retry_exc:
                    self._record_responses_stream_error(retry_exc)
                    raise
                finally:
                    await _close_async_stream(stream_resp)
            else:
                self._record_responses_stream_error(exc)
                raise
        finally:
            await _close_async_stream(stream_resp)
        if final_response is not None:
            _capture_response(self, final_response)
        elif stop_reason is not None:
            self.last_stop_reason = stop_reason
        self._commit_responses_cursor(
            cursor_state, _event_field(final_response, "id"), blocks=blocks
        )
        return blocks

    async def generate_with_tools(  # type: ignore[override]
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
        if self._transport == "websocket" or on_chunk is not None or on_tool_call is not None:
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
        del cache_breakpoints
        kwargs, cursor_state = self._build_responses_kwargs(
            prompt,
            tools=tools,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        self._prepare_and_begin(kwargs)
        try:
            response = await self._request_client().responses.create(**kwargs)
        except Exception as exc:
            if self._recover_lost_previous_response(kwargs, exc):
                kwargs, cursor_state = self._build_responses_kwargs(
                    prompt,
                    tools=tools,
                    max_tokens=max_tokens,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    images=images,
                    stateless=True,
                )
                self._prepare_and_begin(kwargs)
                response = await self._request_client().responses.create(**kwargs)
            else:
                raise
        _capture_response(self, response)
        blocks = _responses_output_to_blocks(response)
        self._commit_responses_cursor(cursor_state, getattr(response, "id", None), blocks=blocks)
        return blocks


# ── Async Anthropic Backend ──────────────────────────────────────


class AsyncAnthropicBackend(_ConversationBackend):
    """Async LLM backend for the Anthropic Messages API.

    Args:
        client: An ``anthropic.AsyncAnthropic`` client instance.
        model: Model name (e.g. ``"claude-sonnet-4-20250514"``).
    """

    _native_blocks = True
    _provider = "anthropic"
    stream_in_loop = False

    def __init__(
        self,
        client: Any,
        *,
        model: str = "claude-sonnet-4-20250514",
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
            "messages": _conversation_messages(self, prompt, native_blocks=True, images=images),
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
            "messages": _conversation_messages(self, prompt, native_blocks=True, images=images),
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
            "messages": _conversation_messages(self, prompt, native_blocks=True, images=images),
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
            "messages": _conversation_messages(self, prompt, native_blocks=True, images=images),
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


# ── Turnkey factory for the RPC `set_backend` wire ───────────────────


class ProviderSelectionWarning(UserWarning):
    """Multiple configured providers need an explicit selection."""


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
         "kwargs": {"model": "claude-sonnet-4-20250514"}}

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

    has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY"))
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
