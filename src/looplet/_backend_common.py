"""Shared conversation translation, capture, and base backend helpers."""

from __future__ import annotations

import inspect
import json
import logging
import sys
import threading
from contextvars import ContextVar
from typing import Any, Callable, Iterator, Sequence

from looplet.backend_contract import (
    BackendRequestPolicy,
    TerminalLLMError,
    _record_request_capture,
    _record_response_capture,
    fast_clone,
    json_snapshot,
    single_model_request_active,
)

logger = logging.getLogger("looplet.backends")


def _resolve_backends_callable(name: str, default: Any) -> Any:
    """Resolve a monkeypatchable helper through ``looplet.backends`` when loaded."""
    mod = sys.modules.get("looplet.backends")
    if mod is not None:
        return getattr(mod, name, default)
    return default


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
    attempt_cb = getattr(backend, "request_attempt_callback", None)
    if callable(attempt_cb):
        attempt_cb()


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
            has_refusal = False
            has_fn = False
            for item in output_items:
                itype = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
                if itype == "function_call":
                    has_fn = True
                elif itype == "message":
                    parts = (
                        item.get("content")
                        if isinstance(item, dict)
                        else getattr(item, "content", None)
                    ) or ()
                    for part in parts:
                        ptype = (
                            part.get("type")
                            if isinstance(part, dict)
                            else getattr(part, "type", None)
                        )
                        if ptype == "refusal":
                            has_refusal = True
            reason = "refusal" if has_refusal else ("tool_use" if has_fn else "stop")
        elif status is not None:
            reason = "incomplete"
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


def _build_tool_result_payload(result: dict[str, Any]) -> dict[str, Any]:
    from looplet.result_projection import model_result_payload

    res_meta = result.get("metadata", {}) or {}
    exec_status = res_meta.get("execution_status")
    return model_result_payload(
        result.get("data"),
        error=result.get("error"),
        error_kind=result.get("error_kind"),
        error_retriable=result.get("error_retriable"),
        execution_status=(exec_status if isinstance(exec_status, str) and exec_status else None),
        result_key=result.get("result_key"),
        warnings=result.get("warnings"),
        delivery=res_meta.get("model_projection", {}).get("delivery"),
    )


def _register_pending_tool_call(
    pending: set[str] | dict[str, str],
    identifier: Any,
    tool_name: str = "",
) -> str:
    if not isinstance(identifier, str) or not identifier or identifier in pending:
        raise TerminalLLMError(
            "Invalid provider tool identifier", termination_reason="unsupported_context"
        )
    if isinstance(pending, dict):
        pending[identifier] = tool_name
    else:
        pending.add(identifier)
    return identifier


def _iter_history_entries(
    raw_messages: list[Any],
    pending: set[str] | dict[str, str],
) -> Iterator[tuple[str, Any]]:
    """Walk serialized conversation messages, pairing tool calls/results and enforcing history rules."""
    for message in raw_messages:
        content = message.get("content", "")
        metadata = message.get("metadata", {}) or {}
        role = message.get("role", "user")
        result = message.get("tool_result")
        if result is not None:
            call_id = result.get("call_id") or metadata.get("tool_call_id")
            tool_name = str(result.get("tool") or "")
            payload = _build_tool_result_payload(result)
            if isinstance(call_id, str) and call_id in pending:
                resolved_name = pending.pop(call_id) if isinstance(pending, dict) else None
                if not isinstance(pending, dict):
                    pending.remove(call_id)
                yield ("tool_result", (call_id, resolved_name or tool_name, payload))
            else:
                if pending:
                    raise TerminalLLMError(
                        "Unpaired provider tool result", termination_reason="unsupported_context"
                    )
                yield ("unpaired_tool_result", (tool_name, payload))
            continue
        if metadata.get("kind") == "compaction_boundary" or role == "system":
            yield ("prior_context", "[PRIOR CONTEXT, NOT VERIFIED FACTS] " + str(content))
            continue
        if role != "user" and metadata.get("origin") not in {"model", "host"}:
            continue
        yield ("message", (role, content))


def _translate_conversation_slice(
    raw_messages: list[Any],
    messages: list[dict[str, Any]],
    pending: set[str],
    *,
    native_blocks: bool,
) -> None:
    for kind, value in _iter_history_entries(raw_messages, pending):
        if kind == "tool_result":
            call_id, _tool_name, payload = value
            rendered = json.dumps(payload, ensure_ascii=False)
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
            continue
        if kind == "unpaired_tool_result":
            tool_name, payload = value
            rendered = json.dumps(payload, ensure_ascii=False)
            messages.append({"role": "user", "content": f"[TOOL RESULT {tool_name}] {rendered}"})
            continue
        if kind == "prior_context":
            messages.append({"role": "user", "content": value})
            continue
        role, content = value
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        blocks = [{"type": block["kind"], **block["data"]} for block in content]
        calls = [block for block in blocks if block.get("type") == "tool_use"]
        for call in calls:
            _register_pending_tool_call(pending, call.get("id"))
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


async def _close_async_stream(stream_resp: Any) -> None:
    if stream_resp is None:
        return
    close_fn: Any = getattr(stream_resp, "aclose", None) or getattr(stream_resp, "close", None)
    if callable(close_fn):
        res = close_fn()
        if inspect.isawaitable(res):
            await res


class ProviderSelectionWarning(UserWarning):
    """Multiple configured providers need an explicit selection."""
