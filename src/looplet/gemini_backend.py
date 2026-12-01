"""Google GenAI (Gemini) LLM backend adapters.

Optional extra: ``pip install "looplet[gemini]"`` (``google-genai>=1.0``).
The module imports ``google.genai`` lazily inside client construction so core
``looplet`` keeps zero third-party runtime dependencies.
"""

from __future__ import annotations

import base64
import inspect
import json
import os
from typing import Any, AsyncGenerator, Callable, Generator, Sequence

from looplet.backend_contract import (
    TerminalLLMError,
    _record_response_capture,
    json_snapshot,
)
from looplet.backends import (
    _attach_stream_partial_state,
    _begin_request,
    _capture_response,
    _ConversationBackend,
    _resolve_image_url,
    _resolve_max_tokens,
)
from looplet.cost import extract_usage


async def _close_async_stream(stream_resp: Any) -> None:
    if stream_resp is None:
        return
    close_fn: Any = getattr(stream_resp, "aclose", None) or getattr(stream_resp, "close", None)
    if callable(close_fn):
        res = close_fn()
        if inspect.isawaitable(res):
            await res


__all__ = [
    "AsyncGeminiBackend",
    "AsyncGeminiStreamingBackend",
    "GeminiBackend",
    "GeminiStreamingBackend",
]

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

_REFUSAL_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "PROHIBITED_CONTENT",
        "BLOCKLIST",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "MODEL_ARMOR",
    }
)
_TOOL_ERROR_FINISH_REASONS = frozenset(
    {
        "MALFORMED_FUNCTION_CALL",
        "UNEXPECTED_TOOL_CALL",
        "TOO_MANY_TOOL_CALLS",
    }
)


def _to_gemini_tools(schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Looplet/Anthropic tool schemas into Gemini FunctionDeclarations."""
    declarations: list[dict[str, Any]] = []
    for schema in schemas:
        declarations.append(
            {
                "name": schema["name"],
                "description": schema.get("description", ""),
                "parameters_json_schema": schema.get(
                    "input_schema", {"type": "object", "properties": {}}
                ),
            }
        )
    return [{"function_declarations": declarations}] if declarations else []


def _to_gemini_image_part(block: dict[str, Any]) -> dict[str, Any]:
    url = _resolve_image_url(block)
    if url.startswith("data:") and ";base64," in url:
        header, b64_data = url.split(";base64,", 1)
        mime = header[5:] or "image/png"
        try:
            raw_bytes = base64.b64decode(b64_data)
        except Exception:  # noqa: BLE001
            raw_bytes = b64_data.encode("utf-8")
        return {"inline_data": {"mime_type": mime, "data": raw_bytes}}
    part: dict[str, Any] = {"file_data": {"file_uri": url}}
    mime_type = block.get("mime_type")
    if isinstance(mime_type, str) and mime_type:
        part["file_data"]["mime_type"] = mime_type
    return part


def _gemini_user_parts(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"text": content}]
    if isinstance(content, list):
        parts: list[dict[str, Any]] = []
        for block in content:
            kind = block.get("kind") or block.get("type")
            data = block.get("data", block)
            if kind == "text":
                parts.append({"text": str(data.get("text", ""))})
            elif kind == "image":
                parts.append(_to_gemini_image_part(data))
            else:
                raise TerminalLLMError(
                    f"Unsupported Gemini user block kind: {kind!r}",
                    termination_reason="unsupported_context",
                )
        return parts or [{"text": ""}]
    return [{"text": str(content)}]


def _append_gemini_turn(
    contents: list[dict[str, Any]], role: str, parts: list[dict[str, Any]]
) -> None:
    if contents and contents[-1]["role"] == role:
        contents[-1]["parts"].extend(parts)
    else:
        contents.append({"role": role, "parts": list(parts)})


def _gemini_conversation_contents(
    snapshot: dict[str, Any] | None,
    prompt: str,
) -> list[dict[str, Any]]:
    """Translate a detached Looplet conversation snapshot into Gemini ``contents``."""
    from looplet.result_projection import model_result_payload

    if snapshot is None:
        return [{"role": "user", "parts": [{"text": prompt}]}]

    contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": snapshot["prompt"]}]}]
    pending: dict[str, str] = {}
    raw_msgs = (snapshot.get("conversation") or {}).get("messages", [])

    for message in raw_msgs:
        role = message.get("role", "user")
        content = message.get("content", "")
        metadata = message.get("metadata", {}) or {}
        result = message.get("tool_result")
        if result is not None:
            call_id = result.get("call_id") or metadata.get("tool_call_id")
            tool_name = str(result.get("tool") or "")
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
            if isinstance(call_id, str) and call_id in pending:
                resolved_name = pending.pop(call_id) or tool_name
                _append_gemini_turn(
                    contents,
                    "user",
                    [{"function_response": {"name": resolved_name, "response": payload}}],
                )
            else:
                if pending:
                    raise TerminalLLMError(
                        "Unpaired provider tool result", termination_reason="unsupported_context"
                    )
                _append_gemini_turn(
                    contents,
                    "user",
                    [
                        {
                            "text": f"[TOOL RESULT {tool_name}] {json.dumps(payload, ensure_ascii=False)}"
                        }
                    ],
                )
            continue

        if metadata.get("kind") == "compaction_boundary" or role == "system":
            _append_gemini_turn(
                contents,
                "user",
                [{"text": f"[PRIOR CONTEXT, NOT VERIFIED FACTS] {content}"}],
            )
            continue

        if role != "user" and metadata.get("origin") not in {"model", "host"}:
            continue

        if role == "user":
            _append_gemini_turn(contents, "user", _gemini_user_parts(content))
            continue

        if isinstance(content, str):
            if content:
                _append_gemini_turn(contents, "model", [{"text": content}])
            continue

        model_parts: list[dict[str, Any]] = []
        for block in content:
            btype = block.get("kind") or block.get("type")
            data = block.get("data", block)
            if btype == "text" and data.get("text"):
                model_parts.append({"text": str(data["text"])})
            elif btype == "tool_use":
                identifier = data.get("id")
                name = str(data.get("name", ""))
                if not isinstance(identifier, str) or not identifier or identifier in pending:
                    raise TerminalLLMError(
                        "Invalid provider tool identifier", termination_reason="unsupported_context"
                    )
                pending[identifier] = name
                raw_input = data.get("input", {})
                args = dict(raw_input) if isinstance(raw_input, dict) else {"value": raw_input}
                model_parts.append({"function_call": {"name": name, "args": args}})
            elif btype == "reasoning":
                continue
            else:
                raise TerminalLLMError(
                    "Provider content cannot be replayed by this adapter",
                    termination_reason="unsupported_context",
                )
        if model_parts:
            _append_gemini_turn(contents, "model", model_parts)

    if pending:
        raise TerminalLLMError(
            "Provider tool calls lack results", termination_reason="unsupported_context"
        )

    turn_update = snapshot.get("turn_update")
    if isinstance(turn_update, str) and turn_update:
        _append_gemini_turn(contents, "user", [{"text": turn_update}])
    return contents


def _normalize_gemini_finish_reason(raw_reason: Any, *, has_tool_use: bool = False) -> str | None:
    if raw_reason is None:
        return "tool_use" if has_tool_use else None
    val = getattr(raw_reason, "value", getattr(raw_reason, "name", raw_reason))
    name = str(val).rsplit(".", 1)[-1].upper()
    if name in {"", "NONE", "FINISH_REASON_UNSPECIFIED"}:
        return "tool_use" if has_tool_use else None
    if name == "STOP":
        return "tool_use" if has_tool_use else "stop"
    if name == "MAX_TOKENS":
        return "max_tokens"
    if name in _REFUSAL_FINISH_REASONS:
        return "refusal"
    if name in _TOOL_ERROR_FINISH_REASONS:
        return "tool_error"
    return name.lower()


def _extract_gemini_finish_reason(response: Any) -> Any:
    candidates = getattr(response, "candidates", None)
    if candidates is None and isinstance(response, dict):
        candidates = response.get("candidates")
    if candidates:
        first = candidates[0]
        return (
            first.get("finish_reason")
            if isinstance(first, dict)
            else getattr(first, "finish_reason", None)
        )
    return None


def _gemini_response_to_blocks(response: Any, *, call_offset: int = 0) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    candidates = getattr(response, "candidates", None)
    if candidates is None and isinstance(response, dict):
        candidates = response.get("candidates")
    call_idx = call_offset

    if candidates:
        first = candidates[0]
        content = (
            first.get("content") if isinstance(first, dict) else getattr(first, "content", None)
        )
        parts = (
            content.get("parts") if isinstance(content, dict) else getattr(content, "parts", None)
        ) or []
        for part in parts:
            is_thought = (
                part.get("thought") if isinstance(part, dict) else getattr(part, "thought", False)
            )
            text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
            if isinstance(text, str) and text:
                if is_thought:
                    blocks.append({"type": "reasoning", "text": text})
                else:
                    blocks.append({"type": "text", "text": text})
            fc = (
                part.get("function_call")
                if isinstance(part, dict)
                else getattr(part, "function_call", None)
            )
            if fc is not None:
                fc_id = (
                    fc.get("id") if isinstance(fc, dict) else getattr(fc, "id", None)
                ) or f"gemini_call_{call_idx}"
                fc_name = (
                    fc.get("name") if isinstance(fc, dict) else getattr(fc, "name", "")
                ) or ""
                fc_args = fc.get("args") if isinstance(fc, dict) else getattr(fc, "args", None)
                args_dict = dict(fc_args) if isinstance(fc_args, dict) else {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(fc_id),
                        "name": str(fc_name),
                        "input": args_dict,
                    }
                )
                call_idx += 1
        if blocks:
            return blocks

    text = getattr(response, "text", None)
    if isinstance(text, str) and text:
        blocks.append({"type": "text", "text": text})
    fcs = getattr(response, "function_calls", None) or []
    for fc in fcs:
        fc_id = (
            fc.get("id") if isinstance(fc, dict) else getattr(fc, "id", None)
        ) or f"gemini_call_{call_idx}"
        fc_name = (fc.get("name") if isinstance(fc, dict) else getattr(fc, "name", "")) or ""
        fc_args = fc.get("args") if isinstance(fc, dict) else getattr(fc, "args", None)
        blocks.append(
            {
                "type": "tool_use",
                "id": str(fc_id),
                "name": str(fc_name),
                "input": dict(fc_args) if isinstance(fc_args, dict) else {},
            }
        )
        call_idx += 1
    return blocks


def _gemini_response_text(response: Any) -> str:
    blocks = _gemini_response_to_blocks(response)
    return "".join(b["text"] for b in blocks if b.get("type") == "text")


class _GeminiToolStreamAssembler:
    """Sans-I/O chunk accumulator shared by sync and async Gemini tool streams."""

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
        self._tool_blocks: list[dict[str, Any]] = []
        self._chunk_index = 0
        self.last_chunk: Any = None
        self.usage_chunk: Any = None
        self.finish_reason: Any = None

    def feed(self, chunk: Any) -> None:
        self.last_chunk = chunk
        if getattr(chunk, "usage_metadata", None) is not None or (
            isinstance(chunk, dict) and chunk.get("usage_metadata") is not None
        ):
            self.usage_chunk = chunk
        fr = _extract_gemini_finish_reason(chunk)
        if fr is not None:
            self.finish_reason = fr
        for block in _gemini_response_to_blocks(chunk, call_offset=len(self._tool_blocks)):
            btype = block.get("type")
            if btype == "reasoning":
                self._reasoning_parts.append(block["text"])
            elif btype == "text":
                text = block["text"]
                if text:
                    self._text_parts.append(text)
                    if self._on_chunk is not None:
                        self._on_chunk(text, self._chunk_index)
                    self._chunk_index += 1
            elif btype == "tool_use":
                idx = len(self._tool_blocks)
                self._tool_blocks.append(block)
                if self._on_tool_call is not None:
                    self._on_tool_call({**block, "index": idx})

    def snapshot_blocks(self) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        if self._reasoning_parts:
            blocks.append({"type": "reasoning", "text": "".join(self._reasoning_parts)})
        if self._text_parts:
            blocks.append({"type": "text", "text": "".join(self._text_parts)})
        blocks.extend(self._tool_blocks)
        return blocks

    def finish(self) -> tuple[list[dict[str, Any]], Any, Any]:
        captured = self.usage_chunk if self.usage_chunk is not None else self.last_chunk
        return self.snapshot_blocks(), self.finish_reason, captured


def _build_gemini_client(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    vertexai: bool | None = None,
    project: str | None = None,
    location: str | None = None,
    http_options: dict[str, Any] | None = None,
) -> Any:
    from google import genai  # noqa: PLC0415

    client_kwargs: dict[str, Any] = {}
    if api_key is not None:
        client_kwargs["api_key"] = api_key
    if vertexai is not None:
        client_kwargs["vertexai"] = vertexai
    if project is not None:
        client_kwargs["project"] = project
    if location is not None:
        client_kwargs["location"] = location
    opts = dict(http_options or {})
    if base_url is not None:
        opts.setdefault("base_url", base_url)
    if opts:
        client_kwargs["http_options"] = opts
    return genai.Client(**client_kwargs)


class _GeminiBase(_ConversationBackend):
    """Shared translation, request options, and capture logic for Gemini adapters."""

    _provider = "gemini"
    _native_blocks = True
    stream_in_loop = False

    def __init__(
        self,
        client: Any = None,
        *,
        model: str = DEFAULT_GEMINI_MODEL,
        default_max_tokens: int | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        vertexai: bool | None = None,
        project: str | None = None,
        location: str | None = None,
        http_options: dict[str, Any] | None = None,
        request_options: dict[str, Any] | None = None,
    ) -> None:
        self.configure_request_options(request_options)
        if client is None:
            client = _build_gemini_client(
                api_key=api_key,
                base_url=base_url,
                vertexai=vertexai,
                project=project,
                location=location,
                http_options=http_options,
            )
        self._client = client
        self._model = model
        self._default_max_tokens = default_max_tokens
        self.last_usage: dict[str, int] = {}

    @property
    def supported_request_options(self) -> frozenset[str]:
        return frozenset(
            {
                "top_p",
                "top_k",
                "seed",
                "thinking_config",
                "response_mime_type",
                "response_schema",
                "cached_content",
            }
        )

    def configure_request_options(self, options: dict[str, Any] | None) -> None:
        if options is None:
            options = {}
        if not isinstance(options, dict):
            raise ValueError("request_options must be an object")
        if any(not isinstance(name, str) for name in options):
            raise ValueError("request_options must use string field names")
        unsupported = set(options) - self.supported_request_options
        if unsupported:
            raise ValueError(f"Unsupported gemini request options: {sorted(unsupported)}")
        try:
            detached = json.loads(json.dumps(options, allow_nan=False))
        except (TypeError, ValueError) as error:
            raise ValueError("request_options must contain finite JSON values") from error
        if detached != options:
            raise ValueError("request_options must contain lossless JSON values")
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
        for name in ("thinking_config", "response_schema"):
            if name in detached and not isinstance(detached[name], dict):
                raise ValueError(f"{name} must be an object")
        for name in ("response_mime_type", "cached_content"):
            if name in detached and (
                not isinstance(detached[name], str) or not detached[name].strip()
            ):
                raise ValueError(f"{name} must be a nonempty string")
        self._request_options = detached
        self._applied_request_options = None

    def _build_gemini_call(
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]] | None,
        max_tokens: int | None,
        system_prompt: str,
        temperature: float | None,
        images: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        snapshot = getattr(self, "_conversation_input", None)
        contents = _gemini_conversation_contents(snapshot, prompt)
        if images:
            _append_gemini_turn(
                contents,
                "user",
                [_to_gemini_image_part({"url": img}) for img in images],
            )
        config: dict[str, Any] = {}
        if system_prompt:
            config["system_instruction"] = system_prompt
        if temperature is not None:
            config["temperature"] = temperature
        _mt = _resolve_max_tokens(max_tokens, self._default_max_tokens)
        if _mt is not None:
            config["max_output_tokens"] = _mt
        if tools is not None:
            gemini_tools = _to_gemini_tools(tools)
            if gemini_tools:
                config["tools"] = gemini_tools

        request_record: dict[str, Any] = {
            "model": self._model,
            "contents": contents,
            "config": config,
        }
        options = json_snapshot(getattr(self, "_request_options", {}))
        if options:
            config.update(options)
        _begin_request(self, request_record)
        # Re-apply config options onto config dict if _begin_request merged anything at top-level.
        for key in list(request_record):
            if key not in {"model", "contents", "config"}:
                config[key] = request_record.pop(key)
        return {"model": self._model, "contents": contents, "config": config}

    def _capture_gemini_response(
        self,
        response: Any,
        *,
        has_tool_use: bool = False,
        explicit_finish_reason: Any = None,
    ) -> None:
        _capture_response(self, response)
        model_ver = getattr(response, "model_version", None)
        if isinstance(model_ver, str) and model_ver:
            self.last_model = model_ver
        raw_fr = (
            explicit_finish_reason
            if explicit_finish_reason is not None
            else _extract_gemini_finish_reason(response)
        )
        stop_reason = _normalize_gemini_finish_reason(raw_fr, has_tool_use=has_tool_use)
        self.last_stop_reason = stop_reason
        usage = extract_usage(response)
        self.last_usage = usage
        _record_response_capture(self.last_response, stop_reason, usage)


class GeminiBackend(_GeminiBase):
    """Sync LLM backend for Google GenAI (Gemini) via ``google-genai``."""

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        default_max_tokens: int | None = None,
    ) -> "GeminiBackend":
        """Build a :class:`GeminiBackend` from ``GEMINI_API_KEY`` or ``GOOGLE_API_KEY``."""
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GeminiBackend.from_env(): set GEMINI_API_KEY or GOOGLE_API_KEY in the environment."
            )
        return cls(
            api_key=api_key,
            model=model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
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
        del cache_breakpoints
        call_kwargs = self._build_gemini_call(
            prompt,
            tools=None,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        response = self._request_client().models.generate_content(**call_kwargs)
        self._capture_gemini_response(response, has_tool_use=False)
        return _gemini_response_text(response)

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
        if getattr(self, "stream_in_loop", False) and (
            on_chunk is not None or on_tool_call is not None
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
        del cache_breakpoints
        call_kwargs = self._build_gemini_call(
            prompt,
            tools=tools,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        response = self._request_client().models.generate_content(**call_kwargs)
        blocks = _gemini_response_to_blocks(response)
        self._capture_gemini_response(
            response,
            has_tool_use=any(b.get("type") == "tool_use" for b in blocks),
        )
        return blocks

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int | None = None,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
        cache_breakpoints: list[Any] | None = None,
    ) -> Generator[str, None, None]:
        """Yield text chunks synchronously from ``models.generate_content_stream``."""
        del cache_breakpoints
        call_kwargs = self._build_gemini_call(
            prompt,
            tools=None,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        stream_resp = self._request_client().models.generate_content_stream(**call_kwargs)
        last_chunk: Any = None
        usage_chunk: Any = None
        finish_reason: Any = None
        try:
            for chunk in stream_resp:
                last_chunk = chunk
                if getattr(chunk, "usage_metadata", None) is not None or (
                    isinstance(chunk, dict) and chunk.get("usage_metadata") is not None
                ):
                    usage_chunk = chunk
                fr = _extract_gemini_finish_reason(chunk)
                if fr is not None:
                    finish_reason = fr
                text = _gemini_response_text(chunk)
                if text:
                    yield text
            captured = usage_chunk if usage_chunk is not None else last_chunk
            if captured is not None:
                self._capture_gemini_response(
                    captured, has_tool_use=False, explicit_finish_reason=finish_reason
                )
        finally:
            close = getattr(stream_resp, "close", None)
            if callable(close):
                close()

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
        """Stream text deltas and function calls synchronously."""
        del cache_breakpoints
        call_kwargs = self._build_gemini_call(
            prompt,
            tools=tools,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        stream_resp = self._request_client().models.generate_content_stream(**call_kwargs)
        assembler = _GeminiToolStreamAssembler(on_chunk=on_chunk, on_tool_call=on_tool_call)
        try:
            for chunk in stream_resp:
                assembler.feed(chunk)
        except BaseException as exc:
            pblocks = assembler.snapshot_blocks()
            if assembler.last_chunk is not None:
                _capture_response(self, assembler.last_chunk)
            if pblocks:
                self.last_stop_reason = "stream_error"
                _record_response_capture(self.last_response, "stream_error", self.last_usage)
            _attach_stream_partial_state(exc, pblocks, assembler.last_chunk)
            raise
        finally:
            close = getattr(stream_resp, "close", None)
            if callable(close):
                close()
        blocks, finish_reason, captured = assembler.finish()
        if captured is not None:
            self._capture_gemini_response(
                captured,
                has_tool_use=any(b.get("type") == "tool_use" for b in blocks),
                explicit_finish_reason=finish_reason,
            )
        return blocks


class GeminiStreamingBackend(GeminiBackend):
    """Sync Gemini backend with token/tool streaming enabled in the loop."""

    stream_in_loop = True


class AsyncGeminiBackend(_GeminiBase):
    """Async LLM backend for Google GenAI (Gemini) via ``client.aio``."""

    async def close(self) -> Any:
        aio = getattr(getattr(self, "_client", None), "aio", None)
        aclose = getattr(aio, "aclose", None)
        if callable(aclose):
            res = aclose()
            if inspect.isawaitable(res):
                await res
        close_fn = getattr(getattr(self, "_client", None), "close", None)
        if callable(close_fn):
            res = close_fn()
            if inspect.isawaitable(res):
                await res

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        default_max_tokens: int | None = None,
    ) -> "AsyncGeminiBackend":
        """Async sibling of :meth:`GeminiBackend.from_env`."""
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "AsyncGeminiBackend.from_env(): set GEMINI_API_KEY or GOOGLE_API_KEY in the environment."
            )
        return cls(
            api_key=api_key,
            model=model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
            default_max_tokens=default_max_tokens,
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
        del cache_breakpoints
        call_kwargs = self._build_gemini_call(
            prompt,
            tools=None,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        response = await self._request_client().aio.models.generate_content(**call_kwargs)
        self._capture_gemini_response(response, has_tool_use=False)
        return _gemini_response_text(response)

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
        if getattr(self, "stream_in_loop", False) and (
            on_chunk is not None or on_tool_call is not None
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
        del cache_breakpoints
        call_kwargs = self._build_gemini_call(
            prompt,
            tools=tools,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        response = await self._request_client().aio.models.generate_content(**call_kwargs)
        blocks = _gemini_response_to_blocks(response)
        self._capture_gemini_response(
            response,
            has_tool_use=any(b.get("type") == "tool_use" for b in blocks),
        )
        return blocks

    async def stream(
        self,
        prompt: str,
        *,
        max_tokens: int | None = None,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
        cache_breakpoints: list[Any] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Yield text chunks asynchronously from ``client.aio.models.generate_content_stream``."""
        del cache_breakpoints
        call_kwargs = self._build_gemini_call(
            prompt,
            tools=None,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        stream_resp = await self._request_client().aio.models.generate_content_stream(**call_kwargs)
        last_chunk: Any = None
        usage_chunk: Any = None
        finish_reason: Any = None
        try:
            async for chunk in stream_resp:
                last_chunk = chunk
                if getattr(chunk, "usage_metadata", None) is not None or (
                    isinstance(chunk, dict) and chunk.get("usage_metadata") is not None
                ):
                    usage_chunk = chunk
                fr = _extract_gemini_finish_reason(chunk)
                if fr is not None:
                    finish_reason = fr
                text = _gemini_response_text(chunk)
                if text:
                    yield text
            captured = usage_chunk if usage_chunk is not None else last_chunk
            if captured is not None:
                self._capture_gemini_response(
                    captured, has_tool_use=False, explicit_finish_reason=finish_reason
                )
        finally:
            await _close_async_stream(stream_resp)

    async def stream_with_tools(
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
        """Stream text deltas and function calls asynchronously."""
        del cache_breakpoints
        call_kwargs = self._build_gemini_call(
            prompt,
            tools=tools,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        stream_resp = await self._request_client().aio.models.generate_content_stream(**call_kwargs)
        assembler = _GeminiToolStreamAssembler(on_chunk=on_chunk, on_tool_call=on_tool_call)
        try:
            async for chunk in stream_resp:
                assembler.feed(chunk)
        except BaseException as exc:
            pblocks = assembler.snapshot_blocks()
            if assembler.last_chunk is not None:
                _capture_response(self, assembler.last_chunk)
            if pblocks:
                self.last_stop_reason = "stream_error"
                _record_response_capture(self.last_response, "stream_error", self.last_usage)
            _attach_stream_partial_state(exc, pblocks, assembler.last_chunk)
            raise
        finally:
            await _close_async_stream(stream_resp)
        blocks, finish_reason, captured = assembler.finish()
        if captured is not None:
            self._capture_gemini_response(
                captured,
                has_tool_use=any(b.get("type") == "tool_use" for b in blocks),
                explicit_finish_reason=finish_reason,
            )
        return blocks


class AsyncGeminiStreamingBackend(AsyncGeminiBackend):
    """Async Gemini backend with token/tool streaming enabled in the loop."""

    stream_in_loop = True
