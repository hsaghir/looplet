"""Sync and async OpenAI Responses API backends (HTTP/SSE and WebSocket)."""

from __future__ import annotations

import inspect
import json
import threading
import time
from copy import deepcopy
from typing import Any, AsyncGenerator, Callable, Generator, Literal, Sequence

from looplet._backend_common import (
    _attach_stream_partial_state,
    _begin_request,
    _capture_response,
    _close_async_stream,
    _ConversationBackend,
    _iter_history_entries,
    _register_pending_tool_call,
    _resolve_backends_callable,
    _resolve_image_url,
    _resolve_max_tokens,
)
from looplet._openai_chat import _finalize_streamed_tool_entry
from looplet.backend_contract import (
    TerminalLLMError,
    _record_response_capture,
    json_snapshot,
    single_model_request_active,
)


def _call_translate_responses_slice(
    messages: list[dict[str, Any]],
    items: list[dict[str, Any]],
    pending: set[str],
) -> None:
    fn = _resolve_backends_callable("_translate_responses_slice", _translate_responses_slice)
    fn(messages, items, pending)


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
    for kind, value in _iter_history_entries(messages, pending):
        if kind == "tool_result":
            call_id, _tool_name, payload = value
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(payload, ensure_ascii=False),
                }
            )
            continue
        if kind == "unpaired_tool_result":
            tool_name, payload = value
            items.append(
                {
                    "type": "message",
                    "role": "user",
                    "content": f"[TOOL RESULT {tool_name}] {json.dumps(payload, ensure_ascii=False)}",
                }
            )
            continue
        if kind == "prior_context":
            items.append({"type": "message", "role": "user", "content": value})
            continue
        role, content = value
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
                identifier = _register_pending_tool_call(pending, block.get("id"))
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
    _call_translate_responses_slice(snapshot["conversation"].get("messages", []), items, set())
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
                if ptype in {"output_text", "text", None}:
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
    status_code = getattr(exc, "status_code", None)
    text = str(exc).lower()
    return (
        "unknown previous_response_id" in text
        or "previous_response_not_found" in text
        or ("previous_response_id" in text and ("not found" in text or "404" in text))
        or ("no tool call found" in text and "output" in text)
        or (
            status_code == 500
            and (
                "internal server error" in text
                or "server error" in text
                or "error code: 500" in text
                or not text
            )
        )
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
        reasoning_effort: str | None = None,
        retry_empty_completions: int = 0,
    ) -> None:
        if transport not in {"http", "websocket"}:
            raise ValueError(f"Unsupported Responses transport: {transport!r}")
        if type(retry_empty_completions) is not int or retry_empty_completions < 0:
            raise ValueError("retry_empty_completions must be a nonnegative integer")
        self.configure_request_options(request_options)
        self._base_url = base_url
        self._api_key = api_key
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
        self._reasoning_effort = reasoning_effort
        self._retry_empty_completions = retry_empty_completions
        self._ws_lock = threading.RLock()
        self._ws_manager: Any = None
        self._ws_conn: Any = None
        self._cursor_lock = threading.RLock()
        self._previous_response_id: str | None = None
        self._synced_item_count: int = 0
        self._response_cursors: dict[str, list[dict[str, Any]]] = {}
        self._reasoning_by_call_id: dict[str, list[dict[str, Any]]] = {}
        self._reasoning_by_text: dict[str, list[dict[str, Any]]] = {}
        self._pending_tool_outputs: list[dict[str, Any]] = []
        self._direct_items: list[dict[str, Any]] = []
        self._cached_resp_prompt: str | None = None
        self._cached_resp_msgs: list[dict[str, Any]] = []
        self._cached_resp_items: list[dict[str, Any]] = []
        self.last_usage: dict[str, int] = {}
        self.last_request_attempts: list[dict[str, Any]] = []
        self.request_attempt_callback: Callable[[], None] | None = None

    @property
    def supports_stateless_text_generation(self) -> bool:
        """Isolated text helpers run statelessly without mutating native-tool cursors."""
        return True

    def set_request_attempt_callback(self, callback: Callable[[], None] | None) -> None:
        self.request_attempt_callback = callback

    def new_run_backend(self) -> "OpenAIResponsesBackend":
        """Create a fresh isolated backend sharing provider configuration and empty state."""
        clone = type(self)(
            self._client,
            model=self._model,
            default_max_tokens=self._default_max_tokens,
            base_url=self._base_url,
            api_key=self._api_key,
            tool_choice=self._tool_choice,
            use_previous_response_id=self._use_previous_response_id,
            store=self._store,
            transport=self._transport,
            request_options=deepcopy(getattr(self, "_request_options", {}) or None),
            reasoning_effort=self._reasoning_effort,
            retry_empty_completions=self._retry_empty_completions,
        )
        return clone

    def checkpoint_state(self) -> dict[str, Any]:
        """Serialize Responses chaining cursors and encrypted reasoning for durable resume."""
        with self._cursor_lock:
            return {
                "schema": "looplet.openai_responses.v1",
                "model": self._model,
                "previous_response_id": self._previous_response_id,
                "synced_item_count": self._synced_item_count,
                "response_cursors": deepcopy(self._response_cursors),
                "reasoning_by_call_id": deepcopy(self._reasoning_by_call_id),
            }

    def restore_checkpoint_state(self, state: dict[str, Any]) -> None:
        """Restore valid serialized Responses state, safely discarding malformed entries."""
        if not isinstance(state, dict):
            self.reset_conversation()
            return
        prev_id = state.get("previous_response_id")
        if prev_id is not None and (not isinstance(prev_id, str) or not prev_id):
            self.reset_conversation()
            return
        raw_cursors = state.get("response_cursors")
        valid_cursors: dict[str, list[dict[str, Any]]] = {}
        if isinstance(raw_cursors, dict):
            for rid, items in raw_cursors.items():
                if (
                    isinstance(rid, str)
                    and rid
                    and isinstance(items, list)
                    and all(
                        isinstance(it, dict) and isinstance(it.get("type"), str) for it in items
                    )
                ):
                    valid_cursors[rid] = deepcopy(items)
        raw_reasoning = state.get("reasoning_by_call_id")
        valid_reasoning: dict[str, list[dict[str, Any]]] = {}
        if isinstance(raw_reasoning, dict):
            for cid, ritems in raw_reasoning.items():
                if (
                    isinstance(cid, str)
                    and cid
                    and isinstance(ritems, list)
                    and all(isinstance(it, dict) and it.get("type") == "reasoning" for it in ritems)
                ):
                    valid_reasoning[cid] = deepcopy(ritems)
        synced = state.get("synced_item_count", 0)
        if type(synced) is not int or synced < 0:
            synced = 0
        with self._cursor_lock:
            self._clear_responses_cursor_locked()
            self._previous_response_id = prev_id
            self._synced_item_count = synced
            self._response_cursors = valid_cursors
            self._reasoning_by_call_id = valid_reasoning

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
        self._reasoning_by_call_id.clear()
        self._reasoning_by_text.clear()
        self._pending_tool_outputs.clear()
        self._direct_items.clear()
        self._cached_resp_prompt = None
        self._cached_resp_msgs = []
        self._cached_resp_items = []

    def record_tool_result(
        self,
        call_id: Any,
        data: Any,
        error: str | None = None,
        *,
        metadata: dict[str, Any] | None = None,
        result_key: str | None = None,
        warnings: list[str] | None = None,
    ) -> None:
        """Record a tool output for direct callers not using ``set_conversation_input``."""
        del metadata, result_key, warnings
        if hasattr(data, "to_full_dict") and hasattr(call_id, "call_id"):
            error = getattr(data, "error", error)
            data = getattr(data, "data", data)
            call_id = getattr(call_id, "call_id", call_id)
        cid = str(call_id or "")
        if not cid:
            return
        with self._cursor_lock:
            has_call = any(
                it.get("type") == "function_call" and it.get("call_id") == cid
                for it in self._direct_items
            )
            has_out = any(
                it.get("type") == "function_call_output" and it.get("call_id") == cid
                for it in self._direct_items
            )
            if not has_call or has_out:
                return
            payload: Any = {"error": error, "data": data} if error else data
            item = {
                "type": "function_call_output",
                "call_id": cid,
                "output": json.dumps(payload, ensure_ascii=False, default=str),
            }
            self._pending_tool_outputs.append(item)
            self._direct_items.append(item)

    def record_tool_receipt(self, call: Any, result: Any) -> None:
        """Alias forwarding a ``(ToolCall, ToolResult)`` pair to ``record_tool_result``."""
        self.record_tool_result(call, result)

    @staticmethod
    def _extract_reasoning_items(response: Any) -> list[dict[str, Any]]:
        """Serialize provider reasoning items (including encrypted_content) without warnings."""
        out: list[dict[str, Any]] = []
        for item in getattr(response, "output", None) or ():
            itype = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
            if itype != "reasoning":
                continue
            if isinstance(item, dict):
                out.append({k: v for k, v in item.items() if k != "content" and v is not None})
            elif hasattr(item, "model_dump"):
                try:
                    dumped = item.model_dump(
                        mode="json",
                        exclude_none=True,
                        exclude={"content"},
                        warnings=False,
                    )
                except TypeError:
                    dumped = item.model_dump(
                        mode="json",
                        exclude_none=True,
                        exclude={"content"},
                    )
                if isinstance(dumped, dict):
                    out.append(dumped)
        return out

    def _inject_reasoning_for_replay(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Splice retained opaque reasoning items ahead of their assistant turn on replay."""
        with self._cursor_lock:
            if not self._reasoning_by_call_id and not self._reasoning_by_text:
                return items
            by_call = dict(self._reasoning_by_call_id)
            by_text = dict(self._reasoning_by_text)
        out: list[dict[str, Any]] = []
        emitted_ids: set[str] = set()
        for item in items:
            itype = item.get("type")
            if itype == "function_call":
                cid = str(item.get("call_id") or "")
                to_insert = []
                for r_item in by_call.get(cid, ()):
                    rid = str(r_item.get("id") or "")
                    if rid and rid in emitted_ids:
                        continue
                    if rid:
                        emitted_ids.add(rid)
                    to_insert.append(deepcopy(r_item))
                if to_insert:
                    insert_at = len(out)
                    while (
                        insert_at > 0
                        and out[insert_at - 1].get("type") == "message"
                        and out[insert_at - 1].get("role") == "assistant"
                    ):
                        insert_at -= 1
                    out[insert_at:insert_at] = to_insert
            elif itype == "message" and item.get("role") == "assistant":
                content = item.get("content")
                if isinstance(content, str) and content in by_text:
                    for r_item in by_text[content]:
                        rid = str(r_item.get("id") or "")
                        if rid and rid in emitted_ids:
                            continue
                        if rid:
                            emitted_ids.add(rid)
                        out.append(deepcopy(r_item))
            out.append(item)
        return out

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
                    _call_translate_responses_slice(msgs[cached_len:], base_items, set())
                    self._cached_resp_msgs = list(msgs)
                    self._cached_resp_items = list(base_items)
            else:
                base_items = [{"type": "message", "role": "user", "content": snap_prompt}]
                _call_translate_responses_slice(msgs, base_items, set())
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
            preserved_call_reasoning = dict(self._reasoning_by_call_id)
            preserved_text_reasoning = dict(self._reasoning_by_text)
            self._clear_responses_cursor_locked()
            self._reasoning_by_call_id.update(preserved_call_reasoning)
            self._reasoning_by_text.update(preserved_text_reasoning)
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
        if snapshot is None:
            with self._cursor_lock:
                has_direct_prev = (
                    self._use_previous_response_id
                    and self._store
                    and not stateless
                    and self._previous_response_id is not None
                    and bool(self._pending_tool_outputs)
                )
                if has_direct_prev:
                    input_payload = list(self._pending_tool_outputs)
                    prev_id = self._previous_response_id
                    use_prev = True
                    persisted_prefix = list(self._direct_items)
                elif stateless and self._pending_tool_outputs and self._direct_items:
                    # Pair only answered function_calls on stateless direct replay
                    answered = {
                        it.get("call_id")
                        for it in self._direct_items
                        if it.get("type") == "function_call_output"
                    }
                    replay = [
                        it
                        for it in self._direct_items
                        if it.get("type") != "function_call" or it.get("call_id") in answered
                    ]
                    input_payload = self._inject_reasoning_for_replay(replay)
                    prev_id = None
                    use_prev = False
                    persisted_prefix = list(self._direct_items)
                else:
                    full_items = self._translate_responses_incremental(None, prompt)
                    if images:
                        full_items = [
                            {
                                "type": "message",
                                "role": "user",
                                "content": self._image_content_parts(prompt, images),
                            }
                        ]
                    input_payload = self._inject_reasoning_for_replay(full_items)
                    prev_id = None
                    use_prev = False
                    persisted_prefix = list(full_items)
        else:
            full_items = self._translate_responses_incremental(snapshot, prompt)
            has_transient_turn_update = bool(
                isinstance(snapshot, dict)
                and isinstance(snapshot.get("turn_update"), str)
                and snapshot["turn_update"]
            )
            persisted_len = len(full_items) - int(has_transient_turn_update)
            if images and persisted_len > 0:
                last_persisted = full_items[persisted_len - 1]
                target_idx = (
                    persisted_len - 1
                    if last_persisted.get("type") == "message"
                    and last_persisted.get("role") == "user"
                    else 0
                )
                full_items[target_idx] = {
                    "type": "message",
                    "role": "user",
                    "content": self._image_content_parts(prompt, images),
                }

            persisted_prefix = full_items[:persisted_len]
            prev_id = None
            synced_count = 0
            if self._use_previous_response_id and self._store and not stateless:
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
                input_payload = self._inject_reasoning_for_replay(full_items)

        kwargs: dict[str, Any] = {
            "model": self._model,
            "input": input_payload,
            "store": self._store,
        }
        if not self._reasoning_effort and temperature is not None:
            kwargs["temperature"] = temperature
        if self._reasoning_effort:
            kwargs["reasoning"] = {"effort": self._reasoning_effort}
            kwargs["include"] = ["reasoning.encrypted_content"]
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
        response: Any = None,
    ) -> None:
        if not (isinstance(resp_id, str) and resp_id and self._use_previous_response_id):
            return
        reasoning_items = self._extract_reasoning_items(response) if response is not None else []
        synced = list(persisted_prefix)
        call_ids: list[str] = []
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
                    cid = str(block.get("id", ""))
                    if cid:
                        call_ids.append(cid)
                    synced.append(
                        {
                            "type": "function_call",
                            "call_id": cid,
                            "name": block.get("name", ""),
                            "arguments": json.dumps(block.get("input", {})),
                        }
                    )
        with self._cursor_lock:
            self._previous_response_id = resp_id
            self._synced_item_count = len(synced)
            self._pending_tool_outputs.clear()
            self._direct_items = list(synced)
            if reasoning_items:
                if call_ids:
                    for cid in call_ids:
                        self._reasoning_by_call_id[cid] = reasoning_items
                else:
                    assistant_texts = [
                        it["content"]
                        for it in synced[len(persisted_prefix) :]
                        if it.get("type") == "message"
                        and it.get("role") == "assistant"
                        and isinstance(it.get("content"), str)
                        and it["content"]
                    ]
                    if assistant_texts:
                        self._reasoning_by_text[assistant_texts[-1]] = reasoning_items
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

    def _execute_responses_create(self, kwargs: dict[str, Any]) -> Any:
        self._prepare_and_begin(kwargs)
        attempt: dict[str, Any] = {
            "stateless": "previous_response_id" not in kwargs,
            "status": "started",
        }
        self.last_request_attempts.append(attempt)
        try:
            response = self._request_client().responses.create(**kwargs)
        except Exception as exc:
            attempt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        attempt.update(status="completed", response_id=getattr(response, "id", None))
        return response

    def _is_isolated_generate(self, stateless: bool) -> bool:
        if stateless:
            return True
        with self._cursor_lock:
            if getattr(self, "_conversation_input", None) is not None or self._pending_tool_outputs:
                return False
            active_cursor = (
                self._response_cursors.get(self._previous_response_id, ())
                if self._previous_response_id is not None
                else ()
            )
            unanswered: set[str] = set()
            has_anon_call = False
            for item in active_cursor:
                itype = item.get("type")
                if itype == "function_call":
                    cid = item.get("call_id")
                    if isinstance(cid, str) and cid:
                        unanswered.add(cid)
                    else:
                        has_anon_call = True
                elif itype == "function_call_output":
                    cid = item.get("call_id")
                    if isinstance(cid, str) and cid:
                        unanswered.discard(cid)
            return has_anon_call or bool(unanswered)

    @staticmethod
    def _image_content_parts(prompt: str, images: Sequence[str]) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        for img in images:
            parts.append({"type": "input_image", "image_url": img})
        return parts

    def _build_stateless_text_kwargs(
        self,
        prompt: str,
        *,
        max_tokens: int | None,
        system_prompt: str,
        temperature: float | None,
        images: Sequence[str] | None,
    ) -> dict[str, Any]:
        input_value: Any = prompt
        if images:
            input_value = [
                {
                    "type": "message",
                    "role": "user",
                    "content": self._image_content_parts(prompt, images),
                }
            ]
        kwargs: dict[str, Any] = {
            "model": self._model,
            "input": input_value,
            "store": False,
        }
        if not self._reasoning_effort and temperature is not None:
            kwargs["temperature"] = temperature
        if self._reasoning_effort:
            kwargs["reasoning"] = {"effort": self._reasoning_effort}
        if system_prompt:
            kwargs["instructions"] = system_prompt
        _mt = _resolve_max_tokens(max_tokens, self._default_max_tokens)
        if _mt is not None:
            kwargs["max_output_tokens"] = _mt
        return kwargs

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
        stateless: bool = False,
    ) -> str:
        isolated = self._is_isolated_generate(stateless)
        if self._transport == "websocket" and not isolated:
            return "".join(
                self.stream(
                    prompt,
                    max_tokens=max_tokens,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    images=images,
                )
            )
        self.last_request_attempts = []
        if isolated:
            kwargs = self._build_stateless_text_kwargs(
                prompt,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
                temperature=temperature,
                images=images,
            )
            response = self._execute_responses_create(kwargs)
            _capture_response(self, response)
            return _responses_output_text(response)
        kwargs, cursor_state = self._build_responses_kwargs(
            prompt,
            tools=None,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        try:
            response = self._execute_responses_create(kwargs)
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
                response = self._execute_responses_create(kwargs)
            else:
                raise
        _capture_response(self, response)
        text = _responses_output_text(response)
        self._commit_responses_cursor(
            cursor_state, getattr(response, "id", None), text=text, response=response
        )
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
        self._commit_responses_cursor(
            cursor_state, _event_field(final_response, "id"), text=text, response=final_response
        )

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
            cursor_state, _event_field(final_response, "id"), blocks=blocks, response=final_response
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
        self.last_request_attempts = []
        retries = self._retry_empty_completions
        for attempt_idx in range(retries + 1):
            kwargs, cursor_state = self._build_responses_kwargs(
                prompt,
                tools=tools,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
                temperature=temperature,
                images=images,
            )
            try:
                response = self._execute_responses_create(kwargs)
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
                    response = self._execute_responses_create(kwargs)
                else:
                    raise
            _capture_response(self, response)
            blocks = _responses_output_to_blocks(response)
            if (
                blocks
                or attempt_idx >= retries
                or self.last_stop_reason == "refusal"
                or single_model_request_active()
            ):
                self._commit_responses_cursor(
                    cursor_state, getattr(response, "id", None), blocks=blocks, response=response
                )
                return blocks
            time.sleep(0.5 * (attempt_idx + 1))
        return []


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
        reasoning_effort: str | None = None,
        retry_empty_completions: int = 0,
    ) -> None:
        if transport not in {"http", "websocket"}:
            raise ValueError(f"Unsupported Responses transport: {transport!r}")
        if type(retry_empty_completions) is not int or retry_empty_completions < 0:
            raise ValueError("retry_empty_completions must be a nonnegative integer")
        self.configure_request_options(request_options)
        self._base_url = base_url
        self._api_key = api_key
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
        self._reasoning_effort = reasoning_effort
        self._retry_empty_completions = retry_empty_completions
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
        self._reasoning_by_call_id: dict[str, list[dict[str, Any]]] = {}
        self._reasoning_by_text: dict[str, list[dict[str, Any]]] = {}
        self._pending_tool_outputs: list[dict[str, Any]] = []
        self._direct_items: list[dict[str, Any]] = []
        self._cached_resp_prompt: str | None = None
        self._cached_resp_msgs: list[dict[str, Any]] = []
        self._cached_resp_items: list[dict[str, Any]] = []
        self.last_usage: dict[str, int] = {}
        self.last_request_attempts: list[dict[str, Any]] = []
        self.request_attempt_callback: Callable[[], None] | None = None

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

    async def _execute_responses_create_async(self, kwargs: dict[str, Any]) -> Any:
        self._prepare_and_begin(kwargs)
        attempt: dict[str, Any] = {
            "stateless": "previous_response_id" not in kwargs,
            "status": "started",
        }
        self.last_request_attempts.append(attempt)
        try:
            response = await self._request_client().responses.create(**kwargs)
        except Exception as exc:
            attempt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        attempt.update(status="completed", response_id=getattr(response, "id", None))
        return response

    async def generate(  # type: ignore[override]
        self,
        prompt: str,
        *,
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
        images: Sequence[str] | None = None,
        stateless: bool = False,
    ) -> str:
        isolated = self._is_isolated_generate(stateless)
        if self._transport == "websocket" and not isolated:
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
        self.last_request_attempts = []
        if isolated:
            kwargs = self._build_stateless_text_kwargs(
                prompt,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
                temperature=temperature,
                images=images,
            )
            response = await self._execute_responses_create_async(kwargs)
            _capture_response(self, response)
            return _responses_output_text(response)
        kwargs, cursor_state = self._build_responses_kwargs(
            prompt,
            tools=None,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            images=images,
        )
        try:
            response = await self._execute_responses_create_async(kwargs)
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
                response = await self._execute_responses_create_async(kwargs)
            else:
                raise
        _capture_response(self, response)
        text = _responses_output_text(response)
        self._commit_responses_cursor(
            cursor_state, getattr(response, "id", None), text=text, response=response
        )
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
        self._commit_responses_cursor(
            cursor_state, _event_field(final_response, "id"), text=text, response=final_response
        )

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
            cursor_state, _event_field(final_response, "id"), blocks=blocks, response=final_response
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
        import asyncio  # noqa: PLC0415

        self.last_request_attempts = []
        retries = self._retry_empty_completions
        for attempt_idx in range(retries + 1):
            kwargs, cursor_state = self._build_responses_kwargs(
                prompt,
                tools=tools,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
                temperature=temperature,
                images=images,
            )
            try:
                response = await self._execute_responses_create_async(kwargs)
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
                    response = await self._execute_responses_create_async(kwargs)
                else:
                    raise
            _capture_response(self, response)
            blocks = _responses_output_to_blocks(response)
            if (
                blocks
                or attempt_idx >= retries
                or self.last_stop_reason == "refusal"
                or single_model_request_active()
            ):
                self._commit_responses_cursor(
                    cursor_state, getattr(response, "id", None), blocks=blocks, response=response
                )
                return blocks
            await asyncio.sleep(0.5 * (attempt_idx + 1))
        return []
