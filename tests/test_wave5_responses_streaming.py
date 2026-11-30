"""Wave 5 tests & dogfooding for OpenAI Responses API streaming."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from looplet import (
    AsyncOpenAIResponsesBackend,
    DefaultState,
    LoopConfig,
    OpenAIResponsesBackend,
    ProvenanceSink,
    RunResult,
    async_composable_loop,
    composable_loop,
    load_model_attempts,
    tool,
    tools_from,
)
from looplet.streaming import CallbackEmitter, LLMChunkEvent, StreamingHook


def _sse_payload(events: list[dict[str, Any]]) -> bytes:
    lines: list[str] = []
    for event in events:
        etype = event["type"]
        lines.append(f"event: {etype}\n")
        lines.append(f"data: {json.dumps(event)}\n\n")
    return "".join(lines).encode("utf-8")


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_responses_text_stream_updates_cursor_usage_and_closes_stream(
    asynchronous: bool,
) -> None:
    httpx = pytest.importorskip("httpx")
    sdk = pytest.importorskip("openai")
    requests: list[dict[str, Any]] = []

    def handle(request: Any) -> Any:
        body = json.loads(request.content)
        requests.append(body)
        turn = len(requests)
        resp_id = f"resp_text_{turn}"
        text_a = "Hello " if turn == 1 else "Again "
        text_b = "world" if turn == 1 else "!"
        events = [
            {
                "type": "response.output_text.delta",
                "sequence_number": 0,
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": text_a,
                "logprobs": [],
            },
            {
                "type": "response.output_text.delta",
                "sequence_number": 1,
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": text_b,
                "logprobs": [],
            },
            {
                "type": "response.completed",
                "sequence_number": 2,
                "response": {
                    "id": resp_id,
                    "object": "response",
                    "created_at": 0,
                    "model": "gpt-4o",
                    "status": "completed",
                    "output": [
                        {
                            "id": "msg_1",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": text_a + text_b,
                                    "annotations": [],
                                }
                            ],
                        }
                    ],
                    "parallel_tool_calls": True,
                    "tool_choice": "auto",
                    "tools": [],
                    "usage": {
                        "input_tokens": 100,
                        "input_tokens_details": {"cached_tokens": 40},
                        "output_tokens": 12,
                        "output_tokens_details": {"reasoning_tokens": 0},
                        "total_tokens": 112,
                    },
                },
            },
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=httpx.ByteStream(_sse_payload(events)),
        )

    transport = httpx.MockTransport(handle)
    http_client = (
        httpx.AsyncClient(transport=transport, trust_env=False)
        if asynchronous
        else httpx.Client(transport=transport, trust_env=False)
    )
    client_cls = sdk.AsyncOpenAI if asynchronous else sdk.OpenAI
    client = client_cls(api_key="offline-fixture", max_retries=0, http_client=http_client)
    backend_cls = AsyncOpenAIResponsesBackend if asynchronous else OpenAIResponsesBackend
    backend = backend_cls(client, model="gpt-4o")

    try:
        if asynchronous:
            chunks1 = [c async for c in backend.stream("Hi")]
        else:
            chunks1 = list(backend.stream("Hi"))
        assert chunks1 == ["Hello ", "world"]
        assert backend.previous_response_id == "resp_text_1"
        assert backend.last_stop_reason == "stop"
        assert backend.last_usage == {"input": 60, "output": 12, "cache_read": 40, "cache_write": 0}

        backend.set_conversation_input(
            {
                "prompt": "Hi",
                "conversation": {
                    "messages": [
                        {
                            "role": "assistant",
                            "content": "Hello world",
                            "metadata": {"origin": "model"},
                        },
                        {"role": "user", "content": "Next"},
                    ]
                },
            }
        )
        if asynchronous:
            chunks2 = [c async for c in backend.stream("Hi")]
        else:
            chunks2 = list(backend.stream("Hi"))
        assert chunks2 == ["Again ", "!"]
        assert requests[1]["previous_response_id"] == "resp_text_1"
        assert requests[1]["input"] == [{"type": "message", "role": "user", "content": "Next"}]
        assert backend.previous_response_id == "resp_text_2"
    finally:
        if asynchronous:
            await client.close()
        else:
            client.close()


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_responses_stream_with_tools_recovers_404_before_emit_but_not_after(
    asynchronous: bool,
) -> None:
    calls: list[dict[str, Any]] = []
    scenario = "before_emit"

    def make_sync_stream(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if len(calls) == 1:
            if scenario == "before_emit":
                raise RuntimeError("Error code: 404 - unknown previous_response_id: resp_stale")

            def _after_emit() -> Any:
                yield {"type": "response.output_text.delta", "delta": "partial"}
                raise RuntimeError("Error code: 404 - unknown previous_response_id: resp_stale")

            return _after_emit()

        def _ok() -> Any:
            yield {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "call_id": "call_ok",
                    "name": "done",
                    "arguments": '{"summary":"recovered"}',
                },
            }
            yield {
                "type": "response.completed",
                "response": {
                    "id": "resp_recovered",
                    "status": "completed",
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "call_ok",
                            "name": "done",
                            "arguments": '{"summary":"recovered"}',
                        }
                    ],
                },
            }

        return _ok()

    async def make_async_stream(**kwargs: Any) -> Any:
        sync_res = make_sync_stream(**kwargs)

        async def _agen() -> Any:
            for item in sync_res:
                yield item

        return _agen()

    client = SimpleNamespace(
        responses=SimpleNamespace(create=make_async_stream if asynchronous else make_sync_stream)
    )
    backend_cls = AsyncOpenAIResponsesBackend if asynchronous else OpenAIResponsesBackend
    backend = backend_cls(client, model="gpt-4o")
    # Seed a stale cursor so the next call sends previous_response_id.
    backend._commit_responses_cursor(
        [{"type": "message", "role": "user", "content": "Goal"}],
        "resp_stale",
        text="old",
    )
    backend.set_conversation_input(
        {
            "prompt": "Goal",
            "conversation": {
                "messages": [
                    {"role": "assistant", "content": "old", "metadata": {"origin": "model"}},
                    {"role": "user", "content": "retry"},
                ]
            },
        }
    )

    tools = [{"name": "done", "description": "d", "input_schema": {"type": "object"}}]
    if asynchronous:
        blocks = await backend.stream_with_tools("Goal", tools=tools, on_chunk=lambda *_: None)
    else:
        blocks = backend.stream_with_tools("Goal", tools=tools, on_chunk=lambda *_: None)

    assert len(calls) == 2
    assert "previous_response_id" in calls[0]
    assert "previous_response_id" not in calls[1]
    assert blocks == [
        {"type": "tool_use", "id": "call_ok", "name": "done", "input": {"summary": "recovered"}}
    ]
    assert backend.previous_response_id == "resp_recovered"

    # Now verify it does NOT retry if chunks were already emitted before 404.
    calls.clear()
    scenario = "after_emit"
    backend._commit_responses_cursor(
        [{"type": "message", "role": "user", "content": "Goal"}],
        "resp_stale_2",
        text="old",
    )
    with pytest.raises(RuntimeError, match="unknown previous_response_id"):
        if asynchronous:
            await backend.stream_with_tools("Goal", tools=tools, on_chunk=lambda *_: None)
        else:
            backend.stream_with_tools("Goal", tools=tools, on_chunk=lambda *_: None)
    assert len(calls) == 1


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_responses_mid_stream_sse_drop_preserves_partial_blocks_in_provenance(
    tmp_path: Path, asynchronous: bool
) -> None:
    def broken_sync_events(**kwargs: Any) -> Any:
        assert kwargs["stream"] is True

        def _gen() -> Any:
            yield {"type": "response.output_text.delta", "delta": "Checking "}
            yield {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "read_file",
                },
            }
            yield {
                "type": "response.function_call_arguments.delta",
                "output_index": 0,
                "item_id": "fc_1",
                "delta": '{"path":"a.py"}',
            }
            yield {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "read_file",
                    "arguments": '{"path":"a.py"}',
                },
            }
            yield {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {
                    "type": "function_call",
                    "id": "fc_2",
                    "call_id": "call_2",
                    "name": "write_file",
                },
            }
            yield {
                "type": "response.function_call_arguments.delta",
                "output_index": 1,
                "item_id": "fc_2",
                "delta": '{"path":"b.',
            }
            raise ConnectionResetError("Responses SSE dropped mid-call")

        return _gen()

    async def broken_async_events(**kwargs: Any) -> Any:
        sync_gen = broken_sync_events(**kwargs)

        async def _agen() -> Any:
            for item in sync_gen:
                yield item

        return _agen()

    client = SimpleNamespace(
        responses=SimpleNamespace(
            create=broken_async_events if asynchronous else broken_sync_events
        )
    )
    trace_dir = tmp_path / ("resp_sse_async" if asynchronous else "resp_sse_sync")
    sink = ProvenanceSink(dir=trace_dir)
    raw = (AsyncOpenAIResponsesBackend if asynchronous else OpenAIResponsesBackend)(
        client, model="gpt-4o"
    )
    rec = sink.wrap_llm(raw)
    chunks: list[str] = []
    tools_emitted: list[dict[str, Any]] = []
    tools = [{"name": "read_file", "description": "r", "input_schema": {"type": "object"}}]

    with pytest.raises(ConnectionResetError, match="Responses SSE dropped"):
        if asynchronous:
            await rec.generate_with_tools(
                "Edit",
                tools=tools,
                on_chunk=lambda c, _: chunks.append(c),
                on_tool_call=tools_emitted.append,
            )
        else:
            rec.generate_with_tools(
                "Edit",
                tools=tools,
                on_chunk=lambda c, _: chunks.append(c),
                on_tool_call=tools_emitted.append,
            )

    assert chunks == ["Checking "]
    assert len(tools_emitted) == 1 and tools_emitted[0]["name"] == "read_file"
    expected_partial = [
        {"type": "text", "text": "Checking "},
        {"type": "tool_use", "id": "call_1", "name": "read_file", "input": {"path": "a.py"}},
        {
            "type": "incomplete_tool_use",
            "id": "call_2",
            "name": "write_file",
            "partial_arguments": '{"path":"b.',
        },
    ]
    assert rec.calls[0].response == expected_partial
    assert rec.calls[0].capture["stop_reason"] == "stream_error"
    attempts = load_model_attempts(trace_dir)
    assert attempts[0]["outcome"]["response_complete"] is False
    assert attempts[0]["outcome"]["capture"]["response"] == expected_partial


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_responses_streaming_tool_execution_overlaps_item_by_item_with_real_sdk(
    asynchronous: bool,
) -> None:
    """Dogfood OpenAIResponsesBackend with real SDK SSE transport + streaming_tool_execution=True."""
    httpx = pytest.importorskip("httpx")
    sdk = pytest.importorskip("openai")
    tool_started = threading.Event()
    requests: list[dict[str, Any]] = []

    @tool(concurrent_safe=True, read_only=True)
    def fast_tool(x: int) -> dict[str, int]:
        tool_started.set()
        return {"val": x * 10}

    def handle(request: Any) -> Any:
        body = json.loads(request.content)
        requests.append(body)
        turn = len(requests)
        if turn == 1:
            assert body.get("stream") is True
            part1 = _sse_payload(
                [
                    {
                        "type": "response.output_text.delta",
                        "sequence_number": 0,
                        "item_id": "msg_1",
                        "output_index": 0,
                        "content_index": 0,
                        "delta": "Running...",
                        "logprobs": [],
                    },
                    {
                        "type": "response.output_item.done",
                        "sequence_number": 1,
                        "output_index": 1,
                        "item": {
                            "id": "fc_1",
                            "type": "function_call",
                            "call_id": "call_fast_1",
                            "name": "fast_tool",
                            "arguments": '{"x": 1}',
                            "status": "completed",
                        },
                    },
                ]
            )
            part2 = _sse_payload(
                [
                    {
                        "type": "response.output_item.done",
                        "sequence_number": 2,
                        "output_index": 2,
                        "item": {
                            "id": "fc_2",
                            "type": "function_call",
                            "call_id": "call_fast_2",
                            "name": "fast_tool",
                            "arguments": '{"x": 2}',
                            "status": "completed",
                        },
                    },
                    {
                        "type": "response.completed",
                        "sequence_number": 3,
                        "response": {
                            "id": "resp_loop_1",
                            "object": "response",
                            "created_at": 0,
                            "model": "gpt-4o",
                            "status": "completed",
                            "output": [
                                {
                                    "id": "msg_1",
                                    "type": "message",
                                    "role": "assistant",
                                    "status": "completed",
                                    "content": [
                                        {
                                            "type": "output_text",
                                            "text": "Running...",
                                            "annotations": [],
                                        }
                                    ],
                                },
                                {
                                    "id": "fc_1",
                                    "type": "function_call",
                                    "call_id": "call_fast_1",
                                    "name": "fast_tool",
                                    "arguments": '{"x": 1}',
                                    "status": "completed",
                                },
                                {
                                    "id": "fc_2",
                                    "type": "function_call",
                                    "call_id": "call_fast_2",
                                    "name": "fast_tool",
                                    "arguments": '{"x": 2}',
                                    "status": "completed",
                                },
                            ],
                            "parallel_tool_calls": True,
                            "tool_choice": "auto",
                            "tools": [],
                            "usage": {
                                "input_tokens": 50,
                                "output_tokens": 20,
                                "total_tokens": 70,
                            },
                        },
                    },
                ]
            )

            if asynchronous:

                class _AsyncGatedStream(httpx.AsyncByteStream):
                    async def __aiter__(self):
                        yield part1
                        for _ in range(100):
                            if tool_started.is_set():
                                break
                            await asyncio.sleep(0.01)
                        assert tool_started.is_set(), "Tool 1 must start before stream completes"
                        yield part2

                stream_obj: Any = _AsyncGatedStream()
            else:

                class _SyncGatedStream(httpx.SyncByteStream):
                    def __iter__(self):
                        yield part1
                        assert tool_started.wait(timeout=2.0), (
                            "Tool 1 must start before stream completes"
                        )
                        yield part2

                stream_obj = _SyncGatedStream()

            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=stream_obj,
            )

        assert body.get("previous_response_id") == "resp_loop_1"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=httpx.ByteStream(
                _sse_payload(
                    [
                        {
                            "type": "response.output_text.delta",
                            "sequence_number": 0,
                            "item_id": "msg_2",
                            "output_index": 0,
                            "content_index": 0,
                            "delta": "Done!",
                            "logprobs": [],
                        },
                        {
                            "type": "response.output_item.done",
                            "sequence_number": 1,
                            "output_index": 1,
                            "item": {
                                "id": "fc_done",
                                "type": "function_call",
                                "call_id": "call_done",
                                "name": "done",
                                "arguments": '{"summary":"both overlapped"}',
                                "status": "completed",
                            },
                        },
                        {
                            "type": "response.completed",
                            "sequence_number": 2,
                            "response": {
                                "id": "resp_loop_2",
                                "object": "response",
                                "created_at": 0,
                                "model": "gpt-4o",
                                "status": "completed",
                                "output": [
                                    {
                                        "id": "fc_done",
                                        "type": "function_call",
                                        "call_id": "call_done",
                                        "name": "done",
                                        "arguments": '{"summary":"both overlapped"}',
                                        "status": "completed",
                                    }
                                ],
                                "parallel_tool_calls": True,
                                "tool_choice": "auto",
                                "tools": [],
                                "usage": {
                                    "input_tokens": 60,
                                    "output_tokens": 10,
                                    "total_tokens": 70,
                                },
                            },
                        },
                    ]
                )
            ),
        )

    transport = httpx.MockTransport(handle)
    http_client = (
        httpx.AsyncClient(transport=transport, trust_env=False)
        if asynchronous
        else httpx.Client(transport=transport, trust_env=False)
    )
    client_cls = sdk.AsyncOpenAI if asynchronous else sdk.OpenAI
    client = client_cls(api_key="offline-fixture", max_retries=0, http_client=http_client)
    llm = (AsyncOpenAIResponsesBackend if asynchronous else OpenAIResponsesBackend)(
        client, model="gpt-4o"
    )
    events: list[Any] = []
    state = DefaultState(max_steps=5)
    cfg = LoopConfig(
        max_steps=5,
        concurrent_dispatch=True,
        streaming_tool_execution=True,
        disabled_defaults=("persistence", "compaction", "stagnation", "tool_budget"),
    )
    hooks = [StreamingHook(CallbackEmitter(events.append))]
    registry = tools_from([fast_tool], include_done=True)

    try:
        if asynchronous:
            steps = [
                s
                async for s in async_composable_loop(
                    llm,
                    task="Run fast_tool twice via Responses streaming",
                    tools=registry,
                    state=state,
                    hooks=hooks,
                    config=cfg,
                )
            ]
        else:
            steps = list(
                composable_loop(
                    llm,
                    task="Run fast_tool twice via Responses streaming",
                    tools=registry,
                    state=state,
                    hooks=hooks,
                    config=cfg,
                )
            )
    finally:
        if asynchronous:
            await client.close()
        else:
            client.close()

    assert [s.tool_call.tool for s in steps] == ["fast_tool", "fast_tool", "done"]
    assert [s.tool_result.data for s in steps[:2]] == [{"val": 10}, {"val": 20}]
    assert RunResult.from_state(state).completed
    chunk_events = [e for e in events if isinstance(e, LLMChunkEvent)]
    assert [e.chunk for e in chunk_events] == ["Running...", "Done!"]
    assert llm.previous_response_id == "resp_loop_2"
