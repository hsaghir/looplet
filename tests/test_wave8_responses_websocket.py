"""Wave 8 PR2 tests: Responses API WebSocket transport (sync & async)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from looplet import LoopConfig, composable_loop, tool, tools_from
from looplet.backends import AsyncOpenAIResponsesBackend, OpenAIResponsesBackend


def _make_completed_response(
    resp_id: str, text: str = "", tool_calls: list[dict[str, Any]] | None = None
) -> Any:
    output: list[Any] = []
    if text:
        output.append(
            SimpleNamespace(
                type="message",
                role="assistant",
                content=[SimpleNamespace(type="output_text", text=text)],
            )
        )
    for tc in tool_calls or []:
        output.append(
            SimpleNamespace(
                type="function_call",
                call_id=tc["id"],
                name=tc["name"],
                arguments=tc["arguments"],
            )
        )
    return SimpleNamespace(
        id=resp_id,
        model="gpt-6-luna",
        status="completed",
        output=output,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
    )


def test_sync_responses_websocket_reuses_connection_and_handles_tools_and_recovery() -> None:
    connect_count = 0
    exit_count = 0
    sent_requests: list[dict[str, Any]] = []
    turn_scripts: list[list[Any]] = [
        # Turn 1: streaming tool call ping(host="a")
        [
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "ping",
                    "arguments": '{"host": "a"}',
                },
            },
            {
                "type": "response.completed",
                "response": _make_completed_response(
                    "resp_1",
                    tool_calls=[{"id": "call_1", "name": "ping", "arguments": '{"host": "a"}'}],
                ),
            },
        ],
        # Turn 2: chains previous_response_id="resp_1" on the SAME open WebSocket!
        [
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": "call_2",
                    "name": "ping",
                    "arguments": '{"host": "b"}',
                },
            },
            {
                "type": "response.completed",
                "response": _make_completed_response(
                    "resp_2",
                    tool_calls=[{"id": "call_2", "name": "ping", "arguments": '{"host": "b"}'}],
                ),
            },
        ],
        # Turn 3a: expired previous_response_id="resp_2" error event -> closes WS & retries statelessly
        [
            {
                "type": "error",
                "error": {
                    "code": "previous_response_not_found",
                    "message": "Previous response not found",
                },
            }
        ],
        # Turn 3b: stateless retry succeeds and calls done()
        [
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": "call_3",
                    "name": "done",
                    "arguments": '{"summary": "all pinged"}',
                },
            },
            {
                "type": "response.completed",
                "response": _make_completed_response(
                    "resp_3",
                    tool_calls=[
                        {"id": "call_3", "name": "done", "arguments": '{"summary": "all pinged"}'}
                    ],
                ),
            },
        ],
    ]

    class FakeSyncWSConn:
        def __init__(self) -> None:
            self._queue: list[Any] = []
            self.response = SimpleNamespace(create=self._create)

        def _create(self, **kwargs: Any) -> None:
            assert "stream" not in kwargs, "WebSocket mode must not send HTTP stream=True"
            sent_requests.append(kwargs)
            self._queue.extend(turn_scripts.pop(0))

        def __iter__(self) -> "FakeSyncWSConn":
            return self

        def __next__(self) -> Any:
            if not self._queue:
                raise StopIteration
            return self._queue.pop(0)

    class FakeSyncWSManager:
        def __enter__(self) -> FakeSyncWSConn:
            nonlocal connect_count
            connect_count += 1
            return FakeSyncWSConn()

        def __exit__(self, *_a: Any) -> None:
            nonlocal exit_count
            exit_count += 1

    client = SimpleNamespace(
        responses=SimpleNamespace(connect=lambda: FakeSyncWSManager()), close=lambda: None
    )
    backend = OpenAIResponsesBackend(client, model="gpt-6-luna", transport="websocket")
    assert backend.transport == "websocket"

    @tool(description="Ping a host.")
    def ping(*, host: str) -> dict[str, Any]:
        return {"host": host, "ok": True}

    tools = tools_from([ping], include_done=True, done_parameters={"summary": "Summary"})
    steps = list(
        composable_loop(
            llm=backend,
            tools=tools,
            config=LoopConfig(max_steps=5),
            task={"goal": "Ping a and b then finish"},
        )
    )

    assert [s.tool_call.tool for s in steps] == ["ping", "ping", "done"]
    # Turn 1 and Turn 2 reused the SAME WebSocket connection; Turn 3a error triggered 1 reconnect.
    assert connect_count == 2
    assert exit_count == 1
    assert sent_requests[1].get("previous_response_id") == "resp_1"
    assert sent_requests[2].get("previous_response_id") == "resp_2"
    # Expired resp_2 was evicted and retry fell back cleanly without resp_2.
    assert sent_requests[3].get("previous_response_id") != "resp_2"

    # Explicit close tears down the pooled WebSocket
    backend.close()
    assert exit_count == 2


@pytest.mark.asyncio
async def test_async_responses_websocket_reuses_connection_and_closes() -> None:
    connect_count = 0
    exit_count = 0
    sent_requests: list[dict[str, Any]] = []
    turn_scripts: list[list[Any]] = [
        [
            {"type": "response.output_text.delta", "delta": "Async "},
            {"type": "response.output_text.delta", "delta": "OK"},
            {
                "type": "response.completed",
                "response": _make_completed_response("aresp_1", text="Async OK"),
            },
        ],
        [
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": "acall_1",
                    "name": "ping",
                    "arguments": "{}",
                },
            },
            {
                "type": "response.completed",
                "response": _make_completed_response(
                    "aresp_2", tool_calls=[{"id": "acall_1", "name": "ping", "arguments": "{}"}]
                ),
            },
        ],
    ]

    class FakeAsyncWSConn:
        def __init__(self) -> None:
            self._queue: list[Any] = []
            self.response = SimpleNamespace(create=self._create)

        async def _create(self, **kwargs: Any) -> None:
            assert "stream" not in kwargs
            sent_requests.append(kwargs)
            self._queue.extend(turn_scripts.pop(0))

        def __aiter__(self) -> "FakeAsyncWSConn":
            return self

        async def __anext__(self) -> Any:
            if not self._queue:
                raise StopAsyncIteration
            return self._queue.pop(0)

    class FakeAsyncWSManager:
        async def __aenter__(self) -> FakeAsyncWSConn:
            nonlocal connect_count
            connect_count += 1
            return FakeAsyncWSConn()

        async def __aexit__(self, *_a: Any) -> None:
            nonlocal exit_count
            exit_count += 1

    async def _close_client() -> None:
        return None

    client = SimpleNamespace(
        responses=SimpleNamespace(connect=lambda: FakeAsyncWSManager()),
        close=_close_client,
    )
    backend = AsyncOpenAIResponsesBackend(client, model="gpt-6-luna", transport="websocket")

    assert await backend.generate("Hi async") == "Async OK"
    assert connect_count == 1
    assert exit_count == 0

    emitted: list[dict[str, Any]] = []
    blocks = await backend.generate_with_tools(
        "Ping",
        tools=[
            {
                "name": "ping",
                "description": "Ping",
                "input_schema": {"type": "object", "properties": {}},
            }
        ],
        on_tool_call=emitted.append,
    )
    assert connect_count == 1
    assert exit_count == 0
    assert any(b.get("type") == "tool_use" and b.get("name") == "ping" for b in blocks)
    assert len(emitted) == 1

    await backend.aclose()
    assert exit_count == 1


def test_responses_invalid_transport_raises() -> None:
    dummy_client = SimpleNamespace(responses=SimpleNamespace())
    with pytest.raises(ValueError, match="Unsupported Responses transport"):
        OpenAIResponsesBackend(dummy_client, transport="grpc")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported Responses transport"):
        AsyncOpenAIResponsesBackend(dummy_client, transport="grpc")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_websocket_stale_eof_before_first_event_reconnects_and_async_reset_drains() -> None:
    # 1. Sync pooled WS silently closes with StopIteration after create() on Turn 2 -> reconnects!
    sync_connects = 0
    sync_scripts: list[list[Any]] = [
        [
            {"type": "response.output_text.delta", "delta": "T1"},
            {"type": "response.completed", "response": _make_completed_response("s1", text="T1")},
        ],
        [],  # Server sent ConnectionClosedOK -> StopIteration before first event on reused WS!
        [
            {"type": "response.output_text.delta", "delta": "T2"},
            {"type": "response.completed", "response": _make_completed_response("s2", text="T2")},
        ],
    ]

    class StaleSyncConn:
        def __init__(self) -> None:
            self._q: list[Any] = []
            self.response = SimpleNamespace(
                create=lambda **_kw: self._q.extend(sync_scripts.pop(0))
            )

        def __iter__(self) -> "StaleSyncConn":
            return self

        def __next__(self) -> Any:
            if not self._q:
                raise StopIteration
            return self._q.pop(0)

    class StaleSyncMgr:
        def __enter__(self) -> StaleSyncConn:
            nonlocal sync_connects
            sync_connects += 1
            return StaleSyncConn()

        def __exit__(self, *_a: Any) -> None:
            return None

    sb = OpenAIResponsesBackend(
        SimpleNamespace(
            responses=SimpleNamespace(connect=lambda: StaleSyncMgr()), close=lambda: None
        ),
        model="gpt-6-luna",
        transport="websocket",
    )
    assert sb.generate("1") == "T1"
    assert sb.generate("2") == "T2"
    assert sync_connects == 2
    sb.close()

    # 2. Async pooled WS silently hits StopAsyncIteration + reset_conversation drains on aclose().
    async_connects = 0
    async_exits = 0
    async_scripts: list[list[Any]] = [
        [
            {"type": "response.output_text.delta", "delta": "A1"},
            {"type": "response.completed", "response": _make_completed_response("a1", text="A1")},
        ],
        [],  # Stale reused socket hits StopAsyncIteration before first event!
        [
            {"type": "response.output_text.delta", "delta": "A2"},
            {"type": "response.completed", "response": _make_completed_response("a2", text="A2")},
        ],
    ]

    class StaleAsyncConn:
        def __init__(self) -> None:
            self._q: list[Any] = []
            self.response = SimpleNamespace(create=self._create)

        async def _create(self, **_kw: Any) -> None:
            self._q.extend(async_scripts.pop(0))

        def __aiter__(self) -> "StaleAsyncConn":
            return self

        async def __anext__(self) -> Any:
            if not self._q:
                raise StopAsyncIteration
            return self._q.pop(0)

    class StaleAsyncMgr:
        async def __aenter__(self) -> StaleAsyncConn:
            nonlocal async_connects
            async_connects += 1
            return StaleAsyncConn()

        async def __aexit__(self, *_a: Any) -> None:
            nonlocal async_exits
            async_exits += 1

    async def _noop_close() -> None:
        return None

    ab = AsyncOpenAIResponsesBackend(
        SimpleNamespace(
            responses=SimpleNamespace(connect=lambda: StaleAsyncMgr()), close=_noop_close
        ),
        model="gpt-6-luna",
        transport="websocket",
    )
    assert await ab.generate("1") == "A1"
    assert await ab.generate("2") == "A2"
    assert async_connects == 2
    assert async_exits == 1

    ab.reset_conversation()
    assert ab._ws_conn is None
    await ab.aclose()
    assert async_exits == 2
