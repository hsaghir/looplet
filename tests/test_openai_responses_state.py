"""Tests for upstreamed OpenAIResponsesBackend state, reasoning replay, and retries."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from looplet._openai_responses import OpenAIResponsesBackend


class _FakeReasoningItem:
    type = "reasoning"

    def __init__(self, rid: str = "rs_1", enc: str = "opaque-enc-1") -> None:
        self.id = rid
        self.encrypted_content = enc

    def model_dump(self, **_: Any) -> dict[str, Any]:
        return {
            "type": "reasoning",
            "id": self.id,
            "summary": [],
            "encrypted_content": self.encrypted_content,
        }


def test_responses_reasoning_replay_checkpoint_and_stateless_generate() -> None:
    calls: list[dict[str, Any]] = []

    def _create(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if len(calls) == 1:
            return SimpleNamespace(
                id="resp-1",
                status="completed",
                output=[
                    _FakeReasoningItem("rs_1", "enc_payload_1"),
                    SimpleNamespace(
                        type="function_call",
                        call_id="call-1",
                        name="lookup",
                        arguments='{"q": "x"}',
                    ),
                ],
                usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
            )
        if len(calls) == 2 and kwargs.get("store") is False:
            # Isolated stateless text review must not touch parent previous_response_id
            return SimpleNamespace(
                id="resp-review",
                status="completed",
                output=[
                    SimpleNamespace(
                        type="message",
                        content=[SimpleNamespace(type="output_text", text="review ok")],
                    )
                ],
                usage=SimpleNamespace(input_tokens=4, output_tokens=2, total_tokens=6),
            )
        if kwargs.get("previous_response_id") == "resp-1":
            raise RuntimeError("Unknown previous_response_id: resp-1")
        return SimpleNamespace(
            id="resp-2",
            status="completed",
            output=[
                SimpleNamespace(
                    type="function_call",
                    call_id="call-2",
                    name="done",
                    arguments='{"answer": "42"}',
                )
            ],
            usage=SimpleNamespace(input_tokens=12, output_tokens=6, total_tokens=18),
        )

    client = SimpleNamespace(responses=SimpleNamespace(create=_create))
    attempts: list[int] = []
    backend = OpenAIResponsesBackend(
        client,
        model="gpt-6-luna",
        reasoning_effort="high",
    )
    backend.set_request_attempt_callback(lambda: attempts.append(1))
    tools = [
        {"name": "lookup", "description": "Lookup", "input_schema": {"type": "object"}},
        {"name": "done", "description": "Done", "input_schema": {"type": "object"}},
    ]

    # Turn 1: reasoning + encrypted_content requested, temperature omitted
    backend.set_conversation_input({"prompt": "Solve task", "conversation": {"messages": []}})
    blocks1 = backend.generate_with_tools("Solve task", tools=tools, temperature=0.5)
    assert blocks1[0]["name"] == "lookup"
    assert calls[0]["reasoning"] == {"effort": "high"}
    assert calls[0]["include"] == ["reasoning.encrypted_content"]
    assert "temperature" not in calls[0]
    assert backend.previous_response_id == "resp-1"

    # Isolated stateless text review does NOT clobber previous_response_id
    assert backend.supports_stateless_text_generation is True
    rev = backend.generate("Check quality", stateless=True)
    assert rev == "review ok"
    assert backend.previous_response_id == "resp-1"

    # Checkpoint round-trip into a fresh backend preserves cursors + encrypted reasoning
    saved = backend.checkpoint_state()
    restored = backend.new_run_backend()
    restored.restore_checkpoint_state(saved)
    assert restored.previous_response_id == "resp-1"

    # Turn 2: previous_response_id expires -> stateless replay injects opaque reasoning item!
    restored.set_conversation_input(
        {
            "prompt": "Solve task",
            "conversation": {
                "messages": [
                    {
                        "role": "assistant",
                        "metadata": {"origin": "model"},
                        "content": [
                            {
                                "kind": "tool_use",
                                "data": {
                                    "id": "call-1",
                                    "name": "lookup",
                                    "input": {"q": "x"},
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_result": {
                            "call_id": "call-1",
                            "tool": "lookup",
                            "data": {"val": 42},
                        },
                    },
                ]
            },
        }
    )
    blocks2 = restored.generate_with_tools("Continue", tools=tools)
    assert blocks2[0]["name"] == "done"
    replay_input = calls[-1]["input"]
    assert any(
        it.get("type") == "reasoning" and it.get("encrypted_content") == "enc_payload_1"
        for it in replay_input
    )
    assert len(restored.last_request_attempts) == 2
    assert len(attempts) == 2


def test_responses_retries_empty_completion_but_not_refusal() -> None:
    calls: list[dict[str, Any]] = []

    def _create(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if len(calls) == 1:
            return SimpleNamespace(
                id="resp-empty",
                status="completed",
                output=[_FakeReasoningItem()],
                usage=SimpleNamespace(input_tokens=5, output_tokens=5, total_tokens=10),
            )
        return SimpleNamespace(
            id="resp-ok",
            status="completed",
            output=[
                SimpleNamespace(
                    type="function_call",
                    call_id="c-ok",
                    name="done",
                    arguments='{"answer": "ok"}',
                )
            ],
            usage=SimpleNamespace(input_tokens=5, output_tokens=8, total_tokens=13),
        )

    client = SimpleNamespace(responses=SimpleNamespace(create=_create))
    backend = OpenAIResponsesBackend(client, model="gpt-6-luna", retry_empty_completions=2)
    tools = [{"name": "done", "description": "Done", "input_schema": {"type": "object"}}]
    blocks = backend.generate_with_tools("Go", tools=tools)
    assert len(calls) == 2
    assert blocks[0]["name"] == "done"

    # Malformed checkpoint safely resets rather than crashing
    backend.restore_checkpoint_state({"previous_response_id": 12345})
    assert backend.previous_response_id is None


def test_responses_post_tool_generate_with_conversation_input_not_isolated() -> None:
    """Subsequent generate() after an answered tool turn must chain, not auto-isolate."""
    calls: list[dict[str, Any]] = []

    def _create(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if len(calls) == 1:
            return SimpleNamespace(
                id="resp-tool-1",
                status="completed",
                output=[
                    SimpleNamespace(
                        type="function_call",
                        call_id="c1",
                        name="lookup",
                        arguments='{"q": "a"}',
                    )
                ],
                usage=SimpleNamespace(input_tokens=5, output_tokens=3, total_tokens=8),
            )
        return SimpleNamespace(
            id="resp-final-2",
            status="completed",
            output=[
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="output_text", text="final answer")],
                )
            ],
            usage=SimpleNamespace(input_tokens=6, output_tokens=4, total_tokens=10),
        )

    client = SimpleNamespace(responses=SimpleNamespace(create=_create))
    backend = OpenAIResponsesBackend(client, model="gpt-6-luna")
    tools = [{"name": "lookup", "description": "Lookup", "input_schema": {"type": "object"}}]

    snap1 = {"prompt": "Go", "conversation": {"messages": []}}
    backend.set_conversation_input(snap1)
    blocks = backend.generate_with_tools("Go", tools=tools)
    assert blocks[0]["name"] == "lookup"

    # Now tool result is recorded in conversation_input; follow-up generate() must chain
    snap2 = {
        "prompt": "Go",
        "conversation": {
            "messages": [
                {
                    "role": "assistant",
                    "metadata": {"origin": "model"},
                    "content": [
                        {
                            "kind": "tool_use",
                            "data": {"id": "c1", "name": "lookup", "input": {"q": "a"}},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_result": {"call_id": "c1", "tool": "lookup", "data": {"ok": True}},
                },
            ]
        },
    }
    backend.set_conversation_input(snap2)
    text = backend.generate("Go")
    assert text == "final answer"
    assert calls[1].get("previous_response_id") == "resp-tool-1"
    assert calls[1].get("store") is True
    assert backend.previous_response_id == "resp-final-2"


def test_responses_refusal_does_not_retry_and_budget_caps_empty_retry() -> None:
    from looplet.backend_contract import single_model_request

    refusal_calls: list[dict[str, Any]] = []

    def _refusal_create(**kwargs: Any) -> Any:
        refusal_calls.append(kwargs)
        return SimpleNamespace(
            id="resp-refusal",
            status="completed",
            output=[
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="refusal", refusal="Cannot comply")],
                )
            ],
            usage=SimpleNamespace(input_tokens=4, output_tokens=2, total_tokens=6),
        )

    backend = OpenAIResponsesBackend(
        SimpleNamespace(responses=SimpleNamespace(create=_refusal_create)),
        model="gpt-6-luna",
        retry_empty_completions=3,
    )
    tools = [{"name": "done", "description": "Done", "input_schema": {"type": "object"}}]
    blocks = backend.generate_with_tools("Go", tools=tools)
    assert blocks == [{"type": "refusal", "refusal": "Cannot comply"}]
    assert backend.last_stop_reason == "refusal"
    assert len(refusal_calls) == 1

    # Incomplete content_filter with empty output also sets refusal and does not retry
    filter_calls: list[dict[str, Any]] = []

    def _filter_create(**kwargs: Any) -> Any:
        filter_calls.append(kwargs)
        return SimpleNamespace(
            id="resp-filter",
            status="incomplete",
            incomplete_details={"reason": "content_filter"},
            output=[],
            usage=SimpleNamespace(input_tokens=4, output_tokens=0, total_tokens=4),
        )

    backend_filter = OpenAIResponsesBackend(
        SimpleNamespace(responses=SimpleNamespace(create=_filter_create)),
        model="gpt-6-luna",
        retry_empty_completions=3,
    )
    assert backend_filter.generate_with_tools("Go", tools=tools) == []
    assert backend_filter.last_stop_reason == "refusal"
    assert len(filter_calls) == 1

    # Under single_model_request() (SharedModelBudget admission), empty completion must not retry
    empty_calls: list[dict[str, Any]] = []

    def _empty_create(**kwargs: Any) -> Any:
        empty_calls.append(kwargs)
        return SimpleNamespace(
            id="resp-empty",
            status="completed",
            output=[_FakeReasoningItem()],
            usage=SimpleNamespace(input_tokens=4, output_tokens=2, total_tokens=6),
        )

    backend2 = OpenAIResponsesBackend(
        SimpleNamespace(responses=SimpleNamespace(create=_empty_create)),
        model="gpt-6-luna",
        retry_empty_completions=3,
    )
    with single_model_request():
        blocks2 = backend2.generate_with_tools("Go", tools=tools)
    assert blocks2 == []
    assert len(empty_calls) == 1


def test_responses_direct_record_tool_result_and_http_500_recovery() -> None:
    calls: list[dict[str, Any]] = []

    def _create(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if len(calls) == 1:
            return SimpleNamespace(
                id="resp-direct-1",
                status="completed",
                output=[
                    _FakeReasoningItem("rs_d1", "enc_direct_1"),
                    SimpleNamespace(
                        type="function_call",
                        call_id="call-d1",
                        name="lookup",
                        arguments='{"q": "1"}',
                    ),
                ],
                usage=SimpleNamespace(input_tokens=5, output_tokens=5, total_tokens=10),
            )
        if kwargs.get("previous_response_id") == "resp-direct-1":
            err = RuntimeError("Error code: 500 - Internal server error")
            err.status_code = 500  # type: ignore[attr-defined]
            raise err
        return SimpleNamespace(
            id="resp-direct-2",
            status="completed",
            output=[
                SimpleNamespace(
                    type="function_call",
                    call_id="call-d2",
                    name="done",
                    arguments='{"answer": "ok"}',
                )
            ],
            usage=SimpleNamespace(input_tokens=8, output_tokens=4, total_tokens=12),
        )

    backend = OpenAIResponsesBackend(
        SimpleNamespace(responses=SimpleNamespace(create=_create)),
        model="gpt-6-luna",
        reasoning_effort="medium",
    )
    tools = [
        {"name": "lookup", "description": "Lookup", "input_schema": {"type": "object"}},
        {"name": "done", "description": "Done", "input_schema": {"type": "object"}},
    ]
    blocks = backend.generate_with_tools("Run direct", tools=tools)
    assert blocks[0]["id"] == "call-d1"
    backend.record_tool_result("call-d1", {"found": 1})
    blocks2 = backend.generate_with_tools("Continue", tools=tools)
    assert blocks2[0]["name"] == "done"
    assert len(calls) == 3
    assert calls[1]["previous_response_id"] == "resp-direct-1"
    assert "previous_response_id" not in calls[2]
    assert any(
        it.get("type") == "reasoning" and it.get("encrypted_content") == "enc_direct_1"
        for it in calls[2]["input"]
    )


def test_responses_streaming_captures_reasoning_for_replay_and_images_in_stateless() -> None:
    calls: list[dict[str, Any]] = []

    def _create(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if kwargs.get("stream"):
            final_resp = SimpleNamespace(
                id="resp-stream-1",
                status="completed",
                output=[
                    _FakeReasoningItem("rs_s1", "enc_stream_1"),
                    SimpleNamespace(
                        type="function_call",
                        call_id="call-s1",
                        name="lookup",
                        arguments='{"q": "s"}',
                    ),
                ],
                usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
            )
            return iter(
                [
                    SimpleNamespace(
                        type="response.output_item.done",
                        item=SimpleNamespace(
                            type="function_call",
                            call_id="call-s1",
                            name="lookup",
                            arguments='{"q": "s"}',
                        ),
                    ),
                    SimpleNamespace(type="response.completed", response=final_resp),
                ]
            )
        if kwargs.get("store") is False:
            return SimpleNamespace(
                id="resp-img-stateless",
                status="completed",
                output=[
                    SimpleNamespace(
                        type="message",
                        content=[SimpleNamespace(type="output_text", text="saw image")],
                    )
                ],
                usage=SimpleNamespace(input_tokens=4, output_tokens=2, total_tokens=6),
            )
        if kwargs.get("previous_response_id") == "resp-stream-1":
            raise RuntimeError("404 previous_response_id expired")
        return SimpleNamespace(
            id="resp-after-stream",
            status="completed",
            output=[
                SimpleNamespace(
                    type="function_call",
                    call_id="call-s2",
                    name="done",
                    arguments='{"answer": "ok"}',
                )
            ],
            usage=SimpleNamespace(input_tokens=12, output_tokens=4, total_tokens=16),
        )

    backend = OpenAIResponsesBackend(
        SimpleNamespace(responses=SimpleNamespace(create=_create)),
        model="gpt-6-luna",
        reasoning_effort="low",
    )
    tools = [
        {"name": "lookup", "description": "Lookup", "input_schema": {"type": "object"}},
        {"name": "done", "description": "Done", "input_schema": {"type": "object"}},
    ]
    snap1 = {"prompt": "Stream task", "conversation": {"messages": []}}
    backend.set_conversation_input(snap1)
    blocks1 = backend.stream_with_tools("Stream task", tools=tools)
    assert blocks1[0]["id"] == "call-s1"

    # Tool-internal stateless generate preserves images and does not disturb stream cursor
    img_url = "data:image/png;base64,AAAA"
    out_img = backend.generate("Describe", images=[img_url], stateless=True)
    assert out_img == "saw image"
    assert calls[1]["store"] is False
    assert calls[1]["input"][0]["content"][1] == {"type": "input_image", "image_url": img_url}
    assert backend.previous_response_id == "resp-stream-1"

    # Compaction preserves reasoning map and replay injects stream-captured encrypted_content
    snap2 = {
        "prompt": "Stream task",
        "conversation": {
            "messages": [
                {
                    "role": "assistant",
                    "metadata": {"origin": "model"},
                    "content": [
                        {
                            "kind": "tool_use",
                            "data": {"id": "call-s1", "name": "lookup", "input": {"q": "s"}},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_result": {"call_id": "call-s1", "tool": "lookup", "data": {"v": 1}},
                },
            ]
        },
    }
    assert backend.apply_context_compaction(snap2) is True
    blocks2 = backend.generate_with_tools("Continue", tools=tools)
    assert blocks2[0]["name"] == "done"
    assert any(
        it.get("type") == "reasoning" and it.get("encrypted_content") == "enc_stream_1"
        for it in calls[-1]["input"]
    )


async def test_async_responses_parity_stateless_retry_and_loop_dogfood(
    monkeypatch: Any,
) -> None:
    import asyncio

    from looplet import LoopConfig, ToolContext, run_result_async, tool, tools_from
    from looplet._openai_responses import AsyncOpenAIResponsesBackend
    from looplet.backend_contract import single_model_request

    sleep_delays: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)

    # Part 1: Direct AsyncOpenAIResponsesBackend retries empty completions via asyncio.sleep,
    # while single_model_request() caps it at 1 request.
    direct_calls: list[dict[str, Any]] = []

    async def _direct_create(**kwargs: Any) -> Any:
        direct_calls.append(kwargs)
        if len(direct_calls) == 1:
            return SimpleNamespace(
                id="aresp-empty",
                status="completed",
                output=[_FakeReasoningItem()],
                usage=SimpleNamespace(input_tokens=4, output_tokens=2, total_tokens=6),
            )
        return SimpleNamespace(
            id="aresp-direct-ok",
            status="completed",
            output=[
                SimpleNamespace(
                    type="function_call",
                    call_id="acall-d",
                    name="done",
                    arguments='{"summary": "ok"}',
                )
            ],
            usage=SimpleNamespace(input_tokens=5, output_tokens=3, total_tokens=8),
        )

    direct_backend = AsyncOpenAIResponsesBackend(
        SimpleNamespace(responses=SimpleNamespace(create=_direct_create)),
        model="gpt-6-luna",
        retry_empty_completions=2,
    )
    tools = [{"name": "done", "description": "Done", "input_schema": {"type": "object"}}]
    blocks = await direct_backend.generate_with_tools("Go", tools=tools)
    assert len(direct_calls) == 2
    assert blocks[0]["name"] == "done"
    assert sleep_delays == [0.5]
    assert len(direct_backend.last_request_attempts) == 2

    direct_calls.clear()
    with single_model_request():
        blocks_capped = await direct_backend.generate_with_tools("Go", tools=tools)
    assert blocks_capped == []
    assert len(direct_calls) == 1

    # Part 2: Full async loop dogfooding with auto-isolated ctx.llm.generate() and 404 replay
    calls: list[dict[str, Any]] = []

    async def _create(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if len(calls) == 1:
            return SimpleNamespace(
                id="aresp-1",
                status="completed",
                output=[
                    _FakeReasoningItem("ars_1", "aenc_1"),
                    SimpleNamespace(
                        type="function_call",
                        call_id="acall-1",
                        name="inspect_with_llm",
                        arguments='{"item": "widget"}',
                    ),
                ],
                usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
            )
        if kwargs.get("store") is False:
            return SimpleNamespace(
                id="aresp-helper",
                status="completed",
                output=[
                    SimpleNamespace(
                        type="message",
                        content=[SimpleNamespace(type="output_text", text="helper note")],
                    )
                ],
                usage=SimpleNamespace(input_tokens=3, output_tokens=2, total_tokens=5),
            )
        if kwargs.get("previous_response_id") == "aresp-1":
            raise RuntimeError("Unknown previous_response_id: aresp-1")
        return SimpleNamespace(
            id="aresp-2",
            status="completed",
            output=[
                SimpleNamespace(
                    type="function_call",
                    call_id="acall-2",
                    name="done",
                    arguments='{"summary": "widget verified"}',
                )
            ],
            usage=SimpleNamespace(input_tokens=12, output_tokens=6, total_tokens=18),
        )

    backend = AsyncOpenAIResponsesBackend(
        SimpleNamespace(responses=SimpleNamespace(create=_create)),
        model="gpt-6-luna",
        reasoning_effort="high",
    )
    attempts: list[int] = []
    backend.set_request_attempt_callback(lambda: attempts.append(1))

    @tool
    async def inspect_with_llm(item: str, ctx: ToolContext) -> dict[str, Any]:
        note = await ctx.async_llm.generate(f"Summarize {item}")
        return {"item": item, "note": note}

    res = await run_result_async(
        backend,
        task="Inspect widget",
        tools=tools_from([inspect_with_llm], include_done=True),
        config=LoopConfig(max_steps=4, disabled_defaults=("persistence",)),
    )
    assert res.completed is True
    assert res.steps[0].tool_result is not None
    assert res.steps[0].tool_result.error is None
    assert res.steps[0].tool_result.data == {"item": "widget", "note": "helper note"}
    assert res.output == {"status": "completed", "summary": "widget verified"}
    assert len(attempts) == 4
    assert calls[1]["store"] is False
    assert "previous_response_id" not in calls[1]
    assert any(
        it.get("type") == "reasoning" and it.get("encrypted_content") == "aenc_1"
        for it in calls[-1]["input"]
    )
    assert backend.previous_response_id == "aresp-2"


def test_sync_loop_dogfood_tool_internal_generate_auto_isolated() -> None:
    """Inside a tool turn, ctx.llm.generate() without stateless=True auto-isolates."""
    from looplet import LoopConfig, ToolContext, run_result, tool, tools_from

    calls: list[dict[str, Any]] = []

    def _create(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if len(calls) == 1:
            return SimpleNamespace(
                id="sresp-1",
                status="completed",
                output=[
                    SimpleNamespace(
                        type="function_call",
                        call_id="scall-1",
                        name="summarize",
                        arguments='{"topic": "alpha"}',
                    )
                ],
                usage=SimpleNamespace(input_tokens=8, output_tokens=4, total_tokens=12),
            )
        if kwargs.get("store") is False:
            return SimpleNamespace(
                id="sresp-helper",
                status="completed",
                output=[
                    SimpleNamespace(
                        type="message",
                        content=[SimpleNamespace(type="output_text", text="helper ok")],
                    )
                ],
                usage=SimpleNamespace(input_tokens=3, output_tokens=2, total_tokens=5),
            )
        return SimpleNamespace(
            id="sresp-2",
            status="completed",
            output=[
                SimpleNamespace(
                    type="function_call",
                    call_id="scall-2",
                    name="done",
                    arguments='{"summary": "alpha done"}',
                )
            ],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
        )

    backend = OpenAIResponsesBackend(
        SimpleNamespace(responses=SimpleNamespace(create=_create)),
        model="gpt-6-luna",
    )

    @tool
    def summarize(topic: str, ctx: ToolContext) -> dict[str, Any]:
        # Intentionally omit stateless=True to verify auto-isolation during tool execution.
        text = ctx.llm.generate(f"Summarize {topic}")
        return {"topic": topic, "note": text}

    res = run_result(
        backend,
        task="Summarize alpha",
        tools=tools_from([summarize], include_done=True),
        config=LoopConfig(max_steps=4, disabled_defaults=("persistence",)),
    )
    assert res.completed is True
    assert res.steps[0].tool_result is not None
    assert res.steps[0].tool_result.error is None
    assert res.steps[0].tool_result.data == {"topic": "alpha", "note": "helper ok"}
    assert res.output == {"status": "completed", "summary": "alpha done"}
    assert calls[1]["store"] is False
    assert "previous_response_id" not in calls[1]
    assert calls[2].get("previous_response_id") == "sresp-1"
    assert backend.previous_response_id == "sresp-2"
