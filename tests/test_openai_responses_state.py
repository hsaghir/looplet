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
