"""Wave 8 PR1 tests: uniform multimodal images= parity across all backends."""

from __future__ import annotations

import base64
from types import SimpleNamespace
from typing import Any

import pytest

from looplet.backends import (
    AnthropicBackend,
    AnthropicStreamingBackend,
    AsyncAnthropicBackend,
    AsyncOpenAIBackend,
    AsyncOpenAIStreamingBackend,
    OpenAIBackend,
    OpenAIStreamingBackend,
)
from looplet.gemini_backend import AsyncGeminiBackend, GeminiBackend

DATA_URI = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
HTTP_URL = "https://example.com/chart.png"
SAMPLE_TOOL = [
    {
        "name": "ping",
        "description": "Ping",
        "input_schema": {"type": "object", "properties": {}},
    }
]


def _openai_response(text: str = "ok") -> Any:
    return SimpleNamespace(
        id="chatcmpl-1",
        model="gpt-6-luna",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=text, tool_calls=None), finish_reason="stop"
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def _anthropic_response(text: str = "ok") -> Any:
    return SimpleNamespace(
        id="msg-1",
        model="claude-test",
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


def _gemini_response(text: str = "ok") -> Any:
    return SimpleNamespace(
        text=text,
        candidates=[
            SimpleNamespace(
                finish_reason="STOP",
                content=SimpleNamespace(parts=[SimpleNamespace(text=text, function_call=None)]),
            )
        ],
        usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5),
    )


def test_openai_sync_and_streaming_attach_images() -> None:
    captured: list[dict[str, Any]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            if kwargs.get("stream"):
                return iter(
                    [
                        SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    delta=SimpleNamespace(content="ok", tool_calls=None),
                                    finish_reason="stop",
                                )
                            ],
                            usage=None,
                        )
                    ]
                )
            return _openai_response("red")

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    backend = OpenAIBackend(client, model="gpt-6-luna")
    assert backend.generate("Describe", images=[DATA_URI, HTTP_URL]) == "red"
    user_msg = captured[-1]["messages"][-1]
    assert user_msg["role"] == "user"
    assert user_msg["content"] == [
        {"type": "text", "text": "Describe"},
        {"type": "image_url", "image_url": {"url": DATA_URI}},
        {"type": "image_url", "image_url": {"url": HTTP_URL}},
    ]

    backend.generate_with_tools("Use tool", tools=SAMPLE_TOOL, images=(DATA_URI,))
    assert captured[-1]["messages"][-1]["content"][-1] == {
        "type": "image_url",
        "image_url": {"url": DATA_URI},
    }

    sbackend = OpenAIStreamingBackend(client, model="gpt-6-luna")
    assert "".join(sbackend.stream("Stream", images=[HTTP_URL])) == "ok"
    assert captured[-1]["messages"][-1]["content"][-1] == {
        "type": "image_url",
        "image_url": {"url": HTTP_URL},
    }
    sbackend.generate_with_tools(
        "Stream tools",
        tools=SAMPLE_TOOL,
        images=[DATA_URI],
        on_chunk=lambda _c, _i: None,
    )
    assert captured[-1]["messages"][-1]["content"][-1] == {
        "type": "image_url",
        "image_url": {"url": DATA_URI},
    }


@pytest.mark.asyncio
async def test_openai_async_and_streaming_attach_images() -> None:
    captured: list[dict[str, Any]] = []

    class FakeAsyncStream:
        def __init__(self) -> None:
            self._items = iter(
                [
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(content="ok", tool_calls=None),
                                finish_reason="stop",
                            )
                        ],
                        usage=None,
                    )
                ]
            )

        def __aiter__(self) -> "FakeAsyncStream":
            return self

        async def __anext__(self) -> Any:
            try:
                return next(self._items)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

        async def aclose(self) -> None:
            return None

    class FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            if kwargs.get("stream"):
                return FakeAsyncStream()
            return _openai_response("blue")

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    backend = AsyncOpenAIBackend(client, model="gpt-6-luna")
    assert await backend.generate("Describe", images=[DATA_URI]) == "blue"
    assert captured[-1]["messages"][-1]["content"][-1] == {
        "type": "image_url",
        "image_url": {"url": DATA_URI},
    }
    await backend.generate_with_tools("Use tool", tools=SAMPLE_TOOL, images=[HTTP_URL])
    assert captured[-1]["messages"][-1]["content"][-1] == {
        "type": "image_url",
        "image_url": {"url": HTTP_URL},
    }
    chunks = [c async for c in backend.stream("Stream", images=[DATA_URI])]
    assert "".join(chunks) == "ok"
    assert captured[-1]["messages"][-1]["content"][-1] == {
        "type": "image_url",
        "image_url": {"url": DATA_URI},
    }

    sbackend = AsyncOpenAIStreamingBackend(client, model="gpt-6-luna")
    await sbackend.generate_with_tools(
        "Stream tools",
        tools=SAMPLE_TOOL,
        images=[HTTP_URL],
        on_chunk=lambda _c, _i: None,
    )
    assert captured[-1]["messages"][-1]["content"][-1] == {
        "type": "image_url",
        "image_url": {"url": HTTP_URL},
    }


@pytest.mark.asyncio
async def test_anthropic_sync_streaming_and_async_attach_images() -> None:
    captured: list[dict[str, Any]] = []

    class FakeSyncStreamCtx:
        text_stream = iter(["ok"])

        def __enter__(self) -> "FakeSyncStreamCtx":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def __iter__(self) -> Any:
            return iter([])

        def get_final_message(self) -> Any:
            return _anthropic_response("ok")

    class FakeSyncMessages:
        def create(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            return _anthropic_response("green")

        def stream(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            return FakeSyncStreamCtx()

    sync_client = SimpleNamespace(messages=FakeSyncMessages())
    ab = AnthropicBackend(sync_client, model="claude-test")
    assert ab.generate("Look", images=[DATA_URI, HTTP_URL]) == "green"
    parts = captured[-1]["messages"][-1]["content"]
    assert parts[0] == {"type": "text", "text": "Look"}
    assert parts[1]["type"] == "image" and parts[1]["source"]["type"] == "base64"
    assert parts[2] == {"type": "image", "source": {"type": "url", "url": HTTP_URL}}

    ab.generate_with_tools("Tools", tools=SAMPLE_TOOL, images=[DATA_URI])
    assert captured[-1]["messages"][-1]["content"][-1]["source"]["type"] == "base64"

    sab = AnthropicStreamingBackend(sync_client, model="claude-test")
    assert "".join(sab.stream("Stream", images=[HTTP_URL])) == "ok"
    assert captured[-1]["messages"][-1]["content"][-1]["source"]["url"] == HTTP_URL

    class FakeAsyncStreamCtx:
        async def __aenter__(self) -> "FakeAsyncStreamCtx":
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        @property
        def text_stream(self) -> Any:
            async def _gen() -> Any:
                yield "ok"

            return _gen()

        def get_final_message(self) -> Any:
            return _anthropic_response("ok")

    class FakeAsyncMessages:
        async def create(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            return _anthropic_response("green")

        def stream(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            return FakeAsyncStreamCtx()

    aab = AsyncAnthropicBackend(SimpleNamespace(messages=FakeAsyncMessages()), model="claude-test")
    assert await aab.generate("Async look", images=[DATA_URI]) == "green"
    assert captured[-1]["messages"][-1]["content"][-1]["source"]["type"] == "base64"
    chunks = [c async for c in aab.stream("Async stream", images=[HTTP_URL])]
    assert "".join(chunks) == "ok"
    assert captured[-1]["messages"][-1]["content"][-1]["source"]["url"] == HTTP_URL


@pytest.mark.asyncio
async def test_gemini_sync_and_async_attach_images() -> None:
    captured: list[dict[str, Any]] = []

    class FakeSyncModels:
        def generate_content(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            return _gemini_response("yellow")

        def generate_content_stream(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            return iter([_gemini_response("yellow")])

    class FakeAsyncModels:
        async def generate_content(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            return _gemini_response("yellow")

        async def generate_content_stream(self, **kwargs: Any) -> Any:
            captured.append(kwargs)

            async def _gen() -> Any:
                yield _gemini_response("yellow")

            return _gen()

    client = SimpleNamespace(
        models=FakeSyncModels(),
        aio=SimpleNamespace(models=FakeAsyncModels()),
    )
    gb = GeminiBackend(client, model="gemini-test")
    assert gb.generate("Look", images=[DATA_URI, HTTP_URL]) == "yellow"
    parts = captured[-1]["contents"][-1]["parts"]
    assert parts[0] == {"text": "Look"}
    assert parts[1]["inline_data"]["mime_type"] == "image/png"
    assert parts[2] == {"file_data": {"file_uri": HTTP_URL}}

    gb.generate_with_tools("Tools", tools=SAMPLE_TOOL, images=[DATA_URI])
    assert captured[-1]["contents"][-1]["parts"][-1]["inline_data"]["mime_type"] == "image/png"

    assert "".join(gb.stream("Stream", images=[HTTP_URL])) == "yellow"
    assert captured[-1]["contents"][-1]["parts"][-1] == {"file_data": {"file_uri": HTTP_URL}}

    agb = AsyncGeminiBackend(client, model="gemini-test")
    assert await agb.generate("Async look", images=[DATA_URI]) == "yellow"
    assert captured[-1]["contents"][-1]["parts"][-1]["inline_data"]["mime_type"] == "image/png"
    chunks = [c async for c in agb.stream("Async stream", images=[HTTP_URL])]
    assert "".join(chunks) == "yellow"
    assert captured[-1]["contents"][-1]["parts"][-1] == {"file_data": {"file_uri": HTTP_URL}}
