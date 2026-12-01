"""Tests for Wave 9 PR B: backends module split, Anthropic default model, and loop images=."""

from __future__ import annotations

import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

import looplet
import looplet.backends as backends_mod
from looplet import (
    AgentPreset,
    AnthropicBackend,
    DefaultState,
    LoopConfig,
    MockLLMBackend,
    OpenAIBackend,
    OpenAIResponsesBackend,
    composable_loop,
    run_result,
    tool,
    tools_from,
)
from looplet.async_loop import async_composable_loop, run_result_async
from looplet.backends import (
    DEFAULT_ANTHROPIC_MODEL,
    AnthropicStreamingBackend,
    AsyncAnthropicBackend,
    AsyncOpenAIBackend,
    AsyncOpenAIResponsesBackend,
    AsyncOpenAIStreamingBackend,
    OpenAIStreamingBackend,
    ProviderSelectionWarning,
    make_backend,
)
from looplet.conversation import Conversation
from looplet.gemini_backend import GeminiBackend

SAMPLE_DATA_URI = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aRX0AAAAASUVORK5CYII="
)


def test_backends_facade_preserves_exports_and_monkeypatch_hooks() -> None:
    for name in (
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
        "_resolve_max_tokens",
        "_conversation_messages",
        "_translate_responses_slice",
        "_ConversationBackend",
    ):
        assert hasattr(backends_mod, name), f"Missing export: {name}"

    assert backends_mod.GeminiBackend is GeminiBackend
    assert backends_mod.DEFAULT_ANTHROPIC_MODEL == "claude-sonnet-4-6"
    assert ProviderSelectionWarning is backends_mod.ProviderSelectionWarning
    assert OpenAIStreamingBackend is backends_mod.OpenAIStreamingBackend
    assert AsyncOpenAIBackend is backends_mod.AsyncOpenAIBackend
    assert AsyncOpenAIStreamingBackend is backends_mod.AsyncOpenAIStreamingBackend
    assert AsyncOpenAIResponsesBackend is backends_mod.AsyncOpenAIResponsesBackend

    # Verify monkeypatching looplet.backends._conversation_messages intercepts OpenAIBackend.
    seen: list[str] = []
    orig = backends_mod._conversation_messages

    def spy(backend: Any, prompt: str, **kwargs: Any) -> list[dict[str, Any]]:
        seen.append(prompt)
        return orig(backend, prompt, **kwargs)

    class _FakeChatClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(content="ok", tool_calls=[]),
                                finish_reason="stop",
                            )
                        ],
                        usage=None,
                    )
                )
            )

    with patch.object(backends_mod, "_conversation_messages", side_effect=spy):
        backend = OpenAIBackend(client=_FakeChatClient(), model="gpt-test")
        assert backend.generate("hello-patch") == "ok"
    assert seen == ["hello-patch"]


def test_anthropic_default_model_updated_without_deprecation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)

    fake_client = SimpleNamespace(messages=SimpleNamespace())
    sync_backend = AnthropicBackend(fake_client)
    stream_backend = AnthropicStreamingBackend(fake_client)
    async_backend = AsyncAnthropicBackend(fake_client)

    assert sync_backend._model == DEFAULT_ANTHROPIC_MODEL == "claude-sonnet-4-6"
    assert stream_backend._model == "claude-sonnet-4-6"
    assert async_backend._model == "claude-sonnet-4-6"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b = make_backend(provider="anthropic")
        assert isinstance(b, AnthropicBackend)
        assert b._model == "claude-sonnet-4-6"
    dep_warnings = [w for w in caught if "claude-sonnet-4-20250514" in str(w.message)]
    assert dep_warnings == []


def test_loop_images_validation() -> None:
    llm = MockLLMBackend(responses=['{"tool": "done", "args": {"answer": "ok"}}'])
    tools = tools_from([], include_done=True, done_parameters={"answer": "Answer"})

    with pytest.raises(TypeError, match="sequence of image URLs"):
        list(composable_loop(llm, task="check", tools=tools, images=SAMPLE_DATA_URI))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-empty string"):
        list(composable_loop(llm, task="check", tools=tools, images=["  "]))


def test_loop_images_openai_chat_and_run_result() -> None:
    captured_payloads: list[dict[str, Any]] = []

    class _FakeChatClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create),
            )

        def _create(self, **kwargs: Any) -> Any:
            captured_payloads.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id="call_1",
                                    function=SimpleNamespace(
                                        name="done",
                                        arguments='{"answer": "red pixel"}',
                                    ),
                                )
                            ],
                        ),
                        finish_reason="tool_calls",
                    )
                ],
                usage=None,
            )

    llm = OpenAIBackend(client=_FakeChatClient(), model="gpt-test")
    tools = tools_from([], include_done=True, done_parameters={"answer": "Answer"})
    res = run_result(
        llm,
        task="Inspect the image.",
        tools=tools,
        config=LoopConfig(max_steps=3),
        images=[SAMPLE_DATA_URI],
    )
    assert res.completed is True
    assert res.output["answer"] == "red pixel"
    assert len(captured_payloads) == 1
    msgs = captured_payloads[0]["messages"]
    image_parts = [
        part
        for msg in msgs
        if isinstance(msg.get("content"), list)
        for part in msg["content"]
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]
    assert len(image_parts) == 1
    assert image_parts[0]["image_url"]["url"] == SAMPLE_DATA_URI


def test_loop_images_openai_responses_incremental_no_resend() -> None:
    captured_inputs: list[dict[str, Any]] = []

    class _FakeResponsesClient:
        def __init__(self) -> None:
            self.responses = SimpleNamespace(create=self._create)
            self._turn = 0

        def _create(self, **kwargs: Any) -> Any:
            self._turn += 1
            captured_inputs.append(kwargs)
            if self._turn == 1:
                return SimpleNamespace(
                    id="resp_1",
                    status="completed",
                    output=[
                        SimpleNamespace(
                            type="function_call",
                            call_id="fc_1",
                            name="inspect_note",
                            arguments='{"note": "saw image"}',
                        )
                    ],
                    usage=None,
                )
            return SimpleNamespace(
                id="resp_2",
                status="completed",
                output=[
                    SimpleNamespace(
                        type="function_call",
                        call_id="fc_2",
                        name="done",
                        arguments='{"answer": "verified"}',
                    )
                ],
                usage=None,
            )

    @tool
    def inspect_note(*, note: str) -> dict[str, str]:
        """Record an observation."""
        return {"recorded": note}

    llm = OpenAIResponsesBackend(client=_FakeResponsesClient(), model="gpt-test")
    tools = tools_from([inspect_note], include_done=True, done_parameters={"answer": "Answer"})
    res = run_result(
        llm,
        task="Inspect and finish.",
        tools=tools,
        config=LoopConfig(max_steps=4),
        images=[SAMPLE_DATA_URI],
    )
    assert res.completed is True
    assert len(captured_inputs) == 2

    # Turn 1 sends the input_image block.
    turn1_images = [
        part
        for item in captured_inputs[0]["input"]
        if isinstance(item.get("content"), list)
        for part in item["content"]
        if isinstance(part, dict) and part.get("type") == "input_image"
    ]
    assert len(turn1_images) == 1
    assert turn1_images[0]["image_url"] == SAMPLE_DATA_URI

    # Turn 2 uses previous_response_id and does NOT re-send the image.
    assert captured_inputs[1].get("previous_response_id") == "resp_1"
    turn2_images = [
        part
        for item in captured_inputs[1]["input"]
        if isinstance(item.get("content"), list)
        for part in item["content"]
        if isinstance(part, dict) and part.get("type") == "input_image"
    ]
    assert turn2_images == []


def test_loop_images_anthropic_and_gemini() -> None:
    anth_payloads: list[dict[str, Any]] = []

    class _FakeAnthClient:
        def __init__(self) -> None:
            self.messages = SimpleNamespace(create=self._create)

        def _create(self, **kwargs: Any) -> Any:
            anth_payloads.append(kwargs)
            return SimpleNamespace(
                content=[
                    SimpleNamespace(
                        type="tool_use",
                        id="tu_1",
                        name="done",
                        input={"answer": "anth_ok"},
                    )
                ],
                stop_reason="tool_use",
                usage=None,
            )

    tools = tools_from([], include_done=True, done_parameters={"answer": "Answer"})
    anth_llm = AnthropicBackend(client=_FakeAnthClient())
    res_anth = run_result(
        anth_llm,
        task="Inspect image.",
        tools=tools,
        config=LoopConfig(max_steps=3),
        images=[SAMPLE_DATA_URI],
    )
    assert res_anth.completed is True
    anth_images = [
        block
        for msg in anth_payloads[0]["messages"]
        if isinstance(msg.get("content"), list)
        for block in msg["content"]
        if isinstance(block, dict) and block.get("type") == "image"
    ]
    assert len(anth_images) == 1
    assert anth_images[0]["source"]["media_type"] == "image/png"

    # Gemini
    gem_payloads: list[dict[str, Any]] = []

    class _FakeGemClient:
        def __init__(self) -> None:
            self.models = SimpleNamespace(generate_content=self._generate_content)

        def _generate_content(self, **kwargs: Any) -> Any:
            gem_payloads.append(kwargs)
            return SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[
                                SimpleNamespace(
                                    text=None,
                                    function_call=SimpleNamespace(
                                        name="done",
                                        args={"answer": "gem_ok"},
                                    ),
                                )
                            ]
                        ),
                        finish_reason="STOP",
                    )
                ],
                usage_metadata=None,
            )

    gem_llm = GeminiBackend(client=_FakeGemClient(), model="gemini-2.5-flash")
    res_gem = run_result(
        gem_llm,
        task="Inspect image.",
        tools=tools,
        config=LoopConfig(max_steps=3),
        images=[SAMPLE_DATA_URI],
    )
    assert res_gem.completed is True
    gem_inline_parts = [
        part
        for content in gem_payloads[0]["contents"]
        for part in content.get("parts", [])
        if isinstance(part, dict) and "inline_data" in part
    ]
    assert len(gem_inline_parts) == 1
    assert gem_inline_parts[0]["inline_data"]["mime_type"] == "image/png"


def test_loop_images_text_mode_backend_and_preset_and_async() -> None:
    seen_images: list[Any] = []

    class _TextImageBackend:
        def __init__(self) -> None:
            self._n = 0

        def generate(
            self,
            prompt: str,
            *,
            max_tokens: int = 2000,
            system_prompt: str = "",
            temperature: float = 0.0,
            images: list[str] | None = None,
        ) -> str:
            del prompt, max_tokens, system_prompt, temperature
            self._n += 1
            seen_images.append(images)
            if self._n == 1:
                return '{"tool": "ping", "args": {}}'
            return '{"tool": "done", "args": {"answer": "text_ok"}}'

    @tool
    def ping() -> dict[str, bool]:
        """Ping tool."""
        return {"pong": True}

    tools = tools_from([ping], include_done=True, done_parameters={"answer": "Answer"})
    preset = AgentPreset(
        tools=tools,
        state=DefaultState(max_steps=4),
        config=LoopConfig(max_steps=4, use_native_tools=False),
        hooks=[],
    )
    steps = list(preset.run(_TextImageBackend(), task="Check image", images=[SAMPLE_DATA_URI]))
    assert len(steps) == 2
    assert seen_images == [[SAMPLE_DATA_URI], None]


@pytest.mark.asyncio
async def test_async_loop_and_preset_run_async_images() -> None:
    seen_images: list[Any] = []

    class _AsyncTextImageBackend:
        async def generate(
            self,
            prompt: str,
            *,
            max_tokens: int = 2000,
            system_prompt: str = "",
            temperature: float = 0.0,
            images: list[str] | None = None,
        ) -> str:
            del prompt, max_tokens, system_prompt, temperature
            seen_images.append(images)
            return '{"tool": "done", "args": {"answer": "async_ok"}}'

    tools = tools_from([], include_done=True, done_parameters={"answer": "Answer"})
    res = await run_result_async(
        _AsyncTextImageBackend(),
        task="Async inspect",
        tools=tools,
        config=LoopConfig(max_steps=3, use_native_tools=False),
        images=[SAMPLE_DATA_URI],
    )
    assert res.completed is True
    assert res.output["answer"] == "async_ok"
    assert seen_images == [[SAMPLE_DATA_URI]]

    seen_images.clear()
    preset = AgentPreset(
        tools=tools,
        state=DefaultState(max_steps=3),
        config=LoopConfig(max_steps=3, use_native_tools=False),
        hooks=[],
    )
    async_steps = [
        s
        async for s in preset.run_async(
            _AsyncTextImageBackend(),
            task="Preset async inspect",
            images=[SAMPLE_DATA_URI],
        )
    ]
    assert len(async_steps) == 1
    assert seen_images == [[SAMPLE_DATA_URI]]

    # async_composable_loop rejects bare string images eagerly.
    with pytest.raises(TypeError, match="sequence of image URLs"):
        async for _ in async_composable_loop(
            _AsyncTextImageBackend(),
            task="bad",
            tools=tools,
            config=LoopConfig(max_steps=3, use_native_tools=False),
            images=SAMPLE_DATA_URI,  # type: ignore[arg-type]
        ):
            pass


def test_loop_images_checkpoint_resume_does_not_duplicate(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"

    @tool
    def step_one() -> dict[str, bool]:
        """First step."""
        return {"ok": True}

    tools = tools_from([step_one], include_done=True, done_parameters={"answer": "Answer"})

    # Run 1 stops early after step 1 (incomplete checkpoint with initial_images).
    llm1 = MockLLMBackend(
        responses=[
            '{"tool": "step_one", "args": {}}',
            '{"tool": "done", "args": {"answer": "unused"}}',
        ]
    )
    state1 = DefaultState(max_steps=3)
    gen = composable_loop(
        llm1,
        task="Resume test",
        tools=tools,
        state=state1,
        config=LoopConfig(max_steps=3, checkpoint_dir=str(ckpt_dir)),
        images=[SAMPLE_DATA_URI],
    )
    first_step = next(gen)
    gen.close()
    assert first_step.tool_call.tool == "step_one"
    conv1 = state1.conversation
    assert conv1 is not None
    img_msgs_1 = [m for m in conv1.messages if m.metadata.get("kind") == "initial_images"]
    assert len(img_msgs_1) == 1

    # Run 2 resumes from the incomplete checkpoint without explicit conversation;
    # restored conversation keeps the single initial_images message without duplication.
    llm2 = MockLLMBackend(responses=['{"tool": "done", "args": {"answer": "resumed_ok"}}'])
    state2 = DefaultState(max_steps=3)
    steps2 = list(
        composable_loop(
            llm2,
            task="Resume test",
            tools=tools,
            state=state2,
            config=LoopConfig(max_steps=3, checkpoint_dir=str(ckpt_dir)),
            images=[SAMPLE_DATA_URI],
        )
    )
    assert len(steps2) == 1
    conv2 = state2.conversation
    assert conv2 is not None
    img_msgs_2 = [m for m in conv2.messages if m.metadata.get("kind") == "initial_images"]
    assert len(img_msgs_2) == 1
    assert looplet.composable_loop is composable_loop


def test_loop_images_reused_conversation_appends_new_images() -> None:
    tools = tools_from([], include_done=True, done_parameters={"answer": "Answer"})
    conv = Conversation()
    uri_two = "https://example.com/second.png"

    llm1 = MockLLMBackend(responses=['{"tool": "done", "args": {"answer": "first"}}'])
    run_result(
        llm1,
        task="First image",
        tools=tools,
        conversation=conv,
        config=LoopConfig(max_steps=2),
        images=[SAMPLE_DATA_URI],
    )
    llm2 = MockLLMBackend(responses=['{"tool": "done", "args": {"answer": "second"}}'])
    run_result(
        llm2,
        task="Second image",
        tools=tools,
        conversation=conv,
        config=LoopConfig(max_steps=2),
        images=[uri_two],
    )
    img_msgs = [m for m in conv.messages if m.metadata.get("kind") == "initial_images"]
    assert len(img_msgs) == 2
    assert img_msgs[0].blocks[0].data["url"] == SAMPLE_DATA_URI
    assert img_msgs[1].blocks[0].data["url"] == uri_two
