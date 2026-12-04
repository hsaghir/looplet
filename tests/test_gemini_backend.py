"""Wave 5 tests & dogfooding for optional Google GenAI (Gemini) backend."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from looplet import (
    AsyncGeminiBackend,
    AsyncGeminiStreamingBackend,
    DefaultState,
    GeminiBackend,
    GeminiStreamingBackend,
    LoopConfig,
    ProvenanceSink,
    RequestTokenBudget,
    RunResult,
    async_composable_loop,
    composable_loop,
    replay_loop,
    tool,
    tools_from,
)
from looplet.backend_contract import BackendWrapper, TerminalLLMError
from looplet.backends import ProviderSelectionWarning, make_backend
from looplet.cost import MODEL_PRICES, CostTracker, extract_usage
from looplet.streaming import CallbackEmitter, LLMChunkEvent, StreamingHook


def test_gemini_exports_and_sampling_defaults() -> None:
    import inspect

    from looplet import backends as backends_mod

    for cls in (
        GeminiBackend,
        GeminiStreamingBackend,
        AsyncGeminiBackend,
        AsyncGeminiStreamingBackend,
    ):
        assert getattr(backends_mod, cls.__name__) is cls
        for method_name in ("generate", "generate_with_tools", "stream", "stream_with_tools"):
            method = getattr(cls, method_name)
            assert inspect.signature(method).parameters["temperature"].default is None


def test_gemini_from_env_and_make_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("google.genai")
    for var in (
        "LOOPLET_PROVIDER",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_MODEL",
        "COPILOT_PROXY_URL",
        "COPILOT_PROXY_KEY",
        "LOOPLET_TAX_LLM_BASE_URL",
        "LOOPLET_TAX_LLM_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiBackend.from_env()
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        AsyncGeminiBackend.from_env()

    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")
    backend = make_backend()
    assert isinstance(backend, GeminiBackend)
    assert backend._model == "gemini-2.5-pro"

    monkeypatch.setenv("OPENAI_API_KEY", "test-oai-key")
    with pytest.warns(ProviderSelectionWarning):
        selected = make_backend()
    assert selected._provider == "openai"

    explicit = make_backend(provider="gemini", model="gemini-2.5-flash")
    assert isinstance(explicit, GeminiBackend)
    assert explicit._model == "gemini-2.5-flash"


def test_gemini_request_options_validation_and_admission() -> None:
    with pytest.raises(ValueError, match="Unsupported gemini request options"):
        GeminiBackend(client=object(), request_options={"reasoning_effort": "high"})
    with pytest.raises(ValueError, match="top_k"):
        GeminiBackend(client=object(), request_options={"top_k": 0})
    with pytest.raises(ValueError, match="thinking_config"):
        GeminiBackend(client=object(), request_options={"thinking_config": "invalid"})

    measured: list[dict[str, Any]] = []
    backend = BackendWrapper(
        GeminiBackend(
            client=object(),
            model="gemini-2.5-flash",
            request_options={"top_k": 32, "thinking_config": {"thinking_budget": 512}},
        )
    )
    backend.configure_request_admission(
        RequestTokenBudget(50, lambda req: measured.append(req) or 51)
    )
    with pytest.raises(TerminalLLMError, match="Host request budget exceeded"):
        backend.generate("hello", system_prompt="sys", max_tokens=100)
    assert len(measured) == 1
    assert measured[0]["config"]["top_k"] == 32
    assert measured[0]["config"]["thinking_config"] == {"thinking_budget": 512}


def test_extract_usage_and_cost_tracker_for_gemini() -> None:
    usage = extract_usage(
        {
            "usage_metadata": {
                "prompt_token_count": 200,
                "response_token_count": 50,
                "cached_content_token_count": 80,
            }
        }
    )
    assert usage == {"input": 120, "output": 50, "cache_read": 80, "cache_write": 0}
    tracker = CostTracker(model="gemini-2.5-flash", prices=MODEL_PRICES)
    tracker.record(usage)
    assert tracker.total_tokens == 250
    assert tracker.total_cost > 0


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_gemini_end_to_end_loop_provenance_and_replay_with_real_sdk(
    tmp_path: Path, asynchronous: bool
) -> None:
    """Dogfood GeminiBackend / AsyncGeminiBackend with real google.genai.Client + httpx."""
    httpx = pytest.importorskip("httpx")
    genai = pytest.importorskip("google.genai")
    requests: list[dict[str, Any]] = []

    def handle(request: Any) -> Any:
        payload = json.loads(request.content)
        requests.append(payload)
        turn = len(requests)
        if turn == 1:
            body = {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Looking up value."},
                                {"functionCall": {"name": "lookup", "args": {"key": "alpha"}}},
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 60,
                    "responseTokenCount": 15,
                    "totalTokenCount": 75,
                },
                "modelVersion": "gemini-2.5-flash",
            }
        else:
            body = {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "done",
                                        "args": {"summary": "alpha=42"},
                                    }
                                }
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 90,
                    "cachedContentTokenCount": 30,
                    "responseTokenCount": 12,
                    "totalTokenCount": 102,
                },
                "modelVersion": "gemini-2.5-flash",
            }
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(handle)
    http_client = (
        httpx.AsyncClient(transport=transport, trust_env=False)
        if asynchronous
        else httpx.Client(transport=transport, trust_env=False)
    )
    http_opts = (
        {"httpx_async_client": http_client} if asynchronous else {"httpx_client": http_client}
    )
    client = genai.Client(api_key="offline-gemini-key", http_options=http_opts)
    raw_backend = (AsyncGeminiBackend if asynchronous else GeminiBackend)(
        client,
        model="gemini-2.5-flash",
        request_options={"top_k": 40},
    )

    trace_dir = tmp_path / ("gem_async" if asynchronous else "gem_sync")
    sink = ProvenanceSink(dir=trace_dir)
    llm = sink.wrap_llm(raw_backend)

    @tool(concurrent_safe=True, read_only=True)
    def lookup(key: str) -> dict[str, Any]:
        return {"key": key, "value": 42}

    state = DefaultState(max_steps=4)
    cfg = LoopConfig(
        max_steps=4,
        system_prompt="Be concise.",
        disabled_defaults=("persistence",),
    )
    registry = tools_from([lookup], include_done=True)

    try:
        if asynchronous:
            steps = [
                s
                async for s in async_composable_loop(
                    llm,
                    task="Find alpha",
                    tools=registry,
                    state=state,
                    config=cfg,
                )
            ]
        else:
            steps = list(
                composable_loop(
                    llm,
                    task="Find alpha",
                    tools=registry,
                    state=state,
                    config=cfg,
                )
            )
    finally:
        if asynchronous:
            await raw_backend.close()
        else:
            raw_backend.close()

    assert [s.tool_call.tool for s in steps] == ["lookup", "done"]
    assert RunResult.from_state(state).completed
    assert RunResult.from_state(state).output == {"status": "completed", "summary": "alpha=42"}
    assert len(requests) == 2
    assert requests[0]["generationConfig"]["topK"] == 40
    # Turn 2 contains both the model's functionCall and the user's functionResponse!
    turn2_json = json.dumps(requests[1]["contents"])
    assert "functionCall" in turn2_json
    assert "functionResponse" in turn2_json
    assert "alpha" in turn2_json

    if not asynchronous:
        sink.flush()
        replayed = list(
            replay_loop(
                trace_dir=trace_dir,
                tools=tools_from([lookup], include_done=True),
                config=LoopConfig(max_steps=4, disabled_defaults=("persistence",)),
            )
        )
        assert [s.tool_call.tool for s in replayed] == ["lookup", "done"]


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_gemini_streaming_backend_text_tools_and_partial_error(
    asynchronous: bool,
) -> None:
    chunks_turn1 = [
        SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(text="Working...", thought=False)]
                    ),
                    finish_reason=None,
                )
            ],
            usage_metadata=None,
        ),
        SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                function_call=SimpleNamespace(
                                    id="g1", name="done", args={"summary": "streamed ok"}
                                )
                            )
                        ]
                    ),
                    finish_reason="STOP",
                )
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=20, response_token_count=8, cached_content_token_count=0
            ),
        ),
    ]

    def stream_sync(**kwargs: Any) -> Any:
        return iter(chunks_turn1)

    async def stream_async(**kwargs: Any) -> Any:
        async def _agen() -> Any:
            for item in chunks_turn1:
                yield item

        return _agen()

    client = SimpleNamespace(
        models=SimpleNamespace(generate_content_stream=stream_sync),
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=stream_async)),
    )
    llm = (AsyncGeminiStreamingBackend if asynchronous else GeminiStreamingBackend)(
        client, model="gemini-2.5-flash"
    )
    events: list[Any] = []
    cfg = LoopConfig(
        max_steps=3,
        streaming_tool_execution=True,
        disabled_defaults=("persistence", "compaction", "stagnation", "tool_budget"),
    )
    hooks = [StreamingHook(CallbackEmitter(events.append))]

    if asynchronous:
        steps = [
            s
            async for s in async_composable_loop(
                llm,
                task="Finish",
                tools=tools_from([], include_done=True),
                hooks=hooks,
                config=cfg,
            )
        ]
    else:
        steps = list(
            composable_loop(
                llm,
                task="Finish",
                tools=tools_from([], include_done=True),
                hooks=hooks,
                config=cfg,
            )
        )

    assert [s.tool_call.tool for s in steps] == ["done"]
    chunk_events = [e for e in events if isinstance(e, LLMChunkEvent)]
    assert [e.chunk for e in chunk_events] == ["Working..."]
    assert llm.last_usage == {"input": 20, "output": 8, "cache_read": 0, "cache_write": 0}
    assert llm.last_stop_reason == "tool_use"
