"""Comprehensive tests for Wave 10 PR A: zero-dep OTLP, GenAI spans, and TRACEPARENT."""

from __future__ import annotations

import json
import os
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

import looplet
from looplet import (
    InMemoryOTLPExporter,
    LoopConfig,
    MockLLMBackend,
    OTelGenAIHook,
    OTelSDKBridge,
    OTLPFileExporter,
    OTLPHttpExporter,
    TraceContext,
    TracingHook,
    composable_loop,
    current_trace_context,
    format_traceparent,
    parse_traceparent,
    run_result,
    run_subprocess_tool,
    tool,
    tools_from,
    trace_context_env,
)
from looplet.async_loop import run_result_async
from looplet.otel import (
    SPAN_KIND_CLIENT,
    SPAN_KIND_INTERNAL,
    STATUS_CODE_ERROR,
    STATUS_CODE_OK,
    reset_trace_context,
    set_trace_context,
)
from looplet.testing import AsyncMockLLMBackend


def test_top_level_otel_exports() -> None:
    assert looplet.OTelGenAIHook is OTelGenAIHook
    assert looplet.OTLPFileExporter is OTLPFileExporter
    assert looplet.OTLPHttpExporter is OTLPHttpExporter
    assert looplet.InMemoryOTLPExporter is InMemoryOTLPExporter
    assert looplet.OTelSDKBridge is OTelSDKBridge
    assert looplet.TraceContext is TraceContext


def test_w3c_traceparent_parsing_and_validation() -> None:
    tid = "4bf92f3577b34da6a3ce929d0e0e4736"
    sid = "00f067aa0ba902b7"
    tp = format_traceparent(tid.upper(), sid.upper())
    assert tp == f"00-{tid}-{sid}-01"

    parsed = parse_traceparent(f"  00-{tid.upper()}-{sid.upper()}-01  ", tracestate="vendor=abc")
    assert parsed is not None
    assert parsed.trace_id == tid
    assert parsed.span_id == sid
    assert parsed.trace_flags == "01"
    assert parsed.tracestate == "vendor=abc"

    # Invalid inputs fail cleanly to None.
    assert parse_traceparent(None) is None
    assert parse_traceparent("") is None
    assert parse_traceparent("not-a-traceparent") is None
    assert parse_traceparent(f"ff-{tid}-{sid}-01") is None
    assert parse_traceparent(f"00-{'0' * 32}-{sid}-01") is None
    assert parse_traceparent(f"00-{tid}-{'0' * 16}-01") is None

    with pytest.raises(ValueError, match="trace_id"):
        TraceContext(trace_id="0" * 32, span_id=sid)
    with pytest.raises(ValueError, match="span_id"):
        TraceContext(trace_id=tid, span_id="short")


def test_otel_genai_hook_sync_lifecycle_privacy_and_traceparent_in_subprocess() -> None:
    seen_env_tp: list[str] = []

    @tool
    def run_cmd(*, secret_arg: str) -> dict[str, Any]:
        """Run a python child process and echo TRACEPARENT."""
        del secret_arg
        res = run_subprocess_tool(
            [
                sys.executable,
                "-c",
                "import os; print(os.environ.get('TRACEPARENT', ''))",
            ]
        )
        seen_env_tp.append(res["stdout"].strip())
        return {"output": "SECRET_RESULT_VALUE_999", "returncode": res["returncode"]}

    @tool
    def fail_tool() -> dict[str, Any]:
        """Intentionally fail to test POST_TOOL_FAILURE span status."""
        raise RuntimeError("SECRET_FAILURE_BOOM")

    tools = tools_from(
        [run_cmd, fail_tool], include_done=True, done_parameters={"answer": "Answer"}
    )
    llm = MockLLMBackend(
        responses=[
            '{"tool": "run_cmd", "args": {"secret_arg": "SECRET_ARG_VALUE_123"}}',
            '{"tool": "fail_tool", "args": {}}',
            '{"tool": "done", "args": {"answer": "SECRET_RESPONSE_VALUE_456"}}',
        ]
    )
    exporter = InMemoryOTLPExporter()
    parent_tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    hook = OTelGenAIHook(
        exporter,
        agent_name="code-agent",
        service_name="looplet-test",
        provider_name="openai",
        model_name="gpt-6-luna",
        conversation_id="conv-42",
        parent_traceparent=parent_tp,
        parent_tracestate="looplet=1",
    )

    res = run_result(
        llm,
        task={"description": "SECRET_PROMPT_VALUE_789"},
        tools=tools,
        config=LoopConfig(max_steps=5, use_native_tools=False),
        hooks=[hook],
    )
    assert res.completed is True
    # Trace context must be cleaned up after loop exit.
    assert current_trace_context() is None

    spans = exporter.spans
    names = [s.name for s in spans]
    assert "invoke_agent code-agent" in names
    assert "chat gpt-6-luna" in names
    assert "execute_tool run_cmd" in names
    assert "execute_tool fail_tool" in names

    # Every span inherits the parent trace_id.
    assert {s.trace_id for s in spans} == {"4bf92f3577b34da6a3ce929d0e0e4736"}

    root = next(s for s in spans if s.name == "invoke_agent code-agent")
    assert root.parent_span_id == "00f067aa0ba902b7"
    assert root.kind == SPAN_KIND_INTERNAL
    assert root.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert root.attributes["gen_ai.conversation.id"] == "conv-42"
    assert root.attributes["looplet.termination_reason"] == "done"

    chat_spans = [s for s in spans if s.name == "chat gpt-6-luna"]
    assert len(chat_spans) == 3
    assert all(s.kind == SPAN_KIND_CLIENT and s.parent_span_id == root.span_id for s in chat_spans)

    run_cmd_span = next(s for s in spans if s.name == "execute_tool run_cmd")
    assert run_cmd_span.status_code == STATUS_CODE_OK
    # Subprocess received the EXACT W3C TRACEPARENT of the execute_tool span!
    assert seen_env_tp == [format_traceparent(run_cmd_span.trace_id, run_cmd_span.span_id)]

    fail_span = next(s for s in spans if s.name == "execute_tool fail_tool")
    assert fail_span.status_code == STATUS_CODE_ERROR
    assert "error.type" in fail_span.attributes

    # Privacy-first defaults: NONE of the secrets appear in exported traces or metrics.
    dumped = json.dumps(exporter.trace_payloads + exporter.metric_payloads)
    for secret in (
        "SECRET_PROMPT_VALUE_789",
        "SECRET_ARG_VALUE_123",
        "SECRET_RESULT_VALUE_999",
        "SECRET_RESPONSE_VALUE_456",
        "SECRET_FAILURE_BOOM",
    ):
        assert secret not in dumped


def test_otel_opt_in_capture_redaction_and_truncation() -> None:
    @tool
    def noisy(*, token: str) -> dict[str, str]:
        """Return a large payload."""
        return {"payload": f"token={token} " + ("X" * 200)}

    tools = tools_from([noisy], include_done=True, done_parameters={"answer": "Answer"})
    llm = MockLLMBackend(
        responses=[
            '{"tool": "noisy", "args": {"token": "API_SECRET"}}',
            '{"tool": "done", "args": {"answer": "finished API_SECRET"}}',
        ]
    )
    exporter = InMemoryOTLPExporter()
    hook = OTelGenAIHook(
        exporter,
        capture_prompts=True,
        capture_responses=True,
        capture_tool_args=True,
        max_tool_result_bytes=40,
        redact=lambda s: s.replace("API_SECRET", "[REDACTED]"),
    )
    run_result(
        llm,
        task="Use API_SECRET carefully",
        tools=tools,
        config=LoopConfig(max_steps=4, use_native_tools=False),
        hooks=[hook],
    )
    dumped = json.dumps(exporter.trace_payloads)
    assert "API_SECRET" not in dumped
    assert "[REDACTED]" in dumped
    noisy_span = next(s for s in exporter.spans if s.name == "execute_tool noisy")
    assert noisy_span.attributes["gen_ai.tool.call.result"].endswith("...[truncated]")
    assert len(noisy_span.attributes["gen_ai.tool.call.result"].encode("utf-8")) <= 40


def test_otlp_file_exporter_writes_valid_jsonl_and_private_mode(tmp_path: Path) -> None:
    out_file = tmp_path / "otel" / "spans.jsonl"
    exporter = OTLPFileExporter(out_file)
    hook = OTelGenAIHook(exporter, agent_name="file-agent")
    tools = tools_from([], include_done=True, done_parameters={"answer": "Answer"})
    llm = MockLLMBackend(responses=['{"tool": "done", "args": {"answer": "ok"}}'])
    run_result(
        llm,
        task="hi",
        tools=tools,
        config=LoopConfig(max_steps=3, use_native_tools=False),
        hooks=[hook],
    )
    assert out_file.is_file()
    if os.name == "posix":
        mode = stat.S_IMODE(out_file.stat().st_mode)
        assert mode == 0o600
    lines = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert any("resourceSpans" in obj for obj in lines)
    assert any("resourceMetrics" in obj for obj in lines)
    assert exporter.exported_spans >= 2


def test_otlp_http_exporter_real_localhost_server_tls_policy_and_resilience(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Remote cleartext http:// is refused unless explicitly allowed.
    with pytest.raises(ValueError, match="cleartext http://"):
        OTLPHttpExporter("http://otel.example.com:4318")
    # Explicit opt-in succeeds.
    remote_ok = OTLPHttpExporter("http://otel.example.com:4318", allow_insecure_http=True)
    assert remote_ok.traces_endpoint == "http://otel.example.com:4318/v1/traces"

    received: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            received.append(
                (self.path, {k.lower(): v for k, v in self.headers.items()}, json.loads(raw))
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-env-auth=secret%20token")
        exporter = OTLPHttpExporter(
            f"http://127.0.0.1:{port}",
            headers={"x-custom": "wave10"},
            timeout=3.0,
        )
        hook = OTelGenAIHook(exporter, agent_name="http-agent")
        tools = tools_from([], include_done=True, done_parameters={"answer": "Answer"})
        llm = MockLLMBackend(responses=['{"tool": "done", "args": {"answer": "done"}}'])
        res = run_result(
            llm,
            task="test http export",
            tools=tools,
            config=LoopConfig(max_steps=3, use_native_tools=False),
            hooks=[hook],
        )
        assert res.completed is True
        assert exporter.exported_spans >= 2
        assert exporter.dropped_spans == 0
        paths = [r[0] for r in received]
        assert "/v1/traces" in paths
        assert "/v1/metrics" in paths
        trace_req = next(r for r in received if r[0] == "/v1/traces")
        assert trace_req[1]["x-env-auth"] == "secret token"
        assert trace_req[1]["x-custom"] == "wave10"
        assert "resourceSpans" in trace_req[2]
    finally:
        server.shutdown()
        server.server_close()

    # Unreachable collector NEVER breaks or denies the loop.
    bad_exporter = OTLPHttpExporter(f"http://127.0.0.1:{port}", timeout=0.5)
    hook_bad = OTelGenAIHook(bad_exporter, agent_name="resilient-agent")
    llm2 = MockLLMBackend(responses=['{"tool": "done", "args": {"answer": "still ok"}}'])
    res2 = run_result(
        llm2,
        task="must survive collector outage",
        tools=tools,
        config=LoopConfig(max_steps=3, use_native_tools=False),
        hooks=[hook_bad],
    )
    assert res2.completed is True
    assert bad_exporter.dropped_spans >= 2
    assert bad_exporter.last_error is not None
    assert "secret token" not in bad_exporter.last_error


def test_otel_sdk_bridge_works_with_both_tracing_hook_and_genai_hook() -> None:
    recorded: list[dict[str, Any]] = []

    class _FakeOTelSpan:
        def __init__(self, name: str, attributes: dict[str, Any], start_time: int | None) -> None:
            self.record: dict[str, Any] = {
                "name": name,
                "attributes": dict(attributes),
                "start_time": start_time,
                "status": None,
                "ended": False,
                "end_time": None,
            }
            recorded.append(self.record)

        def set_status(self, *args: Any) -> None:
            self.record["status"] = args

        def end(self, end_time: int | None = None) -> None:
            self.record["ended"] = True
            self.record["end_time"] = end_time

    class _FakeOTelTracer:
        def start_span(
            self,
            name: str,
            *,
            attributes: dict[str, Any] | None = None,
            start_time: int | None = None,
        ) -> _FakeOTelSpan:
            return _FakeOTelSpan(name, attributes or {}, start_time)

    bridge = OTelSDKBridge(_FakeOTelTracer())
    tools = tools_from([], include_done=True, done_parameters={"answer": "Answer"})

    # 1. Works with TracingHook (fixes broken docs/recipes.md bridge)
    llm1 = MockLLMBackend(responses=['{"tool": "done", "args": {"answer": "ok"}}'])
    res1 = run_result(
        llm1,
        task="tracing hook bridge",
        tools=tools,
        config=LoopConfig(max_steps=3, use_native_tools=False),
        hooks=[TracingHook(bridge)],  # type: ignore[arg-type]
    )
    assert res1.completed is True
    assert any(r["name"] == "loop.run" and r["ended"] for r in recorded)
    assert any(r["name"] == "tool.done" and r["ended"] for r in recorded)

    # 2. Works with OTelGenAIHook
    recorded.clear()
    llm2 = MockLLMBackend(responses=['{"tool": "done", "args": {"answer": "ok"}}'])
    res2 = run_result(
        llm2,
        task="genai hook bridge",
        tools=tools,
        config=LoopConfig(max_steps=3, use_native_tools=False),
        hooks=[OTelGenAIHook(bridge, agent_name="bridged-agent")],
    )
    assert res2.completed is True
    assert any(r["name"] == "invoke_agent bridged-agent" and r["ended"] for r in recorded)


def test_crashing_exporter_never_denies_pre_tool_use_or_breaks_loop() -> None:
    class _BrokenExporter:
        def export_spans(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("exporter crashed")

        def export_metrics(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("metrics crashed")

    @tool
    def ping() -> dict[str, bool]:
        """Ping."""
        return {"pong": True}

    tools = tools_from([ping], include_done=True, done_parameters={"answer": "Answer"})
    llm = MockLLMBackend(
        responses=[
            '{"tool": "ping", "args": {}}',
            '{"tool": "done", "args": {"answer": "survived"}}',
        ]
    )
    res = run_result(
        llm,
        task="survive broken exporter",
        tools=tools,
        config=LoopConfig(max_steps=4, use_native_tools=False),
        hooks=[OTelGenAIHook(_BrokenExporter())],
    )
    assert res.completed is True
    assert res.output is not None
    assert res.output["answer"] == "survived"


@pytest.mark.asyncio
async def test_async_loop_concurrent_tools_and_mcp_traceparent_meta() -> None:
    import asyncio

    @tool(concurrent_safe=True)
    async def slow_tool(*, tag: str) -> dict[str, str]:
        """Async tool."""
        await asyncio.sleep(0.01)
        return {"tag": tag, "tp": trace_context_env().get("TRACEPARENT", "")}

    tools = tools_from([slow_tool], include_done=True, done_parameters={"answer": "Answer"})
    llm = AsyncMockLLMBackend(
        responses=[
            '{"tool": "slow_tool", "args": {"tag": "a"}}',
            '{"tool": "done", "args": {"answer": "async_ok"}}',
        ]
    )
    exporter = InMemoryOTLPExporter()
    hook = OTelGenAIHook(exporter, agent_name="async-agent")
    res = await run_result_async(
        llm,
        task="async trace",
        tools=tools,
        config=LoopConfig(max_steps=4, use_native_tools=False),
        hooks=[hook],
    )
    assert res.completed is True
    assert current_trace_context() is None
    assert any(s.name == "execute_tool slow_tool" for s in exporter.spans)

    # Verify MCP _meta.traceparent injection when a TraceContext is active.
    from looplet.mcp import MCPToolAdapter

    sent_params: list[dict[str, Any]] = []
    adapter = MCPToolAdapter([sys.executable, "-c", "pass"])
    adapter._send_request = lambda method, params=None: (  # type: ignore[method-assign]
        sent_params.append(dict(params or {})),
        {"content": [{"type": "text", "text": '{"ok": true}'}]},
    )[1]
    executor = adapter._make_executor("demo")

    # Inactive context -> no _meta added.
    executor({})
    assert "_meta" not in sent_params[-1]

    # Active context -> _meta.traceparent & _meta.tracestate propagated!
    ctx = TraceContext(
        trace_id="4bf92f3577b34da6a3ce929d0e0e4736",
        span_id="00f067aa0ba902b7",
        tracestate="vendor=1",
    )
    tok = set_trace_context(ctx)
    try:
        executor({})
    finally:
        reset_trace_context(tok)
    assert sent_params[-1]["_meta"] == {
        "traceparent": ctx.traceparent,
        "tracestate": "vendor=1",
    }


def test_otel_extracts_canonical_looplet_usage_and_cache_tokens() -> None:
    from looplet.events import EventPayload, LifecycleEvent

    exporter = InMemoryOTLPExporter()
    hook = OTelGenAIHook(exporter, agent_name="usage-agent", model_name="gpt-6-luna")
    hook.on_event(EventPayload(event=LifecycleEvent.SESSION_START))
    hook.on_event(EventPayload(event=LifecycleEvent.PRE_LLM_CALL, step_num=1))
    hook.on_event(
        EventPayload(
            event=LifecycleEvent.POST_LLM_RESPONSE,
            step_num=1,
            usage={"input": 120, "output": 45, "cache_read": 30, "cache_write": 10},
        )
    )
    hook.on_event(EventPayload(event=LifecycleEvent.STOP, termination_reason="done"))

    chat = next(s for s in exporter.spans if s.name == "chat gpt-6-luna")
    assert chat.attributes["gen_ai.usage.input_tokens"] == 120
    assert chat.attributes["gen_ai.usage.output_tokens"] == 45
    assert chat.attributes["gen_ai.usage.cache_read.input_tokens"] == 30
    assert chat.attributes["gen_ai.usage.cache_creation.input_tokens"] == 10
    assert exporter.metric_payloads
    metric_names = [
        m["name"]
        for batch in exporter.metric_payloads
        for rm in batch["resourceMetrics"]
        for sm in rm["scopeMetrics"]
        for m in sm["metrics"]
    ]
    assert "gen_ai.client.token.usage" in metric_names
    assert "gen_ai.client.operation.duration" in metric_names


def test_otel_extracts_mapping_proxy_and_openai_cached_details() -> None:
    from types import MappingProxyType

    from looplet.events import EventPayload, LifecycleEvent

    exporter = InMemoryOTLPExporter()
    hook = OTelGenAIHook(exporter, agent_name="usage-agent", model_name="gpt-5")
    hook.on_event(EventPayload(event=LifecycleEvent.SESSION_START))
    hook.on_event(EventPayload(event=LifecycleEvent.PRE_LLM_CALL, step_num=1))
    hook.on_event(
        EventPayload(
            event=LifecycleEvent.POST_LLM_RESPONSE,
            step_num=1,
            usage=MappingProxyType(
                {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_tokens_details": MappingProxyType({"cached_tokens": 30}),
                }
            ),
        )
    )
    hook.on_event(EventPayload(event=LifecycleEvent.STOP, termination_reason="done"))

    chat = next(s for s in exporter.spans if s.name == "chat gpt-5")
    assert chat.attributes["gen_ai.usage.input_tokens"] == 70
    assert chat.attributes["gen_ai.usage.output_tokens"] == 20
    assert chat.attributes["gen_ai.usage.cache_read.input_tokens"] == 30


def test_otel_hardening_bool_validation_no_redirect_and_no_symlink(tmp_path: Path) -> None:
    import os

    with pytest.raises(ValueError, match="timeout"):
        OTLPHttpExporter("http://127.0.0.1:4318", timeout=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="max_tool_result_bytes"):
        OTelGenAIHook(InMemoryOTLPExporter(), max_tool_result_bytes=True)  # type: ignore[arg-type]

    # 302 redirects must be refused (never follow HTTPS->HTTP downgrade or SSRF).
    redirect_followed = False

    class _RedirectHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal redirect_followed
            if self.path == "/followed":
                redirect_followed = True
                self.send_response(200)
                self.end_headers()
                return
            self.send_response(302)
            self.send_header("Location", "/followed")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = HTTPServer(("127.0.0.1", 0), _RedirectHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        exporter = OTLPHttpExporter(f"http://127.0.0.1:{port}", timeout=2.0)
        hook = OTelGenAIHook(exporter, agent_name="redirect-test")
        tools = tools_from([], include_done=True, done_parameters={"answer": "Answer"})
        llm = MockLLMBackend(responses=['{"tool": "done", "args": {"answer": "ok"}}'])
        res = run_result(
            llm,
            task="test redirect refusal",
            tools=tools,
            config=LoopConfig(max_steps=3, use_native_tools=False),
            hooks=[hook],
        )
        assert res.completed is True
        assert redirect_followed is False
        assert exporter.exported_spans == 0
        assert exporter.dropped_spans >= 2
        assert exporter.last_error == "HTTPError(302)"
    finally:
        server.shutdown()
        server.server_close()

    # File exporter refuses symlink targets when O_NOFOLLOW is supported.
    if hasattr(os, "O_NOFOLLOW"):
        real_file = tmp_path / "real.jsonl"
        real_file.write_text("do-not-overwrite\n", encoding="utf-8")
        link_file = tmp_path / "link.jsonl"
        link_file.symlink_to(real_file)
        file_exporter = OTLPFileExporter(link_file)
        from looplet.otel import OTLPSpan, new_span_id, new_trace_id

        span = OTLPSpan(
            trace_id=new_trace_id(),
            span_id=new_span_id(),
            name="test",
            start_time_ns=1,
            end_time_ns=2,
        )
        with pytest.raises(OSError):
            file_exporter.export_spans([span])
        assert real_file.read_text(encoding="utf-8") == "do-not-overwrite\n"


def test_otel_genai_hook_propagates_conversation_id_to_child_spans() -> None:
    @tool
    def ping() -> dict[str, bool]:
        """Ping."""
        return {"pong": True}

    exporter = InMemoryOTLPExporter()
    hook = OTelGenAIHook(
        exporter,
        agent_name="conv-agent",
        model_name="test-model",
        conversation_id="conv-child-1",
    )
    tools = tools_from([ping], include_done=True, done_parameters={"answer": "Answer"})
    llm = MockLLMBackend(
        responses=[
            '{"tool": "ping", "args": {}}',
            '{"tool": "done", "args": {"answer": "done"}}',
        ]
    )
    res = run_result(
        llm,
        task="propagate conversation id",
        tools=tools,
        config=LoopConfig(max_steps=4, use_native_tools=False),
        hooks=[hook],
    )
    assert res.completed is True
    assert len(exporter.spans) >= 3
    for span in exporter.spans:
        assert span.attributes.get("gen_ai.conversation.id") == "conv-child-1"
