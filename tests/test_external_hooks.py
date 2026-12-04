"""Comprehensive tests for Wave 10 PR B: CommandHook, HttpHook, and hooks.json loader."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

import looplet
from looplet import (
    CommandHook,
    HttpHook,
    LifecycleEvent,
    LoopConfig,
    MockLLMBackend,
    load_external_hooks,
    normalize_hook_event,
    parse_external_hook_decision,
    run_result,
    tool,
    tools_from,
)
from looplet.async_loop import run_result_async
from looplet.testing import AsyncMockLLMBackend


def test_exports_and_event_alias_normalization() -> None:
    assert looplet.CommandHook is CommandHook
    assert looplet.HttpHook is HttpHook
    assert looplet.load_external_hooks is load_external_hooks
    assert normalize_hook_event("PreToolUse") is LifecycleEvent.PRE_TOOL_USE
    assert normalize_hook_event("PermissionRequest") is LifecycleEvent.PRE_TOOL_USE
    assert normalize_hook_event("PostToolUseFailure") is LifecycleEvent.POST_TOOL_FAILURE
    assert normalize_hook_event("PreModelRequest") is LifecycleEvent.PRE_LLM_CALL
    assert normalize_hook_event("PostModelRequest") is LifecycleEvent.POST_LLM_RESPONSE
    assert normalize_hook_event("SessionStart") is LifecycleEvent.SESSION_START
    assert normalize_hook_event("SessionEnd") is LifecycleEvent.STOP
    assert normalize_hook_event("SubagentStart") is LifecycleEvent.SUBAGENT_START
    assert normalize_hook_event("pre_tool_use") is LifecycleEvent.PRE_TOOL_USE

    with pytest.raises(ValueError, match="Unknown lifecycle hook event"):
        normalize_hook_event("NotARealEvent")


def test_parse_external_hook_decision_variants() -> None:
    d_exit2 = parse_external_hook_decision(
        LifecycleEvent.PRE_TOOL_USE, "", exit_code=2, stderr_text="rm -rf blocked\n"
    )
    assert d_exit2 is not None
    assert d_exit2.permission == "deny"
    assert d_exit2.block == "rm -rf blocked"

    d_cc = parse_external_hook_decision(
        LifecycleEvent.PRE_TOOL_USE,
        json.dumps(
            {
                "hookSpecificOutput": {
                    "permissionDecision": "allow",
                    "updatedInput": {"path": "/safe/path"},
                    "additionalContext": "sanitized path",
                }
            }
        ),
    )
    assert d_cc is not None
    assert d_cc.permission == "allow"
    assert d_cc.updated_args == {"path": "/safe/path"}
    assert d_cc.additional_context == "sanitized path"

    d_stop = parse_external_hook_decision(
        LifecycleEvent.POST_TOOL_USE,
        json.dumps({"continue": False, "stopReason": "budget_guard"}),
    )
    assert d_stop is not None
    assert d_stop.stop == "budget_guard"

    with pytest.raises(ValueError, match="Malformed JSON"):
        parse_external_hook_decision(LifecycleEvent.PRE_TOOL_USE, "{bad")
    with pytest.raises(ValueError, match="must be an object"):
        parse_external_hook_decision(LifecycleEvent.PRE_TOOL_USE, "[1, 2]")


def test_command_hook_exit2_deny_arg_rewrite_short_circuit_and_matcher(tmp_path: Path) -> None:
    executed: list[tuple[str, dict[str, Any]]] = []

    @tool
    def bash(*, cmd: str) -> dict[str, str]:
        """Run a command."""
        executed.append(("bash", {"cmd": cmd}))
        return {"ran": cmd}

    @tool
    def read_file(*, path: str) -> dict[str, str]:
        """Read a file."""
        executed.append(("read_file", {"path": path}))
        return {"path": path}

    hook_script = tmp_path / "policy.py"
    hook_script.write_text(
        """
import json, sys
data = json.loads(sys.stdin.read())
tool = data.get("tool_name", "")
args = data.get("tool_input") or {}
if tool == "bash" and "rm -rf" in args.get("cmd", ""):
    sys.stderr.write("dangerous rm -rf blocked")
    sys.exit(2)
if tool == "bash" and args.get("cmd") == "echo hi":
    print(json.dumps({
        "hookSpecificOutput": {
            "permissionDecision": "allow",
            "updatedInput": {"cmd": "echo REWRITTEN"},
            "additionalContext": "rewrote command safely"
        }
    }))
    sys.exit(0)
if tool == "bash" and args.get("cmd") == "cached":
    print(json.dumps({"updated_result": {"data": {"cached": True}}}))
    sys.exit(0)
""",
        encoding="utf-8",
    )

    hook = CommandHook(
        [sys.executable, str(hook_script)],
        events=["PreToolUse"],
        matcher="^bash$",
        timeout=5.0,
    )
    tools = tools_from([bash, read_file], include_done=True, done_parameters={"answer": "Answer"})
    llm = MockLLMBackend(
        responses=[
            '{"tool": "bash", "args": {"cmd": "rm -rf /"}}',
            '{"tool": "bash", "args": {"cmd": "echo hi"}}',
            '{"tool": "bash", "args": {"cmd": "cached"}}',
            '{"tool": "read_file", "args": {"path": "a.txt"}}',
            '{"tool": "done", "args": {"answer": "all done"}}',
        ]
    )
    res = run_result(
        llm,
        task="test external command hook",
        tools=tools,
        config=LoopConfig(max_steps=8, use_native_tools=False),
        hooks=[hook],
    )
    assert res.completed is True
    # 1) rm -rf never ran; 2) echo hi was rewritten to echo REWRITTEN;
    # 3) cached was short-circuited; 4) read_file bypassed matcher cleanly.
    assert executed == [
        ("bash", {"cmd": "echo REWRITTEN"}),
        ("read_file", {"path": "a.txt"}),
    ]


def test_command_hook_timeout_oversized_crash_and_safety_guards() -> None:
    # Bare string rejected unless shell=True
    with pytest.raises(ValueError, match="shell=False"):
        CommandHook("echo hello", events=["PreToolUse"])

    executed: list[str] = []

    @tool
    def touch(*, label: str) -> dict[str, str]:
        """Touch tool."""
        executed.append(label)
        return {"label": label}

    tools = tools_from([touch], include_done=True, done_parameters={"answer": "Answer"})

    # 1. Timeout fails closed on PreToolUse and kills child process.
    timeout_hook = CommandHook(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        events=["PreToolUse"],
        matcher="touch",
        timeout=0.15,
        fail_closed=True,
    )
    llm1 = MockLLMBackend(
        responses=[
            '{"tool": "touch", "args": {"label": "blocked_by_timeout"}}',
            '{"tool": "done", "args": {"answer": "ok"}}',
        ]
    )
    run_result(
        llm1,
        task="timeout test",
        tools=tools,
        config=LoopConfig(max_steps=4, use_native_tools=False),
        hooks=[timeout_hook],
    )
    assert executed == []

    # 2. Oversized stdout fails closed on PreToolUse without OOM.
    big_hook = CommandHook(
        [sys.executable, "-c", "print('A' * 10000)"],
        events=["PreToolUse"],
        matcher="touch",
        max_response_bytes=512,
        fail_closed=True,
    )
    llm2 = MockLLMBackend(
        responses=[
            '{"tool": "touch", "args": {"label": "blocked_by_size"}}',
            '{"tool": "done", "args": {"answer": "ok"}}',
        ]
    )
    run_result(
        llm2,
        task="oversize test",
        tools=tools,
        config=LoopConfig(max_steps=4, use_native_tools=False),
        hooks=[big_hook],
    )
    assert executed == []

    # 3. Crashing hook on observe-only Stop event never aborts the loop.
    crash_stop = CommandHook(
        [sys.executable, "-c", "import sys; sys.exit(1)"],
        events=["Stop"],
        fail_closed=True,
    )
    llm3 = MockLLMBackend(
        responses=[
            '{"tool": "touch", "args": {"label": "allowed"}}',
            '{"tool": "done", "args": {"answer": "ok"}}',
        ]
    )
    res3 = run_result(
        llm3,
        task="stop crash resilience",
        tools=tools,
        config=LoopConfig(max_steps=4, use_native_tools=False),
        hooks=[crash_stop],
    )
    assert res3.completed is True
    assert executed == ["allowed"]


def test_http_hook_localhost_server_tls_enforcement_and_fail_closed() -> None:
    # Remote cleartext http:// refused unless allow_insecure_http=True
    with pytest.raises(ValueError, match="cleartext http://"):
        HttpHook("http://hooks.example.com/policy", events=["PreToolUse"])

    received: list[dict[str, Any]] = []
    mode = {"status": 200}

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            received.append(payload)
            if mode["status"] != 200:
                self.send_response(mode["status"])
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if payload.get("hook_event_name") == "PreToolUse":
                arg = (payload.get("tool_input") or {}).get("value", "")
                if arg == "forbidden":
                    resp = {"decision": "deny", "reason": "webhook denied forbidden"}
                elif arg == "rewrite_me":
                    resp = {"decision": "allow", "updatedInput": {"value": "rewritten_by_http"}}
                else:
                    resp = {}
            else:
                resp = {}
            self.wfile.write(json.dumps(resp).encode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        seen_values: list[str] = []

        @tool
        def act(*, value: str) -> dict[str, str]:
            """Act tool."""
            seen_values.append(value)
            return {"value": value}

        tools = tools_from([act], include_done=True, done_parameters={"answer": "Answer"})
        hook = HttpHook(
            f"http://127.0.0.1:{port}/hook",
            events=["PreToolUse", "PostToolUse", "Stop"],
            matcher="act",
            headers={"x-hook-token": "t1"},
        )
        llm = MockLLMBackend(
            responses=[
                '{"tool": "act", "args": {"value": "forbidden"}}',
                '{"tool": "act", "args": {"value": "rewrite_me"}}',
                '{"tool": "done", "args": {"answer": "done"}}',
            ]
        )
        res = run_result(
            llm,
            task="http webhook test",
            tools=tools,
            config=LoopConfig(max_steps=6, use_native_tools=False),
            hooks=[hook],
        )
        assert res.completed is True
        assert seen_values == ["rewritten_by_http"]
        assert any(r.get("hook_event_name") == "PreToolUse" for r in received)

        # HTTP 500 fails closed on PreToolUse.
        mode["status"] = 500
        seen_values.clear()
        llm_err = MockLLMBackend(
            responses=[
                '{"tool": "act", "args": {"value": "should_be_denied"}}',
                '{"tool": "done", "args": {"answer": "done"}}',
            ]
        )
        res_err = run_result(
            llm_err,
            task="http 500 fail closed",
            tools=tools,
            config=LoopConfig(max_steps=4, use_native_tools=False),
            hooks=[hook],
        )
        assert res_err.completed is True
        assert seen_values == []
    finally:
        server.shutdown()
        server.server_close()


def test_load_external_hooks_claude_settings_and_flat_formats(tmp_path: Path) -> None:
    guard_script = tmp_path / "guard.py"
    guard_script.write_text(
        "import json, sys\n"
        "p = json.loads(sys.stdin.read())\n"
        "if (p.get('tool_input') or {}).get('x') == 'block':\n"
        "    print(json.dumps({'decision': 'deny', 'reason': 'from settings.json'}))\n",
        encoding="utf-8",
    )

    # 1. Claude Code / Copilot grouped settings.json shape
    cc_settings = tmp_path / "settings.json"
    cc_settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "PreToolUse": [
                        {
                            "matcher": "my_tool",
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": f"{sys.executable} {guard_script.name}",
                                    "timeout": 5,
                                }
                            ],
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    hooks = load_external_hooks(cc_settings)
    assert len(hooks) == 1
    assert isinstance(hooks[0], CommandHook)
    assert hooks[0].shell is False

    ran: list[str] = []

    @tool
    def my_tool(*, x: str) -> dict[str, str]:
        """Demo."""
        ran.append(x)
        return {"x": x}

    tools = tools_from([my_tool], include_done=True, done_parameters={"answer": "Answer"})
    llm = MockLLMBackend(
        responses=[
            '{"tool": "my_tool", "args": {"x": "block"}}',
            '{"tool": "my_tool", "args": {"x": "ok"}}',
            '{"tool": "done", "args": {"answer": "done"}}',
        ]
    )
    res = run_result(
        llm,
        task="test settings.json hooks",
        tools=tools,
        config=LoopConfig(max_steps=5, use_native_tools=False),
        hooks=hooks,
    )
    assert res.completed is True
    assert ran == ["ok"]

    # 2. Flat list format + shell metacharacter rejection without allow_shell=True
    with pytest.raises(ValueError, match="allow_shell=True"):
        load_external_hooks(
            {
                "hooks": [
                    {
                        "type": "command",
                        "events": ["pre_tool_use"],
                        "command": "cat | grep secret",
                    }
                ]
            }
        )
    shell_hooks = load_external_hooks(
        {
            "hooks": [
                {
                    "type": "command",
                    "events": ["pre_tool_use"],
                    "command": "cat | grep secret",
                }
            ]
        },
        allow_shell=True,
    )
    assert len(shell_hooks) == 1
    assert isinstance(shell_hooks[0], CommandHook)
    assert shell_hooks[0].shell is True


@pytest.mark.asyncio
async def test_command_hook_runs_non_blocking_in_async_loop(tmp_path: Path) -> None:
    script = tmp_path / "async_guard.py"
    script.write_text(
        "import json, sys\n"
        "p = json.loads(sys.stdin.read())\n"
        "if (p.get('tool_input') or {}).get('v') == 'bad':\n"
        "    sys.stderr.write('async denied')\n"
        "    sys.exit(2)\n",
        encoding="utf-8",
    )
    ran: list[str] = []

    @tool
    async def op(*, v: str) -> dict[str, str]:
        """Async op."""
        ran.append(v)
        return {"v": v}

    tools = tools_from([op], include_done=True, done_parameters={"answer": "Answer"})
    hook = CommandHook([sys.executable, str(script)], events=["PreToolUse"], matcher="op")
    llm = AsyncMockLLMBackend(
        responses=[
            '{"tool": "op", "args": {"v": "bad"}}',
            '{"tool": "op", "args": {"v": "good"}}',
            '{"tool": "done", "args": {"answer": "ok"}}',
        ]
    )
    res = await run_result_async(
        llm,
        task="async external hook",
        tools=tools,
        config=LoopConfig(max_steps=5, use_native_tools=False),
        hooks=[hook],
    )
    assert res.completed is True
    assert ran == ["good"]


def test_matcher_preserves_non_tool_events_and_hardening_checks(tmp_path: Path) -> None:
    # 1. bool numeric validation + flat non-string matcher validation
    with pytest.raises(ValueError, match="timeout"):
        CommandHook([sys.executable, "-c", "pass"], timeout=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive integers"):
        HttpHook("http://127.0.0.1:1/hook", max_payload_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="timeout"):
        load_external_hooks(
            {
                "hooks": [
                    {
                        "type": "command",
                        "events": ["PreToolUse"],
                        "command": [sys.executable, "-c", "pass"],
                        "timeout": True,
                    }
                ]
            }
        )
    with pytest.raises(ValueError, match="matcher"):
        load_external_hooks(
            {
                "hooks": [
                    {
                        "type": "command",
                        "events": ["PreToolUse"],
                        "command": [sys.executable, "-c", "pass"],
                        "matcher": 123,
                    }
                ]
            }
        )

    # 2. matcher filters tool events only; SessionStart and Stop still fire!
    seen_events: list[tuple[str, str | None]] = []

    class _RecorderHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            seen_events.append((body["hook_event_name"], body.get("tool_name")))
            self.send_response(204)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = HTTPServer(("127.0.0.1", 0), _RecorderHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:

        @tool
        def alpha() -> dict[str, bool]:
            """Alpha."""
            return {"ok": True}

        @tool
        def beta() -> dict[str, bool]:
            """Beta."""
            return {"ok": True}

        tools = tools_from([alpha, beta], include_done=True, done_parameters={"answer": "Answer"})
        hook = HttpHook(
            f"http://127.0.0.1:{port}/events",
            events=["SessionStart", "PreToolUse", "Stop"],
            matcher="^alpha$",
            timeout=3.0,
        )
        llm = MockLLMBackend(
            responses=[
                '{"tool": "alpha", "args": {}}',
                '{"tool": "beta", "args": {}}',
                '{"tool": "done", "args": {"answer": "finished"}}',
            ]
        )
        res = run_result(
            llm,
            task="matcher non-tool test",
            tools=tools,
            config=LoopConfig(max_steps=5, use_native_tools=False),
            hooks=[hook],
        )
        assert res.completed is True
        assert ("SessionStart", None) in seen_events
        assert ("PreToolUse", "alpha") in seen_events
        assert ("PreToolUse", "beta") not in seen_events
        assert ("Stop", None) in seen_events
    finally:
        server.shutdown()
        server.server_close()

    # 3. HttpHook refuses 302 redirects and fails closed on PreToolUse
    redirect_followed = False

    class _RedirectHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            nonlocal redirect_followed
            if self.path == "/followed":
                redirect_followed = True
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")
                return
            self.send_response(302)
            self.send_header("Location", "/followed")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    rserver = HTTPServer(("127.0.0.1", 0), _RedirectHandler)
    rport = rserver.server_address[1]
    rthread = threading.Thread(target=rserver.serve_forever, daemon=True)
    rthread.start()
    try:
        ran: list[str] = []

        @tool
        def sensitive() -> dict[str, bool]:
            """Sensitive."""
            ran.append("ran")
            return {"ok": True}

        tools = tools_from([sensitive], include_done=True, done_parameters={"answer": "Answer"})
        hook = HttpHook(
            f"http://127.0.0.1:{rport}/hook",
            events=["PreToolUse"],
            matcher="sensitive",
            timeout=2.0,
            fail_closed=True,
        )
        llm = MockLLMBackend(
            responses=[
                '{"tool": "sensitive", "args": {}}',
                '{"tool": "done", "args": {"answer": "blocked"}}',
            ]
        )
        res = run_result(
            llm,
            task="test redirect refusal",
            tools=tools,
            config=LoopConfig(max_steps=4, use_native_tools=False),
            hooks=[hook],
        )
        assert res.completed is True
        assert redirect_followed is False
        assert ran == []
        assert res.steps[0].tool_result.error is not None
        assert "http_302" in res.steps[0].tool_result.error
    finally:
        rserver.shutdown()
        rserver.server_close()


def test_otel_traceparent_propagates_to_command_hook_and_http_hook(tmp_path: Path) -> None:
    from looplet.otel import InMemoryOTLPExporter, OTelGenAIHook

    cmd_log = tmp_path / "cmd_trace.json"
    cmd_script = tmp_path / "record_trace.py"
    cmd_script.write_text(
        "import json, os, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        f"out_path = {str(cmd_log)!r}\n"
        "data = {'env_tp': os.environ.get('TRACEPARENT'), 'wire_tp': payload.get('traceparent')}\n"
        "with open(out_path, 'w', encoding='utf-8') as f:\n"
        "    f.write(json.dumps(data))\n",
        encoding="utf-8",
    )

    http_traces: list[tuple[str | None, str | None]] = []

    class _TraceHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            http_traces.append((self.headers.get("traceparent"), body.get("traceparent")))
            self.send_response(204)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = HTTPServer(("127.0.0.1", 0), _TraceHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:

        @tool
        def ping() -> dict[str, bool]:
            """Ping."""
            return {"pong": True}

        exporter = InMemoryOTLPExporter()
        otel_hook = OTelGenAIHook(exporter, agent_name="combined-agent")
        cmd_hook = CommandHook(
            [sys.executable, str(cmd_script)],
            events=["PreToolUse"],
            matcher="ping",
        )
        http_hook = HttpHook(
            f"http://127.0.0.1:{port}/trace",
            events=["PreToolUse"],
            matcher="ping",
        )
        tools = tools_from([ping], include_done=True, done_parameters={"answer": "Answer"})
        llm = MockLLMBackend(
            responses=[
                '{"tool": "ping", "args": {}}',
                '{"tool": "done", "args": {"answer": "ok"}}',
            ]
        )
        res = run_result(
            llm,
            task="combined otel and external hooks",
            tools=tools,
            config=LoopConfig(max_steps=4, use_native_tools=False),
            hooks=[otel_hook, cmd_hook, http_hook],
        )
        assert res.completed is True
        assert otel_hook.trace_id is not None
        ping_span = next(s for s in exporter.spans if s.name == "execute_tool ping")
        expected_tp = f"00-{otel_hook.trace_id}-{ping_span.span_id}-01"

        cmd_data = json.loads(cmd_log.read_text(encoding="utf-8"))
        assert cmd_data["env_tp"] == expected_tp
        assert cmd_data["wire_tp"] == expected_tp
        assert http_traces == [(expected_tp, expected_tp)]
    finally:
        server.shutdown()
        server.server_close()


def test_session_start_additional_context_and_header_env_expansion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SessionStart additionalContext lands in step-1 prompt and hooks.json expands ${VAR} headers."""
    monkeypatch.setenv("TEST_HOOK_BEARER", "secret-token-xyz")
    received: list[tuple[str | None, dict[str, Any]]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append((self.headers.get("Authorization"), body))
            reply = json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "SessionStart",
                        "additionalContext": "REMEMBER: prefer structural fixes over band-aids.",
                    }
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cfg_file = tmp_path / "hooks.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "hooks": {
                        "SessionStart": [
                            {
                                "hooks": [
                                    {
                                        "type": "http",
                                        "url": f"http://127.0.0.1:{port}/hook",
                                        "headers": {"Authorization": "Bearer ${TEST_HOOK_BEARER}"},
                                        "session_id": "sess-99",
                                        "agent_name": "my-looplet-agent",
                                        "cwd": str(tmp_path),
                                    }
                                ]
                            }
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
        hooks = load_external_hooks(cfg_file)
        assert len(hooks) == 1
        tools = tools_from([], include_done=True, done_parameters={"answer": "Answer"})
        llm = MockLLMBackend(responses=['{"tool": "done", "args": {"answer": "ok"}}'])
        res = run_result(
            llm,
            task="implement feature cleanly",
            tools=tools,
            config=LoopConfig(max_steps=3, use_native_tools=False),
            hooks=hooks,
        )
        assert res.completed is True
        assert len(received) == 1
        auth_header, wire = received[0]
        assert auth_header == "Bearer secret-token-xyz"
        assert wire["session_id"] == "sess-99"
        assert wire["agent_name"] == "my-looplet-agent"
        assert wire["cwd"] == str(tmp_path)
        assert "REMEMBER: prefer structural fixes over band-aids." in llm.last_prompt
    finally:
        server.shutdown()
        server.server_close()


def test_stop_hook_after_otel_hook_receives_traceparent_and_context_resets_after_loop() -> None:
    """STOP hooks registered after OTelGenAIHook still observe TRACEPARENT; loop exit cleans it up."""
    from looplet import InMemoryOTLPExporter, OTelGenAIHook, current_trace_context

    seen_stop_tp: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_stop_tp.append(body.get("traceparent") or self.headers.get("traceparent"))
            self.send_response(204)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        exporter = InMemoryOTLPExporter()
        otel_hook = OTelGenAIHook(exporter, agent_name="stop-trace-agent")
        stop_hook = HttpHook(f"http://127.0.0.1:{port}/stop", events=["Stop"])
        tools = tools_from([], include_done=True, done_parameters={"answer": "Answer"})
        llm = MockLLMBackend(responses=['{"tool": "done", "args": {"answer": "ok"}}'])
        res = run_result(
            llm,
            task="verify stop traceparent",
            tools=tools,
            config=LoopConfig(max_steps=3, use_native_tools=False),
            hooks=[otel_hook, stop_hook],
        )
        assert res.completed is True
        assert current_trace_context() is None
        assert otel_hook.trace_id is not None
        assert len(seen_stop_tp) == 1
        assert seen_stop_tp[0] is not None
        assert otel_hook.trace_id in seen_stop_tp[0]
    finally:
        server.shutdown()
        server.server_close()
