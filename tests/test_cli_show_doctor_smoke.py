"""Smoke tests for ``looplet show``, ``looplet inspect`` traces, ``--version``, and ``looplet doctor``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from looplet import (
    BaseToolRegistry,
    DefaultState,
    LoopConfig,
    composable_loop,
)
from looplet.__main__ import main as cli_main
from looplet.artifact_compat import ARTIFACT_DESCRIPTOR
from looplet.evals import EvalHook, EvalResult, eval_mark, save_eval_run
from looplet.provenance import ProvenanceSink
from looplet.testing import MockLLMBackend
from looplet.tools import ToolSpec


def _make_tools() -> BaseToolRegistry:
    tools = BaseToolRegistry()
    tools.register(
        ToolSpec(
            name="add",
            description="Add two integers",
            parameters={"a": "int", "b": "int"},
            execute=lambda *, a, b: {"sum": a + b},
        )
    )
    tools.register(
        ToolSpec(
            name="done",
            description="Finish",
            parameters={"answer": "str"},
            execute=lambda *, answer: {"answer": answer},
        )
    )
    return tools


def _captured_dir(tmp_path: Path, *, task: dict | None = None) -> Path:
    """Capture a small scripted run and return the trace directory."""
    responses = [
        '{"tool":"add","args":{"a":1,"b":2},"reasoning":"s1"}',
        '{"tool":"add","args":{"a":3,"b":4},"reasoning":"s2"}',
        '{"tool":"done","args":{"answer":"ok"},"reasoning":"end"}',
    ]
    sink = ProvenanceSink(dir=tmp_path / "run_1")
    llm = sink.wrap_llm(MockLLMBackend(responses=responses))
    for _ in composable_loop(
        llm=llm,
        tools=_make_tools(),
        state=DefaultState(max_steps=5),
        hooks=[sink.trajectory_hook()],
        config=LoopConfig(max_steps=5, use_native_tools=False),
        task=task,
    ):
        pass
    return sink.flush()


class TestShowCLISmoke:
    @pytest.mark.parametrize("command", ["show", "inspect"])
    @pytest.mark.parametrize("json_output", [False, True])
    @pytest.mark.parametrize(
        "field",
        [
            "run_id",
            "termination_reason",
            "tool",
            "args_summary",
            "error",
            "result",
            "failure_mode",
            "call_index",
            "step_number",
            "total_items",
            "step_error",
            "result_args",
        ],
    )
    def test_saved_result_controls_are_inert_without_changing_evidence(
        self, tmp_path, capsys, command, json_output, field
    ):
        trace_dir = _captured_dir(tmp_path)
        payload = "probe\x1b[2K\r\b\a\x9b2K\x7f\x00\u03bb\n\tok"
        visible = "probe\\x1b[2K\\r\\x08\\x07\\x9b2K\\x7f\\x00\u03bb\n\tok"
        trajectory_path = trace_dir / "trajectory.json"
        trajectory = json.loads(trajectory_path.read_text())
        terminal = trajectory["steps"][-1]
        if field in {"run_id", "termination_reason"}:
            trajectory[field] = payload
        elif field == "tool":
            terminal["tool_call"]["tool"] = payload
        elif field == "args_summary":
            terminal["args_summary"] = payload
        elif field == "error":
            terminal["tool_result"]["error"] = payload
        elif field == "result":
            terminal["tool_result"]["data"] = payload
        elif field == "failure_mode":
            trajectory["failure_modes"] = [payload]
        elif field == "step_number":
            terminal["step_num"] = payload
        elif field == "total_items":
            terminal["tool_result"]["data"] = {"observed": "marker"}
            terminal["tool_result"]["total_items"] = payload
        elif field == "step_error":
            terminal["error"] = payload
        elif field == "result_args":
            terminal.pop("args_summary", None)
            terminal["tool_result"]["args"] = payload
        else:
            terminal["llm_call_indices"] = [payload]
        trajectory_path.write_text(json.dumps(trajectory), encoding="utf-8")
        before = {path.name: path.read_bytes() for path in trace_dir.iterdir() if path.is_file()}

        assert cli_main([command, str(trace_dir), *(["--json"] if json_output else [])]) == 0
        output = capsys.readouterr().out
        assert not any(
            (ord(character) < 32 and character not in "\n\t") or 127 <= ord(character) < 160
            for character in output
        )
        if json_output:
            assert json.loads(output)["trajectory"] == trajectory
        else:
            assert visible in output
        assert {
            path.name: path.read_bytes() for path in trace_dir.iterdir() if path.is_file()
        } == before

    @pytest.mark.parametrize("command", ["show", "inspect"])
    @pytest.mark.parametrize("json_output", [False, True])
    @pytest.mark.parametrize("legacy", [False, True])
    @pytest.mark.parametrize("relative", [False, True])
    @pytest.mark.parametrize(
        "filename", ["trajectory.json", "manifest.jsonl", "evals.json", "artifacts.json"]
    )
    @pytest.mark.parametrize("destination", ["outside", "inside", "broken"])
    def test_trace_component_links_are_contained_before_open(
        self,
        tmp_path,
        capsys,
        monkeypatch,
        command,
        json_output,
        legacy,
        relative,
        filename,
        destination,
    ):
        trace_dir = _captured_dir(tmp_path)
        if legacy:
            (trace_dir / ARTIFACT_DESCRIPTOR).unlink()
        selected = trace_dir / filename
        if filename in {"evals.json", "artifacts.json"}:
            selected.write_text("[]" if filename == "evals.json" else "{}", encoding="utf-8")
        content = selected.read_bytes()
        parent = (
            tmp_path / f"{trace_dir.name}-private"
            if destination == "outside"
            else trace_dir / "payloads"
        )
        parent.mkdir()
        target = parent / filename
        if destination != "broken":
            target.write_bytes(content)
        selected.unlink()
        link = (
            Path("..") / parent.name / filename
            if destination == "outside"
            else Path("payloads") / filename
        )
        selected.symlink_to(link if relative else target)
        before = {
            path.relative_to(trace_dir).as_posix(): path.read_bytes()
            for path in trace_dir.rglob("*")
            if path.is_file() and not path.is_symlink()
        }
        opened = []
        open_path = Path.open

        def record_open(path, *arguments, **keywords):
            if path.resolve() == target.resolve():
                opened.append(str(path))
            return open_path(path, *arguments, **keywords)

        with monkeypatch.context() as patcher:
            patcher.setattr(Path, "open", record_open)
            status = cli_main([command, str(trace_dir), *(["--json"] if json_output else [])])
        captured = capsys.readouterr()
        if not legacy and filename in {"evals.json", "artifacts.json"}:
            assert status == 0
            assert opened == []
            if json_output:
                assert set(json.loads(captured.out)) == {"trajectory", "manifest"}
            else:
                assert "saved evals:" not in captured.out
        elif destination == "inside":
            assert status == 0
            assert opened
            if json_output:
                assert json.loads(captured.out)["trajectory"]["termination_reason"] == "done"
        else:
            assert status == 1, {"opened": opened}
            assert opened == []
            assert captured.out == ""
            assert captured.err
        assert selected.readlink() == (link if relative else target)
        assert {
            path.relative_to(trace_dir).as_posix(): path.read_bytes()
            for path in trace_dir.rglob("*")
            if path.is_file() and not path.is_symlink()
        } == before
        if destination != "broken":
            assert target.read_bytes() == content

    @pytest.mark.parametrize("command", ["show", "inspect"])
    @pytest.mark.parametrize("json_output", [False, True])
    def test_all_terminal_controls_keep_json_and_layout_lossless(
        self, tmp_path, capsys, command, json_output
    ):
        payload = "unicode \u03bb\n\t" + "".join(
            chr(number) for number in (*range(32), *range(127, 160))
        )
        trajectory = {
            "termination_reason": "done",
            "steps": [{"tool_result": {"data": payload}}],
        }
        selected = tmp_path / "trajectory.json"
        selected.write_text(json.dumps(trajectory), encoding="utf-8")
        before = selected.read_bytes()

        assert cli_main([command, str(tmp_path), *(["--json"] if json_output else [])]) == 0
        output = capsys.readouterr().out
        assert not any(
            (ord(character) < 32 and character not in "\n\t") or 127 <= ord(character) < 160
            for character in output
        )
        if json_output:
            assert json.loads(output)["trajectory"] == trajectory
        else:
            assert "result:\nunicode \u03bb\n\t" in output
            for escaped in ("\\x00", "\\x1b", "\\x7f", "\\x9b", "\\x9f", "\\r"):
                assert escaped in output
        assert selected.read_bytes() == before

    @pytest.mark.parametrize("command", ["show", "inspect"])
    @pytest.mark.parametrize("json_output", [False, True])
    @pytest.mark.parametrize(
        "fault",
        [
            "missing",
            "empty",
            "trajectory_parse",
            "trajectory_shape",
            "manifest_parse",
            "manifest_shape",
            "manifest_read",
            "descriptor",
            "eval_parse",
        ],
    )
    def test_trace_diagnostic_controls_are_inert(
        self, tmp_path, capsys, command, json_output, fault
    ):
        trace_dir = tmp_path / "trace\x1b[2K\r\a"
        if fault != "missing":
            trace_dir.mkdir()
        if fault == "trajectory_parse":
            (trace_dir / "trajectory.json").write_text("not JSON", encoding="utf-8")
        elif fault == "trajectory_shape":
            (trace_dir / "trajectory.json").write_text("[]", encoding="utf-8")
        elif fault == "manifest_parse":
            (trace_dir / "manifest.jsonl").write_text("not JSON", encoding="utf-8")
        elif fault == "manifest_shape":
            (trace_dir / "manifest.jsonl").write_text("[]", encoding="utf-8")
        elif fault == "manifest_read":
            (trace_dir / "manifest.jsonl").mkdir()
        elif fault == "descriptor":
            (trace_dir / ARTIFACT_DESCRIPTOR).write_text("{}", encoding="utf-8")
        elif fault == "eval_parse":
            (trace_dir / "trajectory.json").write_text('{"steps":[]}', encoding="utf-8")
            (trace_dir / "evals.json").write_text("not JSON", encoding="utf-8")
        before = {
            path.relative_to(trace_dir).as_posix(): path.read_bytes()
            for path in trace_dir.rglob("*")
            if path.is_file()
        }

        assert cli_main([command, str(trace_dir), *(["--json"] if json_output else [])]) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err
        assert not any(
            (ord(character) < 32 and character not in "\n\t") or 127 <= ord(character) < 160
            for character in captured.err
        )
        assert {
            path.relative_to(trace_dir).as_posix(): path.read_bytes()
            for path in trace_dir.rglob("*")
            if path.is_file()
        } == before

    @pytest.mark.parametrize("command", ["show", "inspect"])
    @pytest.mark.parametrize(
        "step_durations,call_durations,total_ms",
        [([None, 4], [8, None], 4), ([None], [None, 8], 8), ([None], [None], 0)],
    )
    def test_nullable_timings_render_without_changing_trace(
        self, tmp_path, capsys, command, step_durations, call_durations, total_ms
    ):
        trajectory = {
            "run_id": "nullable-timing",
            "steps": [
                {"step_num": index, "duration_ms": duration}
                for index, duration in enumerate(step_durations, start=1)
            ],
        }
        calls = [
            {"duration_ms": duration, "prompt_chars": None, "response_chars": None}
            for duration in call_durations
        ]
        (tmp_path / "trajectory.json").write_text(json.dumps(trajectory))
        (tmp_path / "manifest.jsonl").write_text("\n".join(json.dumps(call) for call in calls))

        assert cli_main([command, str(tmp_path)]) == 0
        assert f"{total_ms}ms" in capsys.readouterr().out.splitlines()[0]
        assert cli_main([command, str(tmp_path), "--json"]) == 0
        assert json.loads(capsys.readouterr().out) == {
            "trajectory": trajectory,
            "manifest": calls,
        }
        assert json.loads((tmp_path / "trajectory.json").read_text()) == trajectory

    def test_show_renders_summary(self, tmp_path: Path, capsys):
        trace_dir = _captured_dir(tmp_path)
        rc = cli_main(["show", str(trace_dir)])
        assert rc == 0
        out = capsys.readouterr().out
        assert "done" in out
        assert "3 steps" in out
        assert "LLM:" in out
        assert "add" in out

    @pytest.mark.parametrize("command", ["show", "inspect"])
    @pytest.mark.parametrize("json_output", [False, True])
    @pytest.mark.parametrize("legacy", [False, True])
    @pytest.mark.parametrize("controls", [False, True])
    def test_saved_eval_evidence_is_visible_without_execution(
        self, tmp_path, capsys, command, json_output, legacy, controls
    ):
        calls = {"grader": 0, "collector": 0}
        suffix = " \x1b[2K\r\a\x9b2K\u03bb" if controls else ""

        @eval_mark("required")
        def eval_content(ctx):
            calls["grader"] += 1
            return EvalResult(
                name="eval_content" + suffix,
                score=0.0,
                label="fail" + suffix,
                explanation="The output file is missing." + suffix,
                details=["Expected hello in result.txt." + suffix],
                metrics={"observed" + suffix: 0.0},
            )

        def collect_content(state):
            calls["collector"] += 1
            return {"content": None}

        hook = EvalHook(evaluators=[eval_content], collectors=[collect_content])
        sink = ProvenanceSink(dir=tmp_path / "trace")
        list(
            composable_loop(
                llm=sink.wrap_llm(
                    MockLLMBackend(['{"tool":"done","args":{"answer":"Task complete."}}'])
                ),
                tools=_make_tools(),
                hooks=[sink.trajectory_hook(), hook],
                config=LoopConfig(use_native_tools=False),
            )
        )
        trace_dir = sink.flush()
        save_eval_run(trace_dir, eval_hook=hook)
        if legacy:
            (trace_dir / ARTIFACT_DESCRIPTOR).unlink()
        original = {path.name: path.read_bytes() for path in trace_dir.iterdir() if path.is_file()}
        arguments = [command, str(trace_dir), *(["--json"] if json_output else [])]

        assert cli_main(arguments) == 0
        rendered = capsys.readouterr().out
        assert not any(
            (ord(character) < 32 and character not in "\n\t") or 127 <= ord(character) < 160
            for character in rendered
        )
        if json_output:
            payload = json.loads(rendered)
            assert payload["evals"] == json.loads((trace_dir / "evals.json").read_text())
            assert payload["artifacts"] == {"content": None}
        else:
            assert "done" in rendered
            assert "saved evals:" in rendered
            assert "eval_content" in rendered
            assert "fail" in rendered
            assert "The output file is missing." in rendered
            assert "Expected hello in result.txt." in rendered
            assert '"content": null' in rendered
            if controls:
                assert "\\x1b[2K\\r\\x07\\x9b2K\u03bb" in rendered
        assert calls == {"grader": 1, "collector": 1}
        assert {
            path.name: path.read_bytes() for path in trace_dir.iterdir() if path.is_file()
        } == original

    @pytest.mark.parametrize("json_output", [False, True])
    def test_saved_eval_evidence_accepts_forward_compatible_records(self, capsys, json_output):
        trace_dir = Path(__file__).parent / "fixtures" / "artifact_compat" / "v1_eval_run"
        arguments = ["inspect", str(trace_dir), *(["--json"] if json_output else [])]

        assert cli_main(arguments) == 0
        rendered = capsys.readouterr().out
        if json_output:
            assert json.loads(rendered)["evals"] == json.loads(
                (trace_dir / "evals.json").read_text()
            )
        else:
            assert "saved evals:" in rendered
            assert "eval_tests_pass" in rendered

    @pytest.mark.parametrize("json_output", [False, True])
    def test_saved_eval_evidence_rejects_corrupt_files(self, tmp_path, capsys, json_output):
        trace_dir = _captured_dir(tmp_path)
        (trace_dir / ARTIFACT_DESCRIPTOR).unlink()
        (trace_dir / "evals.json").write_text("not JSON")
        arguments = ["inspect", str(trace_dir), *(["--json"] if json_output else [])]

        assert cli_main(arguments) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "could not read saved eval evidence" in captured.err
        assert "evals.json" in captured.err
        assert "Traceback" not in captured.err

    @pytest.mark.parametrize("json_output", [False, True])
    def test_provenance_ignores_undeclared_eval_files(self, tmp_path, capsys, json_output):
        trace_dir = _captured_dir(tmp_path)
        (trace_dir / "evals.json").write_text("not JSON")
        (trace_dir / "artifacts.json").write_text("not JSON")
        arguments = ["inspect", str(trace_dir), *(["--json"] if json_output else [])]

        assert cli_main(arguments) == 0
        rendered = capsys.readouterr().out
        if json_output:
            assert set(json.loads(rendered)) == {"trajectory", "manifest"}
        else:
            assert "saved evals:" not in rendered
            assert "artifacts:" not in rendered

    @pytest.mark.parametrize("command", ["show", "inspect"])
    @pytest.mark.parametrize("terminal_tool", ["done", "finish"])
    def test_renders_complete_final_result(self, tmp_path, capsys, command, terminal_tool):
        output = {"answer": "The payment service is owned by fintech-platform."}
        tools = BaseToolRegistry()
        tools.register(
            ToolSpec(
                name=terminal_tool,
                description="Finish the task.",
                parameters={"answer": "str"},
                execute=lambda *, answer: {"answer": answer},
            )
        )
        sink = ProvenanceSink(dir=tmp_path / "trace")
        backend = sink.wrap_llm(
            MockLLMBackend([json.dumps({"tool": terminal_tool, "args": output})])
        )
        list(
            composable_loop(
                llm=backend,
                tools=tools,
                config=LoopConfig(done_tool=terminal_tool, use_native_tools=False),
                hooks=[sink.trajectory_hook()],
            )
        )
        trace_dir = sink.flush()
        original = (trace_dir / "trajectory.json").read_bytes()

        assert cli_main([command, str(trace_dir)]) == 0
        rendered = capsys.readouterr().out
        assert "result:" in rendered
        assert json.dumps(output, indent=2) in rendered
        assert cli_main([command, str(trace_dir), "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["trajectory"] == json.loads(original)
        assert (trace_dir / "trajectory.json").read_bytes() == original

    @pytest.mark.parametrize("command", ["show", "inspect"])
    @pytest.mark.parametrize(
        "output", ["A complete answer with more than thirty characters.", [], 0, False]
    )
    def test_renders_scalar_and_list_final_results(self, tmp_path, capsys, command, output):
        trajectory = {
            "termination_reason": "done",
            "steps": [{"tool_result": {"data": output}}],
        }
        (tmp_path / "trajectory.json").write_text(json.dumps(trajectory))

        assert cli_main([command, str(tmp_path)]) == 0
        rendered = capsys.readouterr().out
        expected = output if isinstance(output, str) else json.dumps(output, indent=2)
        assert f"result:\n{expected}\n" in rendered

    @pytest.mark.parametrize("command", ["show", "inspect"])
    @pytest.mark.parametrize(
        "reason, output, result_error, step_error",
        [
            ("budget", {"answer": "partial"}, None, None),
            ("cancelled", {"answer": "partial"}, None, None),
            ("error", {"answer": "partial"}, None, None),
            ("done", {"rejected": True, "reason": "Check failed."}, None, None),
            ("done", {"answer": "partial"}, "Tool failed.", None),
            ("done", {"answer": "partial"}, None, "Step failed."),
            ("done", None, None, None),
        ],
    )
    def test_does_not_label_nonfinal_output_as_result(
        self, tmp_path, capsys, command, reason, output, result_error, step_error
    ):
        trajectory = {
            "termination_reason": reason,
            "steps": [
                {"tool_result": {"data": output, "error": result_error}, "error": step_error}
            ],
        }
        (tmp_path / "trajectory.json").write_text(json.dumps(trajectory))

        assert cli_main([command, str(tmp_path)]) == 0
        assert "result:" not in capsys.readouterr().out

    def test_show_json_preserves_trace_artifacts(self, tmp_path: Path, capsys):
        trace_dir = _captured_dir(tmp_path)

        rc = cli_main(["show", str(trace_dir), "--json"])

        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["trajectory"] == json.loads((trace_dir / "trajectory.json").read_text())
        assert payload["manifest"] == [
            json.loads(line)
            for line in (trace_dir / "manifest.jsonl").read_text().splitlines()
            if line.strip()
        ]

    def test_show_missing_dir(self, tmp_path: Path, capsys):
        rc = cli_main(["show", str(tmp_path / "no-such-dir")])
        assert rc == 1
        err = capsys.readouterr().err
        assert "does not exist" in err

    def test_show_empty_dir(self, tmp_path: Path, capsys):
        empty = tmp_path / "empty"
        empty.mkdir()
        rc = cli_main(["show", str(empty)])
        assert rc == 1
        err = capsys.readouterr().err
        assert "not a trace directory" in err

    def test_show_tolerates_missing_trajectory(self, tmp_path: Path, capsys):
        """With only manifest.jsonl present, `show` still prints LLM summary."""
        trace_dir = _captured_dir(tmp_path)
        (trace_dir / "trajectory.json").unlink()
        (trace_dir / ARTIFACT_DESCRIPTOR).unlink()
        rc = cli_main(["show", str(trace_dir)])
        assert rc == 0
        out = capsys.readouterr().out
        assert "LLM:" in out

    def test_show_json_tolerates_missing_trajectory(self, tmp_path: Path, capsys):
        trace_dir = _captured_dir(tmp_path)
        (trace_dir / "trajectory.json").unlink()
        (trace_dir / ARTIFACT_DESCRIPTOR).unlink()

        rc = cli_main(["show", str(trace_dir), "--json"])

        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["trajectory"] is None
        assert len(payload["manifest"]) == 3

    def test_show_rejects_nonobject_trajectory(self, tmp_path: Path, capsys):
        trace_dir = tmp_path / "trace"
        trace_dir.mkdir()
        (trace_dir / "trajectory.json").write_text("[1]\n")

        rc = cli_main(["show", str(trace_dir)])

        assert rc == 1
        captured = capsys.readouterr()
        assert "expected a JSON object" in captured.err

    def test_show_rejects_malformed_manifest_line(self, tmp_path: Path, capsys):
        trace_dir = tmp_path / "trace"
        trace_dir.mkdir()
        (trace_dir / "manifest.jsonl").write_text('{"index": 0}\nnot-json\n')

        rc = cli_main(["show", str(trace_dir), "--json"])

        assert rc == 1
        captured = capsys.readouterr()
        assert "manifest.jsonl line 2" in captured.err
        assert captured.out == ""

    def test_show_rejects_manifest_directory(self, tmp_path: Path, capsys):
        trace_dir = tmp_path / "trace"
        trace_dir.mkdir()
        (trace_dir / "manifest.jsonl").mkdir()

        rc = cli_main(["show", str(trace_dir)])

        assert rc == 1
        captured = capsys.readouterr()
        assert "could not read" in captured.err
        assert "Traceback" not in captured.err
        assert captured.out == ""

    def test_show_rejects_nonobject_manifest_record(self, tmp_path: Path, capsys):
        trace_dir = tmp_path / "trace"
        trace_dir.mkdir()
        (trace_dir / "manifest.jsonl").write_text("42\n")

        rc = cli_main(["show", str(trace_dir), "--json"])

        assert rc == 1
        captured = capsys.readouterr()
        assert "expected a JSON object" in captured.err
        assert captured.out == ""

    @pytest.mark.parametrize(
        "trajectory, expected",
        [
            ({"run_id": "r", "steps": 1}, "trajectory.steps must be an array"),
            ({"run_id": "r", "steps": [42]}, "trajectory.steps[0] must be an object"),
            (
                {"run_id": "r", "steps": [{"tool_call": 42}]},
                "trajectory.steps[0].tool_call must be an object",
            ),
            (
                {"run_id": "r", "steps": [{"tool_result": 42}]},
                "trajectory.steps[0].tool_result must be an object",
            ),
            (
                {"run_id": "r", "steps": [{"llm_call_indices": 1}]},
                "trajectory.steps[0].llm_call_indices must be an array",
            ),
            (
                {"run_id": "r", "steps": [{"duration_ms": "slow"}]},
                "trajectory.steps[0].duration_ms must be a finite number",
            ),
            (
                {"run_id": "r", "termination_reason": {}, "steps": []},
                "trajectory.termination_reason must be a string",
            ),
            (
                {"run_id": "r", "step_count": [], "steps": []},
                "trajectory.step_count must be a non-negative integer",
            ),
            (
                {"run_id": "r", "failure_modes": 1, "steps": []},
                "trajectory.failure_modes must be an array",
            ),
            (
                {"run_id": "r", "steps": [{"duration_ms": 10**1000}]},
                "trajectory.steps[0].duration_ms must be a finite number",
            ),
        ],
    )
    @pytest.mark.parametrize("json_mode", [False, True])
    def test_show_rejects_malformed_nested_trajectory(
        self,
        tmp_path: Path,
        capsys,
        trajectory,
        expected: str,
        json_mode: bool,
    ):
        trace_dir = tmp_path / "trace"
        trace_dir.mkdir()
        (trace_dir / "trajectory.json").write_text(json.dumps(trajectory))
        args = ["show", str(trace_dir)]
        if json_mode:
            args.append("--json")

        rc = cli_main(args)

        assert rc == 1
        captured = capsys.readouterr()
        assert expected in captured.err
        assert "traceback" not in captured.err.lower()
        assert captured.out == ""

    def test_show_rejects_malformed_manifest_summary(self, tmp_path: Path, capsys):
        trace_dir = tmp_path / "trace"
        trace_dir.mkdir()
        (trace_dir / "manifest.jsonl").write_text('{"duration_ms":"slow"}\n')

        rc = cli_main(["show", str(trace_dir)])

        assert rc == 1
        captured = capsys.readouterr()
        assert "manifest[0].duration_ms must be a finite number" in captured.err
        assert "traceback" not in captured.err.lower()


@pytest.mark.parametrize("use_sys_argv", [False, True])
def test_version_flag_needs_no_command_or_backend(tmp_path, capsys, monkeypatch, use_sys_argv):
    import looplet
    from looplet.__main__ import _build_check

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOOPLET_PROVIDER", "invalid-provider")
    monkeypatch.setattr(
        "looplet.backends.make_backend",
        lambda **kwargs: pytest.fail("Version lookup must not build a backend"),
    )
    monkeypatch.setattr(sys, "argv", ["looplet", "--version"])
    with pytest.raises(SystemExit) as stopped:
        cli_main(None if use_sys_argv else ["--version"])
    assert stopped.value.code == 0
    captured = capsys.readouterr()
    identity = _build_check(Path(looplet.__file__).parent)["detail"]
    assert identity.startswith("sha256:")
    assert " ".join(captured.out.split()) == f"looplet {looplet.__version__} ({identity})"
    assert captured.err == ""


def test_version_reports_unavailable_fingerprint_without_traceback(capsys, monkeypatch):
    def denied_read(source):
        raise PermissionError("private-path")

    monkeypatch.setattr(Path, "read_bytes", denied_read)
    with pytest.raises(SystemExit) as stopped:
        cli_main(["--version"])
    assert stopped.value.code == 0
    captured = capsys.readouterr()
    assert "Source fingerprint unavailable (PermissionError)" in captured.out
    assert "private-path" not in captured.out
    assert captured.err == ""


def test_help_does_not_compute_build_fingerprint(capsys, monkeypatch):
    def unexpected_build_check(package_root):
        pytest.fail("Help must not fingerprint library sources")

    monkeypatch.setattr("looplet.__main__._build_check", unexpected_build_check)
    with pytest.raises(SystemExit) as stopped:
        cli_main(["--help"])
    assert stopped.value.code == 0


@pytest.mark.parametrize("command", ["run", "blueprint"])
def test_step_budget_help_clarifies_free_calls(command, capsys):
    with pytest.raises(SystemExit) as stopped:
        cli_main([command, "--help"])
    assert stopped.value.code == 0
    output = " ".join(capsys.readouterr().out.split())
    assert "Charged-step budget" in output
    assert "successful free calls do not count" in output


class TestDoctorCLISmoke:
    @pytest.mark.parametrize("json_output", [False, True])
    def test_doctor_reports_build_fingerprint(self, capsys, json_output):
        arguments = ["doctor", "--no-backend"]
        if json_output:
            arguments.append("--json")
        assert cli_main(arguments) == 0
        output = capsys.readouterr().out
        if json_output:
            checks = json.loads(output)["checks"]
            build = next(check for check in checks if check["name"] == "build")
            assert build["status"] == "ok"
            detail = build["detail"]
        else:
            detail = next(line for line in output.splitlines() if line.startswith("OK build:"))
            detail = detail.removeprefix("OK build: ")
        assert detail.startswith("sha256:")
        assert len(detail.removeprefix("sha256:")) == 64
        int(detail.removeprefix("sha256:"), 16)

    def test_build_fingerprint_tracks_sources_without_git(self, tmp_path):
        from looplet.__main__ import _build_check

        first = tmp_path / "first" / "looplet"
        second = tmp_path / "second" / "looplet"
        for package_root in (first, second):
            (package_root / "nested").mkdir(parents=True)
            (package_root / "__init__.py").write_text("VERSION = 1\n")
            (package_root / "nested" / "tools.py").write_text("VALUE = 2\n")
        original = _build_check(first)
        assert original["status"] == "ok"
        assert _build_check(second) == original
        (second / "__pycache__").mkdir()
        (second / "__pycache__" / "tools.pyc").write_bytes(b"cache")
        assert _build_check(second) == original
        (second / "_bundled").mkdir()
        (second / "_bundled" / "example.py").write_text("EXAMPLE = 1\n")
        assert _build_check(second) == original
        source = second / "nested" / "tools.py"
        source.write_text("VALUE = 3\n")
        changed = _build_check(second)
        assert changed != original
        source.rename(source.with_name("renamed.py"))
        assert _build_check(second) != changed

    def test_build_fingerprint_reports_unreadable_sources(self, tmp_path, monkeypatch):
        from looplet.__main__ import _build_check

        (tmp_path / "__init__.py").write_text("VERSION = 1\n")

        def denied_read(source):
            raise PermissionError("private-path")

        monkeypatch.setattr(Path, "read_bytes", denied_read)
        assert _build_check(tmp_path) == {
            "name": "build",
            "status": "warn",
            "detail": "Source fingerprint unavailable (PermissionError)",
        }

    @pytest.mark.parametrize("json_output", [False, True])
    @pytest.mark.parametrize(
        ("provider", "variable", "endpoint", "origin"),
        [
            ("openai", "OPENAI_BASE_URL", "http://localhost:1234/v1", "http://localhost:1234"),
            ("openai", "OPENAI_BASE_URL", "http://[::1]:1234/v1", "http://[::1]:1234"),
            (
                "openai",
                "OPENAI_BASE_URL",
                "https://review_user:review_password@provider.invalid:8443/private-path?key=review_query#review_fragment",
                "https://provider.invalid:8443",
            ),
            (
                "anthropic",
                "ANTHROPIC_BASE_URL",
                "https://anthropic-review.invalid/private-path",
                "https://anthropic-review.invalid",
            ),
            ("proxy", "COPILOT_PROXY_URL", "http://localhost:4321/v1", "http://localhost:4321"),
            ("openai", None, None, "https://api.openai.com"),
        ],
    )
    def test_doctor_reports_effective_endpoint_without_credentials(
        self, capsys, json_output, provider, variable, endpoint, origin
    ):
        import os
        from unittest.mock import patch

        environment = {
            "LOOPLET_PROVIDER": provider,
            "ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY": "review_key",
        }
        if variable is not None:
            environment[variable] = endpoint
            if provider in {"anthropic", "proxy"}:
                environment["OPENAI_BASE_URL"] = endpoint
        else:
            environment["COPILOT_PROXY_URL"] = "https://api.openai.com/v1"
        arguments = ["doctor", "--no-backend", "--strict"]
        if json_output:
            arguments.append("--json")
        with patch.dict(os.environ, environment, clear=True):
            assert cli_main(arguments) == 0
        output = capsys.readouterr()
        assert not output.err
        if json_output:
            checks = json.loads(output.out)["checks"]
            detail = next(check["detail"] for check in checks if check["name"] == "endpoint")
        else:
            detail = next(
                line for line in output.out.splitlines() if line.startswith("OK endpoint:")
            )
        assert origin in detail
        assert (variable or "provider client default") in detail
        assert "origin only" in detail
        assert all(
            secret not in output.out
            for secret in (
                "review_user",
                "review_password",
                "private-path",
                "review_query",
                "review_fragment",
                "review_key",
            )
        )

    @pytest.mark.parametrize("json_output", [False, True])
    @pytest.mark.parametrize("provider", [None, "openai", "anthropic"])
    def test_doctor_reports_ambiguous_provider_selection(self, capsys, provider, json_output):
        import os
        from unittest.mock import patch

        environment = {
            "OPENAI_BASE_URL": "http://localhost:1234/v1",
            "ANTHROPIC_API_KEY": "review-placeholder",
        }
        if provider is not None:
            environment["LOOPLET_PROVIDER"] = provider
        arguments = ["doctor", "--no-backend", "--strict"]
        if json_output:
            arguments.append("--json")
        with patch.dict(os.environ, environment, clear=True):
            assert cli_main(arguments) == (1 if provider is None else 0)
        output = capsys.readouterr()
        assert not output.err
        if json_output:
            checks = json.loads(output.out)["checks"]
            warnings = [check for check in checks if check["name"] == "provider_selection"]
            assert len(warnings) == (1 if provider is None else 0)
            if warnings:
                assert warnings[0]["status"] == "warn"
                assert "LOOPLET_PROVIDER=openai" in warnings[0]["detail"]
        else:
            assert ("WARN provider_selection:" in output.out) is (provider is None)

    @pytest.mark.parametrize(
        "environment",
        [
            {"OPENAI_API_KEY": "test"},
            {"OPENAI_BASE_URL": "http://localhost:1234/v1"},
            {"ANTHROPIC_API_KEY": "test"},
        ],
    )
    def test_doctor_strict_accepts_provider_defaults(self, capsys, environment):
        import os
        from unittest.mock import patch

        with patch.dict(os.environ, environment, clear=True):
            assert cli_main(["doctor", "--no-backend", "--strict", "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert all(check["status"] == "ok" for check in payload["checks"])

    def test_doctor_no_backend_renders_local_checks(self, capsys, monkeypatch):
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_MODEL", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        rc = cli_main(["doctor", "--no-backend"])

        assert rc == 0
        out = capsys.readouterr().out
        assert "looplet doctor" in out
        assert "python" in out
        assert "backend_probe" in out

    def test_doctor_json_output(self, capsys, monkeypatch):
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_MODEL", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        rc = cli_main(["doctor", "--no-backend", "--json"])

        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert "checks" in payload
        assert any(check["name"] == "looplet" for check in payload["checks"])

    def test_doctor_strict_fails_on_missing_env_warnings(self, capsys, monkeypatch):
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_MODEL", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        rc = cli_main(["doctor", "--no-backend", "--strict"])

        assert rc == 1
        assert "OPENAI_BASE_URL" in capsys.readouterr().out
