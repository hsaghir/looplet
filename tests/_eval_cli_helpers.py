"""Shared synthetic cartridge and scripted-response helpers for eval CLI tests."""

from __future__ import annotations

import json
from pathlib import Path

# ── A minimal but real cartridge built on the fly ────────────────

_SYSTEM = "Implement greeting.py so test_greeting.py passes, then call done."

_DONE_TOOL_YAML = """\
name: done
description: Signal completion with a one-line summary.
parameters:
  summary:
    type: string
    description: One-line summary.
"""
_DONE_EXEC = "def execute(*, summary: str) -> dict:\n    return {'status': 'completed', 'summary': summary}\n"

_WRITE_TOOL_YAML = """\
name: write_file
description: Write text to a file in the project root.
parameters:
  path:
    type: string
    description: Relative path.
  content:
    type: string
    description: File contents.
requires:
  - project_dir
"""
_WRITE_EXEC = """\
from looplet.types import ToolContext


def execute(ctx: ToolContext, *, path: str, content: str) -> dict:
    from pathlib import Path

    root = Path(ctx.resources.get("project_dir") or ".")
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    return {"ok": True, "bytes": len(content)}
"""

_PROJECT_DIR_RES = """\
def build(runtime=None):
    return (runtime or {}).get("project_root", ".")
"""

_GRADERS = """\
from looplet import eval_mark


@eval_mark("smoke")
def eval_completed(ctx):
    return ctx.completed


def eval_wrote_file(ctx):
    return "write_file" in ctx.tool_sequence


def eval_expected_available(ctx):
    return ctx.task.get("expected") == {"file_written": True}


def eval_judge_quality(ctx, llm):
    # LLM-as-judge grader: only runs when a judge backend is supplied.
    raw = llm.generate("rate 0..1").strip()
    import re
    m = re.search(r"[01](?:\\.\\d+)?", raw)
    return float(m.group(0)) if m else 0.0
"""

_COLLECTOR = """\
def collect_marker(state, runtime):
    from pathlib import Path

    root = Path((runtime or {}).get("project_root", "."))
    return {
        "file_written": (root / "greeting.py").exists(),
        "expected_leaked": "expected" in state.task,
    }
"""

_CASE = {
    "id": "make_greeting",
    "task": {
        "goal": "Write greeting.py",
        "files": {
            "test_greeting.py": "from greeting import hi\n\n\ndef test_hi():\n    assert hi() == 'hi'\n"
        },
    },
    "expected": {"file_written": True},
    "marks": ["regression"],
}


def _make_cartridge(root: Path, *, with_evals: bool = True) -> Path:
    cart = root / "greeter.cartridge"
    (cart).mkdir(parents=True, exist_ok=True)
    (cart / "cartridge.json").write_text(
        json.dumps({"name": "greeter", "schema_version": 2, "description": "test"})
    )
    (cart / "config.yaml").write_text("max_steps: 6\ndone_tool: done\n")
    (cart / "runtime.yaml").write_text("use_native_tools: false\n")
    (cart / "prompts").mkdir(exist_ok=True)
    (cart / "prompts" / "system.md").write_text(_SYSTEM)
    # tools
    for name, ty, ex in (
        ("done", _DONE_TOOL_YAML, _DONE_EXEC),
        ("write_file", _WRITE_TOOL_YAML, _WRITE_EXEC),
    ):
        d = cart / "tools" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "tool.yaml").write_text(ty)
        (d / "execute.py").write_text(ex)
    # resources
    (cart / "resources").mkdir(exist_ok=True)
    (cart / "resources" / "project_dir.py").write_text(_PROJECT_DIR_RES)
    if not with_evals:
        return cart
    # evals slot
    (cart / "evals" / "cases").mkdir(parents=True, exist_ok=True)
    (cart / "evals" / "cases" / "make_greeting.json").write_text(json.dumps(_CASE))
    (cart / "evals" / "eval_correctness.py").write_text(_GRADERS)
    (cart / "evals" / "collect_outcome.py").write_text(_COLLECTOR)
    return cart


def _scripted() -> list[str]:
    return [
        json.dumps(
            {
                "tool": "write_file",
                "args": {"path": "greeting.py", "content": "def hi():\n    return 'hi'\n"},
                "reasoning": "create module",
            }
        ),
        json.dumps({"tool": "done", "args": {"summary": "wrote greeting.py"}, "reasoning": "done"}),
    ]


def _add_embedded_eval_hook(cartridge: Path) -> None:
    hook_dir = cartridge / "hooks" / "09_EmbeddedEvaluation"
    hook_dir.mkdir(parents=True)
    (hook_dir / "config.yaml").write_text(
        "class_name: EmbeddedEvaluation\nkwargs:\n  project_root: '@project_dir'\n"
    )
    (hook_dir / "hook.py").write_text(
        "from pathlib import Path\n"
        "from looplet import EvalHook\n\n"
        "class EmbeddedEvaluation(EvalHook):\n"
        "    def __init__(self, project_root):\n"
        "        def collect_existing(state):\n"
        "            marker = Path(project_root) / 'embedded-collector-count.txt'\n"
        "            count = int(marker.read_text()) if marker.exists() else 0\n"
        "            marker.write_text(str(count + 1))\n"
        "            return {'embedded_count': count + 1}\n"
        "        super().__init__([lambda ctx: True], collectors=[collect_existing])\n"
    )
