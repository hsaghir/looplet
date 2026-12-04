"""Shared markdown fence extraction and shell-recipe helpers for docs smoke tests."""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def python_blocks(path: Path) -> list[str]:
    return re.findall(r"^```python[^\n]*\n(.*?)^```[ \t]*$", path.read_text(), re.M | re.S)


def named_python_blocks(path: Path) -> dict[str, str]:
    return dict(
        re.findall(r'^```python title="([^"]+)"\n(.*?)^```[ \t]*$', path.read_text(), re.M | re.S)
    )


def quickstart_agent_source(guide: Path) -> str:
    first_loop = named_python_blocks(guide)["first_loop.py"]
    main = ast.parse(first_loop).body[-1]
    assert isinstance(main, ast.If)
    declarations = "".join(first_loop.splitlines(keepends=True)[: main.lineno - 1])
    blocks = python_blocks(guide)
    grading = next(block for block in blocks if "def assess_result(" in block)
    factory = next(block for block in blocks if "def build(runtime):" in block)
    return declarations + "\n\n" + factory + "\n\n" + grading


def run_documented_shell(guide: Path, name: str, project: Path) -> subprocess.CompletedProcess[str]:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("The documented recipe uses Bash")
    match = re.search(
        rf'^```bash title="{re.escape(name)}"\n(.*?)^```[ \t]*$',
        guide.read_text(),
        re.M | re.S,
    )
    assert match is not None
    script = project / name
    script.write_text(match.group(1))
    environment = os.environ.copy()
    environment["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + environment.get("PATH", "")
    )
    return subprocess.run(
        [bash, "-e", "-u", "-o", "pipefail", str(script)],
        cwd=project,
        env=environment,
        text=True,
        capture_output=True,
        timeout=20,
    )
