"""Common test fixtures for the looplet test suite.

The ``MockLLMBackend`` implementation lives in ``looplet.testing`` so
downstream packages can reuse it; this conftest only exposes pytest
fixtures around it.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from looplet.cartridge.scaffold import scaffold_cartridge
from looplet.testing import MockLLMBackend


@pytest.fixture
def rpc_greet_cartridge(tmp_path: Path) -> Path:
    """Scaffold a minimal cartridge with a schema-typed ``greet`` tool."""
    ws = scaffold_cartridge(tmp_path / "w.workspace", name="w", tools=["greet"])
    (ws / "tools" / "greet" / "tool.yaml").write_text(
        "name: greet\n"
        "description: |-\n"
        "  Greet someone by name.\n"
        "parameters:\n"
        "  name:\n"
        "    type: string\n"
        "    description: The name to greet.\n"
    )
    (ws / "tools" / "greet" / "execute.py").write_text(
        "def execute(ctx, *, name):\n    return {'greeting': f'Hi {name}'}\n"
    )
    return ws


@pytest.fixture
def register_factory_module(monkeypatch: pytest.MonkeyPatch):
    """Register a temporary ``module:build`` factory in ``sys.modules``."""

    def _register(module_name: str, build: Any) -> str:
        module = ModuleType(module_name)
        setattr(module, "build", build)
        monkeypatch.setitem(sys.modules, module_name, module)
        return f"{module_name}:build"

    return _register


@pytest.fixture
def mock_llm() -> MockLLMBackend:
    """Return a MockLLMBackend with a single default response."""
    return MockLLMBackend()


@pytest.fixture
def mock_llm_scripted():
    """Factory fixture: call with a list of responses to get a scripted backend."""

    def _factory(responses: list[str]) -> MockLLMBackend:
        return MockLLMBackend(responses=responses)

    return _factory


@pytest.fixture
def sample_task() -> dict[str, Any]:
    """Return a minimal task dict suitable for pipeline tests."""
    return {
        "id": "test-task-001",
        "description": "A sample task for unit testing the looplet pipeline.",
    }
