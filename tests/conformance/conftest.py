"""Shared fixtures for cross-runtime conformance tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TINYLOOP_PATH = REPO_ROOT / "examples" / "alt_runtime" / "tinyloop.py"


@pytest.fixture(scope="module")
def tinyloop_module():
    """Import tinyloop.py without polluting the looplet package."""
    spec = importlib.util.spec_from_file_location("tinyloop_alt", TINYLOOP_PATH)
    assert spec and spec.loader, f"failed to load {TINYLOOP_PATH}"
    module = importlib.util.module_from_spec(spec)
    sys.modules["tinyloop_alt"] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("tinyloop_alt", None)
