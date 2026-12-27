"""Regression tests for non-retryable auth/egress errors and provider inference."""

from __future__ import annotations

import warnings
from typing import Any

import pytest

from looplet import backends
from looplet.scaffolding import (
    _is_non_retryable_http_error,
    _is_terminal_llm_error,
    llm_call_with_retry,
)


class _StatusError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class _CountingFailBackend:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc
        self.calls = 0

    def generate(self, prompt: str, **kwargs: Any) -> str:
        del prompt, kwargs
        self.calls += 1
        raise self.exc

    def generate_with_tools(self, prompt: str, **kwargs: Any) -> list[dict[str, Any]]:
        del prompt, kwargs
        self.calls += 1
        raise self.exc


@pytest.mark.parametrize(
    "exc",
    [
        _StatusError("unauthorized", status_code=401),
        _StatusError("forbidden", status_code=403),
        RuntimeError("Error code: 401 - invalid_api_key"),
        RuntimeError("Error code: 403 - permission_denied"),
        RuntimeError("502 Bad Gateway: egress denied by allowlist"),
        RuntimeError("Incorrect API key provided"),
    ],
)
def test_auth_and_egress_errors_fail_fast_without_retry(
    exc: Exception,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", sleeps.append)

    assert _is_non_retryable_http_error(exc)
    assert _is_terminal_llm_error(exc)

    backend = _CountingFailBackend(exc)
    res = llm_call_with_retry(backend, "hello", max_retries=3)
    assert not res.ok
    assert backend.calls == 1
    assert sleeps == []


def test_transient_500_still_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", sleeps.append)

    exc = _StatusError("internal server error", status_code=500)
    assert not _is_non_retryable_http_error(exc)

    backend = _CountingFailBackend(exc)
    res = llm_call_with_retry(backend, "hello", max_retries=2)
    assert not res.ok
    assert backend.calls == 3
    assert len(sleeps) == 2


def test_make_backend_infers_provider_from_model_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "LOOPLET_PROVIDER",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "COPILOT_PROXY_URL",
        "COPILOT_PROXY_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9999/anthropic")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9999/openai/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    captured: dict[str, Any] = {}

    class _FakeOpenAI:
        @classmethod
        def from_env(cls, *, model: str | None = None) -> Any:
            captured["provider"] = "openai"
            captured["model"] = model
            return object()

    monkeypatch.setattr(backends, "OpenAIBackend", _FakeOpenAI)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        backends.make_backend(model="gpt-6-luna")

    assert captured == {"provider": "openai", "model": "gpt-6-luna"}
    assert not [w for w in caught if issubclass(w.category, backends.ProviderSelectionWarning)]


def test_make_backend_skips_uninstalled_sdk_when_multiple_env_vars_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "LOOPLET_PROVIDER",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "COPILOT_PROXY_URL",
        "COPILOT_PROXY_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9999/anthropic")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9999/openai/v1")
    monkeypatch.setattr(
        backends,
        "_provider_sdk_available",
        lambda name: name == "openai",
    )

    captured: dict[str, Any] = {}

    class _FakeOpenAI:
        @classmethod
        def from_env(cls, *, model: str | None = None) -> Any:
            captured["provider"] = "openai"
            captured["model"] = model
            return object()

    monkeypatch.setattr(backends, "OpenAIBackend", _FakeOpenAI)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        backends.make_backend(model="custom-model")

    assert captured == {"provider": "openai", "model": "custom-model"}
    assert not [w for w in caught if issubclass(w.category, backends.ProviderSelectionWarning)]
