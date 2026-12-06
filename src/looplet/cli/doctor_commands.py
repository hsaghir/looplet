"""Diagnostic checks for ``looplet doctor`` and ``looplet --version``."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

from looplet import __version__


def _status_line(status: str, name: str, detail: str) -> str:
    marks = {"ok": "OK", "warn": "WARN", "error": "ERROR"}
    return f"{marks.get(status, '?')} {name}: {detail}"


def _endpoint_check(backend: Any) -> dict[str, str] | None:
    from urllib.parse import urlsplit

    from looplet.backends import AnthropicBackend, OpenAIBackend

    endpoint = getattr(getattr(backend, "_client", None), "base_url", None)
    if endpoint is None:
        return None
    try:
        parsed = urlsplit(str(endpoint))
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("unsupported endpoint")
        host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
        port = f":{parsed.port}" if parsed.port is not None else ""
        origin = f"{parsed.scheme}://{host}{port}"
    except ValueError:
        return {
            "name": "endpoint",
            "status": "warn",
            "detail": "endpoint could not be safely displayed",
        }
    source = "provider client default"
    normalized = parsed._replace(path=parsed.path.rstrip("/"), query=parsed.query.rstrip("/"))
    variables: tuple[str, ...] = ()
    if isinstance(backend, AnthropicBackend):
        variables = ("ANTHROPIC_BASE_URL",)
    elif getattr(backend, "_provider", None) == "gemini":
        variables = ("GEMINI_BASE_URL", "GOOGLE_GEMINI_BASE_URL")
    elif isinstance(backend, OpenAIBackend):
        provider = os.environ.get("LOOPLET_PROVIDER", "").lower()
        if provider in {"openai", "oai"} or (
            not provider and (os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_BASE_URL"))
        ):
            variables = ("OPENAI_BASE_URL",)
        else:
            variables = ("COPILOT_PROXY_URL", "LOOPLET_TAX_LLM_BASE_URL", "OPENAI_BASE_URL")
    for variable in variables:
        configured = os.environ.get(variable)
        if not configured:
            continue
        try:
            candidate = urlsplit(configured)
        except ValueError:
            continue
        if (
            candidate._replace(path=candidate.path.rstrip("/"), query=candidate.query.rstrip("/"))
            == normalized
        ):
            source = variable
            break
    return {
        "name": "endpoint",
        "status": "ok",
        "detail": f"{origin} (origin only; source: {source})",
    }


def _build_check(package_root: Path) -> dict[str, str]:
    digest = hashlib.sha256()
    try:
        for source in sorted(package_root.rglob("*.py")):
            relative_path = source.relative_to(package_root)
            if relative_path.parts[0] == "_bundled":
                continue
            digest.update(relative_path.as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(source.read_bytes())
            digest.update(b"\0")
    except OSError as exc:
        return {
            "name": "build",
            "status": "warn",
            "detail": f"Source fingerprint unavailable ({type(exc).__name__})",
        }
    return {"name": "build", "status": "ok", "detail": f"sha256:{digest.hexdigest()}"}


def _doctor_checks(*, probe_backend: bool) -> list[dict[str, str]]:
    import warnings

    checks: list[dict[str, str]] = []

    py_ok = sys.version_info >= (3, 11)
    checks.append(
        {
            "name": "python",
            "status": "ok" if py_ok else "error",
            "detail": platform.python_version() + (" (>=3.11)" if py_ok else " (<3.11)"),
        }
    )
    checks.append({"name": "looplet", "status": "ok", "detail": f"version {__version__}"})
    main_mod = sys.modules.get("looplet.__main__")
    build_check_fn = (
        getattr(main_mod, "_build_check", _build_check) if main_mod is not None else _build_check
    )
    checks.append(build_check_fn(Path(__file__).resolve().parents[1]))

    from looplet.backends import ProviderSelectionWarning, make_backend  # noqa: PLC0415

    llm = None
    with warnings.catch_warnings(record=True) as backend_warnings:
        warnings.simplefilter("always", ProviderSelectionWarning)
        try:
            llm = make_backend()
            checks.append({"name": "provider", "status": "ok", "detail": type(llm).__name__})
            checks.append(
                {
                    "name": "model",
                    "status": "ok",
                    "detail": str(getattr(llm, "_model", "backend default")),
                }
            )
            endpoint = _endpoint_check(llm)
            if endpoint is not None:
                checks.append(endpoint)
        except Exception as exc:
            checks.append({"name": "backend_config", "status": "warn", "detail": str(exc)})
    for warning in backend_warnings:
        if issubclass(warning.category, ProviderSelectionWarning):
            checks.append(
                {"name": "provider_selection", "status": "warn", "detail": str(warning.message)}
            )
        else:
            warnings.warn_explicit(
                warning.message, warning.category, warning.filename, warning.lineno
            )

    if not probe_backend:
        checks.append(
            {"name": "backend_probe", "status": "ok", "detail": "skipped by --no-backend"}
        )
        return checks
    if llm is None:
        checks.append(
            {
                "name": "backend_probe",
                "status": "warn",
                "detail": "skipped; configure a provider first",
            }
        )
        return checks

    try:
        from looplet.native_tools import probe_native_tool_support  # noqa: PLC0415

        probe = probe_native_tool_support(llm)
        checks.append(
            {
                "name": "native_tools",
                "status": "ok" if probe.supported else "warn",
                "detail": probe.reason,
            }
        )
        if not probe.supported:
            checks.append(
                {
                    "name": "tool_protocol",
                    "status": "warn",
                    "detail": "native tools unavailable; set use_native_tools=False for JSON-text mode",
                }
            )
    except Exception as exc:  # noqa: BLE001
        checks.append(
            {
                "name": "backend_probe",
                "status": "warn",
                "detail": f"could not probe backend: {type(exc).__name__}: {exc}",
            }
        )
    return checks


def _render_doctor(*, probe_backend: bool, json_output: bool, strict: bool) -> int:
    checks = _doctor_checks(probe_backend=probe_backend)
    if json_output:
        print(json.dumps({"checks": checks}, indent=2))
    else:
        print("looplet doctor")
        print()
        for check in checks:
            print(_status_line(check["status"], check["name"], check["detail"]))
    bad = [
        check
        for check in checks
        if check["status"] == "error" or (strict and check["status"] == "warn")
    ]
    return 1 if bad else 0
