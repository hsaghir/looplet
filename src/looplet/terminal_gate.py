"""Programmatic proof-before-claim gate for terminal tool calls."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from looplet.hook_decision import HookDecision
from looplet.types import ToolCall

__all__ = ["TerminalGateHook"]


def _invoke_gate_check(
    check: Callable[..., str | bool | None],
    state: Any,
    tool_call: ToolCall,
    step_num: int,
    loop_ctx: Any,
) -> str | bool | None:
    try:
        sig = inspect.signature(check)
        params = list(sig.parameters.values())
    except (TypeError, ValueError):
        return check(state, tool_call)
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    if has_varargs:
        return check(state, tool_call)
    positional = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    if len(positional) == 0:
        return check()
    if len(positional) == 1:
        return check(state)
    if len(positional) == 2:
        return check(state, tool_call)
    if len(positional) == 3:
        return check(state, tool_call, step_num)
    return check(state, tool_call, step_num, loop_ctx)


def _extract_quote_values(raw: Any) -> list[str]:
    if isinstance(raw, str):
        stripped = raw.strip()
        return [stripped] if stripped else []
    if isinstance(raw, (list, tuple)):
        out: list[str] = []
        for item in raw:
            if isinstance(item, str) and item.strip():
                out.append(item.strip())
            elif isinstance(item, dict):
                q = item.get("quote") or item.get("text")
                if isinstance(q, str) and q.strip():
                    out.append(q.strip())
        return out
    return []


class TerminalGateHook:
    """Intercept terminal tool calls in ``pre_dispatch`` until required checks pass.

    Blocks premature ``done`` / terminal tool calls with an actionable
    ``HookDecision(permission="deny", block=...)`` whenever any configured
    predicate, required tool execution, required output artifact, or
    provenance quote verification fails.

    Escape hatches (``allow_on_settlement=True`` and ``allow_on_last_step=True``)
    prevent deadlock when :class:`looplet.limits.SettlementHook` or exhausted
    budgets require immediate termination.
    """

    _DEFAULT_QUOTE_KEYS: tuple[str, ...] = ("evidence", "quote", "quotes", "citations")

    def __init__(
        self,
        checks: Sequence[Callable[..., str | bool | None]] = (),
        *,
        required_tools: Iterable[str] = (),
        required_artifacts: Iterable[str] = (),
        workspace_root: str | Path | None = None,
        provenance_hook: Any | None = None,
        verify_quotes: bool = False,
        quote_args: Iterable[str] = (),
        done_tools: Iterable[str] | None = None,
        allow_on_settlement: bool = True,
        allow_on_last_step: bool = True,
        settlement_hook: Any | None = None,
        max_denials: int | None = None,
    ) -> None:
        if max_denials is not None and (type(max_denials) is not int or max_denials < 1):
            raise ValueError("max_denials must be a positive integer or None")
        for fn in checks:
            if not callable(fn):
                raise ValueError(
                    f"TerminalGateHook checks must be callable, got {type(fn).__name__}"
                )
        self.checks: tuple[Callable[..., str | bool | None], ...] = tuple(checks)
        self.required_tools: tuple[str, ...] = tuple(
            str(t).strip() for t in required_tools if str(t).strip()
        )
        self.required_artifacts: tuple[str, ...] = tuple(
            str(a).strip() for a in required_artifacts if str(a).strip()
        )
        self._explicit_workspace_root: Path | None = (
            Path(workspace_root).resolve() if workspace_root is not None else None
        )
        self.workspace_root: Path | None = self._explicit_workspace_root
        self.provenance_hook = provenance_hook
        self.verify_quotes = bool(verify_quotes or provenance_hook is not None or quote_args)
        self.quote_args: tuple[str, ...] = tuple(
            str(k).strip() for k in quote_args if str(k).strip()
        )
        self._explicit_done_tools: frozenset[str] | None = (
            frozenset(str(n) for n in done_tools if str(n)) if done_tools is not None else None
        )
        self._terminal_tools: frozenset[str] = (
            self._explicit_done_tools
            if self._explicit_done_tools is not None
            else frozenset({"done"})
        )
        self.allow_on_settlement = bool(allow_on_settlement)
        self.allow_on_last_step = bool(allow_on_last_step)
        self.settlement_hook = settlement_hook
        self.max_denials = max_denials
        self._loop_ctx: Any = None
        self._denials: int = 0

    @property
    def denial_count(self) -> int:
        return self._denials

    def to_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "required_tools": list(self.required_tools),
            "required_artifacts": list(self.required_artifacts),
            "verify_quotes": self.verify_quotes,
            "quote_args": list(self.quote_args),
            "allow_on_settlement": self.allow_on_settlement,
            "allow_on_last_step": self.allow_on_last_step,
        }
        if self.workspace_root is not None:
            cfg["workspace_root"] = str(self.workspace_root)
        if self._explicit_done_tools is not None:
            cfg["done_tools"] = sorted(self._explicit_done_tools)
        if self.max_denials is not None:
            cfg["max_denials"] = self.max_denials
        return cfg

    def provenance_config(self) -> dict[str, Any]:
        cfg = self.to_config()
        if self.checks:
            cfg["check_names"] = [getattr(c, "__name__", type(c).__name__) for c in self.checks]
        return cfg

    def bind(self, loop_ctx: Any) -> None:
        self._loop_ctx = loop_ctx
        config = getattr(loop_ctx, "config", None)
        if self._explicit_done_tools is None:
            if config is not None:
                names = {
                    getattr(config, "done_tool", "done"),
                    *(getattr(config, "done_tools", ()) or ()),
                }
                self._terminal_tools = frozenset(str(n) for n in names if n) or frozenset({"done"})
            else:
                self._terminal_tools = frozenset({"done"})
        if self._explicit_workspace_root is None:
            ws_root = None
            if config is not None:
                ep = getattr(config, "execution_policy", None)
                ws_root = getattr(ep, "workspace_root", None) if ep is not None else None
            if ws_root is None:
                resources = getattr(loop_ctx, "resources", None)
                if isinstance(resources, dict):
                    ws_root = resources.get("workspace_root")
            if isinstance(ws_root, Path) or (isinstance(ws_root, str) and ws_root.strip()):
                self.workspace_root = Path(ws_root).resolve()
            else:
                self.workspace_root = None

    def pre_loop(self, state: Any, session_log: Any, context: Any) -> None:
        del state, session_log, context
        self._denials = 0

    def on_loop_end(self, state: Any, session_log: Any, context: Any, llm: Any) -> int:
        del state, session_log, context, llm
        self._loop_ctx = None
        if self._explicit_workspace_root is None:
            self.workspace_root = None
        if self._explicit_done_tools is None:
            self._terminal_tools = frozenset({"done"})
        return 0

    def _is_settling(self, state: Any) -> bool:
        if self.settlement_hook is not None:
            if getattr(self.settlement_hook, "is_settling", False):
                return True
            checker = getattr(self.settlement_hook, "_should_settle", None)
            if callable(checker) and checker(state):
                return True
        if self._loop_ctx is not None and getattr(self._loop_ctx, "_settling", False):
            return True
        return False

    def _is_last_step(self, state: Any) -> bool:
        remaining = getattr(state, "budget_remaining", None)
        if type(remaining) is int and remaining <= 1:
            return True
        meta = getattr(state, "metadata", None)
        if isinstance(meta, dict):
            turns = meta.get("looplet_assistant_turns")
            if isinstance(turns, dict):
                max_calls = turns.get("max_model_calls")
                used_calls = turns.get("model_calls")
                if type(max_calls) is int and type(used_calls) is int and used_calls >= max_calls:
                    return True
        return False

    def _check_required_tools(self, state: Any) -> list[str]:
        if not self.required_tools:
            return []
        steps = getattr(state, "steps", ()) or ()
        succeeded: set[str] = set()
        for step in steps:
            tc = getattr(step, "tool_call", None)
            tr = getattr(step, "tool_result", None)
            tname = getattr(tc, "tool", "") if tc is not None else ""
            if tname and tr is not None and getattr(tr, "error", None) is None:
                succeeded.add(str(tname))
        missing = [t for t in self.required_tools if t not in succeeded]
        if missing:
            return [
                f"Required verification tool(s) have not succeeded yet: {', '.join(missing)}. "
                "Run them before calling done()."
            ]
        return []

    def _check_required_artifacts(self) -> list[str]:
        if not self.required_artifacts:
            return []
        failures: list[str] = []
        for raw_path in self.required_artifacts:
            cand = Path(raw_path)
            if self.workspace_root is not None:
                if cand.is_absolute():
                    resolved = cand.resolve()
                else:
                    resolved = (self.workspace_root / cand).resolve()
                if not resolved.is_relative_to(self.workspace_root):
                    failures.append(f"Required artifact '{raw_path}' escapes workspace_root")
                    continue
                target = resolved
            else:
                target = cand
            if not target.exists():
                failures.append(f"Required output artifact is missing: {raw_path}")
        return failures

    def _resolve_provenance_hook(self) -> Any:
        if self.provenance_hook is not None:
            return self.provenance_hook
        if self._loop_ctx is not None:
            return getattr(self._loop_ctx, "_provenance_hook", None)
        return None

    def _check_quotes(self, tool_call: ToolCall) -> list[str]:
        if not self.verify_quotes:
            return []
        prov = self._resolve_provenance_hook()
        if prov is None or not callable(getattr(prov, "verify_quote", None)):
            return []
        args = getattr(tool_call, "args", None)
        if not isinstance(args, dict) or not args:
            return []
        keys = self.quote_args or tuple(k for k in self._DEFAULT_QUOTE_KEYS if k in args)
        failures: list[str] = []
        for key in keys:
            if key not in args:
                continue
            for quote in _extract_quote_values(args.get(key)):
                verdict = prov.verify_quote(quote)
                if not getattr(verdict, "verified", False):
                    reason = getattr(verdict, "reason", None) or "quote not grounded in tool output"
                    failures.append(f"Unverified quote in '{key}': {reason}")
        return failures

    def pre_dispatch(
        self,
        state: Any,
        session_log: Any,
        tool_call: ToolCall,
        step_num: int,
    ) -> HookDecision | None:
        del session_log
        tool_name = getattr(tool_call, "tool", "")
        if tool_name not in self._terminal_tools:
            return None
        if self.allow_on_last_step and self._is_last_step(state):
            return None
        if self.allow_on_settlement and self._is_settling(state):
            return None
        if self.max_denials is not None and self._denials >= self.max_denials:
            return None

        failures: list[str] = []
        failures.extend(self._check_required_tools(state))
        failures.extend(self._check_required_artifacts())
        failures.extend(self._check_quotes(tool_call))
        for check in self.checks:
            cname = getattr(check, "__name__", type(check).__name__)
            try:
                outcome = _invoke_gate_check(check, state, tool_call, step_num, self._loop_ctx)
            except Exception as exc:  # noqa: BLE001
                failures.append(
                    f"Terminal gate check '{cname}' failed ({type(exc).__name__}: {exc})"
                )
                continue
            if outcome is False:
                failures.append(f"Terminal gate check '{cname}' failed")
            elif isinstance(outcome, str) and outcome.strip():
                failures.append(outcome.strip())

        if not failures:
            return None

        self._denials += 1
        return HookDecision(
            permission="deny",
            block="; ".join(failures),
            metadata={
                "terminal_gate_denied": True,
                "failures": failures,
                "denial_count": self._denials,
            },
        )
