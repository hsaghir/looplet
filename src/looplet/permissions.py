"""Declarative permission engine for tool calls.

Register a :class:`PermissionEngine` via ``hooks=[PermissionHook(engine)]``
to get:

* Four canonical decisions - ``allow``, ``deny``, ``ask``, ``default``
* Rule-based matching on ``(tool_name, arg_matcher)``
* Automatic audit trail of every denial, surfaced as a
  :class:`looplet.types.ToolError` with
  ``kind=ErrorKind.PERMISSION_DENIED``
* A single extension point - plug in a callable ``ask_handler`` to
  wire up human-in-the-loop prompts without touching the engine

This is the minimum needed to match modern agent permission semantics
while staying domain-agnostic.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, overload

from looplet.types import PolicyDecision, ToolCall

if TYPE_CHECKING:
    from looplet.types import AgentState

logger = logging.getLogger(__name__)


def _same_action_value(before: Any, after: Any) -> bool:
    if type(before) is not type(after):
        return False
    if isinstance(before, dict):
        return {(type(key), key) for key in before} == {(type(key), key) for key in after} and all(
            _same_action_value(value, after[key]) for key, value in before.items()
        )
    if isinstance(before, (list, tuple)):
        return len(before) == len(after) and all(
            _same_action_value(original, current) for original, current in zip(before, after)
        )
    return before == after


class PermissionDecision(str, Enum):
    """Four-way decision produced by a rule or the engine as a whole."""

    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"
    DEFAULT = "default"  # no rule matched - caller decides fallback


ArgMatcher = Callable[[dict[str, Any]], bool]
"""A predicate that inspects the tool's args dict and returns True if
the rule should match. ``None`` rules match regardless of args."""


def _origin_matches(actual: str | None, pattern: str) -> bool:
    if actual is None:
        return False
    if pattern == "*":
        return True
    if pattern.endswith("*"):
        return actual.startswith(pattern[:-1])
    return actual == pattern


@dataclass
class PermissionRule:
    """A single rule in the engine's evaluation list.

    Rules are checked in order; the first matching rule wins. A rule
    matches when the tool name equals ``tool`` (``"*"`` matches any),
    optional ``origin`` matches the tool's :attr:`ToolSpec.origin`
    (exact or ``prefix*``), and - if provided - ``arg_matcher(args)``
    and ``call_matcher(call)`` are truthy.
    """

    tool: str
    decision: PermissionDecision
    arg_matcher: ArgMatcher | None = None
    reason: str = ""
    call_matcher: Callable[[ToolCall], bool] | None = None
    origin: str | None = None
    _tools_ref: Any = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.origin is not None and (
            not isinstance(self.origin, str) or not self.origin.strip()
        ):
            raise ValueError("PermissionRule.origin must be a non-empty string or None")

    def matches(self, call: ToolCall, *, tools: Any = None) -> bool:
        matched, _ = self._match(call, tools=tools)
        return matched

    def _match(self, call: ToolCall, *, tools: Any = None) -> tuple[bool, bool]:
        if self.tool != "*" and self.tool != call.tool:
            return False, False
        if self.origin is not None:
            registry = tools if tools is not None else self._tools_ref
            if registry is None:
                fail_closed_match = self.decision in (
                    PermissionDecision.DENY,
                    PermissionDecision.ASK,
                )
                logger.warning(
                    "PermissionRule origin=%r for '%s' (decision=%s) evaluated without "
                    "a bound tool registry - failing closed (matches=%s)",
                    self.origin,
                    call.tool,
                    self.decision.value,
                    fail_closed_match,
                )
                return fail_closed_match, True
            getter = getattr(registry, "get", None)
            spec = (
                getter(call.tool)
                if callable(getter)
                else getattr(registry, "_tools", {}).get(call.tool)
            )
            actual_origin = getattr(spec, "origin", None) if spec is not None else None
            if not _origin_matches(actual_origin, self.origin):
                return False, False
        if self.arg_matcher is None and self.call_matcher is None:
            return True, False
        try:
            if self.arg_matcher is not None and not bool(self.arg_matcher(call.args)):
                return False, False
            if self.call_matcher is not None and not bool(self.call_matcher(call)):
                return False, False
            return True, False
        except Exception as exc:
            # A buggy matcher must fail closed, which means different things
            # depending on the rule's decision:
            #   DENY  → act as if it matched (block the call)
            #   ALLOW → act as if it did NOT match (don't grant access)
            #   ASK   → deny without calling the approval handler
            #   DEFAULT → act as if it did NOT match
            fail_closed_match = self.decision in (PermissionDecision.DENY, PermissionDecision.ASK)
            logger.warning(
                "PermissionRule matcher for '%s' (decision=%s) raised %s - "
                "failing closed (matches=%s)",
                self.tool,
                self.decision.value,
                type(exc).__name__,
                fail_closed_match,
            )
            return fail_closed_match, True


@dataclass
class PermissionOutcome:
    """Result of evaluating a tool call against the engine."""

    decision: PermissionDecision
    rule: PermissionRule | None = None
    reason: str = ""

    @property
    def allowed(self) -> bool:
        return self.decision == PermissionDecision.ALLOW

    @property
    def denied(self) -> bool:
        return self.decision == PermissionDecision.DENY


@dataclass
class PermissionEngine:
    """Evaluate tool calls against an ordered list of rules.

    ``default`` controls what happens when no rule matches. ``ask_handler``
    is an optional callable that turns an ``ASK`` outcome into a concrete
    ``ALLOW`` or ``DENY`` - typically by prompting a human or another
    agent. An explicit ``ASK`` without a handler denies the call; the
    ``default`` applies only when no rule matches.

    The engine keeps an append-only ``denials`` log for auditability;
    each entry captures the tool name, args, and the rule (if any)
    responsible for the deny.
    """

    rules: list[PermissionRule] = field(default_factory=list)
    default: PermissionDecision = PermissionDecision.ALLOW
    ask_handler: Callable[[ToolCall, PermissionRule], PermissionDecision] | None = None
    denials: list[dict[str, Any]] = field(default_factory=list)
    policy_version: str | int | None = None

    def _policy_snapshot(self) -> tuple[Any, ...]:
        return (
            self.policy_version,
            self.default,
            self.ask_handler,
            tuple(
                (
                    id(rule),
                    rule.tool,
                    rule.origin,
                    rule.decision,
                    rule.arg_matcher,
                    rule.call_matcher,
                    rule.reason,
                )
                for rule in self.rules
            ),
        )

    def allow(
        self, tool: str, *, arg_matcher: ArgMatcher | None = None, reason: str = ""
    ) -> "PermissionEngine":
        self.rules.append(
            PermissionRule(
                tool=tool,
                decision=PermissionDecision.ALLOW,
                arg_matcher=arg_matcher,
                reason=reason,
            )
        )
        return self

    def deny(
        self, tool: str, *, arg_matcher: ArgMatcher | None = None, reason: str = ""
    ) -> "PermissionEngine":
        self.rules.append(
            PermissionRule(
                tool=tool,
                decision=PermissionDecision.DENY,
                arg_matcher=arg_matcher,
                reason=reason,
            )
        )
        return self

    def ask(
        self, tool: str, *, arg_matcher: ArgMatcher | None = None, reason: str = ""
    ) -> "PermissionEngine":
        self.rules.append(
            PermissionRule(
                tool=tool,
                decision=PermissionDecision.ASK,
                arg_matcher=arg_matcher,
                reason=reason,
            )
        )
        return self

    def allow_read_only(
        self, tools: Any, *, reason: str = "read-only tool call"
    ) -> "PermissionEngine":
        """Allow any tool call whose :class:`ToolSpec` reports ``is_read_only(args)``."""

        def _matches(call: ToolCall) -> bool:
            spec = getattr(tools, "_tools", {}).get(call.tool)
            return bool(spec is not None and spec.is_read_only(call.args))

        self.rules.append(
            PermissionRule(
                tool="*",
                decision=PermissionDecision.ALLOW,
                call_matcher=_matches,
                reason=reason,
            )
        )
        return self

    def deny_destructive(
        self, tools: Any, *, reason: str = "destructive tool call denied"
    ) -> "PermissionEngine":
        """Deny any tool call whose :class:`ToolSpec` reports ``is_destructive(args)``."""

        def _matches(call: ToolCall) -> bool:
            spec = getattr(tools, "_tools", {}).get(call.tool)
            return bool(spec is not None and spec.is_destructive(call.args))

        self.rules.append(
            PermissionRule(
                tool="*",
                decision=PermissionDecision.DENY,
                call_matcher=_matches,
                reason=reason,
            )
        )
        return self

    def ask_destructive(
        self, tools: Any, *, reason: str = "destructive tool call requires approval"
    ) -> "PermissionEngine":
        """Require approval for any tool call whose :class:`ToolSpec` reports ``is_destructive(args)``."""

        def _matches(call: ToolCall) -> bool:
            spec = getattr(tools, "_tools", {}).get(call.tool)
            return bool(spec is not None and spec.is_destructive(call.args))

        self.rules.append(
            PermissionRule(
                tool="*",
                decision=PermissionDecision.ASK,
                call_matcher=_matches,
                reason=reason,
            )
        )
        return self

    def _add_origin_rule(
        self,
        tools_or_origin: Any,
        origin: str | None,
        decision: PermissionDecision,
        *,
        reason_prefix: str,
        reason: str = "",
    ) -> "PermissionEngine":
        if origin is None:
            tools_ref = None
            origin_pattern = tools_or_origin
        else:
            tools_ref = tools_or_origin
            origin_pattern = origin
        if not isinstance(origin_pattern, str) or not origin_pattern.strip():
            raise ValueError("origin pattern must be a non-empty string")
        rule = PermissionRule(
            tool="*",
            decision=decision,
            origin=origin_pattern,
            reason=reason or f"{reason_prefix} {origin_pattern!r}",
        )
        rule._tools_ref = tools_ref
        self.rules.append(rule)
        return self

    @overload
    def allow_origin(self, origin: str, /, *, reason: str = "") -> "PermissionEngine": ...

    @overload
    def allow_origin(
        self, tools: Any, origin: str, /, *, reason: str = ""
    ) -> "PermissionEngine": ...

    def allow_origin(
        self, tools_or_origin: Any, origin: str | None = None, /, *, reason: str = ""
    ) -> "PermissionEngine":
        """Allow tool calls whose :attr:`ToolSpec.origin` matches ``origin`` (exact or ``prefix*``)."""
        return self._add_origin_rule(
            tools_or_origin,
            origin,
            PermissionDecision.ALLOW,
            reason_prefix="allowed tool origin",
            reason=reason,
        )

    @overload
    def deny_origin(self, origin: str, /, *, reason: str = "") -> "PermissionEngine": ...

    @overload
    def deny_origin(
        self, tools: Any, origin: str, /, *, reason: str = ""
    ) -> "PermissionEngine": ...

    def deny_origin(
        self, tools_or_origin: Any, origin: str | None = None, /, *, reason: str = ""
    ) -> "PermissionEngine":
        """Deny tool calls whose :attr:`ToolSpec.origin` matches ``origin`` (exact or ``prefix*``)."""
        return self._add_origin_rule(
            tools_or_origin,
            origin,
            PermissionDecision.DENY,
            reason_prefix="denied tool origin",
            reason=reason,
        )

    @overload
    def ask_origin(self, origin: str, /, *, reason: str = "") -> "PermissionEngine": ...

    @overload
    def ask_origin(self, tools: Any, origin: str, /, *, reason: str = "") -> "PermissionEngine": ...

    def ask_origin(
        self, tools_or_origin: Any, origin: str | None = None, /, *, reason: str = ""
    ) -> "PermissionEngine":
        """Require approval for tool calls whose :attr:`ToolSpec.origin` matches ``origin``."""
        return self._add_origin_rule(
            tools_or_origin,
            origin,
            PermissionDecision.ASK,
            reason_prefix="approval required for tool origin",
            reason=reason,
        )

    def evaluate(self, call: ToolCall, *, tools: Any = None) -> PermissionOutcome:
        """Run the call through all rules; first match wins.

        A matching ``DEFAULT`` rule resolves through the engine default.

        When a rule's decision is ``ASK``:
        - If an ``ask_handler`` is set, it is called and must return
          ``ALLOW`` or ``DENY``. Any other value (including ``ASK`` or
          ``DEFAULT``) is treated as ``DENY`` to fail closed.
        - Without a handler, the call is denied, regardless of ``default``.
        """
        for rule in self.rules:
            matched, matcher_failed = rule._match(call, tools=tools)
            if matched:
                decision = rule.decision
                if decision == PermissionDecision.DEFAULT:
                    decision = self._resolve_default(call)
                if matcher_failed and decision == PermissionDecision.ASK:
                    decision = PermissionDecision.DENY
                elif decision == PermissionDecision.ASK:
                    if self.ask_handler is not None:
                        try:
                            original = (call.call_id, call.tool, deepcopy(call.args))
                            policy = self._policy_snapshot()
                            decision = self.ask_handler(call, rule)
                            if decision == PermissionDecision.ALLOW and (
                                not _same_action_value(
                                    original, (call.call_id, call.tool, call.args)
                                )
                                or not _same_action_value(policy, self._policy_snapshot())
                            ):
                                logger.warning(
                                    "Approval changed the action or policy for '%s'", call.tool
                                )
                                decision = PermissionDecision.DENY
                        except Exception as exc:
                            logger.error(
                                "Approval failed for '%s' (%s)", call.tool, type(exc).__name__
                            )
                            decision = PermissionDecision.DENY
                        # Guard: handler must return ALLOW or DENY.
                        if decision not in (PermissionDecision.ALLOW, PermissionDecision.DENY):
                            logger.warning(
                                "ask_handler returned invalid type %s for tool '%s' - "
                                "treating as DENY (must return ALLOW or DENY)",
                                type(decision).__name__,
                                call.tool,
                            )
                            decision = PermissionDecision.DENY
                    else:
                        decision = PermissionDecision.DENY
                outcome = PermissionOutcome(
                    decision=decision,
                    rule=rule,
                    reason=rule.reason,
                )
                if outcome.denied:
                    self._record_denial(call, rule, rule.reason)
                return outcome

        outcome = PermissionOutcome(decision=self._resolve_default(call), reason="no rule matched")
        if outcome.denied:
            self._record_denial(call, None, outcome.reason)
        return outcome

    def _resolve_default(self, call: ToolCall) -> PermissionDecision:
        """Collapse ``self.default`` to a concrete ALLOW/DENY.

        ``DEFAULT`` or ``ASK`` at the engine-default level are ambiguous
        outcomes that would otherwise leak into :class:`PermissionOutcome`
        and be silently treated as not-allowed-and-not-denied (effectively
        fail-open in some callers). Collapse them to ``DENY`` so the
        engine always produces a decisive outcome.
        """
        if self.default in (PermissionDecision.ALLOW, PermissionDecision.DENY):
            return self.default
        logger.warning(
            "PermissionEngine.default=%r is ambiguous for '%s' - "
            "collapsing to DENY (configure default=ALLOW or DENY to silence)",
            self.default,
            call.tool,
        )
        return PermissionDecision.DENY

    def _record_denial(self, call: ToolCall, rule: PermissionRule | None, reason: str) -> None:
        # Strip internal ``__…__`` scaffolding keys (e.g. ``__theory__``)
        # that parse.py stamps onto tool args - those are agent-internal
        # metadata, not user-visible args, and leaking them into an
        # audit log is noisy + potentially sensitive.
        clean_args = {k: v for k, v in call.args.items() if not k.startswith("__")}
        self.denials.append(
            {
                "tool": call.tool,
                "args": clean_args,
                "rule": rule.tool if rule else None,
                "reason": reason,
            }
        )


# ── Permission hook helper ─────────────────────────────────────


class PermissionHook:
    """Adapt a :class:`PermissionEngine` to the :class:`LoopHook` surface.

    This is the principled way to install declarative permission rules
    into the new ``HookDecision`` world: one hook class, registered in
    ``hooks=[...]`` alongside everything else, producing the same
    :class:`HookDecision` shape all other hook slots use.

    Example::

        engine = PermissionEngine(default=PermissionDecision.ALLOW)
        engine.deny("bash", arg_matcher=lambda a: "rm -rf" in a.get("cmd", ""))

        for step in composable_loop(
            llm=..., tools=..., state=...,
            hooks=[PermissionHook(engine)],
        ):
            ...
    """

    def __init__(self, engine: "PermissionEngine") -> None:
        self.engine = engine
        self._lock = threading.RLock()
        self._default_tools: Any = None
        self._tools_by_state_id: OrderedDict[int, tuple[Any, Any]] = OrderedDict()
        self._bound_tools_var: ContextVar[Any] = ContextVar(
            f"looplet_perm_tools_{id(self)}", default=None
        )
        self._approved_by_key: OrderedDict[
            Any, tuple[ToolCall, tuple[int, str, str, int | None, dict[str, Any], tuple[Any, ...]]]
        ] = OrderedDict()
        self._approved_var: ContextVar[
            tuple[int, str, str, int | None, dict[str, Any], tuple[Any, ...]] | None
        ] = ContextVar(f"looplet_perm_approved_{id(self)}", default=None)

    @property
    def _tools(self) -> Any:
        ctx_tools = self._bound_tools_var.get()
        return ctx_tools if ctx_tools is not None else self._default_tools

    @_tools.setter
    def _tools(self, value: Any) -> None:
        with self._lock:
            self._default_tools = value
        self._bound_tools_var.set(value)

    @property
    def _approved(self) -> tuple[int, str, str, int | None, dict[str, Any], tuple[Any, ...]] | None:
        return self._approved_var.get()

    @_approved.setter
    def _approved(
        self, value: tuple[int, str, str, int | None, dict[str, Any], tuple[Any, ...]] | None
    ) -> None:
        self._approved_var.set(value)

    @staticmethod
    def _approval_key(tool_call: ToolCall) -> Any:
        return ("cid", tool_call.call_id) if tool_call.call_id else ("obj", id(tool_call))

    def _resolve_tools(self, state: Any) -> Any:
        if state is not None:
            with self._lock:
                entry = self._tools_by_state_id.get(id(state))
                if entry is not None and entry[0] is state:
                    return entry[1]
        return self._tools

    def bind(self, loop_ctx: Any) -> None:
        tools = getattr(loop_ctx, "tools", None)
        state = getattr(loop_ctx, "state", None)
        self._bound_tools_var.set(tools)
        with self._lock:
            if self._default_tools is None and tools is not None:
                self._default_tools = tools
            if state is not None and tools is not None:
                sid = id(state)
                self._tools_by_state_id.pop(sid, None)
                self._tools_by_state_id[sid] = (state, tools)
                while len(self._tools_by_state_id) > 128:
                    self._tools_by_state_id.popitem(last=False)

    def to_config(self) -> dict:
        """Cartridge round-trip: emit ``engine`` as an ``@ref`` so the
        workspace writer auto-generates ``resources/<name>.py``.

        When ``self.engine`` was produced by a workspace resource
        builder (its class lives in ``_chw_resource_<name>``), the
        original ref name is preserved - e.g. a workspace declaring
        ``resources/sql_permissions.py`` round-trips as
        ``{"engine": "@sql_permissions"}``. Otherwise the writer
        emits the generic ``"@engine"`` name.
        """
        from looplet.refs import resource_ref_for  # noqa: PLC0415

        ref = resource_ref_for(self.engine)
        return {"engine": ref or "@engine"}

    def on_event(self, payload: Any) -> Any:
        """Fire on ``PRE_TOOL_USE`` and convert engine outcomes to decisions."""
        # Lazy import - avoids a hard cycle with looplet.events.
        from looplet.events import LifecycleEvent  # noqa: PLC0415
        from looplet.hook_decision import Allow, Deny  # noqa: PLC0415

        extra = getattr(payload, "extra", None)
        if isinstance(extra, dict) and "subagent_id" in extra:
            return None
        if payload.event == LifecycleEvent.STOP:
            state = getattr(payload, "state", None)
            with self._lock:
                if state is not None:
                    entry = self._tools_by_state_id.get(id(state))
                    if entry is not None and entry[0] is state:
                        self._tools_by_state_id.pop(id(state), None)
                else:
                    self._approved_by_key.clear()
            self._approved = None
            return None
        if payload.event != LifecycleEvent.PRE_TOOL_USE:
            return None
        if payload.tool_call is None:
            return None
        key = self._approval_key(payload.tool_call)
        with self._lock:
            self._approved_by_key.pop(key, None)
        self._approved = None
        tools = self._resolve_tools(getattr(payload, "state", None))
        outcome = self.engine.evaluate(payload.tool_call, tools=tools)
        audit = PolicyDecision(
            decision=outcome.decision.value,
            tool=payload.tool_call.tool,
            policy_id=(
                f"origin:{outcome.rule.origin}"
                if outcome.rule is not None
                and outcome.rule.origin is not None
                and outcome.rule.tool == "*"
                else outcome.rule.tool
                if outcome.rule is not None
                else "default"
            ),
            reason=outcome.reason,
        )
        if outcome.allowed:
            if outcome.rule is not None and outcome.rule.decision == PermissionDecision.ASK:
                spec_id = id(tools.get(payload.tool_call.tool)) if tools is not None else None
                stamp = (
                    id(payload.tool_call),
                    payload.tool_call.call_id,
                    payload.tool_call.tool,
                    spec_id,
                    deepcopy(payload.tool_call.args),
                    self.engine._policy_snapshot(),
                )
                with self._lock:
                    self._approved_by_key.pop(key, None)
                    self._approved_by_key[key] = (payload.tool_call, stamp)
                    while len(self._approved_by_key) > 128:
                        self._approved_by_key.popitem(last=False)
                self._approved = stamp
            return Allow(policy_decision=audit)
        if outcome.denied:
            return Deny(
                outcome.reason or f"permission denied for '{payload.tool_call.tool}'",
                policy_decision=audit,
            )
        # ALLOW by default for ASK/DEFAULT outcomes that slipped through.
        return None

    # Back-compat: many older hooks use check_permission. Expose it so
    # this hook behaves correctly even if someone calls the per-method
    # surface directly (e.g. in tests).
    def check_permission(self, tool_call: ToolCall, state: AgentState) -> bool:
        key = self._approval_key(tool_call)
        approved = None
        with self._lock:
            saved = self._approved_by_key.pop(key, None)
            if saved is not None and (tool_call.call_id or saved[0] is tool_call):
                approved = saved[1]
        ctx_approved = self._approved
        self._approved = None
        if approved is None:
            approved = ctx_approved
        tools = self._resolve_tools(state)
        if approved is not None:
            spec_id = id(tools.get(tool_call.tool)) if tools is not None else None
            if _same_action_value(
                approved,
                (
                    id(tool_call),
                    tool_call.call_id,
                    tool_call.tool,
                    spec_id,
                    tool_call.args,
                    self.engine._policy_snapshot(),
                ),
            ):
                return True
            self.engine._record_denial(tool_call, None, "Approved action or policy changed")
            return False
        outcome = self.engine.evaluate(tool_call, tools=tools)
        return not outcome.denied
