"""High-level presets for common agent configurations.

Presets reduce the boilerplate needed to set up an agent from ~50 lines
to ~3 lines.  Each preset returns an :class:`AgentPreset` dataclass
containing a pre-configured ``LoopConfig``, hook list, tool registry,
and ``DefaultState`` - everything ``composable_loop`` needs.

Usage::

    from looplet.presets import coding_agent_preset

    preset = coding_agent_preset(workspace="/tmp/my-project")
    for step in preset.run(my_llm, task={"description": "Implement fizzbuzz with tests"}):
        print(step.pretty())

Presets are opinionated defaults.  Override any field after creation::

    preset = coding_agent_preset(workspace="/tmp")
    preset.config.max_steps = 50  # override budget
    preset.hooks.append(my_custom_hook)  # add a hook
"""

from __future__ import annotations

import os
import subprocess
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterable, cast

from looplet.budget import ContextBudget, ThresholdCompactHook
from looplet.compact import DefaultCompactService
from looplet.harness import ResolvedHarness, resolve_harness
from looplet.loop import LoopConfig
from looplet.memory import StaticMemorySource
from looplet.tools import BaseToolRegistry, ToolSpec, register_done_tool, tool, tools_from
from looplet.types import CloseableResource, DefaultState, RunResult


@dataclass(frozen=True)
class ShutdownReport:
    """JSON-safe summary of one preset shutdown attempt."""

    closed_components: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "closed_components": list(self.closed_components),
            "errors": list(self.errors),
        }


__all__ = [
    "AgentPreset",
    "ShutdownReport",
    "coding_agent_preset",
    "research_agent_preset",
    "minimal_preset",
]


class _PresetRunIterator:
    """Release a preset claim when closed before execution begins."""

    def __init__(
        self,
        iterator: Any,
        release: Callable[[], None],
        has_executed: Callable[[], bool] | None = None,
    ) -> None:
        self._iterator = iterator
        self._release = release
        self._has_executed = has_executed
        self._started = False
        self._released = False

    def _finish(self) -> None:
        if (
            not self._started
            and not self._released
            and (self._has_executed is None or not self._has_executed())
        ):
            self._released = True
            self._release()

    def __iter__(self) -> "_PresetRunIterator":
        return self

    def __next__(self) -> Any:
        try:
            item = next(self._iterator)
            self._started = True
            return item
        except StopIteration:
            self._started = True
            raise
        except BaseException:
            self._finish()
            raise

    def close(self) -> None:
        try:
            close = getattr(self._iterator, "close", None)
            if callable(close):
                close()
        finally:
            self._finish()

    def __del__(self) -> None:
        self._finish()


class _PresetAsyncIterator:
    """Async equivalent of :class:`_PresetRunIterator`."""

    def __init__(
        self,
        iterator: Any,
        release: Callable[[], None],
        has_executed: Callable[[], bool] | None = None,
    ) -> None:
        self._iterator = iterator
        self._release = release
        self._has_executed = has_executed
        self._started = False
        self._released = False

    def _finish(self) -> None:
        if (
            not self._started
            and not self._released
            and (self._has_executed is None or not self._has_executed())
        ):
            self._released = True
            self._release()

    def __aiter__(self) -> "_PresetAsyncIterator":
        return self

    async def __anext__(self) -> Any:
        try:
            item = await self._iterator.__anext__()
            self._started = True
            return item
        except StopAsyncIteration:
            self._started = True
            raise
        except BaseException:
            self._finish()
            raise

    async def aclose(self) -> None:
        try:
            close = getattr(self._iterator, "aclose", None)
            if callable(close):
                await cast(Awaitable[Any], close())
        finally:
            self._finish()

    def __del__(self) -> None:
        self._finish()


# ── Preset container ─────────────────────────────────────────────


class _ModelGatewayBinding:
    def __init__(self, gateway: Any) -> None:
        self.gateway = gateway

    def bind(self, loop_context: Any) -> None:
        self.gateway.bind(loop_context)


@dataclass
class AgentPreset:
    """Complete agent configuration returned by preset functions.

    Contains everything needed for ``composable_loop``.  All fields are
    mutable - override any after construction for customization.

    For the common case, call :meth:`run` to drive the loop directly::

        preset = coding_agent_preset(workspace="/tmp")
        for step in preset.run(my_llm, task={"description": "..."}):
            print(step.pretty())
    """

    config: LoopConfig
    """Loop configuration (max_steps, system_prompt, compact chain, etc.)."""

    hooks: list[Any]
    """List of LoopHook instances."""

    tools: BaseToolRegistry
    """Pre-registered tool registry."""

    state: DefaultState
    """Agent state with budget tracking."""

    resources: dict[str, Any] = field(default_factory=dict)
    """Cartridge-built resources, exposed by name.

    When a preset is loaded from a workspace, every resource declared
    in ``resources/<name>.py`` is published here under its declared
    name. Callers that need post-load access to live objects (e.g. the
    benchmark harness pulling out an ``ExplorationPrimitives`` to feed
    the loop, or an evidence-bundle writer pulling out a session log
    for archival) read from this dict.

    Empty for presets constructed directly in code (no workspace).
    Mutable: callers may inject test doubles by direct assignment.
    """

    owned_resources: list[CloseableResource] = field(default_factory=list)
    """Closeable instances built by cartridge resource modules.

    Directly constructed presets leave this empty unless the caller
    explicitly transfers ownership. Non-closeable resource values remain
    ordinary dependency-injection data.
    """

    mcp_adapters: list[Any] = field(default_factory=list)
    """Live :class:`looplet.mcp.MCPToolAdapter` instances spawned by the
    cartridge loader, one per ``mcp_servers:`` entry in ``config.yaml``.

    Each adapter owns a subprocess. Call :meth:`close` (or use the
    preset as a context manager) to terminate them cleanly when the
    agent finishes. Empty for cartridges that declare no MCP servers
    and for presets constructed directly in code.
    """

    builtin_tool_names: list[str] = field(default_factory=list)
    """Names of looplet-shipped tools enabled via ``builtin_tools:`` in
    ``config.yaml`` (e.g. ``subagent``).

    Recorded so :func:`looplet.cartridge.preset_to_cartridge` can
    re-emit the ``builtin_tools:`` directive instead of trying to
    serialise the builtin's source (which would lose its loader-provided
    resources like ``workspace_config``). Empty for presets built in
    code or cartridges that declare no builtin tools.
    """

    mcp_servers: dict[str, Any] = field(default_factory=dict)
    """The ``mcp_servers:`` block (server name → config) from
    ``config.yaml``, with ``${runtime.*}`` placeholders already resolved.

    Recorded so :func:`looplet.cartridge.preset_to_cartridge` can
    re-emit the directive (and skip the MCP-discovered tools, whose
    executors are closures that cannot round-trip to disk). Empty for
    presets built in code or cartridges that declare no MCP servers.
    """

    state_service_handles: list[Any] = field(default_factory=list)
    """Live :class:`looplet.state_service.StateServiceHandle` instances
    spawned by the cartridge loader, one per ``state_services:`` entry in
    ``config.yaml``.

    Each handle owns a shared-mutable-state server subprocess (behind a
    Unix socket). Call :meth:`close` (or use the preset as a context
    manager) to terminate them cleanly. Empty for cartridges that declare
    no state services and for presets constructed directly in code.
    """

    state_services: dict[str, Any] = field(default_factory=dict)
    """The ``state_services:`` block (service name → config) from
    ``config.yaml``, with ``${runtime.*}`` placeholders already resolved.

    Recorded so :func:`looplet.cartridge.preset_to_cartridge` can re-emit
    the directive (the injected :class:`StateServiceClient` is a live
    socket proxy that cannot round-trip to disk). Empty for presets built
    in code or cartridges that declare no state services.
    """

    model_gateway: Any = None
    """Live :class:`looplet.model_gateway.ModelGatewayHandle` started by
    the cartridge loader when the cartridge declares out-of-process tool
    servers (``mcp_servers:``) and ``llm_gateway`` is not disabled.

    The gateway exposes the loop's LLM backend to those out-of-process
    tools (and LEP hooks) over a Unix socket so they can call
    ``ctx.llm.generate(...)`` instead of degrading. The backend is bound
    at run time by :meth:`run` (``set_backend(llm)``); until then the
    gateway reports "no backend" and tools fall back gracefully. ``None``
    for cartridges with no out-of-process tools, presets built in code,
    or when ``llm_gateway: false`` is set.
    """

    llm_gateway_enabled: bool | None = None
    """Explicit cartridge ``llm_gateway:`` value for round-trip output.

    ``None`` means the cartridge omitted the directive and the loader default
    applies. Presets constructed directly in code also leave this unset.
    """

    cartridge_manifest: dict[str, Any] = field(default_factory=dict)
    """JSON-safe manifest retained for cartridge round-trips."""

    _lifecycle_lock: threading.RLock = field(
        default_factory=threading.RLock,
        init=False,
        repr=False,
        compare=False,
    )
    _run_claimed: bool = field(default=False, init=False, repr=False, compare=False)
    _closed: bool = field(default=False, init=False, repr=False, compare=False)
    _borrowed_resource_ids: frozenset[int] = field(
        default_factory=frozenset, init=False, repr=False, compare=False
    )
    _borrowed_hook_ids: frozenset[int] = field(
        default_factory=frozenset, init=False, repr=False, compare=False
    )

    def fork(
        self,
        *,
        max_steps: int | None = None,
        hooks: Sequence[Any] | None = None,
        resources: dict[str, Any] | None = None,
    ) -> "AgentPreset":
        """Create a lightweight, isolated runnable copy without reloading disk artifacts.

        Shares immutable :class:`ToolSpec` definitions, cached schema views, and
        parent-owned resources while isolating mutable ``LoopConfig``,
        ``DefaultState``, registry active-loop leases, and stateful built-in hooks.
        Closing a forked preset never closes resources or subprocesses owned by
        the parent template.
        """
        import copy as _copy
        from dataclasses import replace as _dc_replace

        from looplet.approval import ApprovalHook
        from looplet.budget import BudgetTelemetry
        from looplet.harness import _AutomaticResultStore
        from looplet.limits import (
            BudgetWarningHook,
            PerToolLimitHook,
            SettlementHook,
            ToolCallBudgetHook,
        )
        from looplet.permissions import PermissionHook
        from looplet.provenance import ToolOutputProvenanceHook
        from looplet.result_store import ToolOutputSpilloverHook
        from looplet.stagnation import StagnationHook
        from looplet.steering import SteeringHook
        from looplet.telemetry import Tracer, TracingHook
        from looplet.terminal_gate import TerminalGateHook
        from looplet.tools import StopOnUnknownEffectHook
        from looplet.untrusted_boundary import UntrustedBoundaryHook

        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("Cannot fork a closed AgentPreset")
            if self.model_gateway is not None or self.llm_gateway_enabled:
                raise RuntimeError(
                    "Cannot fork an AgentPreset with an active model_gateway; "
                    "load a separate preset per gateway server."
                )

            effective_steps = max_steps if max_steps is not None else self.config.max_steps
            forked_config = _dc_replace(
                self.config,
                max_steps=effective_steps,
                run_envelope=None,
                initial_checkpoint=None,
                disabled_defaults=list(self.config.disabled_defaults),
                done_tools=list(self.config.done_tools),
                done_tool_schemas=_copy.deepcopy(self.config.done_tool_schemas),
                memory_sources=list(self.config.memory_sources),
                scoped_context_sources=list(self.config.scoped_context_sources),
                tool_metadata=dict(self.config.tool_metadata),
                generate_kwargs=dict(self.config.generate_kwargs),
            )
            shared_res = {
                k: v
                for k, v in {**self.tools.resources, **self.resources}.items()
                if not isinstance(v, _AutomaticResultStore)
            }
            if resources:
                shared_res.update(resources)

            forked_tools = self.tools.clone(resources=shared_res, deep_copy_parameters=True)

            def _clone_hook(h: Any) -> Any:
                from typing import Literal as _Lit

                if isinstance(h, ThresholdCompactHook):
                    tier = cast(_Lit["warning", "error"], h.fire_tier)
                    return ThresholdCompactHook(h.budget, fire_tier=tier)
                if isinstance(h, StagnationHook):
                    return StagnationHook(
                        threshold=h._threshold,
                        fingerprint=h._fingerprint_fn,
                        nudge=h._nudge,
                        progress=h._progress_fn,
                        reset_after_nudge=h._reset_after_nudge,
                        ignore_tools=set(h._ignore_tools),
                    )
                if isinstance(h, ToolCallBudgetHook):
                    return ToolCallBudgetHook(max_calls=h.max_calls)
                if isinstance(h, PerToolLimitHook):
                    return PerToolLimitHook(
                        limits=dict(h._limits) if h._limits else None,
                        default_limit=h._default_limit,
                        message=h._message,
                    )
                if isinstance(h, BudgetWarningHook):
                    return BudgetWarningHook(thresholds=h._thresholds, message=h._message)
                if isinstance(h, StopOnUnknownEffectHook):
                    return StopOnUnknownEffectHook()
                if isinstance(h, TracingHook):
                    return TracingHook(Tracer())
                if isinstance(h, PermissionHook):
                    return PermissionHook(h.engine)
                if isinstance(h, UntrustedBoundaryHook):
                    return UntrustedBoundaryHook(
                        trusted_tools=h.trusted_tools,
                        mode=h.mode,
                        frame_errors=h.frame_errors,
                        nonce=h._explicit_nonce,
                        rotate_per_run=h.rotate_per_run,
                    )
                if isinstance(h, SettlementHook):
                    return SettlementHook(
                        reserve_steps=h.reserve_steps,
                        reserve_calls=h.reserve_calls,
                        reserve_tokens=h.reserve_tokens,
                        reserve_seconds=h.reserve_seconds,
                        allowed_tools=h.allowed_tools,
                        blocked_tools=h.blocked_tools,
                        message=h.message,
                    )
                if isinstance(h, ToolOutputProvenanceHook):
                    return ToolOutputProvenanceHook(
                        excluded_tools=sorted(h.excluded_tools),
                        min_line_chars=h.min_line_chars,
                        max_lines=h.max_lines,
                    )
                if isinstance(h, TerminalGateHook):
                    return TerminalGateHook(
                        checks=h.checks,
                        required_tools=h.required_tools,
                        required_artifacts=h.required_artifacts,
                        workspace_root=h.workspace_root,
                        provenance_hook=h.provenance_hook,
                        verify_quotes=h.verify_quotes,
                        quote_args=h.quote_args,
                        done_tools=h._explicit_done_tools,
                        allow_on_settlement=h.allow_on_settlement,
                        allow_on_last_step=h.allow_on_last_step,
                        settlement_hook=h.settlement_hook,
                        max_denials=h.max_denials,
                    )
                if isinstance(h, ToolOutputSpilloverHook):
                    return ToolOutputSpilloverHook(
                        max_inline_chars=h.max_inline_chars,
                        preview_chars=h.preview_chars,
                        store=h._explicit_store,
                        persist_dir=h.persist_dir,
                        max_bytes=h.max_bytes,
                        excluded_tools=h.excluded_tools,
                    )
                if isinstance(h, SteeringHook):
                    return SteeringHook(
                        queue=h.queue,
                        intercept_dispatch=h.intercept_dispatch,
                        mode=h.mode,
                        prefix=h.prefix,
                    )
                if isinstance(h, ApprovalHook):
                    return ApprovalHook()
                if isinstance(h, BudgetTelemetry):
                    return BudgetTelemetry(h.budget)
                return h

            source_hooks = list(hooks) if hooks is not None else self.hooks
            cloned_by_id: dict[int, Any] = {}
            forked_hooks: list[Any] = []
            for orig in source_hooks:
                cloned = _clone_hook(orig)
                cloned_by_id[id(orig)] = cloned
                forked_hooks.append(cloned)
            for cloned in forked_hooks:
                if isinstance(cloned, TerminalGateHook):
                    if (
                        cloned.provenance_hook is not None
                        and id(cloned.provenance_hook) in cloned_by_id
                    ):
                        cloned.provenance_hook = cloned_by_id[id(cloned.provenance_hook)]
                    if (
                        cloned.settlement_hook is not None
                        and id(cloned.settlement_hook) in cloned_by_id
                    ):
                        cloned.settlement_hook = cloned_by_id[id(cloned.settlement_hook)]
            parent_hook_ids = {id(h) for h in self.hooks}

            child = AgentPreset(
                config=forked_config,
                hooks=forked_hooks,
                tools=forked_tools,
                state=DefaultState(max_steps=effective_steps),
                resources=dict(shared_res),
                owned_resources=[],
                mcp_adapters=[],
                builtin_tool_names=list(self.builtin_tool_names),
                mcp_servers=dict(self.mcp_servers),
                state_service_handles=[],
                state_services=dict(self.state_services),
                model_gateway=None,
                llm_gateway_enabled=self.llm_gateway_enabled,
                cartridge_manifest=dict(self.cartridge_manifest),
            )
            child._borrowed_resource_ids = frozenset(id(v) for v in shared_res.values())
            child._borrowed_hook_ids = frozenset(
                id(h) for h in forked_hooks if id(h) in parent_hook_ids
            )
            return child

    def close(self) -> ShutdownReport:
        """Terminate all subprocesses owned by this preset.

        Covers LEP hooks, ``mcp_servers:`` adapters, ``state_services:``
        handles, and the model gateway. Safe to call multiple times.
        Exceptions during close are logged and swallowed so one misbehaving
        server cannot block the rest.
        """
        from looplet.lep import LEPHookAdapter  # noqa: PLC0415

        with self._lifecycle_lock:
            self._closed = True
            hooks_snapshot = [
                h
                for h in self.hooks
                if isinstance(h, LEPHookAdapter) and id(h) not in self._borrowed_hook_ids
            ]
            adapters_snapshot, self.mcp_adapters = list(self.mcp_adapters), []
            handles_snapshot, self.state_service_handles = list(self.state_service_handles), []
            gateway_snapshot, self.model_gateway = self.model_gateway, None
            resources_snapshot, self.owned_resources = list(self.owned_resources), []

        closed_components: list[str] = []
        errors: list[str] = []

        def _close(component: Any, label: str) -> None:
            try:
                component.close()
                closed_components.append(label)
            except Exception as exc:  # pragma: no cover - defensive
                errors.append(f"{label}: {type(exc).__name__}: {exc}")
                import logging  # noqa: PLC0415

                logging.getLogger(__name__).warning("error closing %s", label, exc_info=True)

        for hook in hooks_snapshot:
            _close(hook, "lep_hook")
        for adapter in adapters_snapshot:
            _close(adapter, "mcp_adapter")
        for handle in handles_snapshot:
            _close(handle, "state_service")
        if gateway_snapshot is not None:
            _close(gateway_snapshot, "model_gateway")
        closed_ids: set[int] = set()
        for resource in reversed(resources_snapshot):
            resource_id = id(resource)
            if resource_id in closed_ids:
                continue
            closed_ids.add(resource_id)
            _close(resource, "resource")
        return ShutdownReport(tuple(closed_components), tuple(errors))

    def __enter__(self) -> "AgentPreset":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def _contract_errors(self) -> list[str]:
        """Return errors in this preset's executable wiring."""
        errors: list[str] = []
        names = self.tools.tool_names
        if len(names) != len(set(names)):
            errors.append("tool names must be unique")
        terminal_tools = {self.config.done_tool, *self.config.done_tools}
        if not terminal_tools.intersection(names):
            errors.append(
                "preset must register at least one configured terminal tool: "
                + ", ".join(sorted(terminal_tools))
            )
        if self.config.max_steps <= 0:
            errors.append("config.max_steps must be positive")
        for tool_name, spec in self.tools.tool_specs.items():
            for contract_error in spec.contract_errors():
                errors.append(f"tool {tool_name!r}: {contract_error}")
        declared_resources = {
            resource_name
            for spec in self.tools.tool_specs.values()
            for resource_name in getattr(spec, "requires", ())
        }
        missing_resources = sorted(declared_resources - set(self.resources) - {"tool_result_store"})
        if missing_resources:
            errors.append(
                "tool resource dependencies are not provided by the preset: "
                + ", ".join(missing_resources)
            )
        store = self.resources.get("tool_result_store", self.tools)
        for tool_name, method in (
            ("list_tool_results", "list_results"),
            ("read_tool_result", "read_result"),
            ("search_tool_result", "search_result"),
            ("read_artifact_slice", "read_result"),
            ("search_artifact", "search_result"),
        ):
            if tool_name in names and not callable(getattr(store, method, None)):
                errors.append(f"tool_result_store must provide callable {method} for {tool_name}")
        owned_ids = {id(resource) for resource in self.owned_resources} | set(
            self._borrowed_resource_ids
        )
        for handle in self.state_service_handles:
            client = getattr(handle, "client", None)
            if client is not None:
                owned_ids.add(id(client))
        unowned_closeables = sorted(
            name
            for name, resource in self.resources.items()
            if callable(getattr(resource, "close", None)) and id(resource) not in owned_ids
        )
        if unowned_closeables:
            errors.append(
                "closeable bundle resources are not owned by AgentPreset: "
                + ", ".join(unowned_closeables)
            )
        return errors

    def _contract_warnings(self, runtime_max_steps: int | None = None) -> list[str]:
        """Return non-fatal consistency warnings for this preset."""
        warnings: list[str] = []
        if self.config.max_steps != self.state.max_steps:
            warnings.append("config.max_steps and state.max_steps differ")
        if runtime_max_steps is not None and self.config.max_steps != runtime_max_steps:
            warnings.append(
                "config.max_steps differs from runtime.max_steps "
                f"({self.config.max_steps} != {runtime_max_steps})"
            )
        return warnings

    def _prepare_run(self, llm: Any, extra_hooks: Iterable[Any]) -> list[Any]:
        """Claim, validate, and bind the same wiring for both loop drivers."""
        self._claim_run()
        try:
            resources = {**self.tools.resources, **self.resources}
            self.resources.update(resources)
            self.tools.set_resources(resources)
            errors = self._contract_errors()
            if errors:
                raise ValueError("invalid agent preset: " + "; ".join(errors))
            hooks = [*self.hooks, *extra_hooks]
            components = [*self.mcp_adapters, *hooks, *self.state_service_handles]
            if self.model_gateway is not None:
                components.append(self.model_gateway)
            bound: set[int] = set()
            for component in components:
                if id(component) in bound:
                    continue
                bound.add(id(component))
                setter = getattr(component, "set_run_envelope", None)
                if callable(setter):
                    setter(self.config.run_envelope)
            if self.model_gateway is not None:
                if getattr(self.config, "resource_budget", None) is not None and callable(
                    getattr(self.model_gateway, "set_budget", None)
                ):
                    self.model_gateway.set_budget(self.config.resource_budget)
                self.model_gateway.set_backend(llm)
                if callable(getattr(self.model_gateway, "bind", None)):
                    hooks.append(_ModelGatewayBinding(self.model_gateway))
            return hooks
        except BaseException:
            self._release_failed_claim()
            raise

    def resolve_harness(self) -> ResolvedHarness:
        """Inspect the same effective defaults used by Python and cartridge runs."""
        return resolve_harness(self.config, self.hooks)

    def run(
        self,
        llm: Any,
        *,
        task: Any = None,
        context: Any = None,
        session_log: Any = None,
        conversation: Any = None,
        stream: Any = None,
        images: Sequence[str] | None = None,
        extra_hooks: Iterable[Any] = (),
    ) -> Any:
        """Drive ``composable_loop`` with this preset's wiring.

        Equivalent to::

            composable_loop(
                llm=llm, tools=self.tools, state=self.state,
                config=self.config, hooks=self.hooks, task=task,
            )

        Returns the loop generator - iterate to drive the agent.
        """
        from looplet.loop import composable_loop  # noqa: PLC0415

        hooks = self._prepare_run(llm, extra_hooks)
        try:
            loop = composable_loop(
                llm=llm,
                tools=self.tools,
                state=self.state,
                config=self.config,
                hooks=hooks,
                task=task,
                context=context,
                session_log=session_log,
                conversation=conversation,
                stream=stream,
                images=images,
            )
        except BaseException:
            self._release_failed_claim()
            raise

        def _drive() -> Any:
            try:
                return (yield from loop)
            finally:
                self._mark_run_finished()

        return _PresetRunIterator(_drive(), self._release_failed_claim, self._has_executed)

    def run_async(
        self,
        llm: Any,
        *,
        task: Any = None,
        context: Any = None,
        session_log: Any = None,
        conversation: Any = None,
        stream: Any = None,
        images: Sequence[str] | None = None,
        extra_hooks: Iterable[Any] = (),
    ) -> Any:
        """Drive the async loop with this preset's wiring."""
        from looplet.async_loop import async_composable_loop  # noqa: PLC0415

        hooks = self._prepare_run(llm, extra_hooks)
        try:
            loop = async_composable_loop(
                llm=llm,
                tools=self.tools,
                state=self.state,
                config=self.config,
                hooks=hooks,
                task=task,
                context=context,
                session_log=session_log,
                conversation=conversation,
                stream=stream,
                images=images,
            )
        except BaseException:
            self._release_failed_claim()
            raise

        async def _drive() -> Any:
            try:
                async for step in loop:
                    yield step
            finally:
                try:
                    await loop.aclose()
                finally:
                    self._mark_run_finished()

        return _PresetAsyncIterator(_drive(), self._release_failed_claim, self._has_executed)

    def run_result(self, llm: Any, **kwargs: Any) -> RunResult:
        """Consume :meth:`run` and return its accepted output and stop status.

        Arguments are forwarded to :meth:`run`. The caller retains ownership
        of this single-use preset and closes it, typically with ``with``.
        """
        iterator = self.run(llm, **kwargs)
        try:
            for _step in iterator:
                pass
        finally:
            iterator.close()
        return RunResult.from_state(self.state)

    async def run_result_async(self, llm: Any, **kwargs: Any) -> RunResult:
        """Consume :meth:`run_async` without changing preset ownership."""
        iterator = self.run_async(llm, **kwargs)
        try:
            async for _step in iterator:
                pass
        finally:
            await iterator.aclose()
        return RunResult.from_state(self.state)

    @property
    def run_claimed(self) -> bool:
        """Whether this preset has been claimed for an execution."""
        with self._lifecycle_lock:
            return self._run_claimed

    def _claim_run(self) -> None:
        """Claim this mutable preset for one sync or async execution."""
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("AgentPreset is closed; build a fresh preset for another run")
            if self._run_claimed:
                raise RuntimeError(
                    "AgentPreset is single-use; build a fresh preset for another run "
                    "or use a preset factory for repeated/concurrent execution"
                )
            self._run_claimed = True

    def _has_executed(self) -> bool:
        return getattr(self.state, "llm_calls", 0) > 0 or getattr(self.state, "step_count", 0) > 0

    def _release_failed_claim(self) -> None:
        with self._lifecycle_lock:
            self._run_claimed = False

    def _mark_run_finished(self) -> None:
        # The claim remains permanent. This marker exists only for lifecycle
        # introspection and future host cleanup policies.
        return None

    def runtime(
        self,
        *,
        store: Any = None,
        session: Any = None,
        checkpoint_every_n_steps: int | None = None,
    ) -> Any:
        """Return an :class:`AgentRuntime` around this preset."""
        from looplet.runtime import AgentRuntime  # noqa: PLC0415

        return AgentRuntime(
            self,
            store=store,
            session=session,
            checkpoint_every_n_steps=checkpoint_every_n_steps,
        )


# ── Tool implementations ─────────────────────────────────────────


def _bash(*, command: str, workspace: str = "") -> dict:
    """Execute a bash command.

    .. warning::

       This tool runs arbitrary shell commands with no sandboxing.
       Suitable for local development only.  For production deployments,
       gate with ``PermissionHook`` or replace with a sandboxed executor.
    """
    try:
        result = subprocess.run(
            ["bash", "-c", command],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=workspace or None,
        )
        output = result.stdout.strip()
        err = result.stderr.strip()
        combined = output + ("\n" + err if err else "")
        if len(combined) > 8000:
            combined = combined[:4000] + "\n...(truncated)...\n" + combined[-4000:]
        return {
            "stdout": output[:8000] if output else "",
            "stderr": err[:4000] if err else "",
            "exit_code": result.returncode,
            "next_step": (
                "Command succeeded."
                if result.returncode == 0
                else f"Command failed (exit {result.returncode}). Read stderr and fix."
            ),
        }
    except subprocess.TimeoutExpired:
        return {
            "error": "Command timed out after 120s",
            "remediation": "Check for infinite loops or blocking I/O.",
        }


def _resolve_workspace_path(workspace: str, file_path: str) -> str | None:
    """Resolve ``file_path`` inside ``workspace``, or return ``None`` if it escapes."""
    from pathlib import Path

    if not workspace:
        return file_path
    root = Path(workspace).resolve()
    candidate = Path(file_path)
    target = (candidate if candidate.is_absolute() else root / candidate).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return None
    return str(target)


class _WorkspaceFileCache:
    """Track read snapshots in a preset workspace to detect external modifications."""

    def __init__(self) -> None:
        self._snapshots: dict[str, str] = {}

    def record(self, resolved_path: str, content: str) -> None:
        self._snapshots[resolved_path] = content

    def clear(self) -> None:
        self._snapshots.clear()

    def is_stale(self, resolved_path: str, current_content: str) -> bool:
        snapshot = self._snapshots.get(resolved_path)
        return snapshot is not None and current_content != snapshot


def _fuzzy_line_hints(text: str, needle: str) -> list[tuple[int, float, str]]:
    """Return up to 3 closest lines when an exact string replacement fails."""
    import difflib

    target = needle.strip().splitlines()[0].strip() if needle.strip() else ""
    if not target:
        return []
    scored: list[tuple[int, float, str]] = []
    for index, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        ratio = difflib.SequenceMatcher(None, target, stripped).ratio()
        if ratio >= 0.55:
            scored.append((index, ratio, line))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:3]


def _read(
    *,
    file_path: str,
    workspace: str = "",
    start_line: int = 0,
    end_line: int = 0,
    _cache: _WorkspaceFileCache | None = None,
) -> dict:
    """Read a file with line numbers and optional 1-based inclusive line bounds."""
    full = _resolve_workspace_path(workspace, file_path)
    if full is None:
        return {
            "error": f"Path '{file_path}' is outside the workspace directory.",
            "remediation": "Use a relative path inside the workspace.",
        }
    if start_line < 0 or end_line < 0:
        return {
            "error": "start_line and end_line must be non-negative (1-based).",
            "remediation": "Pass positive 1-based line numbers or 0 for full file.",
        }
    if start_line > 0 and end_line > 0 and end_line < start_line:
        return {
            "error": f"end_line ({end_line}) must be >= start_line ({start_line}).",
            "remediation": "Ensure start_line <= end_line.",
        }
    try:
        with open(full, "rb") as raw_f:
            sample = raw_f.read(8192)
        if b"\x00" in sample:
            return {
                "error": f"Refused: '{file_path}' appears to be a binary file.",
                "binary": True,
                "remediation": "read only handles text files.",
            }
        with open(full, encoding="utf-8", errors="replace") as f:
            text = f.read()
        lines = text.splitlines(keepends=True)
        if _cache is not None:
            _cache.record(full, text)
        start_idx = max(0, start_line - 1) if start_line > 0 else 0
        end_idx = end_line if end_line > 0 else len(lines)
        selected = lines[start_idx:end_idx]
        numbered = "".join(f"{start_idx + i + 1:4d} | {line}" for i, line in enumerate(selected))
        if len(numbered) > 12000:
            numbered = numbered[:6000] + "\n...(truncated)...\n" + numbered[-6000:]
        return {"path": file_path, "content": numbered, "line_count": len(lines)}
    except FileNotFoundError:
        return {
            "error": f"File not found: {file_path}",
            "remediation": "Use glob to find files, or write to create.",
        }
    except IsADirectoryError:
        return {
            "error": f"'{file_path}' is a directory, not a file.",
            "remediation": "Use glob to list files inside the directory.",
        }


def _write(
    *,
    file_path: str,
    content: str,
    workspace: str = "",
    _cache: _WorkspaceFileCache | None = None,
) -> dict:
    """Create or overwrite a file."""
    full = _resolve_workspace_path(workspace, file_path)
    if full is None:
        return {
            "error": f"Path '{file_path}' is outside the workspace directory.",
            "remediation": "Use a relative path inside the workspace.",
        }
    os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(content)
    if _cache is not None:
        _cache.record(full, content)
    return {"written": file_path, "lines": content.count("\n") + 1}


def _edit(
    *,
    file_path: str,
    old_string: str,
    new_string: str,
    workspace: str = "",
    _cache: _WorkspaceFileCache | None = None,
) -> dict:
    """Replace exact string match in a file with staleness detection and diff output."""
    import difflib

    full = _resolve_workspace_path(workspace, file_path)
    if full is None:
        return {
            "error": f"Path '{file_path}' is outside the workspace directory.",
            "remediation": "Use a relative path inside the workspace.",
        }
    try:
        with open(full, encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        return {
            "error": f"File not found: {file_path}",
            "remediation": "Use write to create the file first.",
        }
    if _cache is not None and _cache.is_stale(full, text):
        return {
            "error": f"File '{file_path}' was modified since it was last read.",
            "stale": True,
            "remediation": "Call read first to inspect the latest file contents before editing.",
        }
    count = text.count(old_string)
    if count == 0:
        hints = _fuzzy_line_hints(text, old_string)
        result: dict[str, Any] = {
            "error": "old_string not found",
            "remediation": "Use read to see current content. Match exactly.",
        }
        if hints:
            result["similar_lines"] = [line_no for line_no, _, _ in hints]
        return result
    if count > 1:
        return {
            "error": f"old_string matches {count} locations - ambiguous",
            "remediation": "Include more context to make it unique.",
        }
    updated = text.replace(old_string, new_string, 1)
    with open(full, "w", encoding="utf-8") as f:
        f.write(updated)
    if _cache is not None:
        _cache.record(full, updated)
    diff_text = "".join(
        difflib.unified_diff(
            text.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{file_path}",
            tofile=f"b/{file_path}",
            n=3,
        )
    )
    if len(diff_text) > 2000:
        diff_text = diff_text[:2000] + "\n... [diff truncated]"
    return {"edited": file_path, "replacements": 1, "diff": diff_text}


def _glob(*, pattern: str, workspace: str = "") -> dict:
    """Find files matching a glob pattern."""
    import glob as globmod
    from pathlib import Path

    base = workspace or "."
    root = Path(base).resolve()
    matches = sorted(globmod.glob(os.path.join(base, pattern), recursive=True))
    rel: list[str] = []
    for match in matches:
        try:
            Path(match).resolve().relative_to(root)
        except ValueError:
            continue
        rel.append(os.path.relpath(match, base))
    if len(rel) > 100:
        return {"pattern": pattern, "files": rel[:100], "truncated": True, "total": len(rel)}
    return {"pattern": pattern, "files": rel, "total": len(rel)}


def _grep(*, pattern: str, path: str = ".", workspace: str = "") -> dict:
    """Search file contents with regex."""
    full = _resolve_workspace_path(workspace, path)
    if full is None:
        return {
            "error": f"Path '{path}' is outside the workspace directory.",
            "remediation": "Use a relative path inside the workspace.",
        }
    try:
        result = subprocess.run(
            [
                "grep",
                "-rn",
                "--include=*.py",
                "--include=*.ts",
                "--include=*.js",
                "--include=*.md",
                "--include=*.yaml",
                "--include=*.yml",
                "--include=*.json",
                "--include=*.toml",
                pattern,
                full,
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        lines = result.stdout.strip().splitlines()
        if len(lines) > 50:
            return {"pattern": pattern, "matches": lines[:50], "truncated": True}
        return {"pattern": pattern, "matches": lines, "total": len(lines)}
    except subprocess.TimeoutExpired:
        return {"error": "Search timed out", "remediation": "Narrow your pattern."}


def _build_coding_tools(
    workspace: str,
    file_cache: _WorkspaceFileCache | None = None,
) -> BaseToolRegistry:
    """Build a coding agent tool registry (bash, read, write, edit, glob, grep, think, done)."""
    cache = file_cache if file_cache is not None else _WorkspaceFileCache()

    @tool(
        description=(
            "Execute a bash command. Use for running tests, installing packages, "
            "searching, compiling, and shell operations."
        )
    )
    def bash(*, command: str) -> dict:
        return _bash(command=command, workspace=workspace)

    @tool(description="Read a file with line numbers. Use relative paths.", concurrent_safe=True)
    def read(*, file_path: str, start_line: int = 0, end_line: int = 0) -> dict:
        return _read(
            file_path=file_path,
            workspace=workspace,
            start_line=start_line,
            end_line=end_line,
            _cache=cache,
        )

    @tool(description="Create or overwrite a file. Use relative paths.")
    def write(*, file_path: str, content: str) -> dict:
        return _write(file_path=file_path, content=content, workspace=workspace, _cache=cache)

    @tool(
        description=(
            "Edit a file by replacing an exact string. Use read first to see current content."
        )
    )
    def edit(*, file_path: str, old_string: str, new_string: str) -> dict:
        return _edit(
            file_path=file_path,
            old_string=old_string,
            new_string=new_string,
            workspace=workspace,
            _cache=cache,
        )

    @tool(description="Find files by glob pattern.", concurrent_safe=True)
    def glob(*, pattern: str) -> dict:
        return _glob(pattern=pattern, workspace=workspace)

    @tool(
        description="Search file contents with regex. Returns matching lines with file:line.",
        concurrent_safe=True,
    )
    def grep(*, pattern: str, path: str = ".") -> dict:
        return _grep(pattern=pattern, path=path, workspace=workspace)

    return tools_from(
        [bash, read, write, edit, glob, grep],
        include_think=True,
        include_done=True,
        done_parameters={"summary": "Completion summary after tests pass"},
    )


def _build_research_tools(workspace: str) -> BaseToolRegistry:
    """Build a research agent tool registry (bash, read, glob, grep, think, done)."""

    @tool(description="Execute a bash command for inspection or analysis.")
    def bash(*, command: str) -> dict:
        return _bash(command=command, workspace=workspace)

    @tool(description="Read a file with line numbers. Use relative paths.", concurrent_safe=True)
    def read(*, file_path: str) -> dict:
        return _read(file_path=file_path, workspace=workspace)

    @tool(description="Find files by glob pattern.", concurrent_safe=True)
    def glob(*, pattern: str) -> dict:
        return _glob(pattern=pattern, workspace=workspace)

    @tool(
        description="Search file contents with regex. Returns matching lines with file:line.",
        concurrent_safe=True,
    )
    def grep(*, pattern: str, path: str = ".") -> dict:
        return _grep(pattern=pattern, path=path, workspace=workspace)

    return tools_from(
        [bash, read, glob, grep],
        include_think=True,
        include_done=True,
        done_parameters={"summary": "Research summary and findings"},
    )


# ── Coding agent hook ────────────────────────────────────────────


class _CodingGuardrailHook:
    """Best-effort test freshness and review nudges for the coding preset."""

    def __init__(self) -> None:
        self._tests_passed: bool = False
        self._files_written: set[str] = set()
        self._has_tests: bool = False

    def bind(self, _loop_context: Any) -> None:
        self._tests_passed = False
        self._files_written.clear()
        self._has_tests = False

    def post_dispatch(
        self,
        state: Any,
        session_log: Any,
        tool_call: Any,
        tool_result: Any,
        step_num: int,
    ) -> Any:
        from looplet.hook_decision import InjectContext  # noqa: PLC0415

        if tool_call.tool in {"write", "edit", "bash"}:
            self._tests_passed = False

        if tool_call.tool == "write":
            path = tool_call.args.get("file_path", "")
            self._files_written.add(path)
            if path.startswith("test_") or "/test_" in path:
                self._has_tests = True
            elif not self._has_tests:
                return InjectContext("You wrote source code but no tests yet. Write tests first.")

        if tool_call.tool == "bash":
            cmd = tool_call.args.get("command", "")
            data = tool_result.data or {}
            if "pytest" in cmd or "python -m pytest" in cmd:
                self._tests_passed = tool_result.error is None and data.get("exit_code", 1) == 0
                if not self._tests_passed:
                    return InjectContext(
                        "Tests failed. Read output, fix the exact issue, run tests again."
                    )
        return None

    def check_done(self, state: Any, session_log: Any, context: Any, step_num: int) -> Any:
        from looplet.hook_decision import HookDecision  # noqa: PLC0415

        if not self._tests_passed:
            return HookDecision(
                block="Run tests after the latest write, edit, or shell command before calling done."
            )
        return None

    def should_stop(self, state: Any, step_num: int, new_entities: int) -> bool:
        return False


# ── Preset functions ─────────────────────────────────────────────


def coding_agent_preset(
    workspace: str = ".",
    *,
    max_steps: int = 20,
    context_window: int = 128_000,
    system_prompt: str = "",
    require_tests: bool = True,
) -> AgentPreset:
    """Pre-configured coding agent with bash/read/write/edit/glob/grep tools.

    Returns an :class:`AgentPreset` ready for ``composable_loop``.
    Includes just-in-time guardrails (test enforcement), compaction chain,
    persistent coding standards, and context budget management.

    Args:
        workspace: Directory the agent operates in.
        max_steps: Maximum charged steps; successful free calls do not count.
        context_window: LLM context window size in tokens.
        system_prompt: Override system prompt. If empty, uses a sensible default.
        require_tests: If True, blocks done() until tests pass in this run
            after the latest write, edit, or other shell command.

    Example::

        preset = coding_agent_preset(workspace="/tmp/project")
        for step in composable_loop(
            llm=my_llm, tools=preset.tools, state=preset.state,
            config=preset.config, hooks=preset.hooks,
            task={"description": "Build a fibonacci module with tests"},
        ):
            print(step.pretty())
    """
    tools = _build_coding_tools(workspace)

    hooks: list[Any] = []
    if require_tests:
        hooks.append(_CodingGuardrailHook())
    hooks.append(ThresholdCompactHook(ContextBudget.for_window(context_window)))

    config = LoopConfig(
        max_steps=max_steps,
        system_prompt=system_prompt
        or (
            "You are a software engineer working in a project directory. "
            "Use relative file paths. Use bash to run tests (python -m pytest), "
            "install packages, and execute commands. Use edit for targeted "
            "fixes, write for new files. Run tests before calling done."
        ),
        compact_service=DefaultCompactService(keep_recent=2, keep_recent_tool_results=5),
        memory_sources=[
            StaticMemorySource(
                "## Coding Standards (persistent)\n"
                "1. Write test file before or alongside implementation.\n"
                "2. Type hints on all function signatures.\n"
                "3. Docstrings on public functions.\n"
                "4. No bare except - catch specific exceptions.\n"
                "5. snake_case for functions, PascalCase for classes.\n"
            )
        ],
        context_window=context_window,
    )

    return AgentPreset(
        config=config,
        hooks=hooks,
        tools=tools,
        state=DefaultState(max_steps=max_steps),
    )


def research_agent_preset(
    workspace: str = ".",
    *,
    max_steps: int = 30,
    context_window: int = 128_000,
    system_prompt: str = "",
) -> AgentPreset:
    """Pre-configured research agent with read/grep/glob/bash tools.

    Optimized for information gathering: larger step budget, no test
    requirement, read-heavy tool set with concurrent dispatch enabled.

    Args:
        workspace: Directory the agent operates in.
        max_steps: Maximum charged steps (default 30); successful free calls do not count.
        context_window: LLM context window size in tokens.
        system_prompt: Override system prompt.

    Example::

        preset = research_agent_preset(workspace="/tmp/codebase")
        for step in composable_loop(
            llm=my_llm, tools=preset.tools, state=preset.state,
            config=preset.config, hooks=preset.hooks,
            task={"description": "Analyze the auth module architecture"},
        ):
            print(step.pretty())
    """
    tools = _build_research_tools(workspace)

    hooks: list[Any] = [
        ThresholdCompactHook(ContextBudget.for_window(context_window)),
    ]

    config = LoopConfig(
        max_steps=max_steps,
        system_prompt=system_prompt
        or (
            "You are a research analyst. Read files, search code, run commands "
            "to understand the codebase. Produce clear, structured findings. "
            "Call done with a comprehensive summary when finished."
        ),
        compact_service=DefaultCompactService(keep_recent=3, keep_recent_tool_results=8),
        context_window=context_window,
    )

    return AgentPreset(
        config=config,
        hooks=hooks,
        tools=tools,
        state=DefaultState(max_steps=max_steps),
    )


def minimal_preset(
    *,
    max_steps: int = 10,
    tools: Sequence[ToolSpec | Callable[..., Any]] | None = None,
    system_prompt: str = "You are a helpful assistant.",
    validate: bool = False,
) -> AgentPreset:
    """Minimal agent preset - bare loop with optional custom tools.

    Use as a starting point for custom agents. Provides only the loop
    config and state; bring your own tools or pass them in.
    Returns a single-use run instance, not reusable configuration.
    Call this factory for each task and close the instance afterward.

    Args:
        max_steps: Maximum charged steps; successful free calls do not count.
        tools: Optional sequence of typed functions or ToolSpec objects. If None,
            registers only a ``done`` tool.
        system_prompt: System prompt for the LLM.
        validate: Check top-level tool argument types and enum choices.

    Example::

        from looplet import ToolSpec
        preset = minimal_preset(tools=[
            ToolSpec(name="search", description="Search",
                     parameters={"q": "str"}, execute=my_search),
        ])
    """
    reg = tools_from(tuple(tools or []), validate=validate)
    # Always include done
    if "done" not in reg.tool_names:
        register_done_tool(reg)

    config = LoopConfig(
        max_steps=max_steps,
        system_prompt=system_prompt,
        harness_profile="minimal",
    )

    return AgentPreset(
        config=config,
        hooks=[],
        tools=reg,
        state=DefaultState(max_steps=max_steps),
    )
