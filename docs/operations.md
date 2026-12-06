# Runtime operations

Use `LoopConfig` to set limits and choose where run evidence is saved.
Add hooks for your application's policy.
These controls use the same Python loop.

This page describes the [fixed source preview](install.md#install-the-current-build).
Source-only behavior is marked unreleased.
Start with the [Python quickstart](python.md) before choosing advanced controls.

| Need                               | Start with                                     |
| ---------------------------------- | ---------------------------------------------- |
| Async provider calls or async host | `async_composable_loop()`                      |
| Transient provider failures        | `ResilientBackend`                             |
| Growing prompt context             | Automatic compaction and `context_window`      |
| Repeated or wasteful actions       | `StagnationHook`, tool limits, budget warnings |
| Multi-dimensional spend & time cap | `ResourceBudget` (`LoopConfig(resource_budget=...)`) |
| Graceful wrap-up before budget end | `SettlementHook`                               |
| Mid-turn steering injection        | `SteeringHook(intercept_dispatch=True)`        |
| Untrusted tool-output framing      | `UntrustedBoundaryHook`                        |
| Verbatim quote verification        | `ToolOutputProvenanceHook`                     |
| Tool authorization                 | `PermissionEngine` and `PermissionHook`        |
| Shell command prefix policy        | `PermissionEngine.{allow,deny,ask}_shell_prefix` |
| Live events                        | `StreamingHook` and an emitter                 |
| Local traces and aggregate metrics | `TracingHook` and `MetricsHook`                |
| Crash recovery & suspend/resume    | `checkpoint_dir`, `prepare_resume()`, `AgentRuntime.resume()` / `resume_async()` |
| Cooperative stop & child teardown  | `CancelToken`, `ProcessSupervisor`             |
| Host-owned run lifecycle           | `AgentRuntime` + `RunStore`                    |

## Asynchronous loops

Use the async loop when the host already owns an event loop or the provider
adapter is asynchronous:

```python
from looplet import async_composable_loop, tools_from
from looplet.backends import AsyncOpenAIBackend


llm = AsyncOpenAIBackend.from_env()

async for step in async_composable_loop(
    llm=llm,
    tools=tools_from([lookup_owner], include_done=True),
    task={"goal": "Find the payments owner, then finish."},
    max_steps=5,
):
    await publish_step(step)
```

The async loop yields the same `Step` contract. Coroutine tools are awaited
directly; synchronous tools are moved to a worker thread by the registry.
For long-running synchronous tools, still prefer an explicit host-owned
execution boundary when stronger isolation or resource limits are required.
Hook methods may be synchronous or `async def`; Looplet awaits them in order.
The existing compaction service, terminal output schemas, routing, context
budgets, and cancellation/deadline semantics apply to async runs as well.

Automatic storage initialization, checkpoint loading, writes, and final evidence flushing run in awaited workers.
Automatic trajectory and session-tree disk callbacks use the same ordered worker path.
Each run waits for its current write before submitting another operation or dispatching a tool.
Cancellation drains an in-flight write before finalization releases the registry.
Startup cancellation also drains storage initialization before releasing ownership, without starting model calls or tool dispatch.
Config replacement, checkpoint-owner binding, registry resources, and snapshot descriptions stay on the caller thread.
Checkpoint callbacks and session-log capture remain on the loop thread and should be brief.
Explicit hooks and stores retain their host-defined behavior.

`ResilientBackend` retries synchronous generation. Do not use it as an
async retry layer. Configure retries and timeouts in the async provider client
or an async adapter instead.

## Provider retries and timeouts

```python
from looplet import OpenAIBackend, ResilientBackend


base = OpenAIBackend.from_env()
llm = ResilientBackend(
    base,
    retries=3,
    timeout_s=30,
    base_delay_s=0.5,
    max_delay_s=8,
    jitter=0.2,
    retry_on=lambda exc: isinstance(exc, (TimeoutError, ConnectionError)),
)
```

`retries` is the total number of attempts, so `retries=1` performs no retry.
A non-retriable exception is raised immediately. Exhausted retriable failures
raise `RetryExhausted`, whose `attempts` list preserves every exception.

The caller-side timeout uses a daemon worker thread. It stops waiting but
cannot force every provider SDK to cancel its underlying request. Set socket
and request timeouts in the provider client as well. Avoid retrying validation,
authentication, permission, and other permanent failures.

### Text streams

**Unreleased:** transparent and routing wrappers preserve text chunks and recording.
OpenAI text streams close their SDK response on completion, early close, and failure.

Without a positive `timeout_s`, `ResilientBackend` forwards the inner text stream
with one attempt. It does not restart streamed output or apply generation backoff.
With a positive wrapper timeout, loops use generation to retain that deadline policy.
Configure streaming request deadlines in the provider client.

`FallbackRouter` handles both synchronous and awaited generation failures.
For streams, it switches only before the first delivered chunk and outside
single-request model admission. A failure after delivered text propagates
without restarting the response. Async callers run synchronous fallback work
and stream reads in awaited workers.

### Tool timeouts

`ToolSpec(timeout_s=...)` sets a caller-side timeout, not an execution or effect boundary.
A synchronous worker may continue and commit effects after the caller receives `TIMEOUT`.
Async cancellation is cooperative; a coroutine may delay or suppress it.
Neither outcome proves that the external effect did not occur.

Since `0.4.1`, tool timeout exceptions are marked `retriable=False`.
Their error text warns about continuing execution and unknown effects.
`error_detail.context` includes `effect_unknown=True`.
The recovery hint names the action `reconcile_tool_effect`.
Published `0.4.0` may instead return a blank, retryable timeout error.

These diagnostics do not stop the run or prevent another dispatch.
Stop new calls in your host before investigating.
Wait for the worker or use a host-owned process boundary when execution must be contained.
Inspect the external system's authoritative state before deciding whether a retry is safe.
Do not infer retry safety from a timeout, cancellation, or failure to observe a local result.

### Stop on uncertain effects

**Development source:** attach `StopOnUnknownEffectHook` to stop after a tool reports `effect_unknown=True`.
This addition is not in PyPI `0.4.1` or the fixed preview pin.
Use a development checkout or a qualified wheel containing the hook.

```python
from looplet import LoopConfig, StopOnUnknownEffectHook, run_result

result = run_result(
        llm,
        task=task,
        tools=tools,
        config=LoopConfig(concurrent_dispatch=False),
        hooks=[StopOnUnknownEffectHook()],
)
if result.termination_reason == "effect_unknown":
        receipt = result.steps[-1].tool_result
```

The hook reads the structured tool-error signal, not the model's explanation.
It leaves ordinary errors and successful calls unchanged.
The failed step and its original error remain available in run evidence.
Put this hook before hooks that replace tool results.

Sequential dispatch stops before the next tool, including later calls in one native response.
Concurrent batches can finish before post-dispatch hooks observe their results.
The hook cannot cancel already running workers or reverse committed effects.
The host must inspect authoritative state before choosing whether to start another run.
It does not add retries, automatic reconciliation, or a recovery workflow.

Cartridges can attach the same hook explicitly:

```yaml
builtin_hooks:
    - stop_on_unknown_effect
```

## Standard agent harness

**Unreleased:** the default harness is the set of policies added to an ordinary run.
Its profile is named `execution-v1`.
Python loops and loaded cartridges use the same profile.
It supplies compaction, typed tool history, and private run evidence.

Inspect the selected policies before running an agent:

```python
from looplet import LoopConfig, resolve_harness

config = LoopConfig(max_steps=8)
print(resolve_harness(config).describe())
```

Inspection does not access files, call a model, or change supplied objects.
Use `preset.resolve_harness().describe()` for a loaded cartridge.
Loading the cartridge itself can execute Python.

Automatic compaction and evidence bindings belong to the active run.
They do not overwrite your config's compaction service or checkpoint paths.
Your supplied config stays live, and explicit services keep their identity.
Changes made by your code remain in place after the run.

`execution-v1` installs deterministic compaction and native typed history, not a
completion policy, repetition nudge, or derived tool quota. Plain text backends
receive continuation context without pretending that tool results are system
instructions. Custom message renderers remain authoritative. Inspection includes
effective step, output, continuation, and model-call limits.

Automatic execution compaction starts at the warning tier, around 60% estimated history pressure.
The estimate includes serialized selected conversation metadata, warnings, and result references.
Automatic thresholds reserve `max_tokens`, or 3,000 output tokens when it is unset.
The estimate still excludes some request overhead. Configure context headroom explicitly for small windows.
Deterministic summaries retain bounded tool receipts without making a model request.
Receipt excerpts are data, not verified conclusions or instructions. Full results remain in the registry and raw steps.
Built-in compaction services change the conversation projection, not those original results.

Portable model-gateway calls use the active loop's admitted backend.
Text and native helper requests share explicit host ceilings and accounting.
Native gateway replies preserve content blocks and call identifiers. Unsupported modes fail without a text fallback.

`LoopConfig.temperature` defaults to `None`, leaving sampling to the provider.
The built-in SDK adapters omit that wire field when unset; an explicit numeric
temperature is forwarded unchanged. Standalone adapter methods and recovery calls
also default to `None`.

The following policies remain available by explicitly selecting `standard-v1`:

| Capability           | `standard-v1` policy                                                                                                   | Replacement                                                                                             |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Context management   | `ThresholdCompactHook` at 80% estimated history pressure; deterministic `DefaultCompactService(use_llm_summary=False)` | Supply a `compact_service`; any explicit callable `should_compact` hook replaces the automatic trigger. |
| Repetition detection | `StagnationHook(fingerprint="result", threshold=6)`; terminal tools and `think` ignored                                | Supply a `StagnationHook` with your domain policy.                                                      |
| Dispatch budget      | `ToolCallBudgetHook(max_calls=max(16, 4 * max_steps))`, including free calls                                           | Supply a `ToolCallBudgetHook` with a reviewed cap.                                                      |

The result fingerprint compares actual arguments, result values, and errors, not
generated call IDs or just payload size. Legitimate changing poll results are distinct.
The stagnation policy only adds context; it does not stop or deny work.
The dispatch guard reserves before a batch executes and stops with `tool_call_budget`.
Reservations are conservative: later denials can still consume them. The guard is
per invocation, not a durable cross-resume quota or a provider-request ceiling.
Set `max_model_calls`, a deadline, and provider timeouts explicitly for host admission controls.

```python
from looplet import LoopConfig, StagnationHook, ToolCallBudgetHook, resolve_harness


config = LoopConfig(disabled_defaults=["compaction"])
hooks = [StagnationHook(threshold=8), ToolCallBudgetHook(max_calls=100)]
print(resolve_harness(config, hooks).describe())
```

`disabled_defaults` accepts `compaction`, `stagnation`, `tool_budget`, `history`,
`result_retention`, `provenance`, `checkpointing`, `branching`, and `persistence`.
The last name omits all automatic persistence additions.
It omits automatic additions, not explicit hooks or services.
`LoopConfig(harness_profile="minimal")` and `minimal_preset()` omit all automatic additions.
Unknown profile or capability names fail before model calls. The profile and opt-outs
round-trip in a cartridge's contract-tier configuration.

Defaults do not configure credentials, add approval prompts, enable telemetry export,
or provide an OS sandbox. Native tool protocol, registry validation, and reactive recovery
remain the loop's existing mechanisms. Prompt previews and compaction are lossy, but
do not mutate original results in run history. `BaseToolRegistry` retains detached,
content-addressed originals: `result.result_key` identifies the value returned by
`registry.get_result(key)`. Existing checkpoint result stores preserve those values
across resume. Lookup and snapshots return detached copies. A host can expose recall
as a domain tool, replace the registry store, or disable new retention with
`BaseToolRegistry(retain_results=False)`. Retention consumes host disk space;
it is not an external archive or a substitute for host retention policy.
Configured `tool_result_persist_dir` previews still write large original outputs to disk.
Compaction does not guarantee that retained evidence is present in the current prompt.

Model-visible envelopes are bounded for nested JSON as well as plain strings.
Native batches share the context-result budget; retrieval pages arrive intact
or return an explicit refusal so the model can retry a smaller page.
Retrieval replies do not become new source results. Default execution binds
`FileToolResultStore` through the existing `tool_result_store` resource unless
the host supplies one. It supports a content quota and reusable serialized views. See
[result projection and retention](provenance.md#bounded-model-views) for budgets,
fixed-boundary paging, cartridge policy, authority, and failure semantics.

See the [default-harness dogfood report](default-harness-dogfood.md) for live cases,
observed failures, artifact bindings, and reproduction commands.
The [bounded-results qualification](bounded-results-dogfood.md) covers the newer
envelope, page-delivery, disk-retention, and downstream compatibility contracts.

### Default persistence and memory

Starting a standard-profile run creates `.looplet/runs/<unique-id>` unless
`LoopConfig(run_dir=...)` selects another directory. Resolution alone creates nothing.
New run directories are private and contain a wildcard Git ignore policy.
The state metadata reports `run_dir` and `trace_dir` for inspection.

The harness composes existing primitives, without extra model calls or tool retries:

| Primitive       | Default                                                               | Explicit replacement                                                                                            |
| --------------- | --------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Raw history     | Lazy disk-backed `DefaultState.steps`                                 | Supply a custom state type or disable `history`.                                                                |
| Tool evidence   | `FileToolResultStore` in the run directory                            | Bind `tool_result_store`; the supplied resource retains identity.                                               |
| Provenance      | Recording backend and `TrajectoryRecorder`, saved at run finalization | Supply a `TrajectoryRecorder` and its recording backend.                                                        |
| Checkpoints     | Per-step manifests sharing immutable JSON records                     | Set `checkpoint_dir`, supply `CheckpointHook`, or mark a checkpoint-owning hook with `checkpoint_owner = True`. |
| Branch topology | `SessionTreeRecorder`, saved as `session.jsonl`                       | Supply a `SessionTreeRecorder`.                                                                                 |

Explicit services, hooks, resource bindings, and checkpoint paths win independently.
An explicit hook is not removed by a disabled default.
Automatic bindings stay private to the run; there are no temporary config edits to restore.
Read the allocated path from `state.metadata["run_dir"]`.
Changing `config.run_dir` after startup affects later runs, not the current evidence directory.
`run_dir` round-trips through cartridge `runtime.yaml`, not the agent contract.

A completed automatic result store remains readable through its registry.
The next run replaces that automatic binding, even when reusing the registry.
Persistence opt-outs remove the previous automatic binding instead of inheriting its evidence.
Keep the old store handle or run directory when earlier evidence is needed.
An explicit `tool_result_store` remains host-owned and can share evidence across runs.

One registry can serve only one active loop, including minimal-profile runs.
Overlapping sync or async use raises before resource bindings change.
Create fresh registries for concurrent runs; shared client resources keep their identity.
Completion, explicit closure, setup failure, and finalization errors release the registry claim.

Automatic trajectories include a `harness_snapshot` in their metadata.
It records allowlisted limits, resolved defaults, tool schemas, component names, and the full system prompt's SHA-256 hash.
Provider kwargs and live resource contents are not exported by this snapshot.
Explicit recorders remain host-owned.
The snapshot identifies configuration; it does not freeze code, dependencies, data, or external effects.

History indexing and iteration load records lazily. Assign an edited record back to
its sequence when it may have left the one-record cache. `RunResult.from_state()`
creates an independent lazy snapshot for disk-backed history; it does not collect every output.
Automatic history preserves picklable Python values, including tuples, integer keys, and `Decimal` values.
Its temporary spool uses private pickles, never imported checkpoint or cartridge data.
Supply custom state or disable `history` for values that cannot be pickled.
Portable evidence and conversation checkpoints remain JSON; unsupported result values use their text representation there.
Budget reads use an incremental charge total without decoding or serializing old result payloads.
The default synchronous return trace includes the last five steps, `steps_total`, and
`trace_dir`; the complete sequence remains available on the state and in provenance.
Explicit `build_trace`, full slices, `to_dict()`, and `snapshot_results()` may materialize
complete history. The runtime's `events()` tuple is also an explicit full export.
Explicitly restoring a checkpoint into an unbound in-memory registry materializes
its values after verification. Bind a file store for incremental restore instead.
Eval runs without an evidence output directory omit automatic persistence;
the CLI's `--no-save` keeps that explicit opt-out.

Automatic checkpointing uses immutable SHA-256-bound result-catalog references,
not a full payload copy per step. Keep the referenced source directory for resume.
Each checkpoint binds a byte length and digest in an append-only catalog.
Creating later checkpoints appends only new entries; earlier checkpoints keep their original boundary.
Restore verifies the selected prefix and each source value's content hash.
Earlier full-catalog references remain readable.
Restore an earlier checkpoint into a fresh registry or separate file store to branch
without replacing later evidence. Missing or corrupt evidence fails restoration.
An explicit registry snapshot implementation remains authoritative.

Automatic checkpoint manifests also share unchanged conversation, session, and metadata records.
Their private SQLite database stores immutable, SHA-256-verified JSON values and list chunks.
Discovery verifies referenced records once and reconstructs only the selected snapshot.
Keep the complete checkpoint directory, including its database, when copying a run.
A manifest alone is not a standalone backup.
`FileCheckpointStore.load()` reads both automatic manifests and legacy JSON snapshots.
`Checkpoint.to_dict()` still returns a complete portable JSON snapshot.
An explicitly selected `checkpoint_dir` or `CheckpointHook` retains plain JSON saves.
Missing or corrupt selected-run records block automatic recovery.

This bounds automatic retention of accumulated outputs, not total process RSS.
One active result, a live batch, selected context, JSON extraction, native database
buffers, and OS file caches still need memory. Host tools, custom state or hooks,
and callers collecting every yielded step can retain additional memory.
No disk quota, cleanup schedule, remote archive, external-system rollback, or
fsync durability guarantee is installed. The host owns retention and recovery policy.

## Context pressure and compaction

Thresholds classify an approximate history token count, including structured tool
arguments and results. Standard source builds install a trigger and service automatically.
Override the thresholds or allow summary-model calls explicitly when appropriate:

```python
from looplet import (
    ContextBudget,
    DefaultCompactService,
    LoopConfig,
    ThresholdCompactHook,
)


budget = ContextBudget(
    context_window=128_000,
    warning_at=76_000,
    error_at=102_000,
    compact_buffer=10_000,
)

config = LoopConfig(compact_service=DefaultCompactService())
hooks = [ThresholdCompactHook(budget, fire_tier="error")]
```

The ordering must remain `warning_at < error_at < blocking_at`, where
`blocking_at` is `context_window - compact_buffer`. Keep enough buffer for the
next response and provider-added framing.

### Choose a compaction strategy

| Service                           | Tradeoff                                                                                                  |
| --------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `DefaultCompactService`           | Recommended starting chain: prune bulky results, preserve a summary where possible, and fall back safely. |
| `TruncateCompact(keep_recent=N)`  | No model call and deterministic, but discarded middle context is gone.                                    |
| `SummarizeCompact(keep_recent=N)` | Retains a compact narrative but spends a model call and can omit details.                                 |
| `PruneToolResults(keep_recent=N)` | Clears old bulky payloads while preserving conversation structure.                                        |

Compaction is a harness behavior. Test what must survive it, such as user
constraints, artifact paths, accepted decisions, and unresolved work. Observe
`PRE_COMPACT` and `POST_COMPACT` lifecycle events when production diagnostics
need the boundary.

The history estimate is intentionally approximate, not an exact full-request budget.
System prompts, tool schemas, provider tokenization, and hidden framing can add pressure.
Set `context_window` for the actual backend and keep thresholds conservative.
The separate preflight check and reactive recovery remain in place.

### Host request admission

Result envelopes use portable character limits. An optional backend callback checks the prepared provider request before transmission.
It receives a detached JSON snapshot after provider options are applied.
It runs synchronously, including on asynchronous adapters. Awaitable callbacks are rejected without sending a request.

`RequestTokenBudget` compares a host-owned token count with an input limit.
Supply a provider-aware synchronous counter as `host_count_input_tokens`:

```python
from looplet import RequestTokenBudget


llm.configure_request_admission(
    RequestTokenBudget(
        max_input_tokens=90_000,
        count_input_tokens=host_count_input_tokens,
    )
)
```

The counter must return a nonnegative integer. Counts equal to the limit are admitted.
An excessive count raises `TerminalLLMError` with `termination_reason="context_overflow"` before the provider request.
The callback does not compact history or retry the request. No admission policy is installed by default.

The host owns the counter's accuracy, tokenizer, and allowance for provider framing.
Serialized request length is only an estimate, not exact provider tokenization or billing.
Responses requests can reference provider-held history through `previous_response_id`.
The host must account for that history separately; it is not present in the prepared request's serialized length.
Set output allowance separately. This input limit does not replace model-call ceilings, deadlines, or provider timeouts.

## Stagnation and call limits

Use a stagnation nudge when repeated actions indicate no progress:

```python
from looplet import StagnationHook, result_size_fingerprint


stagnation = StagnationHook(
    fingerprint=result_size_fingerprint,
    threshold=3,
    ignore_tools={"done", "note"},
    nudge="The last actions did not add evidence. Try a different approach.",
)
```

An explicitly constructed `StagnationHook()` compares tool name and arguments.
The standard harness instead selects the actual-value `result` fingerprint.
The result-size fingerprint above considers only coarse result shape. For domain progress,
provide a monotonic `progress(state)` counter, such as accepted artifacts or
distinct verified records.

Stagnation detection nudges; it does not stop the loop. Add hard limits when a
resource needs an enforceable cap:

```python
from looplet import BudgetWarningHook, PerToolLimitHook


hooks = [
    BudgetWarningHook(thresholds=(0.5, 0.2)),
    PerToolLimitHook(limits={"web_search": 5, "write_file": 3}),
]
```

Tune these limits from traces. Speculative low caps often prevent valid work.

### Unified resource quotas and graceful settlement

Use `ResourceBudget` when one quota must bound calls, tokens, USD cost,
monotonic deadlines, and cancellation across a parent loop, `run_sub_loop`,
router selections, and out-of-process `ModelGatewayServer` (`MGP`) requests:

```python
from looplet import LoopConfig, ResourceBudget, SettlementHook, run_result

budget = ResourceBudget(max_calls=20, max_tokens=50_000, max_cost_usd=0.25, timeout_s=60.0)
result = run_result(
    llm,
    task=task,
    tools=tools,
    config=LoopConfig(max_steps=15, resource_budget=budget),
    hooks=[SettlementHook(reserve_steps=2, reserve_calls=2)],
)
```

`SettlementHook` injects a wrap-up instruction and blocks non-settlement tools
when remaining steps, calls, tokens, or seconds fall inside the configured
reserve window. `ToolOutputProvenanceHook` records tool outputs per run so
downstream validators can verify verbatim quoted lines and reject input echoes.
For untrusted external tool payloads, attach `UntrustedBoundaryHook` to wrap
outputs in cryptographic per-run nonce delimiters, and attach
`SteeringHook(queue, intercept_dispatch=True)` to drain mid-turn host steering
in `pre_dispatch` before remaining tool calls execute.

## Permissions and approval

Rules are evaluated in order; the first match wins:

```python
from looplet import PermissionDecision, PermissionEngine, PermissionHook


def approve(call, rule):
    return prompt_operator(call.tool, call.args, rule.reason)


engine = PermissionEngine(
    default=PermissionDecision.DENY,
    ask_handler=approve,
)
engine.allow("read_file", reason="read-only workspace access")
engine.ask("write_file", reason="writes need operator approval")
engine.deny(
    "bash",
    arg_matcher=lambda args: "rm " in args.get("command", ""),
    reason="destructive shell command",
)

hooks = [PermissionHook(engine)]
```

An `ASK` rule without a handler denies, even when the engine default is allow.
An invalid handler result also collapses to deny. Matcher failures fail closed: a failing
deny matcher blocks, while a failing allow matcher does not grant access.

`engine.denials` is an append-only in-memory audit list with internal
scaffolding arguments removed. Export it through a host-controlled logger if a
durable audit record is required. For shell tools, prefer
`engine.allow_shell_prefix("bash", ["pytest"])` and
`engine.deny_shell_prefix("bash", ["rm", "-rf"])`: `ALLOW` matches only a single
literal simple command, while `DENY`/`ASK` inspect pipelines, redirections,
quotes, and wrappers (`env`, `sudo`, `sh -c`) via `decode_shell_commands()`.
Permission rules are policy, not a process sandbox. Untrusted code still needs
OS or process isolation.

## Structured events

Use a callback emitter for a local UI, logger, or adapter:

```python
from looplet import StreamingHook
from looplet.streaming import CallbackEmitter


events = []


def handle_event(event):
    events.append(event)


hooks = [StreamingHook(CallbackEmitter(handle_event))]
```

`QueueEmitter` bridges to a consumer thread. `CompositeEmitter` fans out to
multiple sinks. Events include loop, step, tool dispatch, tool result, hook,
recovery, and context-pressure records. Token-level `LLMChunkEvent` requires a
streaming backend and loop stream emitter.

Choose either the loop's `stream=` parameter or a `StreamingHook` for the same
emitter path. Installing both can duplicate lifecycle events.

## Traces and aggregate metrics

```python
from looplet import MetricsCollector, MetricsHook, Tracer, TracingHook


tracer = Tracer()
metrics = MetricsCollector()
hooks = [TracingHook(tracer), MetricsHook(metrics)]

for step in composable_loop(..., hooks=hooks):
    route(step)

print(metrics.report())
for root_span in tracer.root_spans:
    export_span(root_span)
```

`TracingHook` builds local loop and tool spans. `MetricsHook` counts steps,
tool calls, errors, durations, and LLM response events. Its token fields remain
zero unless the host records provider usage separately. These are in-memory
structures, not a hosted telemetry service. For industry-standard OpenTelemetry
(OTLP) traces and metrics following the GenAI Semantic Conventions
(`invoke_agent`, `chat`, `execute_tool`) plus W3C `TRACEPARENT` propagation into
subprocess tools and MCP calls, attach `OTelGenAIHook` with `OTLPHttpExporter`,
`OTLPFileExporter`, or `OTelSDKBridge`. Prompts, responses, tool arguments, and
tool results are omitted by default unless explicitly opted in. See the
[OpenTelemetry recipe](recipes.md#opentelemetry).

Use `ProvenanceSink` when the goal is durable, replayable run evidence. Use
streaming events, spans, and metrics when the goal is live operational
visibility. They can coexist but answer different questions.

## Checkpoints and cancellation

Set a checkpoint directory to save JSON checkpoints.
A later run can resume an incomplete checkpoint:

```python
from looplet import LoopConfig


config = LoopConfig(
    max_steps=100,
    checkpoint_dir=".looplet/checkpoints/task-42",
)
```

Use a unique directory per logical task.
With no explicit `initial_checkpoint`, Looplet selects the highest-step incomplete checkpoint for that run.
A terminal checkpoint prevents implicit resume of earlier snapshots.
Calling the loop again can still start fresh; it does not undo earlier effects.

Since `0.4.1`, resumed `DefaultState` preserves the saved charged-step budget.
Changing `max_steps` changes the total cap, not the number of additional steps.
Its `steps` list contains only steps from the current iterator.
Custom states must preserve cumulative charged budgets through their own state contract.

Automatic resume refuses unreadable or invalid checkpoint files for the selected run.
This includes legacy files whose run identity cannot be verified.
Preserve damaged files and reconcile possible effects before repairing recovery state.
Other named run namespaces remain isolated.
These recovery changes require [version `0.4.1` or newer](install.md#unreleased-safety-fixes).


For explicit suspend/resume after `ApprovalHook` (`waiting_for_approval`) or an
external pause, call `prepare_resume(source, approval_decision=..., input_event=...)`
or `AgentRuntime.resume()` / `await AgentRuntime.resume_async()`. Completed
checkpoints require `branch_from_checkpoint()` instead. Use `ProcessSupervisor`
to track spawned protocol handles (`MCPToolAdapter`, `LEPHookAdapter`,
`StateServiceHandle`, `ModelGatewayHandle`) for deterministic LIFO teardown.
An interrupted tool can leave an `effect_unknown` pending record.
Resume then raises `UncertainToolEffect` before another model or tool call.
This prevents a blind retry that could duplicate an external effect.
Inspect the external system before resolving the record.
See the [worked recovery example](host-integration.md#reconcile-an-interrupted-tool).

### Preserve application state

Automatic checkpoints save conversation history, session entries, tool-result storage, and budget counters.
They do not call `state.snapshot()` or save arbitrary `state.metadata` by default.
Provide both callbacks when application state must survive a restart.

Keep application-owned JSON-safe data under `state.metadata["app"]`.
This namespace separates application data from lifecycle fields that Looplet owns.

```python
from copy import deepcopy

from looplet import DefaultState, LoopConfig


def checkpoint_application_state(loop_ctx):
    return {"app": deepcopy(loop_ctx.state.metadata.get("app", {}))}


def restore_application_state(loop_ctx, saved):
    if "app" in saved:
        loop_ctx.state.metadata["app"] = deepcopy(saved["app"])


state = DefaultState(max_steps=4, metadata={"app": {"entities": ["customer-42"]}})
config = LoopConfig(
    max_steps=4,
    checkpoint_dir=".looplet/checkpoints/task-42",
    checkpoint_state=checkpoint_application_state,
    restore_checkpoint_state=restore_application_state,
)
```

Pass `state` and `config` to either loop.
Recreate this configuration with fresh state when restarting.
The callbacks copy nested values and leave other host metadata unchanged.
Older checkpoints without `app` leave existing application metadata unchanged.
Extend this namespace for hook progress or other application data.

Do not repopulate `state.steps`.
Recovery already supplies the prior step offset.
Adding old steps can count that offset twice.
Checkpoint files contain application data; apply the same privacy controls as traces.

### Cancellation

Cancellation is cooperative:

```python
from looplet import CancelToken, LoopConfig


cancel = CancelToken()
config = LoopConfig(cancel_token=cancel)

# Another host-controlled path may call:
cancel.cancel("operator requested stop")
```

The loop checks between turns and passes the token through `ToolContext`.
Long-running tools must poll `ctx.cancel_token.is_cancelled` or call
`raise_if_cancelled()` at safe points. Cancellation does not terminate an
arbitrary blocking system call.

`CancelToken.reason` exposes the first local reason, or a cancelled parent's reason.
Later local cancellation does not replace an already active parent reason.
`RunHandle.cancel(reason)` preserves it in cancelled result metadata as `cancel_reason`.
The lifecycle status and termination reason remain `cancelled`.
An unfinished handle reports the latest retained event phase, or `starting` before any event.
Terminal handles expose status and phase without retrieving their result.
Result retrieval still propagates the original admission error.

External `asyncio.Task.cancel()` still raises `CancelledError` to the host.
An unfinished async run becomes cancelled rather than failed.
`AgentRuntime.run_async()` attempts to save that terminal result and any configured runtime checkpoint before propagation.
Successfully created records are finalized even when cancellation interrupts admission.
An already accepted terminal outcome is not replaced by cancellation during cleanup.
Evidence-flush failures do not replace an external cancellation.
They emit a warning with the exception type.
Cancellation does not prove that an interrupted tool had no effects.
Reconcile any `effect_unknown` record before retrying.

Checkpoint and trace files may contain prompts, tool results, and task data.
Apply explicit access, redaction, retention, and deletion policies.

## Bound free-tool runs

Since `0.4.1`, `max_steps` limits charged steps, not total tool or model calls.
Successful nonterminal free calls preserve that budget.
The source build's standard dispatch guard also bounds successful free calls.
Add a host deadline for elapsed-time control, including when automatic guards are disabled:

```python
from time import time

from looplet import DefaultState, LoopConfig, RunEnvelope, composable_loop


config = LoopConfig(
    max_steps=8,
    run_envelope=RunEnvelope(run_id="bounded-run", deadline_at=time() + 30),
)
state = DefaultState(max_steps=config.max_steps)
for step in composable_loop(llm=llm, tools=tools, state=state, config=config, task=task):
    route(step)
```

Use this configuration with `async_composable_loop` for async runs.
The deadline uses a Unix timestamp and applies even when charged budget remains.
The loop reports `deadline_exceeded` when it observes expiry at a cancellation boundary.
This control is cooperative; it does not interrupt a provider or tool call already running.
Configure provider timeouts and cooperative tool cancellation separately.
Use a supervised process when the host requires forced termination.

## Coding test freshness

With `require_tests=True`, `coding_agent_preset` requires a fresh passing pytest command before completion.
Any write, edit, or shell attempt clears earlier evidence.
Read-only tools leave evidence unchanged.
The hook does not run automatic mid-edit checks.
Its pytest-name and exit-status checks are best effort, not independent correctness grading.
Use host-owned completion gates and protected outcome graders when a stronger contract is required.
Container or VM isolation remains the security boundary.

## Release checklist

Before enabling an operational control in a release harness:

1. name the observed failure or requirement it addresses;
2. add one focused test that can disprove the configuration;
3. record its thresholds, defaults, and failure mode in reviewable config;
4. preserve stop reasons and errors instead of turning them into success;
5. inspect redaction and secret exposure in logs, traces, and checkpoints;
6. keep acceptance graders independent from the model's own completion claim;
7. use process or OS isolation when candidate code is untrusted.
