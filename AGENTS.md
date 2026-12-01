# looplet - Agent Guide

> This file is optimized for coding agents and editor assistants.
> For human-oriented docs, see [README.md](README.md).

## What is looplet?

Test-driven harness engineering for Python agents: an owned, composable
tool-calling loop plus reviewable cartridges, run evidence, captured-response
replay, and outcome-grounded behavioral contracts. Core has zero third-party
runtime dependencies and is provider-agnostic.

Agents can be expressed two ways:

- **In Python**: `composable_loop(llm, task="...", tools=[function])` yields steps. `run_result(...)` collects output and status. Source builds infer validated registries and completion defaults. Add config, hooks, and explicit registries only when needed. Source defaults save private run evidence; the minimal profile omits automatic persistence.
- **As a cartridge**: a directory of files (`cartridge.json`, `config.yaml`, `prompts/system.md`, `tools/<name>/{tool.yaml, execute.py}`, `resources/<name>.py`) loaded via `cartridge_to_preset(path)` into the same loop. Best for: agents you want to *ship*, version, share, or have another agent edit.

The two are isomorphic: `preset_to_cartridge(preset, path)` round-trips a Python-built `AgentPreset` to disk; `cartridge_to_preset(path)` round-trips back. Pick whichever shape fits the problem; you can switch later.

## Design principles

Keep looplet minimal, simple, powerful, and familiar to Python users.

- **Minimal core:** `composable_loop(...)` stays small and domain-neutral.
    New capabilities should compile into tools, hooks, config, state,
    presets, skills, bundles, CLI helpers, or docs unless the loop itself
    truly needs to know.
- **Simple story:** the LLM proposes a tool call; the registry validates
    and dispatches it; hooks observe or steer; state records the step; the
    loop yields a `Step` to the caller. Use this as the teaching model and
    the design test for new features.
- **Powerful composition:** grow power by combining ordinary looplet
    primitives, not by hiding orchestration inside a closed monolith.
- **Familiar Python:** prefer functions, classes, dataclasses, protocols,
    iterators, and importable factories. Avoid DSLs, magic globals,
    mandatory inheritance, and dependency-heavy plugin systems.
- **Honest conversion:** exact wrappers and blueprint comparisons are
    reliable; expanded source generation should depend on explicit recorded
    recipes, not decompiling arbitrary Python.
- **Outcome-grounded contracts:** grade independently observed world state when
    possible. Use trajectory assertions for harness mechanics, not as a default
    proxy for product quality.
- **Protected oracles:** colocated cartridge evals are versioned self-tests.
    Keep promotion holdouts host-owned when a candidate can edit its cartridge.
- **Honest replay:** `replay_loop()` fixes captured model responses while fresh
    tools and side effects execute. Never describe it as deterministic replay.

## Anti-features (deliberately out of scope)

These are things looplet does **not** do, on purpose. Each was
considered and rejected because it would either bloat the core or
foreclose a composition the user might want. If you find yourself
asking "should looplet add X?", check this list first.

- **No built-in TUI.** looplet is a library; it yields `Step` objects.
    A TUI/CLI shell ships separately (e.g. `looplet new`) and stays
    optional. Anyone wanting a coding-agent terminal app should
    build it on top, not bake it in.
- **No approval popups in the default path.** `PermissionEngine`
    defaults to ALLOW. Approval gates lead to fatigue or get disabled
    entirely. The recommended security boundary is **the container or
    sandbox the loop runs in**, not a per-tool dialog. `ApprovalHook`
    exists for human-supervised loops; it is opt-in.
- **No plan mode.** Write a `PLAN.md`, or compose a planning sub-agent
    via `run_sub_loop`. The loop does not need to know about phases.
- **No built-in to-do list.** They confuse models. Use a `TODO.md`
    file (the agent can read/write it like any other file) or compose
    one as a tool.
- **No background bash / daemon tasks.** Use tmux, systemd, or a job
    queue. The loop runs to completion synchronously and yields.
- **No mid-edit linting / type-checking.** See
    [Pitfall #11](docs/pitfalls.md). Run checks at `done()` or explicit
    sync points, not after every `write`.
- **No magic globals or DSLs.** Configuration is dataclasses; tools are
    functions; hooks are Protocol-conforming objects. Importable, testable,
    boring.
- **No mandatory inheritance.** Every extension point is a Protocol.
    `class MyHook:` works; `class MyHook(LoopHook):` is unnecessary.

If a feature in this list turns out to be wrong, the bar to add it is:
(a) it cannot be expressed as a hook/tool/preset, AND (b) every loop
user pays for it whether they want it or not. Both must hold.

> **Canonical table:** the principle/alternative/working-example
> mapping for each excluded feature lives in
> [`docs/cartridge.md` → "Principled exclusions"](docs/cartridge.md#principled-exclusions--what-cartridges-deliberately-dont-do).
> Update that table first; this section is the agent-facing summary.

## Security stance: container, not popup

looplet's default permission posture is **allow-all**. This is
deliberate. The reasoning:

1. Approval popups create alarm fatigue - users either rubber-stamp or
   disable them, so they degrade into security theater.
2. Autonomous coding agents need **process isolation** with restricted
    filesystem access, privileges, network access, and resource budgets.
    A container or VM must be configured to enforce these limits.
    A worktree, chroot, or network boundary alone is not sufficient isolation.
3. Any project that needs human-in-the-loop approval can opt in
   explicitly with `PermissionHook(engine)` or `ApprovalHook(...)`,
   composed like any other hook.

Recommended deployment patterns:

- **Local development:** use an unprivileged, restricted container or VM.
    A fresh git worktree separates edits, not process privileges or secrets.
- **CI / automated runs:** use an ephemeral, unprivileged worker with minimal
    mounts, restricted network access, and external resource limits.
- **Human-supervised:** add `PermissionHook` or `ApprovalHook` within the same
    isolated worker. Approval is an authorization control, not a sandbox.

Follow the [threat model and deployment controls](SECURITY.md#threat-model).

Do not rely on prompt-level guidance ("don't run `rm -rf`") as a
security control. Models will, eventually, ignore it.

## Architecture (30-second version)

```
composable_loop(llm, tools, state, config, hooks)
  │
  ├─ 1. pre_prompt hooks → briefing text
  ├─ 2. Build prompt (task + tools + memory + history + briefing)
  ├─ 3. LLM call (with retry, cancellation, continuation)
  ├─ 4. Parse response → ToolCall (native tool_use or JSON text)
  ├─ 5. Permission check → pre_dispatch hooks
  ├─ 6. Tool dispatch → ToolResult (with timing, error classification)
  ├─ 7. post_dispatch hooks → inject follow-up context
  ├─ 8. check_done / should_stop hooks
  └─ 9. yield Step(number, tool_call, tool_result)
       → repeat until done/budget/stop
```

## Key modules

| Module | Purpose | Key symbols |
|--------|---------|-------------|
| `loop` | Core loop engine | `composable_loop`, `LoopConfig`, `LoopHook`, `DomainAdapter` |
| `types` | Data types & protocols | `Step`, `ToolCall`, `ToolResult`, `LLMBackend`, `DefaultState`, `ToolContext`, `CancelToken` |
| `tools` | Tool schema inference, registry & dispatch | `@tool`, `tools_from`, `BaseToolRegistry`, `ToolSpec` |
| `backends` | LLM adapters | `OpenAIBackend`, `OpenAIResponsesBackend`, `AnthropicBackend`, `AsyncOpenAIBackend`, `GeminiBackend`, `AsyncGeminiBackend` |
| `permissions` | Declarative permission engine | `PermissionEngine`, `PermissionHook`, `PermissionRule` |
| `compact` | Context management | `DefaultCompactService`, `compact_chain`, `PruneToolResults`, `SummarizeCompact`, `TruncateCompact` |
| `checkpoint` | Crash-resume | `FileCheckpointStore`, `resume_loop_state` |
| `hook_decision` | Hook decisions | `HookDecision`, `InjectContext`, `Allow`, `Deny`, `Block`, `Stop` |
| `skills` | Composable bundles | `Skill` |
| `subagent` | Sub-agent spawning | `run_sub_loop`, `clone_tools_excluding` |
| `mcp` | MCP server adapter | `MCPToolAdapter` |
| `evals` | Evaluation system | `EvalHook`, `EvalContext`, `eval_discover`, `eval_run`, `diff_eval_runs`, `EvalRunDiff` |
| `provenance` | Trajectory recording | `ProvenanceSink`, `TrajectoryRecorder` |
| `testing` | Mock backends | `MockLLMBackend`, `AsyncMockLLMBackend` |
| `presets` | One-liner agent setup | `coding_agent_preset`, `research_agent_preset`, `minimal_preset` |
| `memory` | Persistent memory | `StaticMemorySource`, `CallableMemorySource` |
| `budget` | Context budgets | `ContextBudget`, `ThresholdCompactHook` |
| `router` | Multi-model routing | `ModelRouter`, `SimpleRouter`, `RoutingLLMBackend` |
| `streaming` | Event emitters | `StreamingHook`, `EventEmitter`, `CallbackEmitter` |
| `validation` | Schema enforcement | `ValidatingToolRegistry`, `OutputSchema` |

## Cartridge format

A cartridge is a directory of files the loader materialises into a runnable agent. Required + optional layout:

```
my_agent.cartridge/
├── cartridge.json          # REQUIRED  {"name": "my_agent", "schema_version": 2}
├── config.yaml             # REQUIRED  CONTRACT tier - what the agent does (max_steps, system_prompt, done_tool, ...)
├── runtime.yaml            # OPTIONAL  RUNTIME tier - how this host runs it (max_tokens, temperature, compact_service, ...)
├── prompts/system.md       # REQUIRED  the agent's system prompt
├── tools/<name>/
│   ├── tool.yaml           # REQUIRED  name, description, parameters, requires
│   └── execute.py          # REQUIRED  def execute(ctx, *, ...) -> dict
├── tools/done/             # REQUIRED  every agent needs a done tool (scaffold_cartridge adds it)
├── resources/<name>.py     # OPTIONAL  shared singletons (DB clients, configs); each exports build()
├── hooks/<name>/           # OPTIONAL  cross-cutting policy (approval, redaction, ...)
│   ├── hook.py             #          class FooHook with on_event(self, event, payload)
│   └── config.yaml         #          class_name + kwargs for instantiation
├── evals/                  # OPTIONAL  versioned self-test contract
│   ├── cases/*.json        #          agent-visible task + grader-only expected
│   ├── collect_*.py        #          host-side world-state collectors
│   └── eval_*.py           #          outcome graders; mark release gates required
└── memory/*.md             # OPTIONAL  static memory sources
```

Keep protected promotion holdouts outside candidate-editable cartridges. A
colocated `evals/` bundle travels with the harness version and is a self-test,
not a secure oracle when the candidate can modify it.

`config.yaml` (CONTRACT tier) knobs that show up most often:

```yaml
max_steps: 30                        # LoopConfig.max_steps
# system prompt: write it as prompts/system.md - the loader auto-loads
# the file. (Do NOT put `system_prompt_path:` here; that's not a real
# LoopConfig field.) For inline use, set `system_prompt: |- ...` instead.
done_tool: done

# Composition: inherit tools, hooks, resources from another cartridge.
# Resolved relative to this cartridge's directory.
extends: ../coder.cartridge

# Built-in tools to wire in. Currently shipped: subagent, scaffold_cartridge.
builtin_tools:
  - subagent

# External tools served by MCP (Model Context Protocol) subprocesses.
# Each entry's `command:` is spawned at load; discovered tools are
# registered alongside in-process Python tools. CONTRACT-tier:
# the agent's identity depends on which servers it speaks to.
mcp_servers:
  fs:
    command: "npx @modelcontextprotocol/server-filesystem /tmp"
    tools: [read_file, write_file]   # optional allow-list; absent = all
```

`runtime.yaml` (RUNTIME tier) - host-specific knobs that travel
separately so the cartridge stays runtime-agnostic:

```yaml
max_tokens: 2000
temperature: 0.2
context_window: 128000
compact_service: "@compact_service"   # resolves to resources/compact_service.py
```

Field tiers (spec v2):

- **CONTRACT** (`config.yaml`): `max_steps`, `system_prompt`, `done_tool`,
  `permissions`, `memory`, `model`, `extends`,
  `builtin_tools`, `builtin_hooks`, `mcp_servers`. (`tool_metadata` rides along but
  is auto-populated by the loader - do not author.)
- **RUNTIME** (`runtime.yaml`): `max_tokens`, `temperature`,
  `recovery_temperature`, `max_turn_continuations`, `generate_kwargs`,
  `use_native_tools`, `concurrent_dispatch`, `reactive_recovery`,
  `context_window` (and related), `max_briefing_tokens`, `router`,
  `tracer`,
  `recovery_registry`, `compact_service`, `cache_policy`,
  `checkpoint_dir`, `initial_checkpoint`, `tool_result_persist_dir`.
- **HOST** (never serialised; runtime-supplied): `approval_handler`,
  `cancel_token`, `render_messages_override`, `done_tools`, `done_tool_schemas`.

Schema v2 is the current and only supported cartridge contract. Runtime keys
belong in `runtime.yaml`; use `looplet migrate` to convert older cartridges.
`scaffold_cartridge()` and `preset_to_cartridge()` emit the split shape.
Cartridges declare one terminal tool with `done_tool`; express distinct outcomes
in its payload and output schema. Additional terminal tools remain a host-only
`LoopConfig` choice, not a schema-v2 cartridge declaration.

`tool.yaml` for a tool that needs a shared resource:

```yaml
name: search
description: |-
  Search the SIEM for events matching a pattern.

  Usage: pass `pattern` and an optional `window`. Returns up to 100 hits
  ordered by recency. The body uses ``ctx.resources["siem"]`` so the same
  client instance is reused across calls.
parameters:
  pattern:
    type: string
    description: Plain-text pattern to search for.
  window:
    type: string
    description: Time window like '24h' or '7d'.
    default: "24h"
requires:
  - siem      # MUST match resources/siem.py - loader injects ctx.resources["siem"]
```

`tools/search/execute.py`:

```python
def execute(ctx, *, pattern: str, window: str = "24h") -> dict:
    siem = ctx.resources["siem"]            # loader resolved this from resources/siem.py
    hits = siem.search(pattern, window=window)
    return {"hits": hits, "count": len(hits)}
```

`resources/siem.py`:

```python
"""Shared SIEM client singleton - built once when the cartridge loads."""
from mycompany.siem import SIEMClient

def build():
    return SIEMClient.from_env()
```

### Loader rules to know

- **`done` is required.** A cartridge without `tools/done/` will load but the loop has no completion sentinel. `scaffold_cartridge()` always writes one.
- **`requires:` must match a `resources/<name>.py`.** Mismatch → tool dispatch raises `KeyError` deep inside `execute()`. Validate cartridges with `cartridge_to_preset(path, strict=True)` to catch this at load time.
- **`extends:` is resolved before this cartridge's overrides apply.** Tools/hooks defined locally override inherited ones with the same name.
- **No root-level `setup.py`.** Schema v2 uses explicit config references,
  resources, hooks, and runtime values; imperative root-level setup is not a
  supported escape hatch.
- **`builtin_tools:` resolves to looplet-shipped tools.** Today: `subagent` (run a sub-loop), `scaffold_cartridge` (the agent-facing scaffolder).
- **`mcp_servers:` spawns one subprocess per entry at load.** Discovered tools are registered into the cartridge's tool registry. The live adapters are stashed on `preset.mcp_adapters`; use `with cartridge_to_preset(...) as preset:` so the subprocesses are terminated cleanly on exit.

### Round-trip API

```python
from looplet import cartridge_to_preset, preset_to_cartridge, AgentPreset

# Disk → preset → loop
preset = cartridge_to_preset("./my_agent.cartridge", runtime={"workspace": "/path/to/project"})
# preset.config, preset.tools, preset.hooks, preset.state, preset.llm

# Preset → disk (lossless for declarative presets)
preset_to_cartridge(preset, "./serialised.cartridge")
```

`cartridge_to_preset` raises `CartridgeSerializationError` with a structured message naming the offending file when something is malformed.

---

## Recipe 0 - Scaffold a cartridge from Python

This is the agent-facing equivalent of the `looplet new` human CLI: when a coding agent needs to **create a new agent as files**, it calls `scaffold_cartridge()` directly and edits the produced files. No factory, no LLM-in-the-loop.

```python
from pathlib import Path
from looplet import scaffold_cartridge

# 1. Create the skeleton. Always idempotent - existing files are preserved.
root = scaffold_cartridge(
    Path("./url_summariser.cartridge"),
    name="url_summariser",
    tools=["fetch_url", "extract_title", "summarize_text"],
)
# root now contains: cartridge.json, config.yaml, prompts/system.md (with TODO markers),
# and tools/<name>/{tool.yaml, execute.py} stubs that raise NotImplementedError.

# 2. Fill in the system prompt and each tool body. Use ordinary Python file I/O.
(root / "prompts/system.md").write_text("You are a URL summariser. ...")
(root / "tools/fetch_url/execute.py").write_text(
    'import urllib.request\n\n'
    'def execute(ctx, *, url: str) -> dict:\n'
    '    return {"html": urllib.request.urlopen(url).read().decode("utf-8")}\n'
)
# ... and so on for the other tools.

# 3. Validate before running. Catches missing requires:, empty system prompt,
#    unfilled NotImplementedError stubs, etc.
from looplet import cartridge_to_preset
preset = cartridge_to_preset(str(root), runtime={"workspace": "."})

# 4. Run.
for step in preset.run(
    my_llm,
    task={"goal": "Summarize https://example.com"},
):
    print(step.pretty())
```

`scaffold_cartridge(path, *, name, tools, overwrite=False)` raises `FileExistsError` on a non-empty directory unless `overwrite=True`. With `overwrite=True`, files already present are NOT clobbered - safe to re-run after edits.

For class-wraps (singleton resources), write `resources/<name>.py` with a `build()` function and add `requires: [<name>]` to every tool.yaml that uses it. Don't try to construct the singleton at module top-level - the loader expects the `resources/` mechanism so the same instance threads through `ctx.resources["<name>"]` on every dispatch.

---

## Recipe 1 - Minimal agent (5 lines)

```python
from looplet import composable_loop, LoopConfig, tool, tools_from

@tool
def greet(*, name: str) -> dict:
    """Greet someone."""
    return {"greeting": f"Hello, {name}!"}

tools = tools_from([greet], include_done=True, done_parameters={"answer": "Final answer"})

for step in composable_loop(
    llm=my_llm, tools=tools,
    config=LoopConfig(max_steps=5), task={"goal": "Greet Alice, then finish."},
):
    print(step.pretty())
```

## Recipe 2 - Coding agent with presets

```python
from looplet.presets import coding_agent_preset

preset = coding_agent_preset(workspace="/path/to/project")

for step in preset.run(
    my_llm,
    task={"description": "Implement a REST API with tests"},
):
    print(step.pretty())
```

## Recipe 3 - Custom coding agent (full control)

```python
from looplet import (
    composable_loop, LoopConfig, tool, tools_from,
    HookDecision, InjectContext, StaticMemorySource,
    DefaultCompactService,
    ContextBudget, ThresholdCompactHook, EvalHook,
)

# 1. Define tools
@tool(description="Run a shell command.")
def bash(*, command: str) -> dict:
    return my_bash_fn(command=command)

@tool(description="Read a file.")
def read(*, file_path: str) -> dict:
    return my_read_fn(file_path=file_path)

@tool(description="Write a file.")
def write(*, file_path: str, content: str) -> dict:
    return my_write_fn(file_path=file_path, content=content)

tools = tools_from(
    [bash, read, write],
    include_done=True,
    done_parameters={"summary": "Completion summary"},
)

# 2. Write a hook (implement only the methods you need)
class MyHook:
    def post_dispatch(self, state, session_log, tool_call, tool_result, step_num):
        if tool_call.tool == "write" and "test_" not in tool_call.args.get("file_path", ""):
            return InjectContext("Write tests before calling done().")
        return None

    def check_done(self, state, session_log, context, step_num):
        return None  # or HookDecision(block="reason") to block

    def should_stop(self, state, step_num, new_entities):
        return False

# 3. Configure
config = LoopConfig(
    max_steps=20,
    system_prompt="You are a Python developer. Use bash for tests.",
    compact_service=DefaultCompactService(keep_recent=2, keep_recent_tool_results=5),
    memory_sources=[StaticMemorySource("Always write tests first.")],
)

# 4. Run
for step in composable_loop(
    llm=my_llm, tools=tools,
    config=config, hooks=[MyHook(), ThresholdCompactHook(ContextBudget(context_window=128_000))],
    task={"description": "Build a fibonacci module with tests"},
):
    print(step.pretty())
```

## Recipe 4 - Add a tool

```python
from looplet import tool, tools_from

@tool(description="Search for items by query. Returns results list.", concurrent_safe=True)
def my_tool(*, query: str, limit: int = 10) -> dict:
    """Search for items. Returns {"results": [...], "total": int}."""
    results = do_search(query, limit)
    return {"results": results, "total": len(results)}

tools = tools_from([my_tool])
```

## Recipe 5 - Write a hook

Hooks are `@runtime_checkable` Protocols. Implement only the methods you need:

```python
class SecurityGuard:
    """Block dangerous shell commands."""

    def pre_dispatch(self, state, session_log, tool_call, step_num):
        if tool_call.tool == "bash":
            cmd = tool_call.args.get("command", "")
            if any(danger in cmd for danger in ["rm -rf", "sudo", "> /dev/"]):
                from looplet import Deny
                return Deny("Blocked: dangerous shell command (rm -rf / sudo / > /dev/).")
        return None  # allow

    def post_dispatch(self, state, session_log, tool_call, tool_result, step_num):
        return None  # no injection

    def check_done(self, state, session_log, context, step_num):
        return None  # allow done

    def should_stop(self, state, step_num, new_entities):
        return False
```

## Recipe 6 - Test without a real LLM

```python
from looplet import composable_loop, LoopConfig, MockLLMBackend, tool, tools_from

def test_my_agent():
    llm = MockLLMBackend(responses=[
        '{"tool": "bash", "args": {"command": "echo hello"}, "reasoning": "test"}',
        '{"tool": "done", "args": {"summary": "done"}, "reasoning": "finished"}',
    ])

    @tool(description="Run command")
    def bash(*, command: str) -> dict:
        return {"stdout": "hello", "exit_code": 0}

    tools = tools_from([bash], include_done=True, done_parameters={"summary": "Summary"})

    steps = list(composable_loop(
        llm=llm, tools=tools,
        config=LoopConfig(max_steps=5), task={"goal": "run echo"},
    ))

    assert len(steps) == 2
    assert steps[0].tool_call.tool == "bash"
    assert steps[1].tool_call.tool == "done"
    assert steps[0].tool_result.error is None
```

## Recipe 7 - MCP server tools

```python
from looplet import BaseToolRegistry
from looplet.mcp import MCPToolAdapter

tools = BaseToolRegistry()

with MCPToolAdapter("npx @modelcontextprotocol/server-filesystem /tmp") as mcp:
    mcp.register_all(tools)
    # Now tools has read_file, write_file, list_directory, etc.
    # Use in composable_loop as normal
```

## Recipe 8 - Sub-agent for focused task

```python
from looplet.subagent import run_sub_loop

result = run_sub_loop(
    llm=my_llm,
    task={"goal": "Review this code for security issues", "code": file_content},
    tools=my_tools,
    max_steps=5,
    system_prompt="You are a security auditor. Find vulnerabilities.",
)
print(result["summary"])   # concise finding
print(result["findings"])  # list of issues found
```

## Recipe 8b - Compose agents as tools

Any agent can be exposed to another agent as a normal tool:

```python
from looplet import tool, tools_from
from looplet.subagent import run_sub_loop

@tool(description="Run a deep-research sub-agent and return a cited summary.")
def deep_research(question: str) -> str:
    """Multi-step research. Returns a cited summary."""
    result = run_sub_loop(
        llm=cheap_llm, tools=research_tools,
        task={"question": question},
        system_prompt="Research deeply. Cite every claim.",
        max_steps=20,
    )
    return result["summary"]

tools = tools_from([deep_research])
# Parent loop now sees `deep_research` as a regular tool.
```

The parent's `ProvenanceSink` records only the parent trajectory. Wire a
separate child sink and seed its existing metadata field when lineage matters:

```python
child_sink = ProvenanceSink(
    dir="traces/child",
    metadata={"parent_run_id": parent_sink.trajectory_hook().trajectory.run_id},
)
```

## Recipe 9 - Permissions

```python
from looplet import PermissionEngine, PermissionHook, PermissionDecision

engine = PermissionEngine(default=PermissionDecision.ALLOW)
engine.allow("read", reason="safe read operation")
engine.allow("glob", reason="safe file listing")
engine.deny("bash",
            arg_matcher=lambda a: "rm " in a.get("command", ""),
            reason="destructive shell command")
engine.ask("write", reason="file modification needs review")

# Use as a hook:
hooks = [PermissionHook(engine)]
```

## Recipe 10 - Crash-resume with checkpoints

```python
config = LoopConfig(
    max_steps=50,
    checkpoint_dir="./checkpoints",  # auto-save every step, auto-resume on restart
)
# If the process crashes, restart the same script - it resumes from last checkpoint.
```

## Recipe 11 - PII redaction + trajectory capture

```python
import re
from looplet import ProvenanceSink, composable_loop

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

def scrub(s: str) -> str:
    return EMAIL_RE.sub("[EMAIL]", s)

sink = ProvenanceSink(dir="traces/run_1", redact=scrub)
llm  = sink.wrap_llm(AnthropicBackend(...))     # PII scrubbed before Anthropic sees it

for step in composable_loop(llm=llm, tools=tools, hooks=[sink.trajectory_hook()], ...):
    print(step.pretty())
sink.flush()
```

**By default `redact` scrubs upstream too:** secrets never reach the
provider or the trace file. Pass `redact_upstream=False` to get the
legacy record-only behaviour.

## Recipe 12 - Budget-capped loop with meaningful stop reason

```python
from looplet import HookDecision, composable_loop

class TokenBudget:
    def __init__(self, cap: int) -> None:
        self.cap, self.total = cap, 0

    def post_dispatch(self, state, session_log, tool_call, tool_result, step_num):
        usage = getattr(state.steps[-1], "usage", None)
        if usage is not None:
            self.total = getattr(usage, "total_tokens", self.total)
        return None

    def should_stop(self, state, step_num, new_entities):
        if self.total >= self.cap:
            return HookDecision(stop="budget_exceeded")   # shows up as ctx.stop_reason
        return False
```

Evaluators can then dispatch on the reason:

```python
def eval_finished_cleanly(ctx):
    return ctx.completed                     # shorthand for stop_reason == "done"

def eval_no_hard_timeout(ctx):
    return ctx.stop_reason != "timeout"
```

## Recipe 13 - Discovery-safe eval file

`eval_discover` only collects functions defined IN the eval file.
Imports (decorators, helpers, library functions) are filtered out by
`__module__`, so the following is safe:

```python
# eval_my_agent.py
from looplet import eval_mark              # decorator - not collected
from my_helpers import eval_tool_count     # helper from another module - not collected

@eval_mark("verdict")
def eval_correct_answer(ctx):              # collected
    return ctx.final_output.get("answer") == ctx.task.get("expected")
```

## Common patterns

### Error messages ARE prompts
Tool results with errors should include remediation steps. The LLM reads
these and self-corrects:
```python
return {
    "error": f"File not found: {path}",
    "remediation": "Use glob to find existing files, or write to create.",
}
```

### Just-in-time context injection
Don't frontload all rules in the system prompt. Inject them via
`post_dispatch` when they're actionable:
```python
def post_dispatch(self, state, session_log, tool_call, tool_result, step_num):
    if tool_call.tool == "write" and not self._has_tests:
        return InjectContext("Write tests before calling done().")
    return None
```

### Quality gates via check_done
Block premature completion:
```python
def check_done(self, state, session_log, context, step_num):
    if not self._tests_passed:
        return HookDecision(block="Tests must pass before done().")
    return None
```

### Persistent memory (survives compaction)
```python
config = LoopConfig(
    memory_sources=[StaticMemorySource("Always use type hints. Write tests first.")],
    compact_service=DefaultCompactService(),
)
```

## Pitfalls (read this before generating code)

These are the sharp edges coding agents hit most often. All have
principled fixes in the library; the notes below are the "right way."

1. **Configure default-state limits once.** `LoopConfig.max_steps` is
    authoritative. Omit `state` unless you need custom or restored state:
   ```python
    config = LoopConfig(max_steps=20)
    for step in composable_loop(llm=my_llm, tools=tools, config=config):
         print(step.pretty())
   ```
    The loop creates its default state from the config. A supplied
    `DefaultState` with a different limit is synchronized with a warning;
    the lower limit does not win. An explicit `max_steps=` convenience
    argument overrides the config value.

2. **`redact=` in `ProvenanceSink` / `RecordingLLMBackend` scrubs
   UPSTREAM by default.** Secrets never reach the provider OR the
   trace. Do NOT double-wrap the LLM in a separate redactor - pass the
   callable to the sink:
   ```python
   # ✓ do this
   sink = ProvenanceSink(dir="traces/", redact=scrub_pii)
   llm  = sink.wrap_llm(AnthropicBackend(...))
   # ✗ not this (record-only; PII still hits the provider)
   ```

3. **Use `HookDecision(stop="reason")` in `should_stop`**, not a bare
   `True`. The reason string becomes `EvalContext.stop_reason` and
   lets evaluators tell `"budget_exceeded"` apart from `"timeout"`.

4. **`eval_discover` only collects functions defined in the eval
   file.** Imported decorators and helpers are filtered by
   `__module__`. This is intentional - do not work around it by
   defining pass-through wrappers; just import normally.

5. **`should_stop` fires AFTER the current step**, so the last step in
   the trajectory may not be a `done()` call. Trajectory evaluators
   must handle this via `ctx.stop_reason` / `ctx.completed`, not by
   assuming a terminal `done()` exists.

6. **Tool results with errors should include remediation.** The LLM
   reads `tool_result.error` and `tool_result.data` verbatim. A good
   error includes "what went wrong" and "what to try next":
   ```python
   return {"error": "File not found: x.py",
           "remediation": "Use glob to list existing files."}
   ```

7. **Never swallow exceptions in hooks silently.** Let them propagate
   unless you have a specific recovery. A hook that eats
   `KeyError` can mask a missing `tool_call.args` key that should
   have surfaced as a prompt for the model.

8. **`composable_loop` is a generator.** The `for step in ...` pattern
   is mandatory - the loop does not run if you only call
   `composable_loop(...)`. Consume the iterator, or wrap with
   `list(...)` when you don't care about streaming.

9. **`NativeToolBackend.generate_with_tools`** is surfaced via
   `hasattr` on the wrapped backend. Recording/redacting wrappers
   preserve this automatically; custom wrappers must forward it or
    explicitly configure `use_native_tools=False` for JSON-text calls.
    Missing native capability is an error when native tools are enabled,
    not a silent fallback.

10. **Prefer Protocol-conforming classes over inheritance.** All hooks,
    LLM backends, and states are `@runtime_checkable` Protocols -
    any object with the right methods works. No `LoopHook`
    subclassing, no registration.

## Development commands

```bash
uv sync                       # install deps
uv run pytest                 # full suite
uv run pytest -m smoke        # smoke tests only
uv run ruff check .           # lint
uv run ruff format --check .  # format check
uv run pyright src/looplet/   # type check
make check                    # all of the above (matches CI)
make install-hooks            # install pre-commit + pre-push git hooks
```

## File structure

```
src/looplet/
  __init__.py          # Public API - all exports here
  loop.py              # Core loop: composable_loop, LoopConfig, LoopHook
  types.py             # Step, ToolCall, ToolResult, LLMBackend, DefaultState
  tools.py             # BaseToolRegistry, ToolSpec
  backends.py          # OpenAI/Anthropic adapters
  permissions.py       # PermissionEngine, rules
  compact.py           # Context compaction strategies
  checkpoint.py        # Crash-resume
  hook_decision.py     # HookDecision, Allow/Deny/Block/Stop/InjectContext
  skills.py            # Skill bundles
  subagent.py          # run_sub_loop - sub-agents as tools
  mcp.py               # MCP server adapter
  evals.py             # Evaluation system + EvalContext.stop_reason
  provenance.py        # Trajectory recording + redact (scrubs upstream by default)
  testing.py           # MockLLMBackend
  presets.py           # One-liner presets (coding, research, minimal)
  memory.py            # Persistent memory sources
  budget.py            # Context budget management
  router.py            # Multi-model routing
  streaming.py         # Event emitters
  scaffolding.py       # LLM retry, truncation, recovery
  validation.py        # Schema enforcement
  prompts.py           # Prompt assembly
  conversation.py      # Message/conversation management
  session.py           # Session log
  recovery.py          # Error recovery registry
  recovery_strategies.py  # Built-in recovery handlers
  context.py           # Context pressure hook
  events.py            # Lifecycle event types
  flags.py             # Feature flags (env vars)
  parse.py             # LLM response parsing
  history.py           # Single-writer turn/step history
  approval.py          # ApprovalHook
  cache.py             # Prompt caching
  telemetry.py         # Tracer / MetricsCollector / MetricsHook / TracingHook
  examples/
    hello_world.py     # Minimal Python-API example (no cartridge)
    coding_agent.py    # Production reference (bash/read/write/edit/glob/grep)
```

Fully-declarative shipped cartridges live at the repo root under `examples/`:

```
examples/
  hello.cartridge/             # Two-tool starter; load with cartridge_to_preset()
  coder.cartridge/             # Coding agent: bash, read, write, edit, grep, glob, multi_edit
  dep_doctor.cartridge/        # Audits a repo's dependency files
  git_detective.cartridge/     # Investigates repo health from git history
  threat_intel.cartridge/      # Local-first security briefings
  agent_factory.cartridge/     # The factory itself (extends coder.cartridge)
  mcp_demo.cartridge/          # MCP transport demo: declares mcp_servers: with a self-contained Python stdio server bundled at _server/calc.py (no Node/npm)
```

## Type contracts

```python
# The loop yields Step objects:
@dataclass
class Step:
    number: int           # 1-based step index
    tool_call: ToolCall   # what the LLM requested
    tool_result: ToolResult  # what the tool returned

@dataclass
class ToolCall:
    tool: str             # tool name
    args: dict[str, Any]  # keyword arguments
    reasoning: str        # LLM's reasoning
    call_id: str          # unique ID

@dataclass
class ToolResult:
    tool: str             # tool name
    args_summary: str     # compact arg summary
    data: Any             # raw output (dict, list, str, None)
    error: str | None     # error message or None
    error_detail: ToolError | None  # structured error
    duration_ms: float    # execution time

# LLM backends must implement:
class LLMBackend(Protocol):
    def generate(self, prompt: str, *, max_tokens: int = 2000,
                 system_prompt: str = "", temperature: float = 0.2) -> str: ...

# For native tool calling, also implement:
class NativeToolBackend(Protocol):
    def generate_with_tools(self, prompt: str, *, tools: list[dict],
                            max_tokens: int = 2000, system_prompt: str = "",
                            temperature: float = 0.2) -> list[dict]: ...

# Agent state must satisfy:
class AgentState(Protocol):
    steps: list
    queries_used: int
    step_count: int       # property
    budget_remaining: int # property
    def context_summary(self) -> str: ...
    def snapshot(self) -> dict: ...
```

## Error taxonomy

Tools classify errors via `ErrorKind`:
- `PERMISSION_DENIED` - blocked by permission check
- `TIMEOUT` - tool effects may be unknown; reconcile before retrying (non-retriable by default)
- `VALIDATION` - bad args or unknown tool
- `EXECUTION` - generic runtime failure
- `PARSE` - LLM response couldn't be parsed
- `CONTEXT_OVERFLOW` - prompt exceeded context window
- `RATE_LIMIT` - provider throttling (retriable)
- `NETWORK` - transport failure (retriable)
- `CANCELLED` - cancelled via CancelToken

## LoopConfig cheat sheet

`LoopConfig` has ~40 fields. Group them mentally as follows - most agents
only touch the first group.

**Essentials (always set these):**
`max_steps`, `system_prompt`, `temperature`, `done_tool`

**Behavior tuning (usually fine as-is):**
`max_tokens`, `recovery_temperature`, `max_turn_continuations`,
`concurrent_dispatch`, `reactive_recovery`, `use_native_tools`,
`context_window`, `max_briefing_tokens`

**Domain hooks (bundle into `DomainAdapter` or set individually):**
`build_briefing`, `build_prompt`, `extract_entities`,
`extract_step_metadata`, `build_trace`, `domain`

**Wired-in capabilities (opt-in - each enables one feature):**
`compact_service` (compaction) · `checkpoint_dir` (crash-resume) ·
`cache_policy` (prompt caching) · `router` (multi-model) ·
`tracer` (telemetry) · `recovery_registry` (error recovery) ·
`output_schema` (done() validation) · `memory_sources` (persistent notes) ·
`approval_handler` (human-in-the-loop) · `cancel_token` (cooperative stop) ·
`initial_checkpoint` (resume a specific checkpoint)

**Escape hatches (rare - only when `build_prompt` isn't enough):**
`render_messages_override`

> **Default path:** set `LoopConfig(max_steps=N)` and omit `state`.
> Supply a state only for custom fields, host inspection, or recovery.
> A supplied `DefaultState` follows the config limit, with a warning if
> it initially differs. Use a fresh preset for each independent run.

## Canonical hook return values

Decision-returning slots accept `HookDecision` (or a factory helper).
Builders, compaction votes, and cleanup retain their dedicated return
shapes. Legacy returns (`str`, `bool`, raw `ToolResult`) still work via
`normalize_hook_return`. Choose the helper for its slot:

| Intent | Use |
|---|---|
| Allow / no opinion | `return None` |
| Append text to next prompt | `return InjectContext("...")` |
| Reject `done()` in `check_done` | `return Block("reason for the model")` |
| Deny dispatch in a tool/permission slot | `return Deny("reason")` or `return Block("reason")` |
| Stop the loop cleanly | `return Stop("done-ish reason")` |
| Short-circuit with a cached result | `return HookDecision(updated_result=ToolResult(...))` |
| Rewrite the model's tool args | `return HookDecision(updated_args={"path": "..."})` |

Prefer the helpers (`Allow`, `Block`, `Deny`, `Stop`, `InjectContext`)
over bare `HookDecision(...)` for single-intent cases.

`hook_effect_fields(slot)` and `decision.ignored_effects(slot)` in
`looplet.hook_decision` make applicability inspectable. Unsupported fields
are logged and remain ignored: `Stop` in `check_done` does not stop or reject
completion. `Block` denies calls in `pre_dispatch`, `pre_tool_use`, and `check_permission`.
Use `Block` for completion rejection and `Deny` or `Block` for tool gates. Model lifecycle
events apply context/stop in both drivers; terminal `stop` is observation-only.

## Symbol index (A–Z)

Everything in `from looplet import X` is listed here. Submodule-only
symbols live in `looplet.<module>`.

| Symbol | Module | Purpose |
|---|---|---|
| `Allow` | `hook_decision` | Factory: allow / no opinion |
| `AgentPreset` | `presets` | Dataclass returned by preset fns |
| `AnthropicBackend` | `backends` | Claude LLM adapter |
| `ApprovalHook` | `approval` | Pauses loop for external approval |
| `AsyncMockLLMBackend` | `testing` | Async scripted LLM for tests |
| `BaseToolRegistry` | `tools` | Tool registry + dispatch |
| `Block` | `hook_decision` | Factory: block tool call / done() |
| `CachePolicy` | `cache` | Prompt-caching config |
| `CallableMemorySource` | `memory` | Memory from a callable |
| `CancelToken` | `types` | Cooperative cancellation signal |
| `CompactOutcome` | `compact` | Compaction result record |
| `CompactService` | `compact` | Compaction strategy protocol |
| `ContextBudget` | `budget` | Context window thresholds |
| `Continue` | `hook_decision` | Factory: explicit no-op |
| `Conversation` | `conversation` | Message thread container |
| `DefaultCompactService` | `compact` | Recommended production compaction service |
| `DefaultState` | `types` | Built-in `AgentState` impl |
| `Deny` | `hook_decision` | Factory: deny permission |
| `DomainAdapter` | `loop` | Bundle domain callables |
| `ErrorKind` | `types` | Error discriminator enum |
| `EvalContext` | `evals` | Eval run context |
| `EvalHook` | `evals` | Hook for eval scoring |
| `EvalResult` | `evals` | Eval result record |
| `EventPayload` | `events` | Lifecycle event payload |
| `FileCheckpointStore` | `checkpoint` | Disk-backed crash-resume |
| `HookDecision` | `hook_decision` | Unified hook return type |
| `InjectContext` | `hook_decision` | Factory: append text to next prompt |
| `LLMBackend` | `types` | Sync LLM protocol |
| `LifecycleEvent` | `events` | Event name enum |
| `LoopConfig` | `loop` | Loop configuration dataclass |
| `LoopHook` | `loop` | Hook protocol |
| `MCPToolAdapter` | `mcp` | Bridges MCP tools into registry |
| `Message` | `conversation` | Single conversation message |
| `MetricsCollector` | `telemetry` | Metrics backend protocol |
| `MetricsHook` | `telemetry` | Emits metrics during loop |
| `MockLLMBackend` | `testing` | Scripted sync LLM for tests |
| `NativeToolBackend` | `types` | Protocol for native-tool backends |
| `OpenAIBackend` | `backends` | OpenAI LLM adapter |
| `PermissionDecision` | `permissions` | Enum: ALLOW/DENY/ASK/DEFAULT |
| `PermissionEngine` | `permissions` | Declarative permission engine |
| `PermissionHook` | `permissions` | Wraps engine as a hook |
| `PermissionRule` | `permissions` | Single allow/deny/ask rule |
| `ProvenanceSink` | `provenance` | Trajectory recording sink |
| `PruneToolResults` | `compact` | Compaction: drop old results |
| `SessionLog` | `session` | Append-only event log |
| `Skill` | `skills` | Bundle of hooks + tools |
| `StaticMemorySource` | `memory` | Fixed-text memory source |
| `Step` | `types` | Yielded by `composable_loop` |
| `Stop` | `hook_decision` | Factory: stop loop after step |
| `StreamingHook` | `streaming` | Emits lifecycle events |
| `SummarizeCompact` | `compact` | Compaction: summarize via LLM |
| `ThresholdCompactHook` | `budget` | Trigger compact at % window |
| `ToolCall` | `types` | LLM-requested tool call |
| `ToolContext` | `types` | Runtime ctx threaded to tools |
| `ToolError` | `types` | Structured tool error |
| `ToolResult` | `types` | Tool execution result |
| `ToolSpec` | `tools` | Tool definition |
| `Tracer` | `telemetry` | Tracing backend protocol |
| `TracingHook` | `telemetry` | Emits spans during loop |
| `TrajectoryRecorder` | `provenance` | Records trajectories to disk |
| `TruncateCompact` | `compact` | Compaction: drop oldest |
| `coding_agent_preset` | `presets` | Pre-built coding agent |
| `compact_chain` | `compact` | Chain compaction strategies |
| `composable_loop` | `loop` | **The loop generator** |
| `default_compact_service` | `compact` | Factory for the recommended compaction service |
| `emit_event` | `loop` | Fire a `LifecycleEvent` to hooks |
| `eval_cli` | `evals` | CLI entry for evals |
| `eval_discover` | `evals` | Find eval scenarios |
| `eval_mark` | `evals` | Mark eval scenario outcome |
| `eval_run` | `evals` | Run one eval scenario |
| `eval_run_batch` | `evals` | Run many eval scenarios |
| `minimal_preset` | `presets` | Bare-bones agent preset |
| `preview_prompt` | `prompts` | Debug: render next prompt |
| `preset_to_cartridge` | `cartridge` | Serialise an `AgentPreset` to a cartridge directory |
| `replay_loop` | `provenance` | Replay a recorded trajectory |
| `research_agent_preset` | `presets` | Pre-built research agent |
| `run_compact` | `compact` | Invoke a compact service |
| `run_sub_loop` | `subagent` | Spawn a sub-agent loop |
| `scaffold_cartridge` | `scaffold` | Write a cartridge skeleton (cartridge.json + config.yaml + tool stubs); idempotent |
| `cartridge_to_preset` | `cartridge` | Load a cartridge directory into an `AgentPreset` |
| `CartridgeSerializationError` | `cartridge` | Raised on malformed cartridge files; message names the offending file |

