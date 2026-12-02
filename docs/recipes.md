# Recipes

Copy-paste recipes for the most common integrations. Each is a small,
self-contained snippet you can drop into your agent.

## Ollama (local models, zero API key)

```python
from looplet.backends import OpenAIBackend

llm = OpenAIBackend(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    model="llama3.1:8b",
)
```

See [`examples/ollama_hello.py`](https://github.com/hsaghir/looplet/blob/master/src/looplet/examples/ollama_hello.py)
for a runnable end-to-end example.

## Groq / Together / any OpenAI-compatible endpoint

```python
import os
from looplet.backends import OpenAIBackend

llm = OpenAIBackend(
    base_url=os.environ["OPENAI_BASE_URL"],
    api_key=os.environ["OPENAI_API_KEY"],
    model=os.environ["OPENAI_MODEL"],
)
```

## Diagnose your local setup

```bash
looplet doctor                 # checks env vars and probes backend if configured
looplet doctor --no-backend    # local-only checks, safe for CI
looplet doctor --json          # machine-readable diagnostics
```

`doctor` catches the common first-run issues: missing backend env vars,
unavailable OpenAI extras, and OpenAI-compatible proxies that claim tool
support but return plain text instead of native `tool_use` blocks.

## Decorator-first tool construction

```python
from looplet import tool, tools_from

@tool(description="Search the docs by keyword.", concurrent_safe=True)
def search_docs(query: str, limit: int = 5) -> dict:
    return {"results": search(query, limit)}

tools = tools_from([search_docs], include_done=True)
```

The decorator infers JSON Schema from type hints, treats parameters with
defaults as optional, uses the docstring when no description is provided,
and still produces a plain `ToolSpec` you can inspect or mutate.

## Anthropic

```python
from looplet.backends import AnthropicBackend

llm = AnthropicBackend(api_key="sk-ant-...", model="claude-sonnet-4-6")
```

## Gemini (`google-genai`)

Install the optional extra (`pip install "looplet[gemini]"`). Core `looplet` never imports `google-genai` unless you use `GeminiBackend` or `AsyncGeminiBackend`.

```python
from looplet import GeminiBackend, AsyncGeminiBackend

# Constructor api_key takes precedence over GEMINI_API_KEY, then GOOGLE_API_KEY.
llm = GeminiBackend.from_env(model="gemini-2.5-flash")

# Vertex AI is supported by passing an explicitly configured google.genai.Client:
# from google import genai
# vertex_client = genai.Client(vertexai=True, project="my-project", location="us-central1")
# llm = GeminiBackend(client=vertex_client, model="gemini-2.5-flash")
```

- Precedence: explicit `api_key=...` constructor argument overrides `GEMINI_API_KEY`, which overrides `GOOGLE_API_KEY`.
- `cache_breakpoints` is accepted for adapter signature parity and acts as an intentional no-op on Gemini backends.
- Manually verified target model: `gemini-2.5-flash` (verified 2026-11-29; individual models and regions remain provider-governed).

## Multimodal images across backends

All provider backends (`OpenAIBackend`, `OpenAIResponsesBackend`, `AnthropicBackend`, `GeminiBackend`, and their streaming/async variants) accept `images=` (data URLs or HTTP(S) URLs) uniformly:

```python
text = llm.generate(
    "Describe the chart in one sentence.",
    images=["data:image/png;base64,..."],
)
```

## OpenAI Responses WebSocket transport

Opt into a persistent WebSocket session (`client.responses.connect()`) on `OpenAIResponsesBackend` or `AsyncOpenAIResponsesBackend` when targeting endpoints that support `/v1/responses` over WebSocket:

```python
from looplet import OpenAIResponsesBackend

llm = OpenAIResponsesBackend(model="gpt-5.4", transport="websocket")
try:
    reply = llm.generate("Summarize the status.")
finally:
    llm.close()
```

## OpenTelemetry

Looplet ships zero-dependency OTLP/HTTP JSON and OTLP JSONL file exporters plus an OTel GenAI Semantic Convention hook (`invoke_agent` -> `chat` / `execute_tool`) that propagates W3C `TRACEPARENT` into subprocess tools and MCP servers without installing `opentelemetry-sdk`:

```python
from looplet import OTelGenAIHook, OTLPFileExporter, OTLPHttpExporter, composable_loop

# Option 1: zero-dep OTLP/HTTP JSON (honors OTEL_EXPORTER_OTLP_ENDPOINT / HEADERS)
exporter = OTLPHttpExporter("http://127.0.0.1:4318")

# Option 2: zero-dep local OTLP JSONL file (offline / CI friendly)
# exporter = OTLPFileExporter("traces/otel-spans.jsonl")

otel_hook = OTelGenAIHook(
    exporter,
    agent_name="support-agent",
    model_name="gpt-5.4",
    # Privacy-first defaults: prompts, responses, and tool payloads are omitted
    # unless explicitly enabled (capture_prompts=True, max_tool_result_bytes=4096).
)

for step in composable_loop(llm=llm, task=task, tools=tools, hooks=[otel_hook]):
    ...
```

If your application already configures the official `opentelemetry-sdk`, bridge directly using `OTelSDKBridge` (works with both `OTelGenAIHook` and `TracingHook`):

```python
from looplet import OTelGenAIHook, OTelSDKBridge, TracingHook
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
trace.set_tracer_provider(provider)
otel_tracer = trace.get_tracer("looplet")

hooks = [OTelGenAIHook(OTelSDKBridge(otel_tracer), agent_name="my-agent")]
# Or with TracingHook: hooks = [TracingHook(OTelSDKBridge(otel_tracer))]
```

## MCP server as a tool source

```python
from looplet import MCPToolAdapter, BaseToolRegistry

reg = BaseToolRegistry()
adapter = MCPToolAdapter.connect_stdio(
    command=["npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
)
for spec in adapter.list_tools():
    reg.register(spec)
```

No MCP SDK required - `looplet` speaks JSON-RPC over stdio directly.

## Cost accounting on top of provenance

```python
from looplet.provenance import ProvenanceSink

sink = ProvenanceSink(dir="traces/run_1/")
llm = sink.wrap_llm(my_llm)

for step in composable_loop(llm=llm, ...):
    ...
sink.flush()

# Post-hoc cost calculation
import json
total_in, total_out = 0, 0
for line in open("traces/run_1/manifest.jsonl"):
    rec = json.loads(line)
    total_in += rec.get("input_tokens", 0)
    total_out += rec.get("output_tokens", 0)
cost = total_in * 3e-6 + total_out * 15e-6      # $3/M in, $15/M out
print(f"${cost:.4f}")
```

## Golden-test a trajectory

```python
from looplet import eval_discover, eval_run, EvalContext

def eval_matches_golden(ctx):
    golden = open("golden/run_1/tool_sequence.txt").read().splitlines()
    return ctx.tool_sequence == golden

ctx = EvalContext.from_trajectory_dir("traces/run_1/")
print(eval_run([eval_matches_golden], ctx))
```

## Crash-resume with conversation preserved

```python
from looplet import LoopConfig

config = LoopConfig(checkpoint_dir="./checkpoints", max_steps=100)

# First run:
for step in composable_loop(llm=llm, tools=tools, config=config, task=task):
    ...                                  # Ctrl-C or crash

# Later, run the same loop with the same checkpoint_dir. looplet loads
# the latest checkpoint automatically when config.initial_checkpoint is unset.
for step in composable_loop(llm=llm, tools=tools, config=config, task=task):
    ...
```

<a id="deny-by-default-shell-tool"></a>

## Deny-by-default tools

Allow a named tool only for the arguments it needs.
Keep the default decision set to `DENY`.
This example allows `lookup_owner(service="payments")` and the completion tool.

```python
from looplet import PermissionDecision, PermissionEngine, PermissionHook

engine = PermissionEngine(default=PermissionDecision.DENY)
engine.allow(
    "lookup_owner",
    arg_matcher=lambda args: args.get("service") == "payments",
    reason="Allow owner lookups for payments.",
)
engine.allow("done", reason="Allow the completion tool.")

hooks = [PermissionHook(engine)]
```

Do not authorize shell commands with `startswith()`.
Compound commands can pass a prefix check.
Use narrow tools with structured arguments when possible.
Permission rules do not restrict process privileges, filesystem access, or network access.
Run untrusted code in a restricted container or VM that enforces those limits.

## Run a sub-loop with its own tools

```python
from looplet import run_sub_loop

result = run_sub_loop(
    llm=llm,
    tools=specialist_tools,              # scoped toolset
    task={"goal": "summarise the repo"},
    max_steps=10,                        # sub-loop budget
    system_prompt="You are a research specialist.",
)
```

---

Have a recipe we should add? Open a PR against
[`docs/recipes.md`](recipes.md) - recipes under ~40 lines are welcome.
