"""Captured-trace replay backend and loop runners for ``looplet.provenance``."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

from looplet.artifact_compat import (
    _artifact_path,
    _read_artifact,
    _validate_model_call_files,
)
from looplet.backend_contract import (
    TerminalLLMError,
    _record_request_capture,
    _record_response_capture,
    json_snapshot,
)

if TYPE_CHECKING:
    from looplet.provenance import ProvenanceSink


class _ReplayLLMBackend:
    """Internal LLM backend that selects captured responses by request identity.

    Used by :func:`replay_loop`. Not exported in ``__init__.__all__`` -
    most users should call :func:`replay_loop` instead. Surface it via
    ``from looplet.provenance import _ReplayLLMBackend`` if you need
    low-level control.

    Exhaustion and protocol mismatches raise :class:`TerminalLLMError`.
    Recorded ordinary failures raise :class:`RuntimeError`.
    Public replay loops record these failures instead of raising them.
    """

    def __init__(self, calls: list[dict[str, Any]], *, source_trace: str | None = None) -> None:
        from looplet.provenance import _ModelCallIdentity  # noqa: PLC0415

        self._calls = calls
        self._source_trace = source_trace
        self._index = 0
        self._call_identity = _ModelCallIdentity()
        self._calls_by_id = (
            {call["request_id"]: call for call in calls}
            if all("request_id" in call for call in calls)
            else None
        )
        self._lock = Lock()
        # Surface ``generate_with_tools`` only if any recorded call used
        # it - keeps ``hasattr`` detection honest for the loop.
        if any(c.get("method") == "generate_with_tools" for c in calls):
            self.generate_with_tools = self._generate_with_tools_impl

    def _scope_calls(self, scope: str, *, step_num: int | None = None) -> Any:
        return self._call_identity.scope(scope, step_num)

    def _next(self, expected_method: str) -> dict[str, Any]:
        with self._lock:
            return self._next_call(expected_method)

    def _next_call(self, expected_method: str) -> dict[str, Any]:
        if self._index >= len(self._calls):
            raise TerminalLLMError(
                f"replay exhausted: loop asked for call #{self._index + 1} "
                f"but only {len(self._calls)} were recorded. Reduce the "
                f"loop's max_steps or re-record the trace.",
                termination_reason="replay_exhausted",
            )
        if self._calls_by_id is None:
            call = self._calls[self._index]
        else:
            request_id = self._call_identity.next()
            call = self._calls_by_id.pop(request_id, None)
            if call is None:
                raise TerminalLLMError(
                    f"replay has no recorded request for identity {request_id!r}",
                    termination_reason="replay_exhausted",
                )
        if call.get("method") != expected_method:
            raise TerminalLLMError(
                f"replay mismatch at call #{self._index}: recorded "
                f"method={call.get('method')!r} but loop called "
                f"{expected_method!r}. Your tool registry or hooks may "
                f"have diverged from the recorded run.",
                termination_reason="llm_error",
            )
        self._index += 1
        self.last_stop_reason = call.get("stop_reason")
        self.last_usage = call.get("usage") or {}
        self.last_request = call.get("provider_request")
        self.last_response = call.get("provider_response")
        if self.last_request is not None:
            _record_request_capture(self.last_request)
        _record_response_capture(
            self.last_response,
            self.last_stop_reason,
            self.last_usage,
            replay_source={
                "trace": self._source_trace,
                "call_index": call.get("index", self._index - 1),
                "request_id": call.get("request_id"),
                "attempt_id": call.get("attempt_id"),
            },
        )
        return call

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
    ) -> str:
        call = self._next("generate")
        self._raise_recorded_error(call)
        response = call.get("response", "")
        if not isinstance(response, str):
            # Defensive: the manifest should always hold a string for
            # generate(), but tolerate callers that loaded raw dicts.
            return json.dumps(response, default=str)
        return response

    def _generate_with_tools_impl(
        self,
        prompt: str,
        *,
        tools: list[dict[str, Any]],
        max_tokens: int = 2000,
        system_prompt: str = "",
        temperature: float | None = None,
    ) -> list[dict[str, Any]]:
        call = self._next("generate_with_tools")
        self._raise_recorded_error(call)
        response = call.get("response", [])
        if isinstance(response, list):
            return response
        # Defensive: recorded as a JSON string, decode back.
        try:
            decoded = json.loads(response) if isinstance(response, str) else []
            return decoded if isinstance(decoded, list) else []
        except Exception:
            return []

    @staticmethod
    def _raise_recorded_error(call: dict[str, Any]) -> None:
        error = call.get("error")
        if error:
            terminal = call.get("terminal_error")
            if terminal is not None:
                raise TerminalLLMError(
                    f"replayed LLM call failed: {error}",
                    termination_reason=terminal["termination_reason"],
                )
            raise RuntimeError(f"replayed LLM call failed: {error}")


def _load_trace_calls(trace_dir: Path) -> list[dict[str, Any]]:
    return _load_trace_evidence(trace_dir)[0]


def _load_trace_evidence(
    trace_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Read the call stream from ``trace_dir``.

    Prefers ``manifest.jsonl`` (which contains structured metadata per
    call) and joins in the body text from ``call_NN_response.txt``. If
    the manifest is missing, falls back to the response files alone
    (every call treated as ``generate`` returning the file contents).
    """
    from looplet.provenance import (  # noqa: PLC0415
        _CALL_RESPONSE_ARTIFACT,
        _rehydrate_capture_blobs,
        _resolve_blob_roots,
    )

    descriptor, entries = _read_artifact(
        trace_dir,
        expected_kinds=("eval_run", "provenance"),
    )
    if descriptor is not None and "model_calls" not in descriptor["components"]:
        raise ValueError(f"Saved artifact in {trace_dir} does not declare a model_calls component")
    manifest = _artifact_path(trace_dir, "manifest.jsonl")
    calls: list[dict[str, Any]] = []
    request_ids: set[str] = set()
    blob_roots = _resolve_blob_roots(trace_dir)
    blob_cache: dict[str, Any] = {}
    if manifest.exists():
        if entries is None:
            entries = _validate_model_call_files(trace_dir, manifest, require_projections=False)
        for line_number, entry in enumerate(entries, start=1):
            idx = entry["index"]
            method = entry.get("method", "generate")
            capture = entry.get("capture")
            if entry.get("scope") is not None and not (
                isinstance(capture, dict) and capture.get("request_id") is not None
            ):
                raise ValueError(
                    "Recorded helper calls lack request identities. Re-record the trace."
                )
            if capture is not None and capture != {}:
                if (
                    not isinstance(capture, dict)
                    or capture.get("schema")
                    not in {"looplet.model-call.v1", "looplet.model-call.v2"}
                    or not isinstance(capture.get("request"), dict)
                    or capture["request"].get("method") != method
                    or "response" not in capture
                ):
                    raise ValueError(f"invalid structured capture in {manifest} line {line_number}")
                terminal = capture.get("terminal_error")
                if terminal is not None and (
                    not isinstance(terminal, dict)
                    or set(terminal) != {"schema", "termination_reason"}
                    or terminal.get("schema") != "looplet.terminal-error.v1"
                    or not isinstance(terminal.get("termination_reason"), str)
                    or not terminal["termination_reason"]
                    or not isinstance(capture.get("error"), str)
                    or not capture["error"]
                ):
                    raise ValueError(
                        f"invalid terminal error capture in {manifest} line {line_number}"
                    )
                if capture.get("schema") == "looplet.model-call.v2":
                    from looplet.assistant_turns import TURN_STATE_SCHEMA

                    execution = capture.get("execution")
                    if (
                        not isinstance(execution, dict)
                        or execution.get("required_semantics") != TURN_STATE_SCHEMA
                    ):
                        raise ValueError("unsupported required model-call semantics")
                response = capture["response"]
                valid_response = (
                    isinstance(response, str)
                    if method == "generate"
                    else isinstance(response, list)
                    and all(isinstance(block, dict) for block in response)
                )
                if not valid_response:
                    raise ValueError(
                        f"invalid structured response in {manifest} line {line_number}"
                    )
                request_id = capture.get("request_id")
                if request_id is not None:
                    if not isinstance(request_id, str) or not request_id:
                        raise ValueError(
                            f"invalid request identity in {manifest} line {line_number}"
                        )
                    if request_id in request_ids:
                        raise ValueError(
                            f"duplicate request identity in {manifest} line {line_number}"
                        )
                    request_ids.add(request_id)
                rehydrated_capture = json_snapshot(capture)
                _rehydrate_capture_blobs(blob_roots, rehydrated_capture, blob_cache)
                calls.append({**rehydrated_capture, "index": idx, "method": method})
                continue
            response_txt = _read_call_body(trace_dir, idx)
            if response_txt is None:
                raise FileNotFoundError(
                    f"missing recorded response for {manifest} line {line_number}: "
                    f"call_{idx:02d}_response.txt"
                )
            if method == "generate_with_tools":
                # The on-disk .txt file contains a JSON content-block
                # dump after the "## RESPONSE (content blocks)" header.
                try:
                    response: Any = _extract_content_blocks(response_txt)
                except ValueError as exc:
                    raise ValueError(
                        f"invalid recorded response for {manifest} line {line_number}: {exc}"
                    ) from exc
            else:
                response = _extract_response_text(response_txt)
            calls.append(
                {
                    "index": idx,
                    "method": method,
                    "response": response,
                    "error": entry.get("error"),
                }
            )
    else:
        # Fallback: scan call_NN_response.txt files.
        response_files: list[tuple[int, Path]] = []
        for candidate in trace_dir.iterdir():
            match = _CALL_RESPONSE_ARTIFACT.fullmatch(candidate.name)
            if match is not None:
                path = _artifact_path(trace_dir, candidate.name)
                if path.is_file():
                    response_files.append((int(match.group(1)), path))
        response_files.sort(key=lambda item: item[0])
        for expected_index, (index, path) in enumerate(response_files):
            if index != expected_index:
                raise ValueError(
                    f"non-contiguous recorded responses in {trace_dir}: "
                    f"expected index {expected_index}, got {index}"
                )
            body = path.read_text(encoding="utf-8")
            calls.append(
                {
                    "index": index,
                    "method": "generate",
                    "response": _extract_response_text(body),
                    "error": _extract_recorded_error(body),
                }
            )
    if not calls:
        raise FileNotFoundError(
            f"no recorded calls found in {trace_dir} - expected "
            f"manifest.jsonl or call_NN_response.txt files"
        )
    if any("request_id" in call for call in calls) and not all(
        "request_id" in call for call in calls
    ):
        raise ValueError("Recorded calls mix identified and positional requests")
    return calls, descriptor


def _read_call_body(trace_dir: Path, idx: int | None) -> str | None:
    if idx is None:
        return None
    path = _artifact_path(trace_dir, f"call_{idx:02d}_response.txt")
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def _extract_response_text(body: str | None) -> str:
    """Pull the response payload out of a ``call_NN_response.txt`` body.

    The on-disk format begins with ``# call NN ...`` metadata and then
    has a ``## RESPONSE`` header. Strip everything up to that header.
    """
    if not body:
        return ""
    marker = "## RESPONSE\n"
    if marker in body:
        return body.split(marker, 1)[1].lstrip("\n")
    return body


def _extract_recorded_error(body: str | None) -> str | None:
    if not body or "## ERROR\n" not in body:
        return None
    error = body.split("## ERROR\n", 1)[1]
    if "\n## RESPONSE" in error:
        error = error.split("\n## RESPONSE", 1)[0]
    return error.strip() or None


def _extract_content_blocks(body: str | None) -> list[dict[str, Any]]:
    if not body:
        raise ValueError("content-block response is empty")
    marker = "## RESPONSE (content blocks)\n"
    if marker not in body:
        raise ValueError("content-block response header is missing")
    payload = body.split(marker, 1)[1].strip()
    try:
        decoded = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError(f"content blocks are not valid JSON: {exc}") from exc
    if not isinstance(decoded, list) or any(not isinstance(block, dict) for block in decoded):
        raise ValueError("content blocks must be an array of objects")
    return decoded


class _RecordedToolReplayHook:
    """Intercept selected tool calls during replay and return their recorded ToolResult."""

    def __init__(self, recorded_steps: list[dict[str, Any]], stub_tools: set[str] | bool) -> None:
        self._stub_tools = stub_tools
        self._by_tool_queue: dict[str, deque[tuple[int, dict[str, Any]]]] = {}
        self._by_tool_call_id: dict[tuple[str, str], deque[tuple[int, dict[str, Any]]]] = {}
        self._consumed_ordinals: set[int] = set()
        for ordinal, step in enumerate(recorded_steps):
            tc = step.get("tool_call") or {}
            tr = step.get("tool_result") or {}
            tname = tc.get("tool") or tr.get("tool")
            if isinstance(tname, str) and tname:
                pair = (ordinal, step)
                self._by_tool_queue.setdefault(tname, deque()).append(pair)
                cid = tc.get("call_id") or tr.get("call_id")
                if isinstance(cid, str) and cid:
                    self._by_tool_call_id.setdefault((tname, cid), deque()).append(pair)

    def _should_stub(self, tool_name: str) -> bool:
        if self._stub_tools is True:
            return True
        if isinstance(self._stub_tools, set):
            return tool_name in self._stub_tools
        return False

    def pre_dispatch(
        self,
        state: Any,
        session_log: Any,
        tool_call: Any,
        step_num: int,
    ) -> Any:
        from looplet.types import ToolResult  # noqa: PLC0415

        if not self._should_stub(tool_call.tool):
            return None
        tr_dict = None
        selected: tuple[int, dict[str, Any]] | None = None
        if tool_call.call_id:
            id_queue = self._by_tool_call_id.get((tool_call.tool, tool_call.call_id))
            while id_queue:
                candidate = id_queue.popleft()
                if candidate[0] not in self._consumed_ordinals:
                    selected = candidate
                    break
        if selected is None:
            queue = self._by_tool_queue.get(tool_call.tool)
            while queue:
                candidate = queue.popleft()
                if candidate[0] not in self._consumed_ordinals:
                    selected = candidate
                    break
        if selected is not None:
            self._consumed_ordinals.add(selected[0])
            tr_dict = selected[1].get("tool_result")
        if tr_dict is None:
            raise ValueError(f"No recorded result for stubbed tool {tool_call.tool!r}")
        return ToolResult(
            tool=tool_call.tool,
            args_summary=str(tr_dict.get("args", "")),
            data=copy.deepcopy(tr_dict.get("data")),
            error=tr_dict.get("error"),
            duration_ms=float(tr_dict.get("duration_ms", 0.0)),
            result_key=tr_dict.get("result_key"),
            call_id=tool_call.call_id,
            warnings=list(tr_dict.get("warnings") or []),
            metadata={**dict(tr_dict.get("metadata") or {}), "replayed_from_trace": True},
        )


def replay_loop(
    trace_dir: str | Path,
    *,
    tools: Any,
    state: Any | None = None,
    hooks: list[Any] | None = None,
    config: Any | None = None,
    task: dict[str, Any] | None = None,
    recording_sink: ProvenanceSink | None = None,
    max_steps: int | None = None,
    assistant_turn_policy: Callable[..., Any] | None = None,
    policy_override_name: str | None = None,
    stub_tools: Sequence[str] | bool = (),
) -> Any:
    """Replay a captured trace through a fresh agent loop.

    Reads the recorded LLM calls from ``trace_dir`` (as written by
    :meth:`RecordingLLMBackend.save` or :meth:`ProvenanceSink.flush`)
    and yields :class:`Step`\\s from :func:`composable_loop` using a
    replay backend that selects recorded responses by invocation address.

    The user's tool registry, hooks, permission engine, and state are
    the ones passed in - this is what makes replay useful: change those
    and diff the step output without spending a dollar on the LLM.

    Args:
        trace_dir: Directory containing ``manifest.jsonl`` +
            ``call_NN_response.txt`` files.
        tools: Tool registry for the replay loop.
        state: Optional :class:`AgentState`. Defaults to a fresh
            :class:`DefaultState` sized to the replay budget.
        hooks: Optional synchronous hooks to install on the replay loop.
            Use :func:`async_replay_loop` for async hooks or tools.
        config: Optional :class:`LoopConfig` - if omitted, a default is
            constructed from the recorded tool-step count and protocol.
            Call-only captures count native tool calls or text responses.
        task: Optional task dict. Defaults to the saved trajectory task,
            or ``{}`` when none was saved. An explicit ``{}`` stays empty.
        recording_sink: Optional sink for fresh replay prompts, responses,
            and steps. Flush it after closing the replay.
        max_steps: Optional positive step limit. Overrides the recorded
            budget or a supplied configuration without mutating that configuration.
        stub_tools: Tool names whose saved results replace live execution,
            or ``True`` for all tools. A selected call with no recorded result
            raises ``ValueError`` rather than executing live.

    Yields:
        :class:`Step` objects from the replay.

    Exhaustion stops the run with status ``failed`` and termination reason
    ``replay_exhausted``. A protocol mismatch uses the normal model-call
    failure path and reason ``llm_error``. Neither raises to the caller.
    Pass ``state`` and inspect ``RunResult.from_state(state)`` after iteration.

    Raises:
        FileNotFoundError: ``trace_dir`` has no manifest or response files.
        ValueError: Saved replay defaults have an invalid shape or a selected
            tool stub has no recorded result.

    Example::

        from looplet.provenance import replay_loop

        for step in replay_loop("traces/run_1/", tools=my_tools):
            print(step.pretty())
    """
    from looplet.loop import composable_loop  # noqa: PLC0415

    evidence = _load_replay_evidence(
        trace_dir,
        load_trajectory=config is None or task is None or bool(stub_tools),
        max_steps=max_steps,
    )
    yield from composable_loop(
        **_prepare_replay(
            evidence,
            tools=tools,
            state=state,
            hooks=hooks,
            config=config,
            task=task,
            recording_sink=recording_sink,
            max_steps=max_steps,
            assistant_turn_policy=assistant_turn_policy,
            policy_override_name=policy_override_name,
            stub_tools=stub_tools,
        )
    )


async def async_replay_loop(
    trace_dir: str | Path,
    *,
    tools: Any,
    state: Any | None = None,
    hooks: list[Any] | None = None,
    config: Any | None = None,
    task: dict[str, Any] | None = None,
    recording_sink: ProvenanceSink | None = None,
    max_steps: int | None = None,
    assistant_turn_policy: Callable[..., Any] | None = None,
    policy_override_name: str | None = None,
    stub_tools: Sequence[str] | bool = (),
) -> Any:
    """Replay captured model responses through the async agent loop.

    Accepts the same arguments, saved defaults, and evidence formats as
    :func:`replay_loop`. Async hooks and tools are awaited by
    :func:`async_composable_loop`; synchronous hooks and tools also work.
    Model responses stay fixed while fresh tool and hook effects execute.
    No live model service is called.

    Yields :class:`Step` objects. Loading and validation errors match
    :func:`replay_loop`. Use ``contextlib.aclosing`` when stopping early
    so the underlying async loop is closed with the replay iterator.
    """
    from looplet.async_loop import async_composable_loop  # noqa: PLC0415
    from looplet.checkpoint import _run_persistence

    evidence = await _run_persistence(
        _load_replay_evidence,
        trace_dir,
        load_trajectory=config is None or task is None or bool(stub_tools),
        max_steps=max_steps,
    )
    arguments = _prepare_replay(
        evidence,
        tools=tools,
        state=state,
        hooks=hooks,
        config=config,
        task=task,
        recording_sink=recording_sink,
        max_steps=max_steps,
        assistant_turn_policy=assistant_turn_policy,
        policy_override_name=policy_override_name,
        stub_tools=stub_tools,
    )
    async with aclosing(async_composable_loop(**arguments)) as iterator:
        async for step in iterator:
            yield step


def _load_replay_evidence(
    trace_dir: str | Path,
    *,
    load_trajectory: bool,
    max_steps: int | None,
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    from looplet.provenance import _rehydrate_trajectory_doc  # noqa: PLC0415

    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("max_steps must be a positive integer")
    trace_path = Path(trace_dir)
    if not trace_path.exists():
        raise FileNotFoundError(f"trace directory does not exist: {trace_path}")
    calls, descriptor = _load_trace_evidence(trace_path)
    requires_policy = any(
        call.get("execution", {}).get("assistant_policy_required") is True for call in calls
    )
    trajectory: dict[str, Any] = {}
    if load_trajectory or requires_policy:
        trajectory_path = _artifact_path(trace_path, "trajectory.json")
        if trajectory_path.is_file() and (
            descriptor is None or "trajectory" in descriptor["components"]
        ):
            trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
            if not isinstance(trajectory, dict):
                raise ValueError("trajectory.json must contain an object")
            _rehydrate_trajectory_doc(trace_path, trajectory)
    return trace_path, calls, trajectory


def _prepare_replay(
    evidence: tuple[Path, list[dict[str, Any]], dict[str, Any]],
    *,
    tools: Any,
    state: Any | None,
    hooks: list[Any] | None,
    config: Any | None,
    task: dict[str, Any] | None,
    recording_sink: ProvenanceSink | None = None,
    max_steps: int | None = None,
    assistant_turn_policy: Callable[..., Any] | None = None,
    policy_override_name: str | None = None,
    stub_tools: Sequence[str] | bool = (),
) -> dict[str, Any]:
    from looplet.loop import LoopConfig  # noqa: PLC0415
    from looplet.types import DefaultState  # noqa: PLC0415

    trace_path, calls, trajectory = evidence
    requires_policy = any(
        call.get("execution", {}).get("assistant_policy_required") is True for call in calls
    )
    backend = _ReplayLLMBackend(calls, source_trace=str(trace_path))
    if config is None:
        recorded_steps = trajectory.get("step_count")
        if recorded_steps is not None and (
            isinstance(recorded_steps, bool)
            or not isinstance(recorded_steps, int)
            or recorded_steps < 0
        ):
            raise ValueError("trajectory.step_count must be a non-negative integer")
        fallback_steps = sum(
            max(
                sum(block.get("type") == "tool_use" for block in call["response"])
                if call["method"] == "generate_with_tools"
                else 1,
                1,
            )
            for call in calls
        )
        metadata = trajectory.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("trajectory.metadata must be an object")
        run_stats = metadata.get("run_stats", {})
        if not isinstance(run_stats, dict):
            raise ValueError("trajectory.metadata.run_stats must be an object")
        turn_config = run_stats.get("model_turn_config", {})
        if not isinstance(turn_config, dict) or set(turn_config) - {
            "allow_text_completion",
            "max_turn_continuations",
            "max_tokens",
            "done_tool",
            "done_tools",
            "max_model_calls",
            "max_assistant_turns",
            "requires_assistant_turn_policy",
        }:
            raise ValueError("Invalid recorded model_turn_config")
        if (
            "allow_text_completion" in turn_config
            and type(turn_config["allow_text_completion"]) is not bool
        ):
            raise ValueError("Recorded allow_text_completion must be boolean")
        if (
            "requires_assistant_turn_policy" in turn_config
            and type(turn_config["requires_assistant_turn_policy"]) is not bool
        ):
            raise ValueError("Recorded requires_assistant_turn_policy must be boolean")
        for name, minimum in (
            ("max_tokens", 1),
            ("max_turn_continuations", 0),
            ("max_model_calls", 1),
            ("max_assistant_turns", 1),
        ):
            if name != "max_turn_continuations" and turn_config.get(name) is None:
                continue
            if name in turn_config and (
                type(turn_config[name]) is not int or turn_config[name] < minimum
            ):
                raise ValueError(f"Recorded {name} must be an integer >= {minimum}")
        if "done_tool" in turn_config and (
            not isinstance(turn_config["done_tool"], str) or not turn_config["done_tool"]
        ):
            raise ValueError("Recorded done_tool must be a nonempty string")
        done_tools = turn_config.get("done_tools", [])
        if not isinstance(done_tools, list) or any(
            not isinstance(name, str) or not name for name in done_tools
        ):
            raise ValueError("Recorded done_tools must be a list of nonempty strings")
        config = LoopConfig(
            max_steps=recorded_steps or fallback_steps,
            use_native_tools=calls[0]["method"] == "generate_with_tools",
            **turn_config,
        )
    replay_config: LoopConfig = config
    if max_steps is not None or replay_config.router is not None:
        replay_config = replace(
            replay_config,
            max_steps=replay_config.max_steps if max_steps is None else max_steps,
            router=None,
        )
    if task is None:
        recorded_task = trajectory.get("task")
        if recorded_task is not None and not isinstance(recorded_task, dict):
            raise ValueError("trajectory.task must be an object")
        task = recorded_task if recorded_task is not None else {}
    if state is None:
        state = DefaultState(max_steps=replay_config.max_steps)
    state.metadata["replay"] = {
        "schema": "looplet.replay.v1",
        "source_trace": str(trace_path),
        "usage_origin": "captured",
    }
    binding = assistant_turn_policy or replay_config.assistant_turn_policy
    if requires_policy or replay_config.requires_assistant_turn_policy:
        if binding is None:
            raise ValueError("assistant-turn replay requires an explicit host policy binding")
        from looplet.assistant_turns import TURN_STATE_KEY

        metadata = trajectory.get("metadata", {})
        turns = metadata.get(TURN_STATE_KEY, {}) if isinstance(metadata, dict) else {}
        recorded_decisions = turns.get("decisions") if isinstance(turns, dict) else None
        if not isinstance(recorded_decisions, list):
            raise ValueError("assistant-turn replay requires recorded decisions")
        binding = _checked_replay_policy(binding, recorded_decisions, policy_override_name)
    elif policy_override_name is not None:
        if binding is None:
            raise ValueError("a named replay override requires a host policy binding")
        binding = _checked_replay_policy(binding, [], policy_override_name)
    if binding is not None:
        replay_config = replace(replay_config, assistant_turn_policy=binding)
    if policy_override_name is not None:
        state.metadata["replay_policy_override"] = policy_override_name
    effective_hooks = list(hooks or ())
    if stub_tools:
        recorded_steps = trajectory.get("steps")
        if not isinstance(recorded_steps, list):
            raise ValueError("stub_tools replay requires recorded steps in trajectory.json")
        stub_set: set[str] | bool = (
            True if stub_tools is True else {str(name) for name in stub_tools}
        )
        effective_hooks.insert(0, _RecordedToolReplayHook(recorded_steps, stub_set))
    if recording_sink is not None:
        backend = recording_sink.wrap_llm(backend)
        recorder = recording_sink.trajectory_hook()
        if not any(hook is recorder for hook in effective_hooks):
            effective_hooks.append(recorder)
    return {
        "llm": backend,
        "tools": tools,
        "task": task,
        "state": state,
        "hooks": effective_hooks,
        "config": replay_config,
    }


def _checked_replay_policy(
    binding: Callable[..., Any], decisions: list[Any], override_name: str | None
) -> Callable[..., Any]:
    from looplet.assistant_turns import AssistantTurnDecision

    if override_name is not None and (
        not isinstance(override_name, str) or not override_name.strip() or len(override_name) > 128
    ):
        raise ValueError("policy_override_name must contain at most 128 nonempty characters")
    cursor = 0

    def check(decision: Any) -> AssistantTurnDecision:
        nonlocal cursor
        if not isinstance(decision, AssistantTurnDecision):
            raise TypeError("replay policy must return AssistantTurnDecision")
        if override_name is None:
            if cursor >= len(decisions):
                raise ValueError("recorded assistant decisions exhausted")
            expected = decisions[cursor]
            digest = hashlib.sha256(decision.feedback.encode("utf-8")).hexdigest()
            if not isinstance(expected, dict) or (
                expected.get("action"),
                expected.get("feedback_hash"),
            ) != (decision.action, digest):
                raise ValueError(
                    "assistant replay decision differs; supply an explicit named policy override"
                )
        cursor += 1
        return decision

    def policy(context: Any) -> Any:
        decision = binding(context)
        if inspect.isawaitable(decision):

            async def resolve() -> AssistantTurnDecision:
                return check(await decision)

            return resolve()
        return check(decision)

    return policy
