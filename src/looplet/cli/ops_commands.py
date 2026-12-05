"""``looplet ps`` and ``looplet strace`` live run inspection CLIs.

Kernel-level observability over ``.looplet/runs`` (both ``FileRunStore``
directories and default ``ProvenanceSink`` trace trees) without requiring
a hosted control plane.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from looplet.cli import _bold, _dim, _green, _red, _yellow


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _discover_runs(root: Path) -> list[dict[str, Any]]:
    """Collect run summaries from FileRunStore and default harness run directories."""
    if not root.is_dir() or root.is_symlink():
        return []
    by_id: dict[str, dict[str, Any]] = {}
    for entry in root.iterdir():
        if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("."):
            continue
        run_json = _safe_read_json(entry / "run.json")
        if run_json is not None:
            run_id = str(run_json.get("run_id") or entry.name)
            raw_result = run_json.get("result")
            result: dict[str, Any] = raw_result if isinstance(raw_result, dict) else {}
            raw_steps = result.get("steps")
            if isinstance(raw_steps, list):
                step_count = len(raw_steps)
            else:
                step_count = 0
                ev_file = entry / "events.jsonl"
                if ev_file.is_file() and not ev_file.is_symlink():
                    try:
                        for raw_line in ev_file.read_text(encoding="utf-8").splitlines():
                            stripped = raw_line.strip()
                            if not stripped:
                                continue
                            ev = json.loads(stripped)
                            if isinstance(ev, dict) and ev.get("kind") in {
                                "post_tool_use",
                                "post_tool_failure",
                            }:
                                step_count += 1
                    except (OSError, json.JSONDecodeError):
                        pass
            by_id[run_id] = {
                "run_id": run_id,
                "status": str(run_json.get("status") or "unknown"),
                "steps": step_count,
                "termination_reason": result.get("termination_reason") or "-",
                "updated_at": float(run_json.get("updated_at") or entry.stat().st_mtime),
                "path": str(entry),
                "source": "run_store",
            }
            continue

        # Default harness layout: <root>/<uuid>/traces/<trace_uuid>/{trajectory.json, trace.jsonl}
        traces_dir = entry / "traces"
        trace_dirs: list[Path] = []
        if traces_dir.is_dir() and not traces_dir.is_symlink():
            trace_dirs.extend(d for d in traces_dir.iterdir() if d.is_dir() and not d.is_symlink())
        elif (entry / "trajectory.json").is_file() or (entry / "trace.jsonl").is_file():
            trace_dirs.append(entry)

        for tdir in trace_dirs:
            traj = _safe_read_json(tdir / "trajectory.json")
            if traj is not None:
                run_id = str(traj.get("run_id") or entry.name)
                term = traj.get("termination_reason") or "running"
                status = (
                    "completed"
                    if term == "done"
                    else ("running" if term == "running" else "stopped")
                )
                raw_steps_list = traj.get("steps")
                steps_list: list[Any] = raw_steps_list if isinstance(raw_steps_list, list) else []
                raw_step_count = traj.get("step_count")
                traj_steps = (
                    raw_step_count
                    if isinstance(raw_step_count, int) and not isinstance(raw_step_count, bool)
                    else len(steps_list)
                )
                by_id[run_id] = {
                    "run_id": run_id,
                    "status": status,
                    "steps": traj_steps,
                    "termination_reason": term,
                    "updated_at": float((tdir / "trajectory.json").stat().st_mtime),
                    "path": str(tdir),
                    "source": "trace",
                }
            elif (tdir / "trace.jsonl").is_file():
                tfile = tdir / "trace.jsonl"
                last_ev: dict[str, Any] | None = None
                step_nums: set[int] = set()
                try:
                    for raw in tfile.read_text(encoding="utf-8").splitlines():
                        raw = raw.strip()
                        if not raw:
                            continue
                        ev = json.loads(raw)
                        if isinstance(ev, dict):
                            last_ev = ev
                            ev_payload = ev.get("payload")
                            if isinstance(ev_payload, dict) and isinstance(
                                ev_payload.get("step"), int
                            ):
                                step_nums.add(ev_payload["step"])
                except (OSError, json.JSONDecodeError):
                    pass
                run_id = entry.name
                term = "-"
                status = "running"
                if last_ev is not None:
                    ev_kind = str(last_ev.get("kind") or last_ev.get("event") or "")
                    raw_ev_payload = last_ev.get("payload")
                    ev_payload_dict: dict[str, Any] = (
                        raw_ev_payload if isinstance(raw_ev_payload, dict) else {}
                    )
                    if ev_kind in {"stop", "run_stop", "run_end", "trajectory_end"}:
                        term = str(ev_payload_dict.get("termination_reason") or "stopped")
                        status = "completed" if term == "done" else "stopped"
                by_id[run_id] = {
                    "run_id": run_id,
                    "status": status,
                    "steps": len(step_nums),
                    "termination_reason": term,
                    "updated_at": float(tfile.stat().st_mtime),
                    "path": str(tdir),
                    "source": "trace_stream",
                }

    return sorted(by_id.values(), key=lambda r: (-r["updated_at"], r["run_id"]))


def _cmd_ps(args: argparse.Namespace) -> int:
    root = Path(args.root)
    runs = _discover_runs(root)
    if args.status:
        wanted = args.status.strip().lower()
        runs = [r for r in runs if str(r["status"]).lower() == wanted]
    if args.limit is not None and args.limit >= 0:
        runs = runs[: args.limit]
    if args.json:
        print(json.dumps({"root": str(root), "runs": runs}, indent=2))
        return 0
    if not runs:
        print(_dim(f"No runs found under {root}"))
        return 0
    print(_bold(f"{'RUN_ID':<16} {'STATUS':<12} {'STEPS':>5}  {'REASON':<22} {'UPDATED':<20} PATH"))
    for r in runs:
        status = str(r["status"])
        if status == "completed":
            status_col = _green(f"{status:<12}")
        elif status in {"failed", "cancelled"}:
            status_col = _red(f"{status:<12}")
        elif status == "running":
            status_col = _yellow(f"{status:<12}")
        else:
            status_col = f"{status:<12}"
        ts = datetime.fromtimestamp(r["updated_at"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        print(
            f"{str(r['run_id'])[:16]:<16} {status_col} {int(r['steps']):>5}  "
            f"{str(r['termination_reason'])[:22]:<22} {ts:<20} {r['path']}"
        )
    return 0


def _resolve_event_stream(target: str, root: Path) -> Path | None:
    cand = Path(target)
    if cand.is_file() and not cand.is_symlink():
        return cand
    search_dirs: list[Path] = []
    if cand.is_dir() and not cand.is_symlink():
        search_dirs.append(cand)
    by_id = root / Path(target).name
    if by_id.is_dir() and not by_id.is_symlink():
        search_dirs.append(by_id)
    for d in search_dirs:
        for name in ("trace.jsonl", "events.jsonl"):
            p = d / name
            if p.is_file() and not p.is_symlink():
                return p
        traces_dir = d / "traces"
        if traces_dir.is_dir() and not traces_dir.is_symlink():
            for sub in sorted(traces_dir.iterdir()):
                p = sub / "trace.jsonl"
                if p.is_file() and not p.is_symlink():
                    return p
    return None


def _format_event_line(idx: int, record: dict[str, Any], *, t0: float | None) -> str:
    kind = str(record.get("kind") or record.get("event") or "event")
    ts = record.get("timestamp")
    dt = ""
    if isinstance(ts, (int, float)) and t0 is not None:
        dt = f"+{max(0.0, float(ts) - t0):7.3f}s"
    elif isinstance(record.get("seq"), int):
        dt = f"seq={record['seq']:<4}"
    raw_payload = record.get("payload")
    payload: dict[str, Any] = raw_payload if isinstance(raw_payload, dict) else record
    details: list[str] = []
    for key in ("step", "step_num", "tool", "termination_reason", "status", "attempt_id"):
        val = payload.get(key)
        if val is not None:
            details.append(f"{key}={val}")
    decision = payload.get("decision")
    tool_call = payload.get("tool_call")
    err = payload.get("error")
    if isinstance(decision, dict):
        details.append(f"decision={json.dumps(decision, separators=(',', ':'))}")
    elif isinstance(tool_call, dict):
        details.append(
            f"tool={tool_call.get('tool')} args={json.dumps(tool_call.get('args', {}))[:120]}"
        )
    elif err:
        details.append(f"error={str(err)[:120]}")
    suffix = "  " + " ".join(details) if details else ""
    return f"[{idx:04d}] {dt:<10} {kind:<22}{suffix}"


def _cmd_strace(args: argparse.Namespace) -> int:
    if not math.isfinite(args.poll_interval) or args.poll_interval <= 0:
        print("error: --poll-interval must be finite and greater than zero", file=sys.stderr)
        return 2
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout < 0):
        print("error: --timeout must be finite and nonnegative", file=sys.stderr)
        return 2
    if args.max_events is not None and args.max_events < 0:
        print("error: --max-events must be nonnegative", file=sys.stderr)
        return 2
    stream_path = _resolve_event_stream(args.target, Path(args.root))
    if stream_path is None:
        print(f"error: no trace.jsonl or events.jsonl found for {args.target!r}", file=sys.stderr)
        return 1
    if args.max_events == 0:
        return 0

    idx = 0
    t0: float | None = None
    offset = 0
    terminal_seen = False

    def _drain() -> bool:
        nonlocal idx, t0, offset, terminal_seen
        try:
            with stream_path.open("r", encoding="utf-8") as fh:
                fh.seek(offset)
                while True:
                    line = fh.readline()
                    if not line:
                        break
                    offset = fh.tell()
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        rec = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    idx += 1
                    ts = rec.get("timestamp")
                    if t0 is None and isinstance(ts, (int, float)):
                        t0 = float(ts)
                    if args.json:
                        print(json.dumps(rec))
                    else:
                        print(_format_event_line(idx, rec, t0=t0))
                    sys.stdout.flush()
                    kind = str(rec.get("kind") or rec.get("event") or "")
                    if kind in {"stop", "run_stop", "run_end", "trajectory_end"}:
                        terminal_seen = True
                    if args.max_events is not None and idx >= args.max_events:
                        return False
        except OSError:
            return False
        return True

    keep_going = _drain()
    if args.follow and keep_going and not terminal_seen:
        deadline = time.monotonic() + float(args.timeout) if args.timeout is not None else None
        try:
            while not terminal_seen:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                time.sleep(float(args.poll_interval))
                if not _drain():
                    break
        except KeyboardInterrupt:
            pass
    return 0


def add_subparsers(sub: Any) -> None:
    """Register ``ps`` and ``strace`` inspection commands."""
    ps = sub.add_parser(
        "ps",
        help="List active and recent runs under a local .looplet/runs directory",
    )
    ps.add_argument(
        "--root",
        type=Path,
        default=Path(".looplet/runs"),
        help="Run root directory (default: .looplet/runs)",
    )
    ps.add_argument("--status", default=None, help="Filter by status (running, completed, stopped)")
    ps.add_argument("--limit", type=int, default=25, help="Maximum rows to display")
    ps.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    ps.set_defaults(_handler=_cmd_ps)

    strace = sub.add_parser(
        "strace",
        help="Inspect or live-tail events for a run ID, trace directory, or JSONL stream",
    )
    strace.add_argument("target", help="Run ID, run directory, trace directory, or JSONL path")
    strace.add_argument(
        "--root",
        type=Path,
        default=Path(".looplet/runs"),
        help="Run root directory when resolving by run ID (default: .looplet/runs)",
    )
    strace.add_argument("--follow", "-f", action="store_true", help="Tail live events until stop")
    strace.add_argument(
        "--poll-interval",
        type=float,
        default=0.1,
        help="Poll interval in seconds when --follow is set",
    )
    strace.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Optional max follow duration in seconds",
    )
    strace.add_argument("--max-events", type=int, default=None, help="Stop after N events")
    strace.add_argument("--json", action="store_true", help="Emit one JSON event per line")
    strace.set_defaults(_handler=_cmd_strace)
