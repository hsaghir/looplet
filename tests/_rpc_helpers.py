"""Shared JSONL RPC stream parsing helpers for RPC test suites."""

from __future__ import annotations

import io
import json


def parse_rpc_events(out: io.StringIO) -> list[dict]:
    """Read and parse all newline-delimited JSON frames from an RPC output buffer."""
    out.seek(0)
    return [json.loads(line) for line in out.read().splitlines() if line.strip()]
