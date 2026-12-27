"""Canonical SHA-256 cartridge identity digest (SPEC.md 'Cartridge identity')."""

from __future__ import annotations

import hashlib
from pathlib import Path

_HASH_EXCLUDED_DIRS = frozenset(
    {"__pycache__", ".git", ".venv", "seed", ".pytest_cache", ".mypy_cache"}
)
_HASH_EXCLUDED_SUFFIXES = frozenset({".pyc", ".pyo"})


def _iter_hashable_files(root: Path) -> list[tuple[str, Path]]:
    """Yield ``(posix_relative_path, absolute_path)`` for content-bearing files."""
    out: list[tuple[str, Path]] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in _HASH_EXCLUDED_DIRS for part in rel.parts):
            continue
        if path.suffix in _HASH_EXCLUDED_SUFFIXES:
            continue
        out.append((rel.as_posix(), path))
    out.sort(key=lambda pair: pair[0])
    return out


def cartridge_hash(root: Path) -> tuple[str, list[tuple[str, str]]]:
    """Return ``(digest_hex, [(relpath, file_sha256), ...])`` for a cartridge."""
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory")
    per_file: list[tuple[str, str]] = []
    overall = hashlib.sha256()
    for rel, abs_path in _iter_hashable_files(root):
        h = hashlib.sha256()
        with abs_path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        digest = h.hexdigest()
        per_file.append((rel, digest))
        overall.update(rel.encode("utf-8"))
        overall.update(b"\0")
        overall.update(digest.encode("ascii"))
        overall.update(b"\n")
    return overall.hexdigest(), per_file
