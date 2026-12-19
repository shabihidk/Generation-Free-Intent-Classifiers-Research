"""Shared deterministic text normalization and I/O utilities for Phase 2."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

_PUNCT_STRIP_RE = re.compile(r"[^\w\s]|_")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Canonical normalization: lowercase, strip punctuation, collapse whitespace."""
    cleaned = _PUNCT_STRIP_RE.sub("", text.lower())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_text_space(text: str) -> str:
    """Secondary normalization: lowercase, replace punctuation with space, collapse whitespace."""
    cleaned = _PUNCT_STRIP_RE.sub(" ", text.lower())
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write rows deterministically as UTF-8 LF-terminated JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()
