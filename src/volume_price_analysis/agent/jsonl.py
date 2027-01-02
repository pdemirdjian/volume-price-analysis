"""Helpers shared by the agent's append-only JSONL files: the ledger and the scan archive."""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def finite(value: float | None) -> float | None:
    """The value as a float, or None when it is missing or not finite (JSON has no NaN)."""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def iter_rows(path: Path, schema: int) -> Iterator[dict[str, Any]]:
    """The file's rows of one schema version, read line by line; a missing file is empty.

    Unparseable lines (a write cut short) are logged and skipped.
    """
    try:
        lines = path.open(encoding="utf-8")
    except FileNotFoundError:
        return
    with lines:
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                logger.warning("%s line %d is not valid JSON; skipped", path, number)
                continue
            if isinstance(row, dict) and row.get("schema") == schema:
                yield row


def _is_torn(path: Path) -> bool:
    """True when the file ends mid-line, as a write cut short leaves it."""
    try:
        with path.open("rb") as stream:
            if stream.seek(0, os.SEEK_END) == 0:
                return False
            stream.seek(-1, os.SEEK_END)
            return stream.read(1) != b"\n"
    except FileNotFoundError:
        return False


def append_lines(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Append one line per row, never touching existing lines; no rows, no file."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    torn = _is_torn(path)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        if torn:
            stream.write("\n")
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
