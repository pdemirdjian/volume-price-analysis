"""Helpers shared by the agent's append-only JSONL files: the ledger and the scan archive."""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# A writer holds the lock for well under a second; longer means it is stuck.
LOCK_TIMEOUT_SECONDS = 10.0
_LOCK_RETRY_SECONDS = 0.05

if sys.platform == "win32":
    import msvcrt

    # Windows locks block other handles' I/O on the range, so lock a byte no row reaches.
    _LOCK_OFFSET = 0x7FFF0000

    def _try_lock(fd: int) -> None:
        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _unlock(fd: int) -> None:
        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def exclusive_writer(path: Path) -> Iterator[None]:
    """Hold the file's writer lock across processes, creating the file if needed.

    Raises ``TimeoutError`` rather than waiting on a stuck writer.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
        while True:
            try:
                _try_lock(fd)
                break
            except BlockingIOError, PermissionError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{path} is locked by another writer") from None
                time.sleep(_LOCK_RETRY_SECONDS)
        try:
            yield
        finally:
            _unlock(fd)
    finally:
        os.close(fd)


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
