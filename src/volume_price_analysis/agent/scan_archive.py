"""The scan archive: every symbol's scan score per briefing date (PET-35).

The ledger records only delivered picks, which are few and already filtered, so
it cannot show whether a higher composite score leads to better forward returns.
This JSONL file at ``SCAN_ARCHIVE_PATH`` keeps every scored symbol, filter
rejects included (the format is documented in ``CONTEXT.md`` under "scan
archive"). ``calibration_report`` grades it by score decile.
"""

from __future__ import annotations

import functools
import logging
import math
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from ..analysis import SymbolOutcome
from ..data_fetcher import DataSource
from ..sessions import is_trading_day
from .jsonl import append_lines, exclusive_writer, finite, iter_rows
from .ledger import (
    ENTRY_LOOKBACK_DAYS,
    FIXED_HORIZONS,
    MAX_CONCURRENT_FETCHES,
    entry_price,
    grade_pick,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
# Keeps the ledger, which reads a row without a kind as a pick, from taking one for a pick.
ROW_KIND = "scan"

Row = dict[str, Any]
# One graded score: the composite score and its signed return per elapsed horizon.
Graded = tuple[float, dict[int, float]]

_CALIBRATION_HEADER = (
    f"| Decile | Score range | {' | '.join(f'{horizon}d' for horizon in FIXED_HORIZONS)} |"
)
_CALIBRATION_RULE = "|---" * (2 + len(FIXED_HORIZONS)) + "|"
_CALIBRATION_NOTE = (
    "Cells are hit rate / mean signed_return (n): signed_return is positive when the score's "
    "direction was right, and a hit is a positive one."
)


def archive_rows(
    outcomes: Iterable[SymbolOutcome], *, briefing_date: date, holding_period: int
) -> list[Row]:
    """One archive row per scan outcome, in scan order."""
    rows: list[Row] = []
    for outcome in outcomes:
        row: Row = {
            "schema": SCHEMA_VERSION,
            "kind": ROW_KIND,
            "briefing_date": briefing_date.isoformat(),
            "symbol": outcome.symbol,
            "status": outcome.status,
        }
        if outcome.status == "scored":
            score = finite(outcome.composite_score)
            # The split run_scan makes between top_bullish and top_bearish.
            bullish = outcome.composite_score is not None and outcome.composite_score >= 0
            row |= {
                "composite_score": score,
                "adx": finite(outcome.adx),
                "hv_percentile": finite(outcome.hv_percentile),
                "signal_quality": outcome.signal_quality,
                "direction": "bullish" if bullish else "bearish",
                "price": finite(outcome.price),
                "holding_period": holding_period,
                "passed_filters": outcome.passed_filters,
            }
        rows.append(row)
    return rows


def _key(row: Row) -> tuple[Any, ...]:
    return row.get("briefing_date"), row.get("symbol"), row.get("status")


def append_scan_rows(path: Path, rows: Sequence[Row], *, ledger_path: Path | None = None) -> int:
    """Append the rows the archive does not already hold; return how many were written.

    Idempotent on (briefing date, symbol, status), so a symbol that errored and
    then scored on a re-run gets both rows. Only the keys of the dates being
    written are held in memory. The read and the append happen under one writer
    lock, so overlapping runs cannot both add a row.

    Raises ``ValueError``, writing no rows, when ``path`` is the ledger's file.
    """
    if not rows:
        return 0
    dates = {row["briefing_date"] for row in rows}
    with exclusive_writer(path):
        # The lock has created ``path``, so this also catches aliases of a new file.
        if ledger_path is not None and ledger_path.exists() and path.samefile(ledger_path):
            raise ValueError(f"SCAN_ARCHIVE_PATH and LEDGER_PATH are the same file: {path}")
        seen = {
            _key(row)
            for row in iter_rows(path, SCHEMA_VERSION)
            if row.get("briefing_date") in dates
        }
        fresh = []
        for row in rows:
            if _key(row) not in seen:
                seen.add(_key(row))
                fresh.append(row)
        append_lines(path, fresh)
    return len(fresh)


def _sessions_before(start: date, end: date, *, limit: int) -> int:
    """NYSE sessions in [start, end), counting no further than ``limit``."""
    sessions, day = 0, start
    while day < end and sessions < limit:
        sessions += is_trading_day(day)
        day += timedelta(days=1)
    return sessions


def _due_rows(path: Path, as_of: date) -> dict[str, dict[str, tuple[Row, tuple[int, ...]]]]:
    """symbol -> briefing date -> (scored row, horizons elapsed on the NYSE calendar)."""

    @functools.cache
    def elapsed(briefing_date: str) -> tuple[int, ...]:
        start = date.fromisoformat(briefing_date)
        sessions = _sessions_before(start, as_of, limit=max(FIXED_HORIZONS))
        return tuple(horizon for horizon in FIXED_HORIZONS if horizon <= sessions)

    due: dict[str, dict[str, tuple[Row, tuple[int, ...]]]] = {}
    for row in iter_rows(path, SCHEMA_VERSION):
        score = row.get("composite_score")
        if row.get("kind") != ROW_KIND or row.get("status") != "scored":
            continue
        if not isinstance(score, (int, float)):
            continue
        if not math.isfinite(score) or entry_price(row) is None:
            continue
        try:
            briefing_date, symbol = row["briefing_date"], row["symbol"]
            horizons = elapsed(briefing_date)
        except KeyError, TypeError, ValueError:
            continue
        if horizons:
            due.setdefault(symbol, {}).setdefault(briefing_date, (row, horizons))
    return due


def _grade_archive(path: Path, source: DataSource, *, as_of: date) -> list[Graded]:
    """Grade the archive's elapsed scored rows, one fetch per symbol. Writes nothing."""
    due = _due_rows(path, as_of)

    def grade_symbol(symbol: str) -> list[Graded]:
        try:
            start = date.fromisoformat(min(due[symbol])) - timedelta(days=ENTRY_LOOKBACK_DAYS)
            data = source.fetch(symbol, start=start.isoformat(), end=as_of.isoformat())
            graded = []
            for row, horizons in due[symbol].values():
                grades = grade_pick(row, data, as_of=as_of, horizons=horizons)
                if grades:
                    returns = {grade["horizon"]: grade["signed_return"] for grade in grades}
                    graded.append((float(row["composite_score"]), returns))
            return graded
        except Exception:
            logger.warning("Calibration grading failed for %s", symbol, exc_info=True)
            return []

    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_FETCHES) as pool:
        return [graded for batch in pool.map(grade_symbol, sorted(due)) for graded in batch]


def _by_decile(graded: Sequence[Graded]) -> dict[int, list[Graded]]:
    """Group by the decile of the signed score, 1 the most bearish, 10 the most bullish.

    Equal scores share the decile of their middle rank, so ties never split and
    some deciles may be empty.
    """
    ordered = sorted(score for score, _ in graded)
    groups: dict[int, list[Graded]] = {}
    for entry in graded:
        # Integer form of floor(10 * (first rank + last rank + 1) / 2 / count).
        ranks = bisect_left(ordered, entry[0]) + bisect_right(ordered, entry[0])
        groups.setdefault(10 * ranks // (2 * len(ordered)) + 1, []).append(entry)
    return dict(sorted(groups.items()))


def _cell(returns: Sequence[float]) -> str:
    if not returns:
        return "—"
    hit_rate = sum(r > 0 for r in returns) / len(returns)
    return f"{hit_rate:.0%} / {sum(returns) / len(returns):+.2%} (n={len(returns)})"


def calibration_report(path: Path, source: DataSource, *, as_of: date) -> str:
    """Hit rate and mean signed return per score decile at each fixed horizon.

    The deciles are cut once over every row that has at least one grade, so all
    horizons use the same groups. Returns a short message instead of a table
    when there is nothing to grade.
    """
    if not path.exists():
        return f"No scan archive at {path} yet."
    graded = _grade_archive(path, source, as_of=as_of)
    if not graded:
        horizons = " or ".join(f"{horizon}-session" for horizon in FIXED_HORIZONS)
        return (
            f"Nothing to calibrate yet: no archived score could be graded at a {horizons} horizon."
        )
    lines = [_CALIBRATION_HEADER, _CALIBRATION_RULE]
    for decile, entries in _by_decile(graded).items():
        scores = [score for score, _ in entries]
        cells = [
            _cell([returns[horizon] for _, returns in entries if horizon in returns])
            for horizon in FIXED_HORIZONS
        ]
        lines.append(
            f"| {decile} | {min(scores):+.2f} to {max(scores):+.2f} | {' | '.join(cells)} |"
        )
    return "\n".join([*lines, "", _CALIBRATION_NOTE])
