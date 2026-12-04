"""Pin the ranked scan result for a fixed synthetic universe."""

import json
import math
import os
from datetime import date
from difflib import unified_diff
from pathlib import Path

import pytest

from tests.test_backtest_contract import _frame
from volume_price_analysis.analysis import run_scan
from volume_price_analysis.data_fetcher import InMemoryDataSource

_GOLDEN = Path(__file__).parent / "golden" / "scan_scores.json"


def _matches_snapshot(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, float):
        return math.isclose(actual, expected, rel_tol=0, abs_tol=0.01)
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(
            _matches_snapshot(actual[key], expected[key]) for key in actual
        )
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(
            _matches_snapshot(item, reference)
            for item, reference in zip(actual, expected, strict=True)
        )
    return actual == expected


def test_snapshot_comparison():
    expected = {"candidates": [{"score": 1.0, "passes_gate": True}]}

    assert _matches_snapshot({"candidates": [{"score": 1.005, "passes_gate": True}]}, expected)
    assert not _matches_snapshot({"candidates": [{"score": 1.02, "passes_gate": True}]}, expected)
    assert not _matches_snapshot({"candidates": [{"score": 1.0, "passes_gate": 1}]}, expected)
    assert not _matches_snapshot({"picks": expected["candidates"]}, expected)
    assert not _matches_snapshot({"candidates": expected["candidates"][0]}, expected)
    assert not _matches_snapshot({"candidates": []}, expected)


def _round_floats(value):
    if isinstance(value, float):
        return round(value, 2) or 0.0
    if isinstance(value, dict):
        return {key: _round_floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_round_floats(item) for item in value]
    return value


async def test_scan_matches_golden_file():
    frames = {
        **{f"UP{i}": _frame(201, i, 0.5, 1.5) for i in (1, 3, 26, 44)},
        **{f"DOWN{i}": _frame(201, i, -0.25, 1.0) for i in range(5, 9)},
        **{f"CHOP{i}": _frame(201, i, 0.0, 1.5) for i in range(9, 13)},
        # Seed 29 reaches the score cutoff but falls just below the ADX cutoff.
        "ADX_BELOW": _frame(201, 29, 0.5, 1.5),
        "SPY": _frame(201, 13, 0.2, 1.2),
        "XLK": _frame(201, 14, 0.4, 1.3),
        "XLU": _frame(201, 15, -0.15, 1.0),
        "SQUEEZE": _frame(201, 16, 0.1, 2.0),
        "CLIMAX": _frame(201, 17, 0.1, 1.5),
        "SHORT": _frame(20, 18, 0.3, 1.0),
    }
    # Compress the last 35 completed sessions and spike the final completed bar's volume.
    squeeze = frames["SQUEEZE"]
    ohlc = ["Open", "High", "Low", "Close"]
    anchor = squeeze.loc[164, "Close"]
    squeeze.loc[165:199, ohlc] = anchor + (squeeze.loc[165:199, ohlc] - anchor) * 0.08
    frames["CLIMAX"].loc[199, "Volume"] *= 8

    symbols = [*frames, "FETCH_ERROR"]
    result = await run_scan(
        symbols=symbols,
        universes={"sp500": [symbol for symbol in frames if symbol not in {"SPY", "XLK", "XLU"}]},
        data_source=InMemoryDataSource(
            frames, errors={"FETCH_ERROR": ValueError("synthetic fetch failure")}
        ),
        as_of=date(2022, 10, 10),
        holding_period=14,
        # Keep all scored symbols in the ranked lists, even below the gate thresholds.
        min_score=0,
        min_adx=0,
        max_results=len(symbols),
    )

    actual = json.dumps(_round_floats(result), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if os.environ.get("UPDATE_GOLDEN") == "1":
        _GOLDEN.write_text(actual, encoding="utf-8", newline="\n")

    expected = _GOLDEN.read_text(encoding="utf-8")
    if not _matches_snapshot(result, json.loads(expected)):
        diff = "".join(
            unified_diff(
                expected.splitlines(keepends=True),
                actual.splitlines(keepends=True),
                fromfile="scan_scores.json",
                tofile="current scan",
            )
        )
        pytest.fail(f"Scan snapshot changed. If intentional, rerun with UPDATE_GOLDEN=1.\n{diff}")
