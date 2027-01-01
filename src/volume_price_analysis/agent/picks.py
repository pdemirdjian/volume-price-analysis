"""Deterministic pick block for the morning briefing (PDE-69).

The briefing audit found conviction labels drifting between briefings
("High Conviction", "High Signal Quality", nothing at all) because the model
was left to invent them. This module is the single home of the conviction
vocabulary: every pick gets exactly one of ``HIGH`` / ``MEDIUM`` / ``LOW``,
derived from the scan's own gates, and the picks are rendered as a fixed
markdown table that audits can parse without reading prose.

Conviction rule (shares its thresholds with ``analysis.run_scan``):

- ``HIGH``: the scan's high-conviction gate held — |score| >= 4, ADX >= 28 and
  HV percentile <= 50 (``analysis.passes_high_conviction_gate``). Evaluated on
  the candidate itself, not on membership in ``high_conviction_setups``: the
  scan truncates that list to five, but the summary counts every qualifier.
- ``MEDIUM``: one strong leg but not the full gate — |score| >= 4 *or* the
  composite's ``signal_quality`` is ``"high"`` (ADX > 30).
- ``LOW``: everything else that passed the scan filters.

A ``sector_conflict`` note (PDE-248: a bullish pick in the weakest sector by
20-session relative strength, or a bearish one in the strongest) is advisory
only: it adds a table flag and never changes conviction.

An ``earnings_warning`` or ``regime_conflict`` note bars HIGH: the candidate
drops to its next-best leg. :func:`build_picks` takes the regime verdict and
applies that annotation itself (PDE-150), so conviction is derived exactly
once, here, from a candidate that is already fully annotated — callers cannot
get a different answer by calling annotators in a different order.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal

from ..analysis import HIGH_CONVICTION_MIN_ABS_SCORE, passes_high_conviction_gate
from ..sectors import sector_conflict
from .regime import REGIME_DIRECTIONS, annotate_regime_conflicts

Conviction = Literal["HIGH", "MEDIUM", "LOW"]
CONVICTIONS: tuple[Conviction, ...] = ("HIGH", "MEDIUM", "LOW")

# |composite_score| at or above which a pick counts as strongly scored (the
# score leg of the high-conviction gate).
STRONG_SCORE = HIGH_CONVICTION_MIN_ABS_SCORE
STOP_ATR_MULTIPLIER = 2.0
TARGET_RISK_MULTIPLIER = 2.0

_CANDIDATE_LISTS = ("high_conviction_setups", "top_bullish", "top_bearish")

# Column order of the rendered table. Fixed on purpose: audits parse it.
PICK_TABLE_HEADER = "| Symbol | Direction | Conviction | Score | Price | Flags | Stop | Target |"
_PICK_TABLE_RULE = "|---|---|---|---|---|---|---|---|"


@dataclass(frozen=True)
class Pick:
    """One row of the pick block."""

    symbol: str
    direction: str
    conviction: Conviction
    score: float
    price: float | None = None
    regime_conflict: bool = False
    earnings_warning: str | None = None
    stop: float | None = None
    target: float | None = None
    # The deep analysis's option-chain block (PDE-247); None when not deep-analysed.
    option_market: Mapping[str, Any] | None = None
    # PDE-248: the candidate's sector, and a note when the pick fights its sector's RS rank.
    sector: str | None = None
    sector_conflict: str | None = None
    # The earnings date could not be determined. A flag only: never bars HIGH.
    earnings_unknown: bool = False


def _qualifies_high(candidate: dict, *, listed: bool) -> bool:
    """True when the candidate clears the high-conviction gate.

    ``listed`` force-qualifies a candidate the scan already put under
    ``high_conviction_setups``; otherwise the gate is re-evaluated from the
    candidate's own fields, so qualifiers beyond the scan's five-entry cap
    still count.
    """
    return listed or passes_high_conviction_gate(candidate)


def _fights_regime(candidate: dict, verdict: str | None) -> bool:
    """True when the candidate's direction opposes a known regime verdict."""
    if verdict not in REGIME_DIRECTIONS:
        return False
    score = candidate.get("composite_score")
    if score is None:
        return False
    try:
        direction = "bullish" if float(score) >= 0 else "bearish"
    except TypeError, ValueError:
        return False
    return direction != verdict


def _conviction_for(
    candidate: dict,
    *,
    high_conviction: bool = False,
    conflicted: bool = False,
    earnings_warning: str | None = None,
) -> Conviction:
    """Classify one scan candidate. Private: :func:`build_picks` is the seam.

    ``conflicted`` says the candidate fights the prevailing tape; such a
    candidate cannot read HIGH whichever way it would otherwise qualify.
    """
    if (
        not conflicted
        and not earnings_warning
        and _qualifies_high(candidate, listed=high_conviction)
    ):
        return "HIGH"
    if _score_of(candidate) >= STRONG_SCORE or candidate.get("signal_quality") == "high":
        return "MEDIUM"
    return "LOW"


def _score_of(candidate: dict) -> float:
    """Absolute composite score, or 0.0 when missing or non-numeric."""
    try:
        return abs(float(candidate.get("composite_score") or 0.0))
    except TypeError, ValueError:
        return 0.0


def _high_conviction_symbols(scan_results: Mapping[str, Any]) -> set[str]:
    return {
        c["symbol"]
        for c in scan_results.get("high_conviction_setups") or []
        if isinstance(c, dict) and c.get("symbol")
    }


def build_picks(
    scan_results: Mapping[str, Any],
    deep_analyses: Iterable[Mapping[str, Any]] = (),
    *,
    regime: dict | None = None,
    unknown_earnings: Collection[str] = (),
) -> list[Pick]:
    """Collect every scan candidate once, in briefing priority order.

    Order matches ``_get_top_symbols``: high-conviction setups first, then the
    bullish list, then the bearish list. A deep analysis for a symbol supplies
    its score and any earnings warning attached to it. Entry uses the scan
    price so it shares the ATR bar; deep price is a display-only fallback.

    ``regime`` is the verdict from :func:`regime.compute_market_regime`. When
    given, regime-conflict annotation runs here (PDE-150) rather than in the
    caller, so conviction is derived from a fully annotated candidate on one
    call path and no caller-side ordering is load-bearing. Annotation is
    idempotent, so passing an already-annotated ``scan_results`` is safe.

    ``unknown_earnings`` names the symbols whose earnings date could not be
    determined; their picks are flagged, with conviction unchanged.
    """
    if regime is not None:
        scan_results = annotate_regime_conflicts(scan_results, regime)
    verdict = regime.get("regime") if regime else None
    deep_by_symbol = {
        a["symbol"]: a for a in deep_analyses if isinstance(a, dict) and a.get("symbol")
    }
    high = _high_conviction_symbols(scan_results)
    summary = scan_results.get("summary")
    strength = (summary.get("sector_strength") if isinstance(summary, dict) else None) or []
    picks: list[Pick] = []
    seen: set[str] = set()
    for key in _CANDIDATE_LISTS:
        for candidate in scan_results.get(key) or []:
            if not isinstance(candidate, dict):
                continue
            symbol = candidate.get("symbol")
            if not symbol or symbol in seen:
                continue
            seen.add(symbol)
            deep = deep_by_symbol.get(symbol, {})
            composite = deep.get("composite_signal")
            deep_score = composite.get("score") if isinstance(composite, dict) else None
            raw_score = candidate.get("composite_score") if deep_score is None else deep_score
            try:
                score = float(raw_score or 0.0)
            except TypeError, ValueError:
                score = 0.0
            price = candidate.get("latest_price", deep.get("latest_price"))
            stop, target = _exit_levels(candidate.get("latest_price"), candidate.get("atr"), score)
            # `annotate_regime_conflicts` only reaches the scan's five-entry
            # `high_conviction_setups` list, but the gate is re-evaluated here
            # uncapped -- so a sixth-or-later qualifier fighting the tape is
            # flagged here too, rather than slipping through as HIGH.
            conflicted = bool(candidate.get("regime_conflict")) or (
                _qualifies_high(candidate, listed=symbol in high)
                and _fights_regime(candidate, verdict)
            )
            earnings_warning = deep.get("earnings_warning") or candidate.get("earnings_warning")
            option_market = deep.get("option_market")
            sector = candidate.get("sector")
            # Judged on the pick's own direction (the deep score may override the scan's).
            sector_note = sector_conflict({**candidate, "composite_score": score}, strength)
            picks.append(
                Pick(
                    symbol=symbol,
                    direction="bullish" if score >= 0 else "bearish",
                    conviction=_conviction_for(
                        candidate,
                        high_conviction=symbol in high,
                        conflicted=conflicted,
                        earnings_warning=earnings_warning,
                    ),
                    score=round(score, 2),
                    price=None if price is None else float(price),
                    regime_conflict=conflicted,
                    earnings_warning=earnings_warning,
                    stop=stop,
                    target=target,
                    option_market=option_market if isinstance(option_market, dict) else None,
                    sector=sector if isinstance(sector, str) else None,
                    sector_conflict=sector_note,
                    earnings_unknown=symbol in unknown_earnings,
                )
            )
    return picks


def _exit_levels(
    price: float | None, atr: float | None, score: float
) -> tuple[float | None, float | None]:
    """Use the scan's ATR for a structural stop and a two-to-one target."""
    if price is None or atr is None:
        return None, None
    try:
        entry = float(price)
        volatility = float(atr)
    except TypeError, ValueError:
        return None, None
    if not isfinite(entry) or not isfinite(volatility) or volatility <= 0:
        return None, None
    distance = STOP_ATR_MULTIPLIER * volatility
    direction = 1 if score >= 0 else -1
    stop = entry - direction * distance
    target = entry + direction * TARGET_RISK_MULTIPLIER * distance
    if not isfinite(stop) or not isfinite(target):
        return None, None
    return stop, target


def _flags(pick: Pick) -> str:
    flags = []
    if pick.regime_conflict:
        flags.append("counter-regime")
    if pick.earnings_warning:
        flags.append(pick.earnings_warning)
    if pick.earnings_unknown:
        flags.append("earnings unknown")
    if pick.sector_conflict:
        flags.append("counter-sector")
    market = pick.option_market or {}
    if market.get("available") and market.get("liquid") is False:
        flags.append("illiquid options")
    return "; ".join(flags) or "—"


def render_picks_table(picks: Iterable[Pick]) -> str:
    """Render the pick block as a fixed-column markdown table.

    Always emits the header so a briefing with no picks still carries the
    block (audits can then distinguish "no picks" from "block missing").
    """
    rows = [PICK_TABLE_HEADER, _PICK_TABLE_RULE]
    for p in picks:
        price = "—" if p.price is None else f"{p.price:.2f}"
        stop = "—" if p.stop is None else f"{p.stop:.2f}"
        target = "—" if p.target is None else f"{p.target:.2f}"
        rows.append(
            f"| {p.symbol} | {p.direction} | {p.conviction} | {p.score:+.2f} | {price} "
            f"| {_flags(p)} | {stop} | {target} |"
        )
    if len(rows) == 2:
        rows.append("| — | — | — | — | — | no candidates passed the scan filters | — | — |")
    return "\n".join(rows)


def _pct(value: Any, *, scale: float = 1.0, digits: int = 1) -> str:
    try:
        number = float(value) * scale
    except TypeError, ValueError:
        return "—"
    return f"{number:.{digits}f}%" if isfinite(number) else "—"


def _or_dash(value: Any) -> str:
    return "—" if value is None else str(value)


def _options_line(pick: Pick, market: Mapping[str, Any]) -> str:
    if not market.get("available"):
        return f"- {pick.symbol}: option data unavailable ({market.get('reason') or 'unknown'})"
    ratio = market.get("iv_hv20_ratio")
    iv_hv = "—" if ratio is None else f"{float(ratio):.2f} ({market.get('iv_vs_hv')})"
    move = f"±{_pct(market.get('expected_move_pct'), digits=2)}"
    if pick.stop is not None and pick.price:
        move += f" vs stop {_pct(abs(pick.price - pick.stop) / pick.price, scale=100, digits=2)}"
    parts = [
        f"{market.get('expiry')} ({market.get('days_to_expiry')} DTE)",
        f"ATM IV {_pct(market.get('atm_iv'), scale=100)}",
        f"IV/HV20 {iv_hv}",
        f"implied move {move}",
        f"ATM OI {_or_dash(market.get('atm_open_interest'))}",
        f"spread {_pct(market.get('atm_spread_pct'))}",
    ]
    flags = market.get("liquidity_flags") or []
    if flags:
        parts.append("⚠️ " + "; ".join(flags))
    return f"- {pick.symbol}: " + " · ".join(parts)


def render_options_footnote(picks: Iterable[Pick]) -> str:
    """Render the option-market footnote for deep-analysed picks (PDE-247).

    One line per pick carrying an ``option_market`` block: real ATM IV, IV/HV20,
    the straddle's implied move against the pick's stop distance, and
    liquidity. Returns "" when no pick has a block, so the table stands alone.
    """
    lines = [_options_line(p, p.option_market) for p in picks if p.option_market is not None]
    if not lines:
        return ""
    return "Options (ATM, expiry nearest the holding period):\n\n" + "\n".join(lines)
