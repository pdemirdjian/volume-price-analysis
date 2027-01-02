"""Reusable analysis functions for scanning and options analysis.

This module extracts the core analysis logic from server.py so it can be
used by both the MCP server and the morning agent without duplication.
"""

import asyncio
import functools
import logging
import re
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal, cast

import pandas as pd
from curl_cffi.requests.exceptions import ConnectionError as CurlConnectionError
from curl_cffi.requests.exceptions import Timeout as CurlTimeout
from pytickersymbols import PyTickerSymbols
from yfinance.exceptions import YFRateLimitError

from . import interpretation as labels
from .breadth import BREADTH_UNIVERSE, BreadthObservation, observe_breadth, summarize_breadth
from .data_fetcher import DEFAULT_TIMEOUT, DataSource, get_default_data_source
from .indicator_suite import adaptive_periods, build_snapshot
from .indicators import (
    TREND_LOOKBACK,
    analyze_volume_trends,
    calculate_atr,
    calculate_bollinger_bands,
    calculate_chaikin_money_flow,
    calculate_composite_score,
    calculate_enhanced_volume_profile,
    calculate_expected_move,
    calculate_historical_volatility,
    calculate_iv_percentile,
    calculate_mfi,
    calculate_price_roc,
    calculate_relative_volume,
    calculate_vpt,
    calculate_vwma,
    classify_vpa_bars,
    composite_adx_period,
    detect_bollinger_squeeze,
    detect_volume_breakout,
    trend_verdict,
)
from .interpretation import (
    CMF_CONDITION_BANDS,
    CMF_EXTREME_BANDS,
    CMF_SIGNAL_BANDS,
    MFI_CONDITION_BANDS,
    MFI_OPTIONS_SIGNAL_BANDS,
    SQUEEZE_WINDOW,
    threshold_verdict,
)
from .option_market import OptionChain
from .payloads import (
    BollingerSnapshot,
    CompositeScore,
    ComprehensiveAnalysis,
    Headline,
    OptionsAnalysis,
    ScanCandidate,
    ScanResult,
)
from .redaction import redact_error_message
from .retry import retry_call
from .sectors import SECTOR_OVERRIDES, sector_from_industries, sector_relative_strength

logger = logging.getLogger(__name__)

# Concurrency limit for parallel scanning
MAX_CONCURRENT_SCANS = 10

# Shared across event loops: bound worker threads as well as fetches, including backoff.
_SCAN_EXECUTOR = ThreadPoolExecutor(
    max_workers=MAX_CONCURRENT_SCANS, thread_name_prefix="symbol-scan"
)

# Minimum bars of history required to analyze a symbol in a scan.
MIN_SCAN_HISTORY = 30

# Fixed lookback for structural stops carried by scan candidates.
STOP_ATR_PERIOD = 14


class InsufficientDataError(Exception):
    """Raised when a symbol has too little history to analyze.

    This is a *skip* signal, not a failure: the symbol is excluded from the scan
    and counted separately from genuine fetch/calculation errors so the scan's
    diagnostics stay honest about coverage gaps.
    """


def _build_sp500_members() -> dict[str, str | None]:
    """Map each S&P 500 symbol to its sector, from pytickersymbols (bundled data, no network).

    The sector comes from the payload's ``industries`` list
    (``sectors.sector_from_industries``) unless ``sectors.SECTOR_OVERRIDES``
    names the symbol; None when it names no sector. The
    fallback symbols carry no sector.
    """
    try:
        pts = PyTickerSymbols()
        members: dict[str, str | None] = {}
        for stock in pts.get_stocks_by_index("S&P 500"):
            # Prefer the USD-denominated Yahoo symbol (US exchange)
            yahoo_sym = None
            for sym_info in stock.get("symbols", []):
                if sym_info.get("yahoo") and sym_info.get("currency") == "USD":
                    yahoo_sym = sym_info["yahoo"]
                    break
            # Fallback to first available Yahoo symbol
            if not yahoo_sym:
                for sym_info in stock.get("symbols", []):
                    if sym_info.get("yahoo"):
                        yahoo_sym = sym_info["yahoo"]
                        break
            if yahoo_sym:
                members.setdefault(
                    yahoo_sym,
                    SECTOR_OVERRIDES.get(yahoo_sym)
                    or sector_from_industries(stock.get("industries")),
                )
        return members
    except Exception:
        logger.warning(
            "Failed to load S&P 500 symbols from pytickersymbols, using fallback symbols",
            exc_info=True,
        )
        return dict.fromkeys(["AAPL", "AMZN", "GOOGL", "META", "MSFT", "NVDA", "TSLA"])


def _build_sp500_symbols() -> list[str]:
    """Build the S&P 500 symbol list (see ``_build_sp500_members``)."""
    return sorted(_build_sp500_members())


_ETF_LIST: list[str] = [
    "SPY",
    "QQQ",
    "IWM",
    "DIA",
    "EEM",
    "VTI",
    "VOO",
    "VEA",
    "VWO",
    "GLD",
    "SLV",
    "USO",
    "XLF",
    "XLE",
    "XLK",
    "XLV",
    "XLI",
    "XLP",
    "XLY",
    "XLB",
    "XLU",
    "XLRE",
    "XLC",
    "VNQ",
    "HYG",
    "LQD",
    "TLT",
    "IEF",
    "SHY",
    "BND",
    "ARKK",
    "ARKG",
    "ARKW",
    "ARKF",
    "ARKQ",
    "SMH",
    "SOXX",
    "IBB",
    "XBI",
    "KRE",
    "TQQQ",
    "SQQQ",
    "KWEB",
    "FXI",
    "CIBR",
    "TAN",
    "PAVE",
    "SCHD",
    "VIG",
    "UVXY",
]


@functools.lru_cache(maxsize=1)
def _cached_universes() -> dict[str, list[str]]:
    """Build the symbol universes once, on first use."""
    sp500 = _build_sp500_symbols()
    return {
        "sp500": sp500,
        "etfs": list(_ETF_LIST),
        "full_market": sorted(set(sp500 + _ETF_LIST)),
    }


@functools.lru_cache(maxsize=1)
def _cached_sectors() -> dict[str, str | None]:
    """Build the sp500 symbol -> sector map once, on first use."""
    return _build_sp500_members()


def get_symbol_sector(symbol: str) -> str | None:
    """The sp500 member's sector (PDE-248); None for ETFs and other non-members."""
    return _cached_sectors().get(symbol)


def clear_universe_cache() -> None:
    """Rebuild universes on next access from installed pytickersymbols data.

    Picks up changes to the package's loaded constituent data without a process
    restart. The data is static and imported into memory: this does not fetch live
    constituents or reload package files updated on disk.
    """
    _cached_universes.cache_clear()
    _cached_sectors.cache_clear()


def get_universes() -> dict[str, list[str]]:
    """Return the pre-built symbol universes for scanning.

    Built lazily on first call (PyTickerSymbols parsing is not free) and cached
    until ``clear_universe_cache()`` is called, so importing stays cheap. Callers get a
    shallow copy of the mapping; ``run_scan`` accepts a ``universes`` override so
    tests never have to mutate module state.
    """
    return dict(_cached_universes())


def __getattr__(name: str) -> Any:
    """Provide the legacy module-level ``UNIVERSES`` name, built lazily.

    The attribute is a read-only snapshot: each access returns a fresh copy, so
    mutating ``analysis.UNIVERSES`` does not affect ``run_scan``. Callers that
    want custom universes should pass ``universes=`` to ``run_scan`` instead.
    """
    if name == "UNIVERSES":
        return get_universes()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Human-readable labels for composite-score recommendation values.
_RECOMMENDATION_LABELS = {
    "strong_bullish": "Strong bullish",
    "bullish": "Bullish",
    "neutral": "Neutral",
    "bearish": "Bearish",
    "strong_bearish": "Strong bearish",
}

# Maps composite score_breakdown keys to short labels used in the headline
# rationale. Only signals present here are named, so the rationale never invents
# a driver that the composite did not actually score.
_DRIVER_LABELS = {
    "price_vs_vwap": "price vs VWAP",
    "price_vs_vwma": "price vs VWMA",
    "obv_momentum": "OBV momentum",
    "ad_momentum": "A/D line",
    "mfi": "MFI",
    "cmf": "CMF",
    "rsi": "RSI",
    "rsi_divergence": "RSI divergence",
    "adx_direction": "ADX trend",
    "volume_breakout": "volume breakout",
}

# Below this absolute composite score the call is treated as directionally
# neutral (matches the +/-2 recommendation boundary in calculate_composite_score).
_NEUTRAL_SCORE_BAND = 2.0

# High-conviction gate: a scan candidate qualifies only when all three hold.
# `adx` is the composite's adaptive-period ADX (see run_scan); the HV bound is
# read against the iv_percentile/hv_percentile proxy. Shared with the briefing
# pick block (agent/picks.py) so the label there matches the scan's own count.
HIGH_CONVICTION_MIN_ABS_SCORE = 4.0
HIGH_CONVICTION_MIN_ADX = 28.0
HIGH_CONVICTION_MAX_HV_PERCENTILE = 50.0


def passes_high_conviction_gate(candidate: Mapping[str, Any]) -> bool:
    """True when a scan candidate dict clears the high-conviction gate.

    Missing or non-numeric fields fail the gate rather than raising, so partial
    candidate dicts (tests, older payloads) classify as not-high.
    """
    try:
        score = abs(float(candidate["composite_score"]))
        adx = float(candidate["adx"])
        hv = candidate.get("hv_percentile", candidate.get("iv_percentile"))
        hv_pct = float(hv)  # type: ignore[arg-type]
    except KeyError, TypeError, ValueError:
        return False
    return (
        score >= HIGH_CONVICTION_MIN_ABS_SCORE
        and adx >= HIGH_CONVICTION_MIN_ADX
        and hv_pct <= HIGH_CONVICTION_MAX_HV_PERCENTILE
    )


def _build_rationale(score: float, label: str, signal_quality: str, breakdown: dict) -> str:
    """Compose a one-line, data-grounded rationale for the headline.

    Names the strongest score_breakdown components that point the same direction
    as the overall score. Only signals actually present in the breakdown are
    cited, so the sentence stays faithful to the underlying scoring.
    """
    if abs(score) < _NEUTRAL_SCORE_BAND:
        return f"{label} (score {score:+.1f}/10): mixed signals, no clear directional edge."

    direction = "bullish" if score > 0 else "bearish"
    sign = 1 if score > 0 else -1
    aligned = [
        (key, value)
        for key, value in breakdown.items()
        if key in _DRIVER_LABELS and value * sign > 0
    ]
    # Strongest contributors first; stable label-order tiebreak for determinism.
    aligned.sort(key=lambda kv: (-abs(kv[1]), kv[0]))
    drivers = [_DRIVER_LABELS[key] for key, _ in aligned[:3]]

    if drivers:
        return (
            f"{label} (score {score:+.1f}/10, {signal_quality} signal quality): "
            f"{', '.join(drivers)} aligned {direction}."
        )
    return (
        f"{label} (score {score:+.1f}/10, {signal_quality} signal quality): "
        f"driven by aggregate volume-price signals."
    )


def build_headline(composite: CompositeScore) -> Headline:
    """Build a compact top-line headline from a composite-score result.

    Additive summary for MCP tool responses (comprehensive_analysis,
    options_analysis) and the briefing projection. Surfaces the recommendation,
    score, signal quality, and a single grounded rationale sentence so a consumer
    gets the bottom line without parsing the full nested analysis.

    Args:
        composite: The dict returned by ``calculate_composite_score``.

    Returns:
        ``{recommendation, composite_score, signal_quality, rationale}``.
    """
    score = float(composite.get("composite_score", 0.0))
    recommendation = composite.get("recommendation", "neutral")
    signal_quality = composite.get("signal_quality", "low")
    label = _RECOMMENDATION_LABELS.get(recommendation, recommendation.replace("_", " ").title())
    breakdown = composite.get("score_breakdown") or {}

    return {
        "recommendation": recommendation,
        "composite_score": round(score, 2),
        "signal_quality": signal_quality,
        "rationale": _build_rationale(score, label, signal_quality, breakdown),
    }


@dataclass(frozen=True)
class SymbolOutcome:
    """What the scan made of one symbol, filter rejects included (PET-35).

    Only ``symbol`` and ``status`` are set for a skipped or errored symbol.
    """

    symbol: str
    status: Literal["scored", "skipped", "error"]
    composite_score: float | None = None
    adx: float | None = None
    hv_percentile: float | None = None
    signal_quality: str | None = None
    price: float | None = None
    passed_filters: bool | None = None


def analyze_single_symbol(
    symbol: str,
    period: str,
    holding_period: int,
    min_score: float,
    min_adx: float,
    max_iv: float,
    direction: str,
    min_avg_volume: float = 0,
    data_source: DataSource | None = None,
    as_of: date | None = None,
) -> ScanCandidate | None:
    """
    Analyze a single symbol for scan_candidates.

    Returns a candidate dict if it passes filters, None if it was analyzed but
    did not qualify. Raises ``InsufficientDataError`` when there is too little
    history to analyze (a skip), and propagates other exceptions as errors.

    Args:
        data_source: Market-data seam; None uses the production adapter.
        as_of: Exclude bars dated on or after this date; None keeps all fetched bars.
    """
    candidate, _ = scan_symbol(
        symbol,
        period,
        holding_period,
        min_score,
        min_adx,
        max_iv,
        direction,
        min_avg_volume,
        data_source,
        as_of,
    )
    return candidate


def scan_symbol(
    symbol: str,
    period: str,
    holding_period: int,
    min_score: float,
    min_adx: float,
    max_iv: float,
    direction: str,
    min_avg_volume: float = 0,
    data_source: DataSource | None = None,
    as_of: date | None = None,
    on_scored: Callable[[SymbolOutcome], None] | None = None,
) -> tuple[ScanCandidate | None, BreadthObservation | None]:
    """The scan worker's fetch step: one fetch, scored and reduced to breadth.

    Same arguments, cutoff, and skip/error behaviour as ``analyze_single_symbol``,
    plus the symbol's breadth observation, taken from the same ``as_of``-cut
    bars so breadth stays causal. The frame is dropped on return. ``on_scored``
    is called on this worker thread with the symbol's scores, whether or not the
    filters keep it.
    """
    source = data_source if data_source is not None else get_default_data_source()
    sym_data = source.fetch(symbol, period=period)
    if as_of is not None:
        sym_data = sym_data[pd.to_datetime(sym_data["Date"]).dt.date < as_of]
    candidate = _score_and_filter(
        sym_data,
        symbol,
        holding_period,
        min_score,
        min_adx,
        max_iv,
        direction,
        min_avg_volume,
        on_scored,
    )
    return candidate, observe_breadth(symbol, sym_data)


def score_symbol(
    data: pd.DataFrame,
    symbol: str,
    holding_period: int,
    min_score: float,
    min_adx: float,
    max_iv: float,
    direction: str,
    min_avg_volume: float = 0,
) -> ScanCandidate | None:
    """
    Score already-fetched OHLCV data for a single symbol and apply scan filters.

    Pure function: no I/O. Mirrors ``run_options_analysis``, which also takes a
    DataFrame, so scan scoring can be tested with synthetic data and no mocking.
    Callers control which bars are scored; ``analyze_single_symbol`` applies
    the optional ``as_of`` cutoff before calling this function.

    Returns a candidate dict if it passes filters, None if it was scored but did
    not qualify. Raises ``InsufficientDataError`` when there is too little
    history to analyze (a skip, not a failure).
    """
    return _score_and_filter(
        data,
        symbol,
        holding_period,
        min_score,
        min_adx,
        max_iv,
        direction,
        min_avg_volume,
    )


def _score_and_filter(
    sym_data: pd.DataFrame,
    symbol: str,
    holding_period: int,
    min_score: float,
    min_adx: float,
    max_iv: float,
    direction: str,
    min_avg_volume: float = 0,
    on_scored: Callable[[SymbolOutcome], None] | None = None,
) -> ScanCandidate | None:
    """``score_symbol``, also reporting the scores of a symbol the filters reject."""
    if len(sym_data) < MIN_SCAN_HISTORY:
        raise InsufficientDataError(f"{symbol}: {len(sym_data)} bars < {MIN_SCAN_HISTORY} required")

    # Calculate composite score and key indicators
    snapshot = build_snapshot(sym_data, holding_period)
    composite = calculate_composite_score(sym_data, holding_period, snapshot=snapshot)
    # Reuse the ADX the composite already computed (adaptive to holding_period) so the
    # reported adx, the min_adx filter, and signal_quality all reference the same value
    # instead of a separate, fixed-period ADX(14). See HOM-48.
    adx_summary = composite["adx_summary"]
    iv_pct_data = calculate_iv_percentile(sym_data, 20)
    expected_move = calculate_expected_move(sym_data, holding_period, 20)
    rsi_data = snapshot.rsi(14, 10)
    rvol = calculate_relative_volume(sym_data, 20)

    score = composite["composite_score"]
    adx = adx_summary["adx"]
    iv_pct = iv_pct_data["iv_percentile"]
    avg_volume = float(sym_data["Volume"].mean())

    # Apply filters
    passes_score = abs(score) >= min_score
    passes_adx = adx >= min_adx
    passes_iv = iv_pct <= max_iv
    passes_volume = avg_volume >= min_avg_volume if min_avg_volume > 0 else True

    if direction == "bullish":
        passes_direction = score > 0
    elif direction == "bearish":
        passes_direction = score < 0
    else:
        passes_direction = True

    passed = passes_score and passes_adx and passes_direction and passes_iv and passes_volume
    if on_scored is not None:
        # Rounded as the candidate below is, so the two never disagree.
        on_scored(
            SymbolOutcome(
                symbol,
                "scored",
                composite_score=round(score, 2),
                adx=round(adx, 1),
                hv_percentile=round(iv_pct, 1),
                signal_quality=composite["signal_quality"],
                price=round(float(sym_data["Close"].iloc[-1]), 2),
                passed_filters=bool(passed),
            )
        )
    if not passed:
        return None

    return {
        "symbol": symbol,
        "composite_score": round(score, 2),
        "recommendation": composite["recommendation"],
        "signal_quality": composite["signal_quality"],
        "adx": round(adx, 1),
        "adx_period": adx_summary["period"],
        "trend_strength": adx_summary["trend_strength"],
        "trend_direction": adx_summary["trend_direction"],
        "rsi": round(rsi_data["rsi"], 1),
        "rsi_divergence": rsi_data["divergence_type"],
        # iv_percentile kept for backward compat; hv_percentile is the honest name
        # (the value is a historical-volatility proxy, not options-implied vol).
        "iv_percentile": round(iv_pct, 1),
        "hv_percentile": round(iv_pct, 1),
        "iv_implication": iv_pct_data["options_implication"],
        "expected_move_pct": round(expected_move["expected_move_percent"], 2),
        "rvol": round(rvol["current_rvol"], 2),
        "latest_price": round(float(sym_data["Close"].iloc[-1]), 2),
        "atr": round(float(calculate_atr(sym_data, STOP_ATR_PERIOD).iloc[-1]), 2),
        "key_levels": {
            "upper_target": round(expected_move["upper_target_1std"], 2),
            "lower_target": round(expected_move["lower_target_1std"], 2),
        },
    }


class _ScanDataSource:
    """Scan-only retry policy around the adapter's single fetch attempt."""

    def __init__(self, source: DataSource, sleep: Callable[[float], None] | None) -> None:
        self.source = source
        self.sleep = sleep

    def fetch(
        self,
        symbol: str,
        *,
        period: str = "1mo",
        start: str | None = None,
        end: str | None = None,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> pd.DataFrame:
        def attempt() -> pd.DataFrame:
            return self.source.fetch(symbol, period=period, start=start, end=end, timeout=timeout)

        return retry_call(
            attempt,
            attempts=3,
            base_delay=0.25,
            retry_on=_is_transient_fetch_error,
            sleep=self.sleep,
        )

    def earnings_date(self, symbol: str) -> datetime | None:
        return self.source.earnings_date(symbol)

    def fetch_option_chain(
        self, symbol: str, *, target_dte: int, today: date
    ) -> OptionChain | None:
        return self.source.fetch_option_chain(symbol, target_dte=target_dte, today=today)


def _is_rate_limit(exc: Exception) -> bool:
    """Recognize provider errors even when the adapter wraps them in ValueError."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, YFRateLimitError) or re.search(
            r"too many requests|rate[ -]limit(?:ed)?|\b429\b", str(current), re.IGNORECASE
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def _is_transient_fetch_error(exc: Exception) -> bool:
    """Retry connection/timeouts, including explicit adapter ValueError wrappers."""
    if _is_rate_limit(exc):
        return False
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (ConnectionError, TimeoutError, CurlConnectionError, CurlTimeout)):
            return True
        if not isinstance(current, ValueError):
            return False
        current = current.__cause__
    return False


async def _analyze_symbol_async(
    symbol: str,
    period: str,
    holding_period: int,
    min_score: float,
    min_adx: float,
    max_iv: float,
    direction: str,
    semaphore: asyncio.Semaphore,
    min_avg_volume: float = 0,
    data_source: DataSource | None = None,
    as_of: date | None = None,
    on_scored: Callable[[SymbolOutcome], None] | None = None,
) -> tuple[str, ScanCandidate | None, BreadthObservation | None, str | None, bool, bool]:
    """
    Async wrapper for symbol analysis with concurrency limiting.

    Returns (symbol, candidate_or_none, breadth_or_none, error_or_none, skipped, rate_limited).
    ``skipped`` is True when the symbol had insufficient history (a non-error skip).
    """
    scan = scan_symbol if on_scored is None else functools.partial(scan_symbol, on_scored=on_scored)
    async with semaphore:
        try:
            result, breadth = await asyncio.get_running_loop().run_in_executor(
                _SCAN_EXECUTOR,
                scan,
                symbol,
                period,
                holding_period,
                min_score,
                min_adx,
                max_iv,
                direction,
                min_avg_volume,
                data_source,
                as_of,
            )
            return (symbol, result, breadth, None, False, False)
        except InsufficientDataError:
            return (symbol, None, None, None, True, False)
        except Exception as e:
            return (symbol, None, None, redact_error_message(str(e)), False, _is_rate_limit(e))


async def run_scan(
    symbols: list[str] | None = None,
    universe: str = "full_market",
    period: str = "3mo",
    holding_period: int = 14,
    min_score: float = 2.0,
    min_adx: float = 20,
    max_iv_percentile: float = 100,
    direction: str = "any",
    max_results: int = 15,
    max_concurrent: int = MAX_CONCURRENT_SCANS,
    min_avg_daily_volume: float = 0,
    universes: dict[str, list[str]] | None = None,
    timeout_seconds: float = 600,
    data_source: DataSource | None = None,
    as_of: date | None = None,
    retry_sleep: Callable[[float], None] | None = None,
    on_outcome: Callable[[SymbolOutcome], None] | None = None,
) -> ScanResult:
    """
    Scan the market for options trading candidates.

    Args:
        symbols: Custom list of symbols (overrides universe if provided).
        universe: Pre-built universe name. Valid values: "sp500", "etfs", "full_market".
        period: Historical data period for analysis.
        holding_period: Expected options holding period in days.
        min_score: Minimum |composite_score| to include.
        min_adx: Minimum ADX for trend strength.
        max_iv_percentile: Maximum IV percentile filter.
        direction: "bullish", "bearish", or "any".
        max_results: Maximum results per direction.
        retry_sleep: Injectable backoff sleep; defaults to time.sleep in worker threads.
        max_concurrent: Per-scan analyses; active fetches also share a process-wide limit.
        min_avg_daily_volume: Minimum average daily share volume (0 = no filter).
        universes: Universe name -> symbols mapping (defaults to ``get_universes()``).
        timeout_seconds: Overall wall-clock budget for the scan.
        data_source: Market-data seam; None uses the production adapter.
        as_of: Exclude bars dated on or after this date; None keeps all fetched bars.
        on_outcome: Called once per scanned-universe symbol after a successful
            scan, on the event loop, including symbols the filters rejected,
            skipped, or errored. It never changes the result.

    Returns:
        Dictionary with scan results including candidates, summary, and errors.
    """
    if universes is None:
        universes = get_universes()

    direction = direction.lower()
    valid_directions = ("bullish", "bearish", "any")
    if direction not in valid_directions:
        raise ValueError(
            f"Invalid direction '{direction}'. Must be one of: {', '.join(valid_directions)}"
        )

    # Determine symbols to scan
    if symbols and len(symbols) > 0:
        if len(symbols) > 500:
            raise ValueError(f"Too many symbols ({len(symbols)}). Maximum is 500.")
        scan_symbols = [s.upper() for s in symbols]
        universe_used = "custom"
    elif universe.lower() in universes:
        scan_symbols = universes[universe.lower()]
        universe_used = universe.lower()
    elif "full_market" in universes:
        logger.warning(
            "Unknown universe %r; falling back to 'full_market'. Valid values: %s",
            universe,
            ", ".join(sorted(universes)),
        )
        scan_symbols = universes["full_market"]
        universe_used = "full_market"
    else:
        # A caller-supplied `universes` override need not contain 'full_market',
        # so there is nothing to fall back to -- fail loudly rather than KeyError.
        raise ValueError(
            f"Unknown universe '{universe}' and no 'full_market' fallback available. "
            f"Valid values: {', '.join(sorted(universes))}"
        )

    data_source = _ScanDataSource(
        data_source if data_source is not None else get_default_data_source(), retry_sleep
    )

    # Parallel scanning with concurrency limit
    logger.info(
        "Starting parallel scan of %d symbols (max concurrent: %d)",
        len(scan_symbols),
        max_concurrent,
    )
    semaphore = asyncio.Semaphore(max_concurrent)
    # Appended to from worker threads; read only after every worker has finished.
    scored: list[SymbolOutcome] = []

    tasks = [
        _analyze_symbol_async(
            sym,
            period,
            holding_period,
            min_score,
            min_adx,
            max_iv_percentile,
            direction,
            semaphore,
            min_avg_daily_volume,
            data_source,
            as_of,
            None if on_outcome is None else scored.append,
        )
        for sym in scan_symbols
    ]

    try:
        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=timeout_seconds)
    except TimeoutError:
        logger.error("Scan timed out after %s seconds", timeout_seconds)
        raise ValueError(f"Scan timed out after {timeout_seconds:g} seconds") from None

    # Process results. Each symbol falls into exactly one bucket:
    #   - error: a genuine fetch/calculation failure
    #   - skipped: insufficient history to analyze (not a failure)
    #   - scanned: successfully analyzed (may or may not become a candidate)
    candidates: list[ScanCandidate] = []
    errors = []
    observations: list[BreadthObservation] = []
    scanned = 0
    skipped = 0

    rate_limit_errors = 0

    for sym, candidate, breadth, error, was_skipped, rate_limited in results:
        rate_limit_errors += int(rate_limited)
        if error:
            errors.append({"symbol": sym, "error": error})
        elif was_skipped:
            skipped += 1
        else:
            scanned += 1
            if breadth is not None:
                observations.append(breadth)
            if candidate is not None:
                # Copy: a stubbed worker may hand back one shared dict.
                candidates.append({**candidate, "sector": get_symbol_sector(sym)})

    if on_outcome is not None:
        scores = {outcome.symbol: outcome for outcome in scored}
        for sym, _, _, error, was_skipped, _ in results:
            if error is not None:
                on_outcome(SymbolOutcome(sym, "error"))
            elif was_skipped:
                on_outcome(SymbolOutcome(sym, "skipped"))
            elif sym in scores:
                on_outcome(scores[sym])

    logger.info(
        "Scan complete: %d candidates from %d scanned (%d skipped, %d errors)",
        len(candidates),
        scanned,
        skipped,
        len(errors),
    )

    # Sort by absolute composite score (highest first)
    candidates.sort(key=lambda x: abs(x["composite_score"]), reverse=True)

    # Separate into bullish and bearish (zero-score goes to bullish)
    bullish = [c for c in candidates if c["composite_score"] >= 0]
    bearish = [c for c in candidates if c["composite_score"] < 0]

    # Find highest conviction setups. NOTE: c["adx"] is the composite's adaptive-period
    # ADX (ADX(10) for holding_period<=14, else ADX(14)) -- coherent with min_adx and
    # signal_quality. The 28 gate is read against that period; adx_period is reported in
    # scan_parameters so clients can interpret it. See HOM-48.
    high_conviction = [c for c in candidates if passes_high_conviction_gate(c)]

    return {
        "scan_parameters": {
            "universe": universe_used,
            "symbols_in_universe": len(scan_symbols),
            "symbols_scanned": scanned,
            "holding_period": holding_period,
            "min_score": min_score,
            "min_adx": min_adx,
            "max_iv_percentile": max_iv_percentile,
            "min_avg_daily_volume": min_avg_daily_volume,
            "direction_filter": direction,
            # ADX lookback backing the reported `adx`, the min_adx filter, and the
            # high_conviction gate -- adaptive to holding_period (HOM-48).
            "adx_period": composite_adx_period(holding_period),
            # iv_percentile / hv_percentile are an HV-based proxy, not options
            # implied volatility. See indicators.calculate_iv_percentile.
            "volatility_basis": "historical_volatility",
        },
        "summary": {
            "total_candidates": len(candidates),
            "bullish_setups": len(bullish),
            "bearish_setups": len(bearish),
            "high_conviction": len(high_conviction),
            # Symbols skipped for insufficient history, distinct from errors.
            "skipped": skipped,
            "errors": len(errors),
            "rate_limit_errors": rate_limit_errors,
            # Over the scanned sp500 members only, whatever universe was scanned (PDE-210).
            "breadth": summarize_breadth(observations, set(universes.get(BREADTH_UNIVERSE, ()))),
            # Sector ETFs' 20-session return vs SPY's, strongest first; empty when the
            # scanned universe lacks SPY or the sector ETFs (PDE-248).
            "sector_strength": sector_relative_strength(observations),
        },
        "high_conviction_setups": high_conviction[:5] if high_conviction else [],
        "top_bullish": bullish[:max_results] if bullish else [],
        "top_bearish": bearish[:max_results] if bearish else [],
        # Always a list (capped at 10) so consumers never special-case None.
        "errors": errors[:10],
        "rate_limited": rate_limit_errors > 0,
    }


def _adaptive_periods(holding_period: int) -> dict[str, int]:
    """Compatibility wrapper for the suite's single tuning table."""
    return adaptive_periods(holding_period)


def _require_ohlcv(symbol: str, data: pd.DataFrame) -> None:
    """Reject an empty frame or one missing any OHLCV/Date column."""
    if data.empty:
        raise ValueError(f"Empty DataFrame provided for symbol '{symbol}'")
    required_columns = {"Open", "High", "Low", "Close", "Volume", "Date"}
    missing = required_columns - set(data.columns)
    if missing:
        raise ValueError(f"DataFrame missing required columns: {', '.join(sorted(missing))}")


def _bollinger_snapshot(bbands: dict) -> BollingerSnapshot:
    """Latest Bollinger band values, with undefined (NaN) values reported as 0.0.

    Shared by comprehensive and options analysis so both payloads apply the
    same NaN rule; the squeeze verdict is likewise shared via
    detect_bollinger_squeeze.
    """
    snapshot: dict[str, float] = {}
    for key in ("upper", "middle", "lower", "percent_b", "bandwidth"):
        value = bbands[key].iloc[-1]
        snapshot[key] = float(value) if not pd.isna(value) else 0.0
    return cast(BollingerSnapshot, snapshot)


def run_comprehensive_analysis(symbol: str, data: pd.DataFrame) -> ComprehensiveAnalysis:
    """
    Run comprehensive volume-price analysis on a single symbol.

    Args:
        symbol: Stock ticker symbol.
        data: DataFrame with OHLCV data (must already be fetched).

    Returns:
        Dictionary with the comprehensive_analysis tool payload.
    """
    _require_ohlcv(symbol, data)

    snapshot = build_snapshot(data)

    # Calculate all volume indicators
    obv = snapshot.obv
    vwap = snapshot.vwap
    mfi = calculate_mfi(data)
    vpt = calculate_vpt(data)
    trends = analyze_volume_trends(data)
    ad_line = snapshot.ad_line
    cmf = calculate_chaikin_money_flow(data)
    rvol = calculate_relative_volume(data)
    breakout = detect_volume_breakout(data)
    vwma = calculate_vwma(data)
    roc = calculate_price_roc(data)

    # Calculate volatility indicators
    hv = calculate_historical_volatility(data)
    atr = calculate_atr(data)
    bbands = calculate_bollinger_bands(data)

    # Enhanced volume profile with VAH/VAL
    profile = calculate_enhanced_volume_profile(data)

    latest_close = data["Close"].iloc[-1]
    latest_vwap = vwap.iloc[-1]
    latest_vwma = vwma.iloc[-1]
    start_dt = data["Date"].iloc[0].strftime("%Y-%m-%d")
    end_dt = data["Date"].iloc[-1].strftime("%Y-%m-%d")

    # Pre-calculate values for clarity
    obv_trend = trend_verdict(obv, TREND_LOOKBACK)
    ad_trend = trend_verdict(ad_line, TREND_LOOKBACK)
    obv_flow = "into" if obv_trend == "increasing" else "out of"
    ad_action = "buying" if ad_trend == "increasing" else "selling"
    mfi_val = mfi.iloc[-1]
    cmf_val = cmf.iloc[-1]

    mfi_condition = threshold_verdict(mfi_val, MFI_CONDITION_BANDS, "Neutral")
    cmf_condition = threshold_verdict(cmf_val, CMF_CONDITION_BANDS, "Neutral")

    atr_val = atr.iloc[-1]

    is_squeeze = detect_bollinger_squeeze(data)

    if not pd.isna(atr_val):
        atr_interp = f"Expected daily range: ±${atr_val:.2f}"
    else:
        atr_interp = "N/A"

    # Additive top-line headline (recommendation/score/1-line rationale).
    # The detailed `summary` list below is left untouched.
    headline = build_headline(calculate_composite_score(data, snapshot=snapshot))

    return {
        "symbol": symbol,
        "analysis_type": "Comprehensive Volume-Price Analysis",
        "period": f"{start_dt} to {end_dt}",
        "latest_price": float(latest_close),
        "headline": headline,
        "volume_indicators": {
            "obv": {
                "value": float(obv.iloc[-1]),
                "trend": obv_trend,
                "interpretation": f"Money flowing {obv_flow} the security",
            },
            "accumulation_distribution": {
                "value": float(ad_line.iloc[-1]),
                "trend": ad_trend,
                "interpretation": f"Institutional {ad_action} pressure",
            },
            "vpt": {
                "value": float(vpt.iloc[-1]),
                "trend": trend_verdict(vpt, TREND_LOOKBACK),
            },
            "mfi": {"value": float(mfi_val), "condition": mfi_condition},
            "cmf": {
                "value": float(cmf_val),
                "condition": cmf_condition,
                "interpretation": "Positive = buying pressure, Negative = selling pressure",
            },
            # Project scalar fields only: rvol also carries "rvol_series",
            # a pd.Series that would serialize as a truncated repr string.
            "relative_volume": {
                "current_rvol": rvol["current_rvol"],
                "average_volume": rvol["average_volume"],
                "current_volume": rvol["current_volume"],
                "significance": rvol["significance"],
            },
            "volume_breakout": breakout,
        },
        "price_indicators": {
            "vwap": {
                "value": float(latest_vwap),
                "price_vs_vwap": f"{((latest_close / latest_vwap - 1) * 100):.2f}%",
                "position": "above" if latest_close > latest_vwap else "below",
            },
            "vwma_20": {
                "value": float(latest_vwma),
                "price_vs_vwma": f"{((latest_close / latest_vwma - 1) * 100):.2f}%",
                "position": "above" if latest_close > latest_vwma else "below",
            },
            # Same projection: roc carries "roc_series" (pd.Series).
            "price_roc": {
                "current_roc": roc["current_roc"],
                "direction": roc["direction"],
                "strength": roc["strength"],
                "volume_confirmed": roc["volume_confirmed"],
                "signal": roc["signal"],
            },
        },
        "volatility_indicators": {
            "historical_volatility_20d": {
                "value": float(hv.iloc[-1]) if not pd.isna(hv.iloc[-1]) else 0.0,
                "annualized": True,
                "interpretation": "Higher HV = more expensive options",
            },
            "atr_14d": {
                "value": float(atr_val) if not pd.isna(atr_val) else 0.0,
                "interpretation": atr_interp,
            },
            "bollinger_bands": {
                **_bollinger_snapshot(bbands),
                "squeeze_status": "Yes" if is_squeeze else "No",
            },
        },
        "volume_profile": {
            "point_of_control": profile["poc"],
            "value_area_high": profile["vah"],
            "value_area_low": profile["val"],
            "current_position": profile["position"],
            "interpretation": profile["interpretation"],
            "poc_distance": f"{profile['poc_distance_pct']:.2f}%",
            "vah_distance": f"{profile['vah_distance_pct']:.2f}%",
            "val_distance": f"{profile['val_distance_pct']:.2f}%",
        },
        "volume_trends": trends,
        "summary": generate_enhanced_summary(
            data,
            obv,
            ad_line,
            vwap,
            vwma,
            mfi,
            cmf,
            trends,
            latest_close,
            latest_vwap,
            hv,
            atr,
            profile,
            rvol,
            breakout,
        ),
    }


def generate_enhanced_summary(
    data: pd.DataFrame,
    obv: pd.Series,
    ad_line: pd.Series,
    vwap: pd.Series,
    vwma: pd.Series,
    mfi: pd.Series,
    cmf: pd.Series,
    trends: dict[str, Any],
    latest_close: float,
    latest_vwap: float,
    hv: pd.Series,
    atr: pd.Series,
    profile: dict[str, Any],
    rvol: dict[str, Any],
    breakout: dict[str, Any],
) -> list[str]:
    """Generate enhanced human-readable summary of the analysis."""
    summary = []

    # Price vs VWAP
    if latest_close > latest_vwap:
        summary.append("✓ Price trading above VWAP - Bullish institutional sentiment")
    else:
        summary.append("⚠️  Price trading below VWAP - Bearish institutional sentiment")

    # Volume Flow Analysis
    obv_trend = trend_verdict(obv, TREND_LOOKBACK)
    ad_trend = trend_verdict(ad_line, TREND_LOOKBACK)
    if obv_trend == "increasing" and ad_trend == "increasing":
        summary.append("✓ Strong accumulation - Both OBV and A/D Line rising")
    elif obv_trend == "decreasing" and ad_trend == "decreasing":
        summary.append("⚠️  Strong distribution - Both OBV and A/D Line falling")
    else:
        summary.append("⚠️  Mixed volume signals - OBV and A/D Line diverging")

    # Money Flow
    mfi_condition = threshold_verdict(mfi.iloc[-1], MFI_CONDITION_BANDS, "Neutral")
    cmf_condition = threshold_verdict(cmf.iloc[-1], CMF_CONDITION_BANDS, "Neutral")
    if mfi_condition == "Overbought" or cmf_condition == "Strong buying":
        summary.append("⚠️  Overbought conditions detected - Potential reversal risk")
    elif mfi_condition == "Oversold" or cmf_condition == "Strong selling":
        summary.append("✓ Oversold conditions detected - Potential bounce opportunity")

    # Volatility Assessment
    if not pd.isna(hv.iloc[-1]):
        if hv.iloc[-1] > 0.30:
            hv_pct = f"{hv.iloc[-1]:.1%}"
            summary.append(f"⚠️  High volatility ({hv_pct}) - Options expensive, wider stops needed")
        elif hv.iloc[-1] < 0.15:
            hv_pct = f"{hv.iloc[-1]:.1%}"
            summary.append(f"✓ Low volatility ({hv_pct}) - Potential breakout setup")

    # Bollinger Band Squeeze
    if detect_bollinger_squeeze(data):
        summary.append("✓ Bollinger Band squeeze detected - Breakout likely imminent")

    # Volume Profile Position
    summary.append(f"Volume Profile: {profile['interpretation']}")

    # Relative Volume
    if rvol["current_rvol"] > 2.0:
        rvol_val = rvol["current_rvol"]
        summary.append(
            f"⚠️  Extremely high volume ({rvol_val:.1f}x average) - Major catalyst or news"
        )
    elif rvol["current_rvol"] < 0.5:
        summary.append("⚠️  Very low volume - Moves may be unreliable")

    # Volume Breakout
    if breakout["is_breakout"]:
        direction = breakout["direction"].capitalize()
        summary.append(f"✓ Volume breakout detected - {direction} momentum confirmed")

    # Divergence
    if trends["divergence_detected"]:
        div_type = trends["divergence_type"]
        summary.append(f"⚠️  Price-volume divergence: {div_type} - Trend may be weakening")

    return summary


def run_options_analysis(
    symbol: str,
    data: pd.DataFrame,
    holding_period: int = 14,
    days_to_expiration: int | None = None,
) -> OptionsAnalysis:
    """
    Run comprehensive options analysis on a single symbol.

    Args:
        symbol: Stock ticker symbol.
        data: DataFrame with OHLCV data (must already be fetched).
        holding_period: Expected options holding period in days.
        days_to_expiration: Days until options expiration (defaults to holding_period).

    Returns:
        Dictionary with full options analysis results.
    """
    _require_ohlcv(symbol, data)

    if days_to_expiration is None:
        days_to_expiration = holding_period

    # Adaptive indicator periods based on holding period
    snapshot = build_snapshot(data, holding_period)
    periods = snapshot.periods
    mfi_period = periods["mfi_period"]
    volume_window = periods["volume_window"]
    rsi_period = periods["rsi_period"]
    adx_period = periods["adx_period"]
    hv_window = periods["hv_window"]

    # Calculate all indicators with adaptive parameters
    obv = snapshot.obv
    vwap = snapshot.vwap
    vpt = calculate_vpt(data)
    trends = analyze_volume_trends(data, volume_window)
    ad_line = snapshot.ad_line
    rvol = calculate_relative_volume(data, volume_window)
    breakout = snapshot.breakout
    vwma = snapshot.vwma
    roc = calculate_price_roc(data, volume_window)

    # Enhanced indicators
    adx_data = snapshot.adx_data
    rsi_data = snapshot.rsi_data
    iv_percentile = calculate_iv_percentile(data, hv_window)
    expected_move = calculate_expected_move(data, days_to_expiration, hv_window)
    composite = calculate_composite_score(data, holding_period, snapshot=snapshot)

    # Volatility indicators
    atr = calculate_atr(data, volume_window)
    bbands = calculate_bollinger_bands(data, volume_window)

    # Enhanced volume profile with VAH/VAL
    profile = calculate_enhanced_volume_profile(data)

    latest_close = data["Close"].iloc[-1]
    latest_vwap = vwap.iloc[-1]
    latest_vwma = vwma.iloc[-1]
    start_dt = data["Date"].iloc[0].strftime("%Y-%m-%d")
    end_dt = data["Date"].iloc[-1].strftime("%Y-%m-%d")

    # Pre-calculate values for options analysis. The trend rule (and its
    # short-series/NaN handling) lives in indicators.trend_verdict.
    obv_trend = trend_verdict(obv, TREND_LOOKBACK)
    ad_trend = trend_verdict(ad_line, TREND_LOOKBACK)
    vpt_trend = trend_verdict(vpt, TREND_LOOKBACK, flat="unknown")
    obv_up = obv_trend == "increasing"
    ad_up = ad_trend == "increasing"

    # Conviction is a magnitude test against the same bar trend_verdict compares to,
    # so it needs the same amount of history before it can say anything.
    if len(vpt) >= TREND_LOOKBACK + 1:
        vpt_past = vpt.iloc[-TREND_LOOKBACK]
        vpt_conviction = (
            abs(vpt.iloc[-1] - vpt_past) > abs(vpt_past * 0.1) if vpt_past != 0 else False
        )
    else:
        vpt_conviction = False

    mfi_val = snapshot.latest_mfi
    cmf_val = snapshot.latest_cmf

    mfi_cond = threshold_verdict(mfi_val, MFI_CONDITION_BANDS, "Neutral")
    mfi_signal = threshold_verdict(mfi_val, MFI_OPTIONS_SIGNAL_BANDS, "neutral")
    cmf_signal = threshold_verdict(cmf_val, CMF_SIGNAL_BANDS, "neutral")

    bb_pct_b = bbands["percent_b"].iloc[-1]
    atr_val = atr.iloc[-1]

    # The squeeze verdict deliberately ignores the holding-period-adaptive
    # `bbands` (which still drive the displayed band levels); see
    # detect_bollinger_squeeze.
    is_squeeze = detect_bollinger_squeeze(data)

    if not pd.isna(bb_pct_b):
        if bb_pct_b > 0.8:
            bb_position = "overbought"
        elif bb_pct_b < 0.2:
            bb_position = "oversold"
        else:
            bb_position = "neutral"
    else:
        bb_position = "neutral"

    if not pd.isna(atr_val):
        daily_range = f"±${atr_val:.2f}"
        stop_low = latest_close - (2 * atr_val)
        stop_high = latest_close - (1.5 * atr_val)
        stop_loss = f"${stop_low:.2f} to ${stop_high:.2f}"
    else:
        daily_range = "N/A"
        stop_loss = "N/A"

    # Time decay risk assessment
    if days_to_expiration > 21:
        theta_risk = "low"
        theta_note = "Comfortable theta decay - can hold through minor pullbacks"
    elif days_to_expiration > 14:
        theta_risk = "moderate"
        theta_note = "Monitor daily - theta acceleration begins"
    elif days_to_expiration > 7:
        theta_risk = "elevated"
        theta_note = "Active management required - theta decay significant"
    else:
        theta_risk = "critical"
        theta_note = "Urgent - close or roll positions to avoid rapid decay"

    return {
        "symbol": symbol,
        "analysis_type": f"Options Trading ({holding_period}-Day Optimized)",
        "vpa_bars": classify_vpa_bars(data).tail(5).tolist(),
        "period": f"{start_dt} to {end_dt}",
        "latest_price": float(latest_close),
        # Additive top-line summary (recommendation/score/1-line rationale).
        "headline": build_headline(composite),
        "parameters": {
            "holding_period": holding_period,
            "days_to_expiration": days_to_expiration,
            "mfi_period": mfi_period,
            "volume_window": volume_window,
            "rsi_period": rsi_period,
            "adx_period": adx_period,
            "hv_window": hv_window,
            "squeeze_window": SQUEEZE_WINDOW,
            "optimization": f"Adaptive for {holding_period}-day options",
        },
        "composite_signal": {
            "score": composite["composite_score"],
            "recommendation": composite["recommendation"],
            "action": composite["action"],
            "signal_quality": composite["signal_quality"],
            "quality_note": composite["quality_note"],
            "score_breakdown": composite["score_breakdown"],
        },
        "trend_analysis": {
            "adx": {
                "value": adx_data["adx"],
                "plus_di": adx_data["plus_di"],
                "minus_di": adx_data["minus_di"],
                "trend_strength": adx_data["trend_strength"],
                "trend_direction": adx_data["trend_direction"],
                "adx_slope": adx_data["adx_slope"],
                "interpretation": adx_data["interpretation"],
            },
            "rsi": {
                "value": rsi_data["rsi"],
                "condition": rsi_data["condition"],
                "divergence_type": rsi_data["divergence_type"],
                "divergence_signal": rsi_data["signal"],
                "interpretation": rsi_data["interpretation"],
            },
        },
        "volume_indicators": {
            "obv": {
                "value": float(obv.iloc[-1]),
                "trend": obv_trend,
                "short_term_momentum": "bullish" if obv_up else "bearish",
            },
            "accumulation_distribution": {
                "value": float(ad_line.iloc[-1]),
                "trend": ad_trend,
                "signal": "institutional_buying" if ad_up else "institutional_selling",
            },
            "vpt": {
                "value": float(vpt.iloc[-1]),
                "trend": vpt_trend,
                "volume_conviction": "strong" if vpt_conviction else "weak",
            },
            "mfi": {
                "value": float(mfi_val),
                "condition": mfi_cond,
                "options_signal": mfi_signal,
            },
            "cmf": {"value": float(cmf_val), "signal": cmf_signal},
            "relative_volume": {
                "current_rvol": rvol["current_rvol"],
                "significance": rvol["significance"],
            },
            "volume_breakout": breakout,
        },
        "price_indicators": {
            "vwap": {
                "value": float(latest_vwap),
                "price_vs_vwap": f"{((latest_close / latest_vwap - 1) * 100):.2f}%",
                "position": "above" if latest_close > latest_vwap else "below",
                "signal": "bullish_entry" if latest_close > latest_vwap else "bearish_entry",
            },
            "vwma": {
                "value": float(latest_vwma),
                "price_vs_vwma": f"{((latest_close / latest_vwma - 1) * 100):.2f}%",
                "trend": "bullish" if latest_close > latest_vwma else "bearish",
            },
            "price_roc": {
                "current_roc": roc["current_roc"],
                "direction": roc["direction"],
                "strength": roc["strength"],
                "volume_confirmed": roc["volume_confirmed"],
            },
        },
        "volatility_analysis": {
            "iv_percentile_proxy": {
                "percentile": iv_percentile["iv_percentile"],
                "hv_percentile": iv_percentile["hv_percentile"],
                "basis": iv_percentile["basis"],
                "is_proxy": iv_percentile["is_proxy"],
                "current_hv": iv_percentile["current_hv"],
                "hv_range": f"{iv_percentile['hv_min']:.1%} - {iv_percentile['hv_max']:.1%}",
                "interpretation": iv_percentile["interpretation"],
                "options_implication": iv_percentile["options_implication"],
                "strategy_suggestion": iv_percentile["strategy_suggestion"],
            },
            "expected_move": {
                "dollars": expected_move["expected_move_dollars"],
                "percent": expected_move["expected_move_percent"],
                "upper_target": expected_move["upper_target_1std"],
                "lower_target": expected_move["lower_target_1std"],
                "targets": expected_move["targets"],
                "strike_guidance": expected_move["strike_guidance"],
                "interpretation": expected_move["interpretation"],
            },
            "atr": {
                "value": float(atr_val) if not pd.isna(atr_val) else 0.0,
                "daily_range": daily_range,
                "stop_loss_suggestion": stop_loss,
            },
            "bollinger_bands": {
                **_bollinger_snapshot(bbands),
                "squeeze_detected": is_squeeze,
                "position": bb_position,
            },
        },
        "volume_profile": {
            "point_of_control": profile["poc"],
            "value_area_high": profile["vah"],
            "value_area_low": profile["val"],
            "current_position": profile["position"],
            "interpretation": profile["interpretation"],
            "strike_selection_guidance": {
                "poc_strike": f"${profile['poc']:.2f} - Highest probability",
                "vah_strike": f"${profile['vah']:.2f} - Resistance level",
                "val_strike": f"${profile['val']:.2f} - Support level",
                "current_vs_poc": f"{profile['poc_distance_pct']:.2f}%",
            },
        },
        "time_decay": {
            "days_to_expiration": days_to_expiration,
            "theta_risk": theta_risk,
            "theta_note": theta_note,
        },
        "volume_trends": trends,
        "options_insights": _generate_options_insights(
            composite,
            adx_data,
            rsi_data,
            iv_percentile,
            expected_move,
            profile,
            rvol,
            breakout,
            trends,
            mfi_val,
            cmf_val,
            is_squeeze,
            bb_pct_b,
            holding_period,
            latest_close,
        ),
    }


def _generate_options_insights(
    composite: CompositeScore,
    adx_data: dict[str, Any],
    rsi_data: dict[str, Any],
    iv_percentile: dict[str, Any],
    expected_move: dict[str, Any],
    profile: dict[str, Any],
    rvol: dict[str, Any],
    breakout: dict[str, Any],
    trends: dict[str, Any],
    mfi_val: float,
    cmf_val: float,
    is_squeeze: bool,
    bb_pct_b: float,
    holding_period: int,
    latest_close: float,
) -> list[str]:
    """Generate comprehensive options trading insights for 14-30 day plays."""
    insights = []

    # 1. Primary Signal - Composite Score
    score = composite["composite_score"]
    if score >= 5:
        insights.append(
            f"STRONG BULLISH: Composite score {score:.1f}/10 - High conviction call setup"
        )
    elif score >= 2:
        insights.append(
            f"BULLISH: Composite score {score:.1f}/10 - Consider call options or bull spreads"
        )
    elif score <= -5:
        insights.append(
            f"STRONG BEARISH: Composite score {score:.1f}/10 - High conviction put setup"
        )
    elif score <= -2:
        insights.append(
            f"BEARISH: Composite score {score:.1f}/10 - Consider put options or bear spreads"
        )
    else:
        insights.append(
            f"NEUTRAL: Composite score {score:.1f}/10 - "
            f"No clear directional edge, consider iron condors or wait"
        )

    # 2. Trend Quality Assessment
    adx = adx_data["adx"]
    trend_dir = adx_data["trend_direction"]
    tier = labels.adx_options_tier(adx)
    if tier == "strong":
        insights.append(
            f"STRONG TREND: ADX at {adx:.1f} ({trend_dir}) - "
            f"Directional plays have wind at their back"
        )
    elif tier == "moderate":
        insights.append(
            f"Moderate Trend: ADX at {adx:.1f} ({trend_dir}) - Decent setup for directional options"
        )
    elif tier == "weak":
        insights.append(
            f"Weak Trend: ADX at {adx:.1f} - Consider reduced position size or neutral strategies"
        )
    else:
        insights.append(
            f"NO TREND: ADX at {adx:.1f} - Premium selling (iron condors, strangles) preferred"
        )

    # 3. RSI Divergence Alert
    if rsi_data["divergence_type"] == "bullish":
        insights.append(
            "RSI BULLISH DIVERGENCE: Price weakness not confirmed by momentum - "
            "Potential reversal up, favor calls"
        )
    elif rsi_data["divergence_type"] == "bearish":
        insights.append(
            "RSI BEARISH DIVERGENCE: Price strength not confirmed by momentum - "
            "Potential reversal down, favor puts"
        )

    # 4. HV Percentile / Volatility Edge (HV proxy, not options-implied vol)
    hv_pct = iv_percentile["hv_percentile"]
    if hv_pct > 80:
        insights.append(
            f"HIGH HV PERCENTILE ({hv_pct:.0f}%, HV proxy): Options likely EXPENSIVE - "
            f"Favor selling premium (credit spreads, iron condors)"
        )
    elif hv_pct > 60:
        insights.append(
            f"HV slightly elevated ({hv_pct:.0f}%, HV proxy) - "
            f"Consider debit spreads to reduce vega risk"
        )
    elif hv_pct < 20:
        insights.append(
            f"LOW HV PERCENTILE ({hv_pct:.0f}%, HV proxy): Options likely CHEAP - "
            f"Great time for long options, straddles, or strangles"
        )
    elif hv_pct < 40:
        insights.append(
            f"Below-average HV ({hv_pct:.0f}%, HV proxy) - "
            f"Long directional plays are reasonably priced"
        )

    # 5. Expected Move Guidance
    em_pct = expected_move["expected_move_percent"]
    em_upper = expected_move["upper_target_1std"]
    em_lower = expected_move["lower_target_1std"]
    insights.append(
        f"Expected Move: +/-{em_pct:.1f}% by expiration - "
        f"Target range ${em_lower:.2f} to ${em_upper:.2f} (68% probability)"
    )

    # 6. Strike Selection from Volume Profile
    poc = profile["poc"]
    vah = profile["vah"]
    val = profile["val"]
    position = profile["position"]

    if position == "above_value_area":
        insights.append(
            f"Strike Guidance: Price above value area - "
            f"VAH ${vah:.2f} is key support if going long calls, "
            f"POC ${poc:.2f} is downside target for puts"
        )
    elif position == "below_value_area":
        insights.append(
            f"Strike Guidance: Price below value area - "
            f"VAL ${val:.2f} is key resistance if going long puts, "
            f"POC ${poc:.2f} is upside target for calls"
        )
    else:
        insights.append(
            f"Strike Guidance: Price in value area - "
            f"POC ${poc:.2f} acts as magnet, "
            f"VAH ${vah:.2f}/VAL ${val:.2f} are boundary targets"
        )

    # 7. Bollinger Squeeze Alert
    if is_squeeze:
        insights.append(
            "BOLLINGER SQUEEZE DETECTED: Volatility compressed - "
            "Breakout imminent! Consider straddles or wait for direction"
        )

    if bb_pct_b is not None and not pd.isna(bb_pct_b):
        if bb_pct_b > 0.95:
            insights.append(
                f"Price at upper Bollinger Band ({bb_pct_b:.0%}) - "
                f"Extended, consider puts or profit-taking on calls"
            )
        elif bb_pct_b < 0.05:
            insights.append(
                f"Price at lower Bollinger Band ({bb_pct_b:.0%}) - "
                f"Oversold, consider calls or profit-taking on puts"
            )

    # 8. Volume Conviction
    if breakout["is_breakout"]:
        direction = breakout["direction"]
        mult = breakout["multiplier_above_avg"]
        insights.append(
            f"VOLUME BREAKOUT: {mult:.1f}x average ({direction}) - "
            f"Strong conviction behind the move"
        )
    elif rvol["current_rvol"] > 1.5:
        insights.append(
            f"High volume ({rvol['current_rvol']:.1f}x average) - "
            f"Institutional participation detected"
        )
    elif rvol["current_rvol"] < 0.7:
        insights.append("Low volume - Wait for volume confirmation before entry")

    # 9. Divergence Warning
    if trends["divergence_detected"]:
        insights.append(
            f"PRICE-VOLUME DIVERGENCE: {trends['divergence_type']} - Current trend may be weakening"
        )

    # 10. MFI/CMF Extremes
    mfi_cond = threshold_verdict(mfi_val, MFI_CONDITION_BANDS, "Neutral")
    cmf_extreme = threshold_verdict(cmf_val, CMF_EXTREME_BANDS, "neutral")
    if mfi_cond == "Overbought" and cmf_extreme == "elevated":
        insights.append(
            "EXTREME OVERBOUGHT: MFI + CMF both elevated - "
            "High reversal risk, protect call profits or consider puts"
        )
    elif mfi_cond == "Oversold" and cmf_extreme == "depressed":
        insights.append(
            "EXTREME OVERSOLD: MFI + CMF both depressed - "
            "Bounce potential high, consider calls for mean reversion"
        )

    # 11. Holding Period Reminder
    if holding_period <= 14:
        insights.append(
            f"{holding_period}-day holding period: Using fast indicators - "
            f"Execute quickly, manage theta aggressively"
        )
    elif holding_period <= 21:
        insights.append(
            f"{holding_period}-day holding period: Balanced approach - "
            f"Monitor daily, theta decay moderate"
        )
    else:
        insights.append(
            f"{holding_period}-day holding period: Standard indicators - "
            f"Can weather short-term volatility, theta decay manageable"
        )

    return insights
