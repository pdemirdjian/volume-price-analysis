"""Morning briefing agent - main orchestrator.

Usage:
    python -m volume_price_analysis.agent.morning_agent [--dry-run] [--no-ai]

Flags:
    --dry-run   Print briefing to stdout instead of sending email
    --no-ai     Skip AI briefing generation, email raw data instead
"""

import argparse
import asyncio
import logging
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

from ..analysis import (
    SymbolOutcome,
    passes_high_conviction_gate,
    run_options_analysis,
    run_scan,
)
from ..data_fetcher import DataSource, get_default_data_source
from ..indicators import calculate_historical_volatility
from ..option_market import option_market_snapshot
from ..payloads import OptionMarket, OptionsAnalysis, ScanResult
from ..retry import retry_call
from .ai_client import (
    AI_RETRY_ATTEMPTS,
    AI_RETRY_BASE_DELAY_SECONDS,
    PROVIDERS,
    BriefingProvider,
    describe_ai_error,
    generate_briefing,
    is_transient_ai_error,
    resolve_model,
)
from .briefing import BriefingInputs, render, render_raw
from .config import AgentConfig
from .email_sender import SmtpCreds, build_briefing_message, build_error_message, send_email
from .ledger import append_rows, grade_ledger, pick_rows, read_ledger
from .picks import build_picks
from .regime import REGIME_SMA_PERIOD, annotate_regime_conflicts, compute_market_regime
from .scan_archive import append_scan_rows, archive_rows

# Configure logging to stdout (Docker best practice)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Briefings are dated in market time: the scheduler fires at 08:30 ET, and a
# UTC date would roll over at 20:00 ET the evening before.
MARKET_TZ = ZoneInfo("America/New_York")
MAX_CONCURRENT_DEEP_ANALYSES = 4

# The briefing run's injectable steps (PDE-155). Production passes nothing and
# gets analysis.run_scan / analysis.run_options_analysis; tests pass fakes.
ScanFn = Callable[..., Awaitable[ScanResult]]
AnalyzeFn = Callable[..., OptionsAnalysis]


@dataclass
class BriefingRunResult:
    """Outcome of a single morning-briefing run.

    ``degraded`` says the briefing was delivered but not at full quality;
    ``reason`` says why, so callers can log something more useful than a bare
    boolean. ``ai_provider`` names the provider whose prose the briefing
    carries (the primary, or the fallback after a primary failure); None when
    no provider wrote it (--no-ai, or the fallback body was used).
    """

    degraded: bool
    reason: str | None
    regime: dict
    symbols_analyzed: list[str]
    email_sent: bool
    ai_provider: str | None = None


async def run_morning_briefing(
    config: AgentConfig,
    dry_run: bool = False,
    no_ai: bool = False,
    data_source: DataSource | None = None,
    now: datetime | None = None,
    *,
    scan: ScanFn = run_scan,
    analyze: AnalyzeFn = run_options_analysis,
    provider: BriefingProvider | None = None,
    fallback_provider: BriefingProvider | None = None,
) -> BriefingRunResult:
    """
    Execute the full morning briefing pipeline.

    1. Run market scan, and append every symbol's scores to the scan archive
       (only when ``config.scan_archive_path`` is set, never on a dry run)
    2. Run deep options analysis on top candidates
    3. Generate AI briefing (unless --no-ai)
    4. Send email (unless --dry-run)
    5. Append the picks and newly due grades to the ledger (only after a
       successful AI-path send, and only when ``config.ledger_path`` is set)

    Args:
        data_source: Market-data seam used for the scan, the SPY regime fetch,
            per-symbol fetches, and earnings checks. None uses production.
        now: The run's clock reading (aware datetime); the briefing date is its
            Eastern calendar day. None reads the wall clock.
        scan: The universe scan, called with ``run_scan``'s keyword arguments.
        analyze: Per-symbol options analysis, called as
            ``analyze(symbol, data, holding_period=...)`` on fetched history.
        provider: Briefing provider handed each :class:`BriefingRequest`.
            None uses the production adapter for ``config.ai_provider``.
        fallback_provider: Provider called once, with the same request built
            from ``config.ai_fallback_*``, when ``provider`` fails after its
            retry budget. Only used when ``config.ai_fallback_provider`` is
            set; None uses the production adapter for it.

    Returns:
        A BriefingRunResult describing how the run went, including the regime
        the run used.
    """
    source = data_source if data_source is not None else get_default_data_source()
    start_time = time.monotonic()
    if now is None:
        now = datetime.now(UTC)
    elif now.tzinfo is None:
        raise ValueError("now must be an aware datetime")
    briefing_date = now.astimezone(MARKET_TZ).date()
    date_str = briefing_date.isoformat()

    logger.info("Starting morning briefing for %s", date_str)

    # Step 1: Run market scan
    logger.info("Step 1: Scanning universe '%s'...", config.scan_universe)
    archive_path = None
    if config.scan_archive_path and not dry_run:
        archive_path = Path(config.scan_archive_path)
    outcomes: list[SymbolOutcome] = []
    observer: dict[str, Any] = {} if archive_path is None else {"on_outcome": outcomes.append}
    scan_results = await scan(
        universe=config.scan_universe,
        period=config.scan_period,
        holding_period=config.scan_holding_period,
        min_score=config.scan_min_score,
        min_adx=config.scan_min_adx,
        max_iv_percentile=config.scan_max_iv_percentile,
        min_avg_daily_volume=config.scan_min_avg_daily_volume,
        direction="any",
        max_results=config.scan_max_results,
        data_source=source,
        as_of=briefing_date,
        **observer,
    )

    if archive_path is not None:
        try:
            rows = archive_rows(
                outcomes, briefing_date=briefing_date, holding_period=config.scan_holding_period
            )
            written = await asyncio.to_thread(
                append_scan_rows,
                archive_path,
                rows,
                ledger_path=Path(config.ledger_path) if config.ledger_path else None,
            )
            logger.info("Scan archive: appended %d row(s) to %s", written, archive_path)
        except Exception:
            logger.exception("Scan archive write failed; continuing with the briefing")

    total_candidates = scan_results["summary"]["total_candidates"]
    logger.info(
        "Scan complete: %d candidates (%d bullish, %d bearish, %d high conviction)",
        total_candidates,
        scan_results["summary"]["bullish_setups"],
        scan_results["summary"]["bearish_setups"],
        scan_results["summary"]["high_conviction"],
    )

    # Step 1b: Market-regime check (PDE-66). Counter-regime picks are flagged;
    # build_picks later demotes their conviction along with earnings-risk picks.
    # The briefing must never die on this path, so any failure degrades to an
    # unknown verdict with the scan results left unannotated.
    logger.info("Step 1b: Market regime check (SPY close vs %d-day SMA)...", REGIME_SMA_PERIOD)
    try:
        regime = await asyncio.to_thread(_fetch_market_regime, source, today=briefing_date)
        scan_results = annotate_regime_conflicts(scan_results, regime)
    except Exception:
        logger.exception("Regime annotation failed; continuing without it")
        regime = {"regime": "unknown", "reason": "regime check failed"}
    logger.info("Regime verdict: %s", regime.get("regime", "unknown"))

    # Step 2: Deep analysis on top N candidates
    top_symbols = _get_top_symbols(scan_results, config.max_deep_analysis)
    logger.info("Step 2: Deep analysis on %d symbols: %s", len(top_symbols), top_symbols)

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_DEEP_ANALYSES)

    def analyze_symbol(symbol: str) -> OptionsAnalysis:
        data = source.fetch(symbol, period=config.scan_period)
        analysis = analyze(symbol, data, holding_period=config.scan_holding_period)
        # PDE-247: real IV and chain liquidity, never fatal to the analysis.
        analysis["option_market"] = _option_market(
            source,
            symbol,
            data,
            analysis.get("latest_price"),
            target_dte=config.scan_holding_period,
            today=briefing_date,
        )
        return analysis

    async def analyze_symbol_async(symbol: str) -> OptionsAnalysis | None:
        async with semaphore:
            try:
                analysis = await asyncio.to_thread(analyze_symbol, symbol)
                logger.info("  %s: score=%.1f", symbol, analysis["composite_signal"]["score"])
                return analysis
            except Exception:
                logger.exception("  Failed to analyze %s", symbol)
                return None

    results = await asyncio.gather(*(analyze_symbol_async(symbol) for symbol in top_symbols))
    deep_analyses = [analysis for analysis in results if analysis is not None]

    elapsed_analysis = time.monotonic() - start_time
    logger.info("Analysis complete in %.1fs", elapsed_analysis)

    # Step 2b: Earnings guard — check every displayed candidate, including those
    # beyond the deep-analysis cap or whose deep analysis failed.
    analysed_symbols = [a["symbol"] for a in deep_analyses if "symbol" in a]
    earnings_warnings, unknown_earnings = await asyncio.to_thread(
        _fetch_earnings_warnings,
        sorted(_candidate_symbols(scan_results, deep_analyses)),
        now,
        source,
        config.scan_holding_period,
    )
    scan_results = _exclude_earnings_candidates(scan_results, earnings_warnings)
    if earnings_warnings:
        logger.info("Earnings warnings: %s", earnings_warnings)
        for analysis in deep_analyses:
            sym = analysis.get("symbol")
            if sym and sym in earnings_warnings:
                analysis["earnings_warning"] = earnings_warnings[sym]

    # Step 2c: Fixed conviction vocabulary (PDE-69/PDE-150). The picks builder
    # takes the regime, applies regime-conflict annotation itself and derives
    # conviction once; the deep analyses, the AI prompt and the rendered pick
    # table all read the label off this one list, so they cannot disagree and
    # no ordering above is load-bearing.
    picks = build_picks(
        scan_results, deep_analyses, regime=regime, unknown_earnings=unknown_earnings
    )
    conviction_by_symbol = {p.symbol: p.conviction for p in picks}
    for analysis in deep_analyses:
        sym = analysis.get("symbol")
        if sym in conviction_by_symbol:
            analysis["conviction"] = conviction_by_symbol[sym]

    # Step 2d: Ledger (PDE-195). Grade past picks whose horizon has elapsed so
    # the scorecard can show them. Nothing is written here: the new grades and
    # today's picks are appended only after a successful send. The briefing
    # must never die on this path.
    ledger_path = Path(config.ledger_path) if config.ledger_path else None
    ledger_rows: list[dict[str, Any]] = []
    new_grades: list[dict[str, Any]] = []
    if ledger_path is None:
        logger.info("LEDGER_PATH is not set: picks are not recorded and no scorecard is rendered")
    elif not no_ai:
        try:
            ledger_rows = await asyncio.to_thread(read_ledger, ledger_path)
            new_grades = await asyncio.to_thread(
                grade_ledger, ledger_rows, source, as_of=briefing_date
            )
        except Exception:
            logger.exception("Ledger grading failed; continuing without new grades")

    # Step 3: Generate briefing. model_text None renders the fallback body.
    degraded_reason: str | None = None
    model_text: str | None = None
    ai_provider_used: str | None = None
    ai_note: str | None = None
    if no_ai:
        logger.info("Step 3: Skipping AI (--no-ai mode)")
    else:
        logger.info(
            "Step 3: Generating AI briefing via %s (%s)...",
            config.ai_provider,
            config.ai_model or "default model",
        )
        earnings_preamble = build_earnings_preamble(earnings_warnings, config.scan_holding_period)

        def generate(briefing_provider: BriefingProvider, name: str, model: str, key: str) -> str:
            return generate_briefing(
                scan_results=scan_results,
                deep_analyses=deep_analyses,
                provider=briefing_provider,
                model=resolve_model(name, model),
                api_key=key,
                earnings_preamble=earnings_preamble,
                briefing_date=briefing_date,
                picks=picks,
            ).text

        primary = provider if provider is not None else PROVIDERS[config.ai_provider]
        try:
            model_text = await asyncio.to_thread(
                retry_call,
                lambda: generate(
                    primary, config.ai_provider, config.ai_model, config.ai_provider_api_key
                ),
                attempts=AI_RETRY_ATTEMPTS,
                base_delay=AI_RETRY_BASE_DELAY_SECONDS,
                retry_on=is_transient_ai_error,
            )
            ai_provider_used = config.ai_provider
            if config.ai_fallback_provider:
                # With failover configured, the footer always names the writer.
                ai_note = f"AI: {config.ai_provider}"
        except Exception as exc:
            logger.exception("AI briefing generation failed via %s", config.ai_provider)
            primary_failure = f"{config.ai_provider} ({describe_ai_error(exc)})"
            fallback_name = config.ai_fallback_provider
            if fallback_name:
                # PDE-338: one attempt on the second provider before the fallback body.
                logger.warning(
                    "Primary AI provider %s failed; trying fallback provider %s",
                    config.ai_provider,
                    fallback_name,
                )
                secondary = (
                    fallback_provider if fallback_provider is not None else PROVIDERS[fallback_name]
                )
                try:
                    model_text = await asyncio.to_thread(
                        generate,
                        secondary,
                        fallback_name,
                        config.ai_fallback_model,
                        config.ai_fallback_api_key,
                    )
                except Exception as fallback_exc:
                    logger.exception("Fallback AI provider %s also failed", fallback_name)
                    primary_failure += (
                        f" and fallback {fallback_name} ({describe_ai_error(fallback_exc)})"
                    )
                else:
                    ai_provider_used = fallback_name
                    ai_note = (
                        f"AI: {fallback_name} (fallback; {config.ai_provider} failed: "
                        f"{describe_ai_error(exc)})"
                    )
                    logger.warning(
                        "Briefing written by fallback provider %s; %s",
                        fallback_name,
                        ai_note,
                    )
            if model_text is None:
                degraded_reason = (
                    f"AI briefing generation failed via {primary_failure}; used fallback briefing"
                )
                logger.warning("Using fallback briefing — AI provider was unavailable")

    # Step 4: Deliver. The Briefing module owns the whole document; the no-AI
    # path renders the raw-data body instead.
    elapsed_total = time.monotonic() - start_time
    inputs = BriefingInputs(
        scan_results=scan_results,
        deep_analyses=deep_analyses,
        regime=regime,
        briefing_date=briefing_date,
        elapsed_s=elapsed_total,
        model_text=model_text,
        ledger_rows=[*ledger_rows, *new_grades],
        ai_note=ai_note,
        unknown_earnings=unknown_earnings,
    )
    body = render_raw(inputs) if no_ai else render(inputs)

    if dry_run:
        logger.info("Step 4: Dry run - printing to stdout")
        print(body)
    elif no_ai:
        logger.info("Step 4: Sending raw data email")
        creds = SmtpCreds.from_config(config)
        await asyncio.to_thread(
            send_email,
            build_briefing_message(
                creds, subject=f"Morning Market Data (Raw) - {date_str}", body_markdown=body
            ),
            creds,
        )
    else:
        logger.info("Step 4: Sending briefing email")
        creds = SmtpCreds.from_config(config)
        await asyncio.to_thread(
            send_email,
            build_briefing_message(
                creds,
                subject=f"Morning Market Briefing - {date_str}",
                body_markdown=body,
                ticker_symbols=_candidate_symbols(scan_results, deep_analyses),
            ),
            creds,
        )
        if ledger_path is not None:
            today_rows = pick_rows(
                picks,
                briefing_date=briefing_date,
                regime=regime.get("regime"),
                holding_period=config.scan_holding_period,
            )
            try:
                written = await asyncio.to_thread(
                    append_rows, ledger_path, [*new_grades, *today_rows]
                )
                logger.info("Ledger: appended %d row(s) to %s", written, ledger_path)
            except Exception:
                logger.exception("Ledger write failed; the briefing was already sent")

    logger.info("Morning briefing complete in %.1fs", elapsed_total)
    return BriefingRunResult(
        degraded=degraded_reason is not None,
        reason=degraded_reason,
        regime=regime,
        symbols_analyzed=analysed_symbols,
        email_sent=not dry_run,
        ai_provider=ai_provider_used,
    )


# Cap concurrent earnings lookups regardless of how many candidates are displayed
_EARNINGS_MAX_WORKERS = 8
EARNINGS_TIMEOUT_SECONDS = 30


def _check_earnings(
    symbol: str, now: datetime, source: DataSource, holding_period: int = 14
) -> str | None:
    """Return a warning string if the symbol has earnings within the holding period, else None.

    Lookup failures propagate: the caller reports them as unknown.
    """
    earnings_dt = source.earnings_date(symbol)
    if earnings_dt is None:
        return None
    # Use the market day for aware timestamps; preserve naive date-only values.
    # Include the whole briefing day and final holding day.
    if earnings_dt.utcoffset() is not None:
        earnings_dt = earnings_dt.astimezone(MARKET_TZ)
    days_out = (earnings_dt.date() - now.astimezone(MARKET_TZ).date()).days
    if 0 <= days_out <= holding_period:
        return f"EARNINGS in {days_out} day(s) ({earnings_dt.strftime('%Y-%m-%d')})"
    return None


def _fetch_earnings_warnings(
    symbols: list[str], now: datetime, source: DataSource, holding_period: int = 14
) -> tuple[dict[str, str], set[str]]:
    """Fetch earnings dates for all symbols concurrently.

    Returns symbol -> warning string, and the symbols whose date is unknown
    (the lookup raised or timed out), which are logged once as one warning.
    """
    if not symbols:
        return {}, set()
    pool = ThreadPoolExecutor(max_workers=min(len(symbols), _EARNINGS_MAX_WORKERS))
    try:
        futures = {
            sym: pool.submit(_check_earnings, sym, now, source, holding_period) for sym in symbols
        }
        result: dict[str, str] = {}
        unknown: set[str] = set()
        for sym, fut in futures.items():
            try:
                warning = fut.result(timeout=EARNINGS_TIMEOUT_SECONDS)
            except Exception:
                fut.cancel()
                logger.debug("Earnings lookup failed for %s", sym, exc_info=True)
                unknown.add(sym)
                continue
            if warning is not None:
                result[sym] = warning
        if unknown:
            logger.warning(
                "Earnings date unknown for %d symbol(s): %s",
                len(unknown),
                ", ".join(sorted(unknown)),
            )
        return result, unknown
    finally:
        # A context manager waits for running lookups, undoing the timeout.
        # Running threads cannot be cancelled; let the briefing continue.
        pool.shutdown(wait=False, cancel_futures=True)


def _exclude_earnings_candidates(
    scan_results: Mapping[str, Any], warnings: dict[str, str]
) -> ScanResult:
    """Keep earnings plays in the directional lists, outside high conviction.

    Copy candidates because scan result lists share their dictionaries. The
    summary counts qualifiers beyond the capped high-conviction list too.
    """
    if not warnings:
        return cast(ScanResult, scan_results)
    result = dict(scan_results)
    excluded = set()
    for key in ("high_conviction_setups", "top_bullish", "top_bearish"):
        result[key] = []
        for candidate in scan_results.get(key, []):
            symbol = candidate["symbol"]
            if symbol in warnings:
                candidate = {**candidate, "earnings_warning": warnings[symbol]}
                if key == "high_conviction_setups" or passes_high_conviction_gate(candidate):
                    excluded.add(symbol)
            result[key].append(candidate)
    retained = []
    for candidate in result["high_conviction_setups"]:
        if candidate["symbol"] not in warnings:
            retained.append(candidate)
            continue
        key = "top_bullish" if candidate.get("composite_score", 0) >= 0 else "top_bearish"
        if not any(c["symbol"] == candidate["symbol"] for c in result[key]):
            result[key].append(candidate)
    result["high_conviction_setups"] = retained
    summary = scan_results.get("summary", {})
    result["summary"] = {
        **summary,
        "high_conviction": max(0, summary.get("high_conviction", 0) - len(excluded)),
    }
    return cast(ScanResult, result)


def _fetch_market_regime(source: DataSource, today: date | None = None) -> dict:
    """Fetch SPY history and compute the market regime; failures degrade to unknown.

    ``today`` is the briefing's Eastern calendar day (defaults to the wall
    clock's). Bars dated on or after it are excluded so a manual intraday run
    stays strictly causal — the check always reads the prior session's close.
    """
    try:
        spy_data = source.fetch("SPY", period="3mo")
        if today is None:
            today = datetime.now(MARKET_TZ).date()
        return compute_market_regime(spy_data, today=today)
    except Exception:
        logger.exception("Market regime check failed")
        return compute_market_regime(None)


def _option_market(
    source: DataSource,
    symbol: str,
    data: Any,
    price: float | None,
    *,
    target_dte: int,
    today: date,
) -> OptionMarket:
    """Fetch the chain nearest ``target_dte`` and summarise it (PDE-247).

    Any failure -- a source without options, a raising fetch, a malformed
    chain -- is reported as an unavailable block, so a pick is never dropped
    or demoted over option data.
    """
    try:
        chain = source.fetch_option_chain(symbol, target_dte=target_dte, today=today)
        if chain is None:
            return {"available": False, "reason": "no option chain available"}
        if price is None:
            price = float(data["Close"].iloc[-1])
        hv20 = float(calculate_historical_volatility(data, window=20).iloc[-1])
        return option_market_snapshot(chain, price=price, hv20=hv20, today=today)
    except Exception:
        logger.warning("  Option chain unavailable for %s", symbol, exc_info=True)
        return {"available": False, "reason": "option chain fetch failed"}


def _get_top_symbols(scan_results: Mapping[str, Any], max_count: int) -> list[str]:
    """Extract top candidate symbols from scan results for deep analysis."""
    symbols = []
    seen = set()

    # Prioritize high conviction setups
    for candidate in scan_results.get("high_conviction_setups", []):
        sym = candidate.get("symbol")
        if sym and sym not in seen:
            symbols.append(sym)
            seen.add(sym)

    # Then top bullish
    for candidate in scan_results.get("top_bullish", []):
        sym = candidate.get("symbol")
        if sym and sym not in seen:
            symbols.append(sym)
            seen.add(sym)

    # Then top bearish
    for candidate in scan_results.get("top_bearish", []):
        sym = candidate.get("symbol")
        if sym and sym not in seen:
            symbols.append(sym)
            seen.add(sym)

    return symbols[:max_count]


def _candidate_symbols(
    scan_results: Mapping[str, Any], deep_analyses: Sequence[OptionsAnalysis]
) -> set[str]:
    """Collect every symbol the briefing may mention, for ticker linkification."""
    symbols = {
        candidate["symbol"]
        for key in ("high_conviction_setups", "top_bullish", "top_bearish")
        for candidate in scan_results.get(key, [])
        if "symbol" in candidate
    }
    symbols.update(a["symbol"] for a in deep_analyses if "symbol" in a)
    return symbols


def build_earnings_preamble(warnings: dict[str, str], holding_period: int = 14) -> str:
    """Render the earnings-risk preamble prepended to the AI prompt.

    Returns an empty string when no displayed candidate has upcoming earnings.
    """
    if not warnings:
        return ""
    lines = [f"  - {sym}: {warn}" for sym, warn in sorted(warnings.items())]
    return (
        "\n\n**EARNINGS EVENT RISK** — the following candidates have earnings "
        f"within {holding_period} days. These are earnings plays — binary risk; "
        "never present them as high conviction. Keep them flagged in the regular list:\n"
        + "\n".join(lines)
        + "\n"
    )


def _config_errors(config: AgentConfig, dry_run: bool, no_ai: bool) -> list[str]:
    """Select the config errors that actually block this run mode.

    A dry run never emails, and --no-ai never calls a provider, so each mode
    ignores the corresponding provider or email errors. Scan errors always block.
    """
    errors = config.validate()
    return [
        error
        for error in errors
        if not (dry_run and error.startswith("EMAIL_"))
        and not (no_ai and error.startswith(("AI_PROVIDER", "AI_FALLBACK")))
    ]


def main() -> None:
    """Entry point for the morning briefing agent."""
    parser = argparse.ArgumentParser(description="Morning market briefing agent")
    parser.add_argument("--dry-run", action="store_true", help="Print to stdout, don't email")
    parser.add_argument("--no-ai", action="store_true", help="Skip AI generation, send raw data")
    args = parser.parse_args()

    config = AgentConfig.from_env()

    errors = _config_errors(config, dry_run=args.dry_run, no_ai=args.no_ai)
    if errors:
        for error in errors:
            logger.error("Config error: %s", error)
        sys.exit(1)

    try:
        result = asyncio.run(run_morning_briefing(config, dry_run=args.dry_run, no_ai=args.no_ai))
        if result.degraded:
            sys.exit(2)
    except Exception as e:
        logger.exception("Morning briefing failed critically")
        # Try to send error notification
        if not args.dry_run and config.email_from and config.email_password and config.email_to:
            try:
                creds = SmtpCreds.from_config(config)
                send_email(build_error_message(creds, str(e)), creds)
            except Exception:
                logger.exception("Failed to send error email")
        sys.exit(1)


if __name__ == "__main__":
    main()
