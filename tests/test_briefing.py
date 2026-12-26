"""Tests for the Briefing module: the one owner of the delivered document."""

import dataclasses
from datetime import date
from pathlib import Path

import pytest

from volume_price_analysis.agent.briefing import BriefingInputs, render, render_raw

_GOLDEN = Path(__file__).parent / "golden" / "briefing_body.md"

_BULLISH_REGIME = {
    "regime": "bullish",
    "spy_close": 500.0,
    "sma20": 494.07,
    "close_vs_sma_pct": 1.2,
    "as_of": "2026-09-03",
}


def _ledger_rows() -> list[dict]:
    """Two graded ledger picks: HIGH/aligned AAPL and MEDIUM/counter-regime TSLA."""

    def pick(symbol, conviction, regime_conflict):
        return {
            "schema": 1,
            "kind": "pick",
            "briefing_date": "2026-08-10",
            "symbol": symbol,
            "conviction": conviction,
            "regime_conflict": regime_conflict,
            "holding_period": 14,
        }

    def grade(symbol, horizon, signed_return, excess_return=None):
        # TSLA's grades are pre-benchmark rows: no excess, left out of the xs mean.
        extra = {} if excess_return is None else {"excess_return": excess_return}
        return {
            "schema": 1,
            "kind": "grade",
            "briefing_date": "2026-08-10",
            "symbol": symbol,
            "horizon": horizon,
            "signed_return": signed_return,
            **extra,
        }

    return [
        pick("AAPL", "HIGH", False),
        pick("TSLA", "MEDIUM", True),
        grade("AAPL", 5, 0.021, 0.011),
        grade("AAPL", 10, 0.034, 0.004),
        grade("AAPL", 14, 0.05, 0.02),
        grade("TSLA", 5, -0.012),
        grade("TSLA", 10, 0.008),
    ]


def _sector_row(sector, etf, rs_20d, rs_5d, rank) -> dict:
    return {
        "sector": sector,
        "etf": etf,
        "return_5d": None if rs_5d is None else rs_5d + 0.5,
        "return_20d": rs_20d + 1.5,
        "rs_5d": rs_5d,
        "rs_20d": rs_20d,
        "rank": rank,
    }


def golden_inputs(**overrides) -> BriefingInputs:
    """The inputs that render tests/golden/briefing_body.md."""
    scan = {
        "scan_parameters": {"symbols_scanned": 540},
        "summary": {
            "total_candidates": 3,
            "breadth": {
                "universe": "sp500",
                "symbols_counted": 498,
                "pct_above_sma20": 38.2,
                "pct_above_sma50": 44.6,
                "up_volume": 1.1e9,
                "down_volume": 1.6e9,
                "up_down_volume_ratio": 0.69,
                "new_highs": 9,
                "new_lows": 31,
                "net_new_highs": -22,
            },
            "sector_strength": [
                _sector_row("Consumer Discretionary", "XLY", 3.4, 1.2, 1),
                _sector_row("Information Technology", "XLK", 2.1, -0.4, 2),
                _sector_row("Financials", "XLF", -0.3, 0.2, 3),
                _sector_row("Utilities", "XLU", -1.8, None, 4),
                _sector_row("Energy", "XLE", -4.6, -2.0, 5),
            ],
        },
        "high_conviction_setups": [
            {
                "symbol": "AAPL",
                "composite_score": 5.2,
                "latest_price": 190.1,
                "atr": 3.0,
                "regime_conflict": "",
                "sector": "Information Technology",
            }
        ],
        "top_bullish": [
            {
                "symbol": "AAPL",
                "composite_score": 5.2,
                "latest_price": 190.1,
                "sector": "Information Technology",
            },
            {
                "symbol": "MSFT",
                "composite_score": 2.4,
                "signal_quality": "medium",
                "sector": "Information Technology",
            },
        ],
        "top_bearish": [
            {
                "symbol": "TSLA",
                "composite_score": -4.1,
                "latest_price": 240.55,
                "atr": 5.0,
                "regime_conflict": "bearish setup against a bullish tape",
                "sector": "Consumer Discretionary",
            }
        ],
    }
    deep = [
        {"symbol": "AAPL", "latest_price": 190.25, "earnings_warning": "EARNINGS in 5 day(s)"},
    ]
    inputs = BriefingInputs(
        scan_results=scan,
        deep_analyses=deep,
        regime=_BULLISH_REGIME,
        briefing_date=date(2026, 9, 4),
        elapsed_s=42.0,
        model_text=(
            "## Executive Summary\n\nTape is constructive.\n\n"
            "## Top Picks\n\n- **AAPL** @ $190.10 | Score +5.2 | bullish | Conviction: MEDIUM\n"
        ),
        ledger_rows=_ledger_rows(),
    )
    return dataclasses.replace(inputs, **overrides)


class TestRender:
    def test_matches_golden_file(self):
        # Normalise CRLF so a Windows checkout with autocrlf still compares.
        expected = _GOLDEN.read_text(encoding="utf-8").replace("\r\n", "\n")
        assert render(golden_inputs()) == expected, (
            "Email body layout changed. If intentional, regenerate tests/golden/"
            "briefing_body.md from render(golden_inputs()) and review the diff."
        )

    def test_option_market_footnote_sits_between_table_and_scorecard(self):
        market = {
            "available": True,
            "expiry": "2026-09-25",
            "days_to_expiry": 21,
            "atm_iv": 0.28,
            "iv_hv20_ratio": 0.7,
            "iv_vs_hv": "cheap",
            "expected_move_pct": 4.1,
            "atm_open_interest": 50,
            "atm_spread_pct": 3.0,
            "liquid": False,
            "liquidity_flags": ["low ATM open interest (<100 per leg)"],
        }
        deep = [{"symbol": "AAPL", "latest_price": 190.25, "option_market": market}]
        body = render(golden_inputs(deep_analyses=deep))
        footnote = "Options (ATM, expiry nearest the holding period):"
        assert body.index("## Pick Summary") < body.index(footnote) < body.index("## Scorecard")
        assert "- AAPL: 2026-09-25 (21 DTE) · ATM IV 28.0% · IV/HV20 0.70 (cheap)" in body
        assert "illiquid options" in body
        assert footnote not in render(golden_inputs())
        footer = body.split("\n---\n")[-1]
        assert "14-day holding period" in footer
        assert "sampled expiry 2026-09-25 (21 DTE)" in footer
        assert "option-based strategies" in footer
        assert "strategies are calibrated for approx. 14 DTE" not in footer
        assert "sampled expiry" not in render(golden_inputs())

    def test_footer_ignores_option_data_the_body_does_not_show(self):
        # A deep analysis with no matching pick never reaches the footnote,
        # so the footer must not claim its expiry either.
        market = {"available": True, "expiry": "2026-09-25", "days_to_expiry": 21}
        deep = [{"symbol": "NFLX", "option_market": market}]
        body = render(golden_inputs(deep_analyses=deep))
        assert "Options (ATM" not in body
        assert "sampled expiry" not in body
        assert "strategies are calibrated for approx. 14 DTE" in body

    def test_sector_line_sits_under_the_regime_header(self):
        body = render(golden_inputs())
        line = next(ln for ln in body.splitlines() if ln.startswith("**Leading / lagging"))
        assert body.index("**Market Regime:") < body.index(line) < body.index("## Pick Summary")
        assert "leading Consumer Discretionary (XLY) +3.4 (5d +1.2), Information" in line
        assert "lagging Energy (XLE) -4.6 (5d -2.0), Utilities (XLU) -1.8." in line
        assert "Financials" not in line  # 5 rows: two per side, never overlapping
        assert line in render_raw(golden_inputs())

    def test_sector_line_absent_without_sector_strength(self):
        scan = dict(golden_inputs().scan_results)
        scan["summary"] = {k: v for k, v in scan["summary"].items() if k != "sector_strength"}
        assert "Leading / lagging" not in render(golden_inputs(scan_results=scan))

    def test_counter_sector_pick_is_flagged_without_changing_conviction(self):
        body = render(golden_inputs())
        tsla = next(ln for ln in body.splitlines() if ln.startswith("| TSLA"))
        assert "| MEDIUM |" in tsla
        assert "counter-regime; counter-sector" in tsla
        aapl = next(ln for ln in body.splitlines() if ln.startswith("| AAPL"))
        assert "counter-sector" not in aapl

    def test_inputs_are_frozen(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            golden_inputs().model_text = "x"  # type: ignore[misc]


class TestRenderScorecard:
    """PDE-195: the scorecard sits under the pick table once the ledger has grades."""

    def test_section_follows_the_pick_table(self):
        body = render(golden_inputs())
        assert body.index("## Pick Summary") < body.index("## Scorecard")
        assert body.index("## Scorecard") < body.index("## Executive Summary")
        assert "| HIGH | 100% / +2.10% (xs +1.10%, n=1) | 100% / +3.40% (xs +0.40%, n=1) |" in body

    @pytest.mark.parametrize("rows", [[], _ledger_rows()[:2]], ids=["empty", "ungraded"])
    def test_absent_without_graded_rows(self, rows):
        body = render(golden_inputs(ledger_rows=rows))
        assert "Scorecard" not in body
        assert "|\n\n## Executive Summary" in body

    def test_absent_when_every_graded_pick_is_older_than_the_window(self):
        body = render(golden_inputs(briefing_date=date(2027, 3, 1)))
        assert "Scorecard" not in body

    def test_raw_body_has_no_scorecard(self):
        assert "Scorecard" not in render_raw(golden_inputs())


class TestRenderFallback:
    """model_text None: the same template wraps a programmatic body."""

    def _body(self) -> str:
        return render(
            golden_inputs(
                model_text=None,
                scan_results={
                    "summary": {
                        "total_candidates": 2,
                        "bullish_setups": 1,
                        "bearish_setups": 1,
                        "high_conviction": 1,
                    },
                    "high_conviction_setups": [{"symbol": "AAPL", "composite_score": 5.2}],
                    "top_bullish": [{"symbol": "AAPL", "composite_score": 5.2}],
                    "top_bearish": [{"symbol": "TSLA", "composite_score": -2.0}],
                },
                deep_analyses=[
                    {
                        "symbol": "AAPL",
                        "latest_price": 150.0,
                        "composite_signal": {"score": 5.5, "recommendation": "strong_bullish"},
                    },
                    {
                        "symbol": "TSLA",
                        "latest_price": 240.5,
                        "composite_signal": {"score": -2.0, "recommendation": "bearish"},
                    },
                ],
                regime={
                    "regime": "bearish",
                    "spy_close": 550.0,
                    "sma20": 560.0,
                    "close_vs_sma_pct": -1.8,
                    "as_of": "2026-09-03",
                },
            )
        )

    def test_fallback_body_sits_between_table_and_footer(self):
        body = self._body()
        expected = (
            "## Fallback Briefing (AI unavailable)\n\n"
            "**Candidates found:** 2\n"
            "**Bullish setups:** 1\n"
            "**Bearish setups:** 1\n"
            "**High conviction:** 1\n\n"
            "## Top Candidates\n\n"
            "- **AAPL** @ $150.00 | Score: 5.5 | strong_bullish | ⚠️ counter-regime setup\n"
            "- **TSLA** @ $240.50 | Score: -2.0 | bearish"
            "\n\n---\n"
        )
        assert expected in body
        assert body.index("## Pick Summary") < body.index("## Fallback Briefing")

    def test_one_h1_and_the_dated_title(self):
        body = self._body()
        assert body.startswith("# Morning Market Briefing — Friday, September 4, 2026\n\n")
        assert sum(line.startswith("# ") for line in body.splitlines()) == 1

    def test_header_counts_the_flagged_pick(self):
        body = self._body()
        assert body.splitlines()[2].startswith("**Market Regime: BEARISH**")
        assert "1 high-conviction pick flagged as counter-regime." in body


class TestRenderFooter:
    def test_reports_scanned_and_found_separately(self):
        body = render(golden_inputs())
        assert "540 symbols scanned | 3 candidates found | 1 deep analyses*" in body

    def test_omits_scanned_count_when_absent(self):
        body = render(golden_inputs(scan_results={"summary": {"total_candidates": 3}}))
        assert "symbols scanned" not in body
        assert "*Generated in 42.0s | 3 candidates found | 1 deep analyses*" in body

    def test_names_the_fallback_provider_when_it_wrote_the_briefing(self):
        note = "AI: anthropic (fallback; gemini failed: APIError 503)"
        body = render(golden_inputs(ai_note=note))
        assert body.endswith(f"1 deep analyses | {note}*")

    def test_no_ai_note_by_default(self):
        assert "AI:" not in render(golden_inputs()).split("---")[-1]


class TestRenderUnknownRegime:
    def test_header_says_unknown_and_nothing_is_flagged(self):
        body = render(golden_inputs(regime={"regime": "unknown", "reason": "regime check failed"}))
        assert body.splitlines()[2] == (
            "**Market Regime: UNKNOWN** — regime check unavailable (regime check failed)."
        )
        tsla = "| TSLA | bearish | MEDIUM | -4.10 | 240.55 | counter-regime; counter-sector |"
        assert tsla in body


class TestRenderRaw:
    """The no-AI body: regime header, then the raw scan and deep-analysis JSON."""

    def test_exact_body(self):
        inputs = golden_inputs(
            model_text=None,
            scan_results={"summary": {"total_candidates": 1}, "top_bullish": []},
            deep_analyses=[{"symbol": "AAPL", "score": 4.5}, {"score": 2.0}],
            regime={"regime": "unknown", "reason": "SPY data unavailable"},
        )
        expected = (
            "**Market Regime: UNKNOWN** — regime check unavailable (SPY data unavailable).\n\n"
            "# Morning Market Scan Results\n\n"
            "```json\n"
            "{\n"
            '  "summary": {\n'
            '    "total_candidates": 1\n'
            "  },\n"
            '  "top_bullish": [],\n'
            '  "market_regime": {\n'
            '    "regime": "unknown",\n'
            '    "reason": "SPY data unavailable"\n'
            "  },\n"
            '  "high_conviction_setups": []\n'
            "}\n"
            "```\n\n"
            "# Deep Analysis Results\n\n"
            "## AAPL\n"
            "```json\n"
            "{\n"
            '  "symbol": "AAPL",\n'
            '  "score": 4.5\n'
            "}\n"
            "```\n\n"
            "## Unknown\n"
            "```json\n"
            "{\n"
            '  "score": 2.0\n'
            "}\n"
            "```\n\n"
        )
        assert render_raw(inputs) == expected

    def test_no_deep_section_without_analyses(self):
        body = render_raw(golden_inputs(deep_analyses=[]))
        assert "Deep Analysis Results" not in body
        assert body.startswith("**Market Regime: BULLISH (narrow)**")
