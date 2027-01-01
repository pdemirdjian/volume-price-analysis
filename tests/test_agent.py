"""Tests for the morning briefing agent."""

import email
import json
import logging
import smtplib
import ssl
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from volume_price_analysis.agent.ai_client import (
    _TRUNCATION_WARNING,
    AI_RETRY_ATTEMPTS,
    MAX_OUTPUT_TOKENS,
    PROVIDERS,
    SYSTEM_PROMPT,
    BriefingRequest,
    BriefingResult,
    _drop_superseded_scan_fields,
    _project_deep_analysis,
    _project_scan_results,
    build_briefing_prompt,
    find_ungrounded_levels,
    find_ungrounded_tickers,
    format_briefing_date,
    generate_anthropic,
    generate_briefing,
    generate_gemini,
    is_transient_ai_error,
    resolve_model,
    strip_date_placeholders,
)
from volume_price_analysis.agent.config import MAX_DEEP_ANALYSIS_CAP, AgentConfig
from volume_price_analysis.agent.email_sender import (
    SmtpCreds,
    _linkify_tickers,
    _parse_recipients,
    build_briefing_message,
    build_error_message,
    send_email,
)
from volume_price_analysis.agent.morning_agent import (
    BriefingRunResult,
    _candidate_symbols,
    _check_earnings,
    _config_errors,
    _fetch_earnings_warnings,
    _get_top_symbols,
    build_earnings_preamble,
    main,
    run_morning_briefing,
)
from volume_price_analysis.agent.picks import build_picks
from volume_price_analysis.data_fetcher import (
    EarningsDateUnknownError,
    InMemoryDataSource,
    YFinanceDataSource,
)

# A minimal frame standing in for fetched history. These tests mock
# run_options_analysis, so only the fetch succeeding matters.
_STUB_FRAME = pd.DataFrame(
    {
        "Date": pd.date_range("2026-01-01", periods=5),
        "Open": [100.0] * 5,
        "High": [101.0] * 5,
        "Low": [99.0] * 5,
        "Close": [100.0] * 5,
        "Volume": [1_000_000] * 5,
    }
)


def _briefing_result(degraded=False, reason=None):
    """Stand-in for run_morning_briefing's return value in main() tests."""
    return BriefingRunResult(
        degraded=degraded,
        reason=reason,
        regime={"regime": "bullish"},
        symbols_analyzed=["AAPL"],
        email_sent=True,
    )


def agent_source(symbols=(), *, spy=None, earnings=None, errors=None):
    """Build the DataSource run_morning_briefing should use.

    Injecting one keeps the whole pipeline — scan, SPY regime fetch, per-symbol
    fetches, earnings guard — off the network without patching import paths.
    Symbols absent from ``frames`` fail exactly as they would in production.
    """
    frames = dict.fromkeys(symbols, _STUB_FRAME)
    if spy is not None:
        frames["SPY"] = spy
    return InMemoryDataSource(frames=frames, earnings=earnings, errors=errors)


class TestAgentConfig:
    """Test configuration loading and validation."""

    def test_from_env_loads_required_vars(self, monkeypatch):
        monkeypatch.setenv("AI_PROVIDER", "gemini")
        monkeypatch.setenv("AI_PROVIDER_API_KEY", "test-key")
        monkeypatch.setenv("EMAIL_FROM", "test@example.com")
        monkeypatch.setenv("EMAIL_PASSWORD", "test-password")
        monkeypatch.setenv("EMAIL_TO", "recipient@example.com")

        config = AgentConfig.from_env()
        assert config.ai_provider == "gemini"
        assert config.ai_provider_api_key == "test-key"
        assert config.email_from == "test@example.com"
        assert config.email_password == "test-password"
        assert config.email_to == "recipient@example.com"

    def test_from_env_anthropic_provider(self, monkeypatch):
        monkeypatch.setenv("AI_PROVIDER", "anthropic")
        monkeypatch.setenv("AI_PROVIDER_API_KEY", "sk-test-key")

        config = AgentConfig.from_env()
        assert config.ai_provider == "anthropic"
        assert config.ai_provider_api_key == "sk-test-key"

    def test_from_env_uses_defaults(self):
        assert AgentConfig.from_env() == AgentConfig()

    def test_from_env_overrides_defaults(self, monkeypatch):
        monkeypatch.setenv("SCAN_UNIVERSE", "tech")
        monkeypatch.setenv("MAX_DEEP_ANALYSIS", "10")
        monkeypatch.setenv("EMAIL_SMTP_PORT", "465")

        config = AgentConfig.from_env()
        assert config.scan_universe == "tech"
        assert config.max_deep_analysis == 10
        assert config.email_smtp_port == 465

    def test_from_env_handles_invalid_int(self, monkeypatch):
        monkeypatch.setenv("EMAIL_SMTP_PORT", "not_a_number")
        monkeypatch.setenv("MAX_DEEP_ANALYSIS", "abc")

        config = AgentConfig.from_env()
        assert config.email_smtp_port == 587
        assert config.max_deep_analysis == 5

    def test_from_env_rejects_nonpositive_max_deep(self, monkeypatch):
        monkeypatch.setenv("MAX_DEEP_ANALYSIS", "0")
        assert AgentConfig.from_env().max_deep_analysis == 5

        monkeypatch.setenv("MAX_DEEP_ANALYSIS", "-3")
        assert AgentConfig.from_env().max_deep_analysis == 5

    def test_from_env_clamps_oversized_max_deep(self, monkeypatch):
        monkeypatch.setenv("MAX_DEEP_ANALYSIS", "1000")
        assert AgentConfig.from_env().max_deep_analysis == MAX_DEEP_ANALYSIS_CAP

    def test_validate_missing_api_key(self):
        config = AgentConfig(
            ai_provider="gemini",
            email_from="a@b.com",
            email_password="pass",
            email_to="c@d.com",
        )
        errors = config.validate()
        assert len(errors) == 1
        assert "AI_PROVIDER_API_KEY" in errors[0]

    def test_validate_ollama_needs_no_api_key(self):
        config = AgentConfig(
            ai_provider="ollama", email_from="a@b.com", email_password="pass", email_to="c@d.com"
        )
        assert config.validate() == []

    def test_validate_invalid_provider(self):
        config = AgentConfig(
            ai_provider="openai",
            ai_provider_api_key="key",
            email_from="a@b.com",
            email_password="pass",
            email_to="c@d.com",
        )
        errors = config.validate()
        assert any("AI_PROVIDER" in e for e in errors)

    def test_validate_missing_email(self):
        config = AgentConfig(ai_provider="gemini", ai_provider_api_key="key")
        errors = config.validate()
        assert any("EMAIL_FROM" in e for e in errors)
        assert any("EMAIL_PASSWORD" in e for e in errors)
        assert any("EMAIL_TO" in e for e in errors)

    def test_validate_all_present(self):
        config = AgentConfig(
            ai_provider="gemini",
            ai_provider_api_key="test-key",
            email_from="a@b.com",
            email_password="pass",
            email_to="c@d.com",
        )
        errors = config.validate()
        assert len(errors) == 0

    def test_validate_rejects_out_of_range_max_deep(self):
        base = {
            "ai_provider": "gemini",
            "ai_provider_api_key": "test-key",
            "email_from": "a@b.com",
            "email_password": "pass",
            "email_to": "c@d.com",
        }
        errors = AgentConfig(**base, max_deep_analysis=0).validate()
        assert any("max_deep_analysis" in e for e in errors)

        errors = AgentConfig(**base, max_deep_analysis=MAX_DEEP_ANALYSIS_CAP + 1).validate()
        assert any("max_deep_analysis" in e for e in errors)

        assert AgentConfig(**base, max_deep_analysis=MAX_DEEP_ANALYSIS_CAP).validate() == []

    def test_validate_all_present_anthropic(self):
        config = AgentConfig(
            ai_provider="anthropic",
            ai_provider_api_key="sk-test",
            email_from="a@b.com",
            email_password="pass",
            email_to="c@d.com",
        )
        errors = config.validate()
        assert len(errors) == 0


class TestAgentConfigFallback:
    """PDE-338: optional second provider tried when the primary fails."""

    _BASE = {
        "ai_provider": "gemini",
        "ai_provider_api_key": "k",
        "email_from": "a@b.com",
        "email_password": "p",
        "email_to": "c@d.com",
    }

    def test_unset_by_default(self):
        config = AgentConfig.from_env()
        assert (config.ai_fallback_provider, config.ai_fallback_api_key) == ("", "")
        assert config.ai_fallback_model == ""

    def test_from_env_reads_fallback_vars(self, monkeypatch):
        monkeypatch.setenv("AI_FALLBACK_PROVIDER", "Anthropic")
        monkeypatch.setenv("AI_FALLBACK_API_KEY", "sk-fallback")
        monkeypatch.setenv("AI_FALLBACK_MODEL", "claude-x")
        config = AgentConfig.from_env()
        assert config.ai_fallback_provider == "anthropic"
        assert config.ai_fallback_api_key == "sk-fallback"
        assert config.ai_fallback_model == "claude-x"

    def test_valid_fallback_has_no_errors(self):
        config = AgentConfig(
            **self._BASE, ai_fallback_provider="anthropic", ai_fallback_api_key="sk"
        )
        assert config.validate() == []

    def test_ollama_fallback_needs_no_key(self):
        assert AgentConfig(**self._BASE, ai_fallback_provider="ollama").validate() == []

    def test_invalid_fallback_provider(self):
        errors = AgentConfig(
            **self._BASE, ai_fallback_provider="openai", ai_fallback_api_key="k"
        ).validate()
        assert len(errors) == 1
        assert errors[0].startswith("AI_FALLBACK_PROVIDER='openai' is invalid")

    def test_fallback_provider_requires_key(self):
        errors = AgentConfig(**self._BASE, ai_fallback_provider="anthropic").validate()
        assert errors == ["AI_FALLBACK_API_KEY is required when AI_FALLBACK_PROVIDER is set"]

    def test_key_or_model_without_provider_is_an_error(self):
        for field in ("ai_fallback_api_key", "ai_fallback_model"):
            errors = AgentConfig(**self._BASE, **{field: "x"}).validate()
            assert errors == [
                "AI_FALLBACK_PROVIDER is required when AI_FALLBACK_API_KEY or "
                "AI_FALLBACK_MODEL is set"
            ]

    def test_repr_masks_fallback_key(self):
        config = AgentConfig(ai_fallback_provider="anthropic", ai_fallback_api_key="sk-secret")
        assert "sk-secret" not in repr(config)
        assert "ai_fallback_provider='anthropic'" in repr(config)

    def test_no_ai_ignores_fallback_errors(self):
        config = AgentConfig(**self._BASE, ai_fallback_provider="openai")
        assert _config_errors(config, dry_run=False, no_ai=True) == []
        assert _config_errors(config, dry_run=False, no_ai=False) != []


class TestGetTopSymbols:
    """Test symbol extraction from scan results."""

    def test_prioritizes_high_conviction(self):
        scan_results = {
            "high_conviction_setups": [
                {"symbol": "NVDA"},
                {"symbol": "AAPL"},
            ],
            "top_bullish": [
                {"symbol": "MSFT"},
                {"symbol": "NVDA"},  # duplicate
            ],
            "top_bearish": [
                {"symbol": "TSLA"},
            ],
        }
        symbols = _get_top_symbols(scan_results, 3)
        assert symbols == ["NVDA", "AAPL", "MSFT"]

    def test_deduplicates(self):
        scan_results = {
            "high_conviction_setups": [{"symbol": "AAPL"}],
            "top_bullish": [{"symbol": "AAPL"}, {"symbol": "MSFT"}],
            "top_bearish": [{"symbol": "MSFT"}, {"symbol": "TSLA"}],
        }
        symbols = _get_top_symbols(scan_results, 10)
        assert len(symbols) == len(set(symbols))

    def test_skips_candidates_without_symbol(self):
        scan_results = {
            "high_conviction_setups": [{"score": 9.0}, {"symbol": "AAPL"}],
            "top_bullish": [{}, {"symbol": "MSFT"}],
            "top_bearish": [{"direction": "bearish"}, {"symbol": "TSLA"}],
        }
        assert _get_top_symbols(scan_results, 10) == ["AAPL", "MSFT", "TSLA"]

    def test_respects_max_count(self):
        scan_results = {
            "high_conviction_setups": [{"symbol": f"SYM{i}"} for i in range(10)],
            "top_bullish": [],
            "top_bearish": [],
        }
        symbols = _get_top_symbols(scan_results, 3)
        assert len(symbols) == 3

    def test_handles_empty_results(self):
        scan_results = {
            "high_conviction_setups": [],
            "top_bullish": [],
            "top_bearish": [],
        }
        symbols = _get_top_symbols(scan_results, 5)
        assert symbols == []


class TestCandidateSymbols:
    """Test symbol collection for ticker linkification."""

    def test_collects_from_all_lists(self):
        scan_results = {
            "high_conviction_setups": [{"symbol": "NVDA"}],
            "top_bullish": [{"symbol": "AAPL"}, {"symbol": "NVDA"}],
            "top_bearish": [{"symbol": "TSLA"}],
        }
        deep_analyses = [{"symbol": "MSFT"}, {"score": 1.0}]
        assert _candidate_symbols(scan_results, deep_analyses) == {
            "NVDA",
            "AAPL",
            "TSLA",
            "MSFT",
        }

    def test_handles_empty_results(self):
        assert _candidate_symbols({}, []) == set()


def _full_deep_analysis():
    """A representative run_options_analysis-shaped dict for projection tests."""
    return {
        "symbol": "AAPL",
        "analysis_type": "Options Trading (14-Day Optimized)",
        "period": "2024-01-01 to 2024-03-01",
        "latest_price": 150.25,
        "headline": {
            "recommendation": "bullish",
            "composite_score": 4.2,
            "signal_quality": "high",
            "rationale": (
                "Bullish (score +4.2/10, high signal quality): price vs VWAP aligned bullish."
            ),
        },
        "parameters": {"holding_period": 14, "mfi_period": 7, "volume_window": 10},
        "composite_signal": {
            "score": 4.2,
            "recommendation": "bullish",
            "action": "Consider call options or call spreads",
            "signal_quality": "high",
            "quality_note": "Strong trend supports directional trades",
            "score_breakdown": {"price_vs_vwap": 2, "obv_momentum": 2, "rsi": 1},
        },
        "trend_analysis": {
            "adx": {
                "value": 31.5,
                "plus_di": 28.0,
                "minus_di": 12.0,
                "trend_strength": "strong",
                "trend_direction": "bullish",
                "adx_slope": "rising",
                "interpretation": "Strong bullish trend",
            },
            "rsi": {
                "value": 58.0,
                "condition": "neutral",
                "divergence_type": "none",
                "divergence_signal": "none",
                "interpretation": "Momentum neutral",
            },
        },
        "volume_indicators": {
            "obv": {"value": 123456789.0, "trend": "increasing", "short_term_momentum": "bullish"},
            "accumulation_distribution": {
                "value": 98765.0,
                "trend": "increasing",
                "signal": "institutional_buying",
            },
            "vpt": {"value": 4567.0, "trend": "increasing", "volume_conviction": "strong"},
            "mfi": {"value": 62.0, "condition": "Neutral", "options_signal": "neutral"},
            "cmf": {"value": 0.15, "signal": "neutral"},
            "relative_volume": {"current_rvol": 1.4, "significance": "elevated"},
            "volume_breakout": {"is_breakout": False, "direction": "none"},
        },
        "volatility_analysis": {
            "iv_percentile_proxy": {
                "percentile": 45.0,
                "hv_percentile": 45.0,
                "basis": "historical_volatility",
                "is_proxy": True,
                "current_hv": 0.22,
                "hv_range": "15.0% - 30.0%",
                "interpretation": "mid",
                "options_implication": "fairly priced",
                "strategy_suggestion": "debit spreads",
            },
            "expected_move": {
                "dollars": 7.5,
                "percent": 5.0,
                "upper_target": 157.75,
                "lower_target": 142.75,
                "targets": {},
                "strike_guidance": "near ATM",
                "interpretation": "moderate move",
            },
            "atr": {
                "value": 3.2,
                "daily_range": "±$3.20",
                "stop_loss_suggestion": "$143.85 to $145.45",
            },
            "bollinger_bands": {
                "upper": 158.0,
                "middle": 150.0,
                "lower": 142.0,
                "percent_b": 0.6,
                "bandwidth": 0.1,
                "squeeze_detected": False,
                "position": "neutral",
            },
        },
        "volume_profile": {
            "point_of_control": 149.0,
            "value_area_high": 153.0,
            "value_area_low": 145.0,
            "current_position": "in_value_area",
            "interpretation": "balanced",
            "strike_selection_guidance": {"poc_strike": "$149.00 - Highest probability"},
        },
        "time_decay": {"days_to_expiration": 14, "theta_risk": "moderate", "theta_note": "monitor"},
        "volume_trends": {"divergence_detected": False, "divergence_type": "none"},
        "options_insights": [
            "BULLISH: Composite score 4.2/10 - Consider call options or bull spreads",
            "STRONG TREND: ADX at 31.5 (bullish)",
        ],
    }


class TestProjectScanResults:
    """Test the curated scan-results projection (O3)."""

    def test_keeps_curated_keys(self):
        scan = {
            "scan_parameters": {"universe": "full_market"},
            "summary": {"total_candidates": 2},
            "high_conviction_setups": [{"symbol": "NVDA"}],
            "top_bullish": [{"symbol": "AAPL"}],
            "top_bearish": [{"symbol": "TSLA"}],
        }
        projected = _project_scan_results(scan)
        assert set(projected) == {
            "scan_parameters",
            "summary",
            "high_conviction_setups",
            "top_bullish",
            "top_bearish",
        }

    def test_drops_raw_error_list(self):
        scan = {
            "summary": {"total_candidates": 1, "errors": 3},
            "errors": [{"symbol": "BADX", "error": "delisted traceback noise"}],
        }
        projected = _project_scan_results(scan)
        # The verbose per-symbol error list is noise; the count stays in summary.
        assert "errors" not in projected
        assert projected["summary"]["errors"] == 3

    def test_omits_absent_keys(self):
        assert _project_scan_results({"summary": {}}) == {"summary": {}}

    def test_keeps_regime_fields(self):
        scan = {
            "summary": {"total_candidates": 1},
            "market_regime": {"regime": "bearish", "spy_close": 550.0},
            "high_conviction_setups": [
                {"symbol": "AAPL", "regime_conflict": "bullish setup against a bearish tape"}
            ],
        }
        projected = _project_scan_results(scan)
        assert projected["market_regime"]["regime"] == "bearish"
        assert projected["high_conviction_setups"][0]["regime_conflict"]


class TestDropSupersededScanFields:
    """Scan-level targets must be dropped for symbols that have a deep analysis."""

    def _scan(self):
        return {
            "summary": {"total_candidates": 2},
            "top_bullish": [
                {
                    "symbol": "BSX",
                    "composite_score": -4.0,
                    "expected_move_pct": 6.4,
                    "key_levels": {"upper_target": 45.8, "lower_target": 40.32},
                },
                {
                    "symbol": "AAPL",
                    "composite_score": 3.0,
                    "expected_move_pct": 4.1,
                    "key_levels": {"upper_target": 160.0, "lower_target": 148.0},
                },
            ],
        }

    def test_strips_targets_for_deep_analyzed_symbols(self):
        result = _drop_superseded_scan_fields(self._scan(), [{"symbol": "BSX"}])
        bsx, aapl = result["top_bullish"]
        # BSX has a deep analysis: its scan targets would conflict, so drop them.
        assert "key_levels" not in bsx
        assert "expected_move_pct" not in bsx
        assert bsx["composite_score"] == -4.0
        # AAPL has no deep analysis: its scan targets are the only ones, keep them.
        assert aapl["key_levels"]["lower_target"] == 148.0
        assert aapl["expected_move_pct"] == 4.1

    def test_does_not_mutate_input(self):
        scan = self._scan()
        _drop_superseded_scan_fields(scan, [{"symbol": "BSX"}])
        assert "key_levels" in scan["top_bullish"][0]

    def test_no_deep_analyses_returns_unchanged(self):
        scan = self._scan()
        assert _drop_superseded_scan_fields(scan, []) is scan

    def test_handles_malformed_entries(self):
        scan = {"top_bullish": "not-a-list", "top_bearish": [None, {"symbol": "BSX"}]}
        result = _drop_superseded_scan_fields(scan, [{"symbol": "BSX"}, "junk", {}])
        assert result["top_bullish"] == "not-a-list"
        assert result["top_bearish"][0] is None


class TestProjectDeepAnalysis:
    """Test the curated deep-analysis projection (O3)."""

    def test_keeps_high_signal_sections(self):
        projected = _project_deep_analysis(_full_deep_analysis())
        assert projected["symbol"] == "AAPL"
        assert projected["latest_price"] == 150.25
        for key in (
            "headline",
            "composite",
            "trend",
            "volatility",
            "key_levels",
            "volume_signals",
            "insights",
        ):
            assert key in projected

    def test_drops_internal_noise(self):
        projected = _project_deep_analysis(_full_deep_analysis())
        # Internal scoring detail and tuning params are not briefing-relevant.
        assert "parameters" not in projected
        assert "score_breakdown" not in projected.get("composite", {})
        # Raw indicator magnitudes (OBV/AD absolute values) are dropped.
        flat = json.dumps(projected)
        assert "123456789" not in flat
        assert "plus_di" not in flat

    def test_carries_hv_honest_levels(self):
        projected = _project_deep_analysis(_full_deep_analysis())
        # Key tradeable levels survive: support/resistance and HV percentile.
        assert projected["key_levels"]["point_of_control"] == 149.0
        assert projected["volatility"]["hv_percentile"] == 45.0
        assert projected["volatility"]["upper_target"] == 157.75

    def test_handles_minimal_dict(self):
        # Sparse dicts (e.g. fallback paths/tests) must not raise.
        assert _project_deep_analysis({"symbol": "MSFT"}) == {"symbol": "MSFT"}

    def test_handles_missing_symbol(self):
        projected = _project_deep_analysis({"latest_price": 10.0})
        assert projected["symbol"] == "Unknown"

    def test_handles_malformed_nested_values(self):
        # A section present but holding non-dict (scalar) values must degrade
        # gracefully, not raise AttributeError.
        malformed = {
            "symbol": "X",
            "trend_analysis": {"adx": 14.5, "rsi": "n/a"},
            "volatility_analysis": "unexpected",
            "volume_indicators": {"obv": 123, "cmf": None},
        }
        projected = _project_deep_analysis(malformed)
        assert projected["symbol"] == "X"
        assert projected["trend"]["adx"] is None
        assert projected["volume_signals"]["obv_trend"] is None


class TestBuildBriefingPrompt:
    """Test that _build_user_message emits the curated projection (O3)."""

    def test_curated_message_is_smaller_than_raw_dump(self, sample_stock_data):
        from volume_price_analysis.analysis import run_options_analysis

        analysis = run_options_analysis("TEST", sample_stock_data)
        scan = {
            "scan_parameters": {"universe": "full_market"},
            "summary": {"total_candidates": 1, "high_conviction": 1, "errors": 0},
            "high_conviction_setups": [{"symbol": "TEST", "composite_score": 4.0}],
            "top_bullish": [{"symbol": "TEST", "composite_score": 4.0}],
            "top_bearish": [],
            "errors": [],
        }
        curated = build_briefing_prompt(scan, [analysis])
        raw_dump = f"{json.dumps(scan, default=str)}{json.dumps(analysis, default=str)}"
        # The whole point of O3: meaningfully less text than the raw JSON dump.
        assert len(curated) < len(raw_dump)
        # But the essential symbol and headline call still survive.
        assert "TEST" in curated
        assert analysis["headline"]["recommendation"] in curated

    def test_excludes_score_breakdown_noise(self, sample_stock_data):
        from volume_price_analysis.analysis import run_options_analysis

        analysis = run_options_analysis("TEST", sample_stock_data)
        curated = build_briefing_prompt({"summary": {}}, [analysis])
        # Internal scoring detail is dropped from the model-facing prompt.
        assert "score_breakdown" not in curated
        assert "plus_di" not in curated

    def test_deep_analyzed_symbol_gets_single_target_source(self):
        # A symbol with a deep analysis must not also carry scan-level targets:
        # the two are computed from different data windows and the model would
        # cite both (e.g. "$40.32 scan target" vs "$39.75 lower target").
        scan = {
            "summary": {"total_candidates": 1},
            "top_bearish": [
                {
                    "symbol": "BSX",
                    "expected_move_pct": 6.4,
                    "key_levels": {"upper_target": 45.8, "lower_target": 40.32},
                }
            ],
        }
        deep = {
            "symbol": "BSX",
            "volatility_analysis": {
                "expected_move": {"upper_target": 46.37, "lower_target": 39.75},
            },
        }
        curated = build_briefing_prompt(scan, [deep])
        assert "40.32" not in curated
        assert "39.75" in curated


def _request(user_content="prompt", model="model", api_key="key", **kwargs) -> BriefingRequest:
    """A provider request whose system prompt is distinguishable from the module's."""
    return BriefingRequest(
        system_prompt=kwargs.pop("system_prompt", "System prompt under test"),
        user_content=user_content,
        model=model,
        api_key=api_key,
        **kwargs,
    )


class _FakeProvider:
    """Records the BriefingRequest objects a provider is handed.

    ``errors`` are raised (in order) before the text is returned, so a test can
    script transient failures ahead of a recovery.
    """

    def __init__(self, text="# Morning Briefing\nTest content", errors=()):
        self.text = text
        self.errors = list(errors)
        self.requests: list[BriefingRequest] = []

    def __call__(self, request: BriefingRequest) -> str:
        self.requests.append(request)
        if self.errors:
            raise self.errors.pop(0)
        return self.text

    @property
    def user_content(self):
        return self.requests[-1].user_content


class TestGenerateBriefing:
    """generate_briefing orchestrates prompt + provider + grounding check."""

    def test_returns_provider_text(self):
        provider = _FakeProvider()

        result = generate_briefing(
            scan_results={"summary": {"total_candidates": 5}},
            deep_analyses=[],
            provider=provider,
            model="test-model",
            api_key="test-key",
        )

        assert isinstance(result, BriefingResult)
        assert "Morning Briefing" in result.text
        assert result.ungrounded_tickers == []

    def test_passes_model_and_key_through(self):
        provider = _FakeProvider()

        generate_briefing(
            scan_results={},
            deep_analyses=[],
            provider=provider,
            model="some-model",
            api_key="sk-test",
        )

        request = provider.requests[0]
        assert request.model == "some-model"
        assert request.api_key == "sk-test"

    def test_request_carries_system_prompt_and_token_budget(self):
        provider = _FakeProvider()

        generate_briefing(
            scan_results={}, deep_analyses=[], provider=provider, model="m", api_key="k"
        )
        generate_briefing(
            scan_results={},
            deep_analyses=[],
            provider=provider,
            model="m",
            api_key="k",
            max_tokens=512,
        )

        assert [r.system_prompt for r in provider.requests] == [SYSTEM_PROMPT] * 2
        assert [r.max_tokens for r in provider.requests] == [MAX_OUTPUT_TOKENS, 512]

    def test_request_repr_hides_the_api_key(self):
        assert "sk-secret" not in repr(_request(api_key="sk-secret"))

    def test_includes_scan_data_in_prompt(self):
        provider = _FakeProvider(text="briefing")

        generate_briefing(
            scan_results={
                "summary": {"total_candidates": 1, "high_conviction": 1},
                "high_conviction_setups": [{"symbol": "NVDA", "composite_score": 6.2}],
            },
            deep_analyses=[{"symbol": "AAPL"}],
            provider=provider,
            model="m",
            api_key="k",
        )

        # Curated high-signal data reaches the model: candidate + deep symbols.
        assert "AAPL" in provider.user_content
        assert "NVDA" in provider.user_content
        assert "total_candidates" in provider.user_content

    def test_includes_earnings_preamble(self):
        provider = _FakeProvider(text="briefing")

        generate_briefing(
            scan_results={},
            deep_analyses=[],
            provider=provider,
            model="m",
            api_key="k",
            earnings_preamble="**EARNINGS EVENT RISK** — NVDA reports tomorrow.",
        )

        assert "EARNINGS EVENT RISK" in provider.user_content

    def test_provider_error_propagates(self):
        def boom(request):
            raise RuntimeError("provider down")

        with pytest.raises(RuntimeError, match="provider down"):
            generate_briefing(
                scan_results={},
                deep_analyses=[],
                provider=boom,
                model="m",
                api_key="k",
            )


class TestProviderRegistry:
    """PROVIDERS maps AI_PROVIDER names onto the production adapters."""

    def test_registry_contents(self):
        assert PROVIDERS["anthropic"] is generate_anthropic
        assert PROVIDERS["gemini"] is generate_gemini

    def test_registry_covers_every_valid_config_provider(self):
        # config.AgentConfig.validate() is the single validator of names.
        assert set(PROVIDERS) == {"gemini", "anthropic", "ollama"}

    def test_resolve_model_defaults_per_provider(self):
        assert resolve_model("gemini") == "gemini-3.8-flash"
        assert resolve_model("anthropic") == "claude-sonnet-4-6"
        assert resolve_model("ollama") == "qwen3.8:27b"

    def test_resolve_model_honours_explicit_override(self):
        assert resolve_model("gemini", "gemini-flash") == "gemini-flash"


class TestGenerateOllamaAdapter:
    """HTTP-level tests for the Ollama adapter."""

    @staticmethod
    def _run(mocker, monkeypatch, payload):
        import io

        from volume_price_analysis.agent.ai_client import BriefingRequest, generate_ollama

        monkeypatch.setenv("OLLAMA_HOST", "http://ollama.test:11434/")
        urlopen = mocker.patch(
            "urllib.request.urlopen", return_value=io.BytesIO(json.dumps(payload).encode())
        )
        req = BriefingRequest(
            system_prompt="sys", user_content="data", model="m", api_key="", max_tokens=99
        )
        return generate_ollama(req), urlopen.call_args.args[0]

    def test_sends_chat_request_and_returns_text(self, mocker, monkeypatch):
        text, sent = self._run(
            mocker, monkeypatch, {"message": {"content": "brief"}, "done_reason": "stop"}
        )
        assert text == "brief"
        assert sent.full_url == "http://ollama.test:11434/api/chat"
        body = json.loads(sent.data)
        assert body["model"] == "m" and body["stream"] is False and body["truncate"] is False
        assert body["options"]["num_predict"] == 99
        assert [m["role"] for m in body["messages"]] == ["system", "user"]

    def test_length_stop_appends_truncation_warning(self, mocker, monkeypatch):
        text, _ = self._run(
            mocker, monkeypatch, {"message": {"content": "brief"}, "done_reason": "length"}
        )
        assert text.startswith("brief") and "cut short" in text


@pytest.mark.parametrize("status, retryable", [(404, False), (500, True), (503, True)])
def test_ollama_http_error_retry_policy(status, retryable):
    import urllib.error

    from volume_price_analysis.agent.ai_client import is_transient_ai_error

    error = urllib.error.HTTPError("http://ollama.test", status, "x", {}, None)  # type: ignore[arg-type]
    assert is_transient_ai_error(error) is retryable


def test_ollama_dropped_body_is_retried():
    import http.client

    from volume_price_analysis.agent.ai_client import is_transient_ai_error

    assert is_transient_ai_error(http.client.IncompleteRead(b"partial")) is True


class TestGenerateAnthropicAdapter:
    """SDK-level tests for the Anthropic adapter itself."""

    @staticmethod
    def _mock_client(mocker, text="# Morning Briefing", stop_reason="end_turn"):
        mock_client = MagicMock()
        mock_message = MagicMock()
        mock_message.content = [SimpleNamespace(type="text", text=text)]
        mock_message.usage.input_tokens = 100
        mock_message.usage.output_tokens = 200
        mock_message.stop_reason = stop_reason
        mock_client.messages.create.return_value = mock_message
        mocker.patch("anthropic.Anthropic", return_value=mock_client)
        return mock_client

    @pytest.mark.parametrize("has_thinking", [False, True])
    def test_returns_first_text_block(self, mocker, has_thinking):
        client = self._mock_client(mocker)
        blocks = [
            SimpleNamespace(type="text", text="First briefing"),
            SimpleNamespace(type="text", text="Second briefing"),
        ]
        if has_thinking:
            blocks.insert(0, SimpleNamespace(type="thinking", thinking="Reasoning"))
        client.messages.create.return_value.content = blocks

        assert generate_anthropic(_request("prompt", "model", "key")) == "First briefing"

    @pytest.mark.parametrize(
        "blocks", [[], [SimpleNamespace(type="thinking", thinking="Reasoning")]]
    )
    def test_missing_text_is_non_transient_failure(self, mocker, blocks):
        client = self._mock_client(mocker)
        client.messages.create.return_value.content = blocks

        with pytest.raises(ValueError, match="no text block") as raised:
            generate_anthropic(_request("prompt", "model", "key"))

        assert not is_transient_ai_error(raised.value)
        client.messages.create.assert_called_once()

    def test_request_has_finite_timeout(self, mocker):
        mock_client = self._mock_client(mocker)
        with patch("anthropic.Anthropic", return_value=mock_client) as client:
            generate_anthropic(_request("user content", "claude-test", "sk-test"))
        client.assert_called_once_with(api_key="sk-test", timeout=120, max_retries=0)

    def test_calls_messages_api(self, mocker):
        mock_client = self._mock_client(mocker)

        result = generate_anthropic(_request("user content", "claude-test", "sk-test"))

        assert "Morning Briefing" in result
        assert _TRUNCATION_WARNING not in result
        kwargs = mock_client.messages.create.call_args.kwargs
        assert kwargs["model"] == "claude-test"
        assert kwargs["system"] == "System prompt under test"
        assert kwargs["max_tokens"] == MAX_OUTPUT_TOKENS
        assert kwargs["messages"][0]["content"] == "user content"

    def test_appends_warning_on_truncation(self, mocker):
        self._mock_client(mocker, text="# Truncated", stop_reason="max_tokens")

        result = generate_anthropic(_request("user content", "claude-test", "sk-test"))

        assert _TRUNCATION_WARNING in result

    def test_max_tokens_override(self, mocker):
        mock_client = self._mock_client(mocker)

        generate_anthropic(_request("user content", "claude-test", "sk-test", max_tokens=512))

        assert mock_client.messages.create.call_args.kwargs["max_tokens"] == 512


class TestGenerateGeminiAdapter:
    """SDK-level tests for the Gemini adapter itself."""

    @staticmethod
    def _mock_client(mocker, text="# Morning Briefing", finish_reason=None):
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.text = text
        if finish_reason is None:
            mock_response.candidates = []
        else:
            mock_candidate = MagicMock(spec=[])
            mock_candidate.finish_reason = finish_reason
            mock_response.candidates = [mock_candidate]
        mock_client.models.generate_content.return_value = mock_response
        mocker.patch("google.genai.Client", return_value=mock_client)
        return mock_client

    def test_request_has_finite_timeout(self, mocker):
        mock_client = self._mock_client(mocker)
        with patch("google.genai.Client", return_value=mock_client) as client:
            generate_gemini(_request("user content", "gemini-test", "test-key"))
        client.assert_called_once_with(
            api_key="test-key", http_options={"timeout": 120_000, "retry_options": {"attempts": 1}}
        )

    def test_calls_generate_content(self, mocker):
        mock_client = self._mock_client(mocker)

        result = generate_gemini(_request("user content", "gemini-test", "test-key"))

        assert "Morning Briefing" in result
        assert _TRUNCATION_WARNING not in result
        kwargs = mock_client.models.generate_content.call_args.kwargs
        assert kwargs["model"] == "gemini-test"
        assert kwargs["contents"] == "user content"
        assert kwargs["config"]["system_instruction"] == "System prompt under test"
        assert kwargs["config"]["max_output_tokens"] == MAX_OUTPUT_TOKENS

    def test_appends_warning_on_truncation(self, mocker):
        """Enum-like finish_reason exposing a .name attribute."""
        enum_like = MagicMock()
        enum_like.name = "MAX_TOKENS"
        self._mock_client(mocker, text="# Truncated", finish_reason=enum_like)

        result = generate_gemini(_request("user content", "gemini-test", "test-key"))

        assert _TRUNCATION_WARNING in result

    def test_truncation_detection_with_string_finish_reason(self, mocker):
        """Handles SDK versions where finish_reason is a plain string."""
        self._mock_client(mocker, text="# Truncated", finish_reason="MAX_TOKENS")

        result = generate_gemini(_request("user content", "gemini-test", "test-key"))

        assert _TRUNCATION_WARNING in result

    def test_max_tokens_override(self, mocker):
        mock_client = self._mock_client(mocker)

        generate_gemini(_request("user content", "gemini-test", "test-key", max_tokens=512))

        kwargs = mock_client.models.generate_content.call_args.kwargs
        assert kwargs["config"]["max_output_tokens"] == 512


class TestAgentConfigRepr:
    """Test that AgentConfig.__repr__ masks secrets."""

    def test_repr_masks_secrets(self):
        config = AgentConfig(
            ai_provider="gemini",
            ai_provider_api_key="super-secret-api-key-12345",
            ai_model="gemini-2.5-flash",
            email_from="sender@test.com",
            email_password="my-secret-password",
            email_to="recipient@test.com",
            email_smtp_host="smtp.gmail.com",
            email_smtp_port=587,
            scan_universe="full_market",
            max_deep_analysis=5,
        )

        result = repr(config)

        # Secrets must be masked
        assert "super-secret-api-key-12345" not in result
        assert "my-secret-password" not in result
        assert "***" in result

        # Non-secret fields must still be visible
        assert "gemini" in result
        assert "gemini-2.5-flash" in result
        assert "sender@test.com" in result
        assert "recipient@test.com" in result
        assert config.email_smtp_host in result
        assert "587" in result
        assert "full_market" in result
        assert "5" in result


class FakeSmtp:
    """Minimal stand-in for ``smtplib.SMTP`` usable as a ``send_email`` factory."""

    def __init__(self, sendmail_error: Exception | None = None):
        self.sendmail_error = sendmail_error
        self.host: str | None = None
        self.port: int | None = None
        self.starttls_calls = 0
        self.login_args: tuple[str, str] | None = None
        self.sent: list[tuple[str, list[str], str]] = []

    def __call__(self, host, port, *, timeout=None):
        self.timeout = timeout
        self.host = host
        self.port = port
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def starttls(self, context=None):
        self.starttls_calls += 1

    def login(self, user, password):
        self.login_args = (user, password)

    def sendmail(self, from_addr, to_addrs, message):
        if self.sendmail_error is not None:
            raise self.sendmail_error
        self.sent.append((from_addr, to_addrs, message))


@pytest.fixture
def fake_smtp(mocker) -> FakeSmtp:
    """Intercept real SMTP delivery so send sites can be observed end to end."""
    smtp = FakeSmtp()
    mocker.patch("volume_price_analysis.agent.email_sender.smtplib.SMTP", smtp)
    return smtp


def _sent_message(smtp: FakeSmtp):
    """Parse the single message the fake SMTP captured."""
    assert len(smtp.sent) == 1, f"expected exactly one sent message, got {len(smtp.sent)}"
    _from_addr, _to_addrs, raw = smtp.sent[0]
    return email.message_from_string(raw)


def _sent_plain_body(smtp: FakeSmtp) -> str:
    """The text/plain part of the single message the fake SMTP captured."""
    for part in _sent_message(smtp).walk():
        if part.get_content_type() == "text/plain":
            return part.get_payload(decode=True).decode()
    raise AssertionError("sent message has no text/plain part")


def _creds(to_addr: str = "recipient@test.com", **kwargs) -> SmtpCreds:
    """Build test credentials from a comma-separated recipient string."""
    return SmtpCreds.from_parts(
        from_addr="sender@test.com", password="test-pass", to_addr=to_addr, **kwargs
    )


def _body_text(message) -> str:
    """Concatenate the decoded payloads of every part of a built message."""
    return "\n".join(
        part.get_payload(decode=True).decode() for part in message.walk() if not part.is_multipart()
    )


class TestSmtpCreds:
    """Test SmtpCreds construction."""

    def test_from_config(self):
        config = AgentConfig(
            email_from="sender@test.com",
            email_password="test-pass",
            email_to="alice@test.com, bob@test.com",
            email_smtp_host="custom.smtp.com",
            email_smtp_port=465,
        )

        creds = SmtpCreds.from_config(config)

        assert creds.from_addr == "sender@test.com"
        assert creds.password == "test-pass"
        assert creds.to_addrs == ["alice@test.com", "bob@test.com"]
        assert creds.smtp_host == "custom.smtp.com"
        assert creds.smtp_port == 465

    def test_defaults_smtp_host_and_port(self):
        creds = SmtpCreds.from_parts("a@b.com", "pw", "c@d.com")
        assert creds.smtp_host == "smtp.gmail.com"
        assert creds.smtp_port == 587

    def test_raises_on_empty_recipients(self):
        with pytest.raises(ValueError, match="No valid recipient"):
            _parse_recipients("")

        with pytest.raises(ValueError, match="No valid recipient"):
            _parse_recipients(",,")

        with pytest.raises(ValueError, match="No valid recipient"):
            SmtpCreds.from_parts("a@b.com", "pw", ",,")

    def test_filters_empty_recipients_from_trailing_comma(self):
        creds = _creds("alice@test.com,bob@test.com,")
        assert creds.to_addrs == ["alice@test.com", "bob@test.com"]


class TestBuildErrorMessage:
    """Test error message construction and sanitization."""

    def test_truncates_long_message(self):
        msg = build_error_message(_creds(), "A" * 1000)

        body = _body_text(msg)
        # The 1000-char message should be truncated to 500 chars
        assert "A" * 501 not in body
        assert "A" * 500 in body

    def test_redacts_urls(self):
        msg = build_error_message(
            _creds(), "Failed at https://api.example.com/key=abc123 during request"
        )

        body = _body_text(msg)
        assert "https://api.example.com/key=abc123" not in body
        assert "[URL redacted]" in body

    def test_redacts_secrets(self):
        msg = build_error_message(
            _creds(), "Error: key=sk-12345 and password: mysecret were exposed"
        )

        body = _body_text(msg)
        assert "sk-12345" not in body
        assert "mysecret" not in body
        assert "[REDACTED]" in body

    def test_empty_message(self):
        assert "Unknown error" in _body_text(build_error_message(_creds(), ""))

    def test_subject_and_recipients(self):
        msg = build_error_message(_creds("alice@test.com,bob@test.com"), "Something failed")

        assert msg["Subject"] == "Morning Briefing - ERROR"
        assert msg["From"] == "sender@test.com"
        assert msg["To"] == "alice@test.com, bob@test.com"


class TestBuildBriefingMessage:
    """Test briefing message construction."""

    def test_multipart_with_plain_and_html(self):
        msg = build_briefing_message(_creds(), "Test Briefing", "# Hello\n\nThis is a **test**.")

        assert msg["Subject"] == "Test Briefing"
        assert msg["From"] == "sender@test.com"
        assert msg["To"] == "recipient@test.com"
        content_types = [p.get_content_type() for p in msg.walk() if not p.is_multipart()]
        assert content_types == ["text/plain", "text/html"]

    def test_recipient_header_lists_every_address(self):
        msg = build_briefing_message(
            _creds("alice@test.com,bob@test.com,carol@test.com"), "Test", "# Hello"
        )
        assert msg["To"] == "alice@test.com, bob@test.com, carol@test.com"

    def test_sanitizes_html(self):
        # Markdown that contains an XSS script tag
        malicious_markdown = "# Hello\n\n<script>alert('xss')</script>\n\nSafe content here."

        msg = build_briefing_message(_creds(), "Test Briefing", malicious_markdown)

        html_part = next(p for p in msg.walk() if p.get_content_type() == "text/html")
        html = html_part.get_payload(decode=True).decode()
        # The script tag must be stripped from the HTML part by nh3
        assert "<script>" not in html
        assert "alert('xss')" not in html
        # But safe content should remain in the HTML part
        assert "Safe content here" in html

    def test_newlines_stripped_from_subject(self):
        msg = build_briefing_message(
            _creds(),
            "Test\r\nBcc: evil@attacker.com\r\nSubject: Injected",
            "# Hello",
        )

        assert msg["Subject"] == "TestBcc: evil@attacker.comSubject: Injected"
        # Newlines removed: no injected Bcc header on its own line
        assert "\nBcc:" not in msg.as_string()
        assert "\r\nBcc:" not in msg.as_string()

    def test_linkifies_ticker_symbols(self):
        msg = build_briefing_message(
            _creds(), "Test", "AAPL looks strong, RSI is high.", ticker_symbols=["AAPL"]
        )

        html_part = next(p for p in msg.walk() if p.get_content_type() == "text/html")
        html = html_part.get_payload(decode=True).decode()
        assert 'href="https://www.tradingview.com/chart/?symbol=AAPL"' in html
        assert ">AAPL</a>" in html
        # Non-candidate acronyms stay unlinked
        assert ">RSI</a>" not in html

    def test_no_linkification_without_symbols(self):
        msg = build_briefing_message(_creds(), "Test", "AAPL looks strong.")

        html_part = next(p for p in msg.walk() if p.get_content_type() == "text/html")
        assert "tradingview.com" not in html_part.get_payload(decode=True).decode()


class TestSendEmail:
    """Test the single SMTP transport function via an injected factory."""

    def test_sends_via_factory(self):
        creds = _creds("alice@test.com,bob@test.com")
        message = build_briefing_message(creds, "Test Briefing", "# Hello")
        smtp = FakeSmtp()

        send_email(message, creds, smtp_factory=smtp)

        assert smtp.host == "smtp.gmail.com"
        assert smtp.port == 587
        assert smtp.timeout == 30
        assert smtp.starttls_calls == 1
        assert smtp.login_args == ("sender@test.com", "test-pass")
        from_addr, to_addrs, sent = smtp.sent[0]
        assert from_addr == "sender@test.com"
        # sendmail must receive a LIST of addresses, not a comma-separated string
        assert to_addrs == ["alice@test.com", "bob@test.com"]
        assert "text/plain" in sent
        assert "text/html" in sent

    def test_uses_custom_host_and_port(self):
        creds = _creds(smtp_host="custom.smtp.com", smtp_port=465)
        smtp = FakeSmtp()

        send_email(build_error_message(creds, "boom"), creds, smtp_factory=smtp)

        assert (smtp.host, smtp.port) == ("custom.smtp.com", 465)

    def test_raises_and_logs_smtp_exception(self, caplog):
        creds = _creds()
        smtp = FakeSmtp(sendmail_error=smtplib.SMTPException("Connection refused"))

        with caplog.at_level(logging.ERROR, logger="volume_price_analysis.agent.email_sender"):
            with pytest.raises(smtplib.SMTPException, match="Connection refused"):
                send_email(build_error_message(creds, "boom"), creds, smtp_factory=smtp)

        assert "Failed to send email" in caplog.text


def _scan_summary(total=0, bullish=0, bearish=0, high_conviction=0) -> dict:
    return {
        "total_candidates": total,
        "bullish_setups": bullish,
        "bearish_setups": bearish,
        "high_conviction": high_conviction,
        "errors": 0,
    }


def _scan_result(top_bullish=(), top_bearish=(), high_conviction=(), **extra) -> dict:
    """A scan result dict shaped like analysis.run_scan's."""
    return {
        "summary": _scan_summary(
            total=len(top_bullish) + len(top_bearish),
            bullish=len(top_bullish),
            bearish=len(top_bearish),
            high_conviction=len(high_conviction),
        ),
        "high_conviction_setups": list(high_conviction),
        "top_bullish": list(top_bullish),
        "top_bearish": list(top_bearish),
        **extra,
    }


class _FakeScan:
    """Stands in for analysis.run_scan; records the keyword arguments it got."""

    def __init__(self, result: dict | None = None):
        self.result = result if result is not None else _scan_result()
        self.calls: list[dict] = []

    async def __call__(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        return self.result


class _FakeAnalyze:
    """Stands in for analysis.run_options_analysis, one canned result per symbol.

    A symbol mapped to an exception raises it; an unmapped one fails like a
    real analysis would.
    """

    def __init__(self, results: dict):
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def __call__(self, symbol, data, *, holding_period):
        self.calls.append((symbol, holding_period))
        result = self.results[symbol]
        if isinstance(result, Exception):
            raise result
        return result


def _config(**overrides) -> AgentConfig:
    """A complete Gemini + email config, overridable per test."""
    return AgentConfig(
        **{
            "ai_provider": "gemini",
            "ai_provider_api_key": "test-key",
            "email_from": "a@b.com",
            "email_password": "pass",
            "email_to": "c@d.com",
            **overrides,
        }
    )


def _analysis(symbol: str, score: float, **extra) -> dict:
    return {"symbol": symbol, "composite_signal": {"score": score}, **extra}


def _prompt_scan(user_content: str) -> dict:
    """The projected scan-results JSON block of a briefing prompt."""
    return json.loads(user_content.split("```json\n", 1)[1].split("```", 1)[0])


def _prompt_deep(user_content: str, symbol: str) -> dict:
    """The projected deep-analysis JSON block for ``symbol`` in a briefing prompt."""
    block = user_content.split(f"### {symbol}\n```json\n", 1)[1]
    return json.loads(block.split("```", 1)[0])


class TestBriefingRunSeams:
    """run_morning_briefing takes scan, analyze and provider as arguments."""

    @pytest.mark.asyncio
    async def test_fakes_drive_the_whole_run_without_patching(self, capsys):
        scan = _FakeScan(_scan_result(top_bullish=[{"symbol": "AAPL"}]))
        analyze = _FakeAnalyze({"AAPL": _analysis("AAPL", 4.2)})
        provider = _FakeProvider(text="# Seam briefing")
        config = AgentConfig(ai_provider="anthropic", ai_model="m", ai_provider_api_key="k")

        result = await run_morning_briefing(
            config,
            dry_run=True,
            data_source=agent_source(["AAPL"]),
            now=datetime(2026, 9, 4, 12, 30, tzinfo=UTC),
            scan=scan,
            analyze=analyze,
            provider=provider,
        )

        assert "# Seam briefing" in capsys.readouterr().out
        assert result.symbols_analyzed == ["AAPL"]
        assert not result.degraded
        assert scan.calls[0]["as_of"] == date(2026, 9, 4)
        assert scan.calls[0]["universe"] == config.scan_universe
        assert analyze.calls == [("AAPL", AgentConfig().scan_holding_period)]
        request = provider.requests[0]
        assert (request.model, request.api_key) == ("m", "k")
        assert request.system_prompt == SYSTEM_PROMPT
        assert "AAPL" in request.user_content

    def test_seams_are_keyword_only_with_production_defaults(self):
        import inspect

        from volume_price_analysis.analysis import run_options_analysis, run_scan

        params = inspect.signature(run_morning_briefing).parameters
        for name in ("scan", "analyze", "provider", "fallback_provider"):
            assert params[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert params["scan"].default is run_scan
        assert params["analyze"].default is run_options_analysis
        # None resolves to PROVIDERS[config.ai_provider] at run time.
        assert params["provider"].default is None
        assert params["fallback_provider"].default is None

    @pytest.mark.asyncio
    async def test_default_provider_is_the_configured_adapter(self, mocker, capsys):
        """No provider argument: the run calls the SDK behind PROVIDERS[ai_provider]."""
        client = TestGenerateAnthropicAdapter._mock_client(mocker, text="# From the adapter")

        await run_morning_briefing(
            AgentConfig(ai_provider="anthropic", ai_provider_api_key="k"),
            dry_run=True,
            data_source=agent_source(),
            scan=_FakeScan(),
        )

        assert "# From the adapter" in capsys.readouterr().out
        assert client.messages.create.call_args.kwargs["system"] == SYSTEM_PROMPT


class TestRunMorningBriefing:
    """The full orchestrator, driven through its scan/analyze/provider seams."""

    @pytest.mark.asyncio
    async def test_dry_run_prints_to_stdout(self, capsys):
        await run_morning_briefing(
            _config(max_deep_analysis=1),
            dry_run=True,
            data_source=agent_source(["AAPL"]),
            scan=_FakeScan(
                _scan_result(top_bullish=[{"symbol": "AAPL"}], top_bearish=[{"symbol": "TSLA"}])
            ),
            analyze=_FakeAnalyze({"AAPL": _analysis("AAPL", 4.2)}),
            provider=_FakeProvider(text="# Test Briefing\nLooks good!"),
        )

        captured = capsys.readouterr()
        assert "Test Briefing" in captured.out

    @pytest.mark.asyncio
    async def test_no_ai_mode_skips_generation(self, fake_smtp):
        provider = _FakeProvider()

        await run_morning_briefing(
            _config(),
            dry_run=False,
            no_ai=True,
            data_source=agent_source(),
            scan=_FakeScan(),
            provider=provider,
        )

        assert provider.requests == []
        assert _sent_message(fake_smtp)["Subject"].startswith("Morning Market Data (Raw) - ")
        # The raw-data renderer produced the body (layout pinned in test_briefing.py).
        assert "# Morning Market Scan Results" in _sent_plain_body(fake_smtp)

    @pytest.mark.asyncio
    async def test_ai_failure_uses_fallback(self, fake_smtp):
        await run_morning_briefing(
            _config(max_deep_analysis=1),
            dry_run=False,
            no_ai=False,
            data_source=agent_source(["AAPL"]),
            scan=_FakeScan(_scan_result(top_bullish=[{"symbol": "AAPL"}])),
            analyze=_FakeAnalyze({"AAPL": _analysis("AAPL", 3.0)}),
            provider=_FakeProvider(errors=[Exception("API Error")]),
        )

        assert "Fallback" in _sent_plain_body(fake_smtp)

    @pytest.mark.asyncio
    async def test_primary_failure_without_fallback_is_degraded(self, capsys):
        result = await run_morning_briefing(
            _config(),
            dry_run=True,
            data_source=agent_source(),
            scan=_FakeScan(),
            provider=_FakeProvider(errors=[Exception("API Error")]),
        )

        assert result.degraded
        assert result.ai_provider is None
        out = capsys.readouterr().out
        assert "Fallback Briefing (AI unavailable)" in out
        assert "AI:" not in out.split("---")[-1]

    @pytest.mark.asyncio
    async def test_primary_success_records_primary_and_skips_fallback(self, capsys):
        fallback = _FakeProvider(text="# From fallback")
        result = await run_morning_briefing(
            _config(ai_fallback_provider="anthropic", ai_fallback_api_key="sk"),
            dry_run=True,
            data_source=agent_source(),
            scan=_FakeScan(),
            provider=_FakeProvider(text="# From primary"),
            fallback_provider=fallback,
        )

        assert (result.degraded, result.ai_provider) == (False, "gemini")
        assert fallback.requests == []
        assert "0 deep analyses | AI: gemini*" in capsys.readouterr().out

    @pytest.mark.asyncio
    async def test_primary_failure_uses_fallback_provider(self, capsys, caplog):
        primary = _FakeProvider(errors=[ValueError("model retired")])
        fallback = _FakeProvider(text="# Written by the fallback")
        config = _config(
            ai_model="gemini-x",
            ai_fallback_provider="anthropic",
            ai_fallback_api_key="sk-fallback",
            ai_fallback_model="claude-x",
        )

        with caplog.at_level(logging.WARNING):
            result = await run_morning_briefing(
                config,
                dry_run=True,
                data_source=agent_source(),
                scan=_FakeScan(),
                provider=primary,
                fallback_provider=fallback,
            )

        assert not result.degraded
        assert result.reason is None
        assert result.ai_provider == "anthropic"
        # Same request, the fallback's own key and model.
        (request,) = fallback.requests
        assert (request.model, request.api_key) == ("claude-x", "sk-fallback")
        assert request.system_prompt == primary.requests[0].system_prompt
        assert request.user_content == primary.requests[0].user_content
        out = capsys.readouterr().out
        assert "# Written by the fallback" in out
        assert "Fallback Briefing (AI unavailable)" not in out
        assert "AI: anthropic (fallback; gemini failed: ValueError)*" in out
        assert any(
            r.levelno == logging.WARNING
            and "Briefing written by fallback provider anthropic" in r.getMessage()
            for r in caplog.records
        )

    @pytest.mark.asyncio
    async def test_fallback_default_model_and_single_attempt(self, capsys):
        from volume_price_analysis.agent.ai_client import resolve_model

        fallback = _FakeProvider(text="# Fallback")
        await run_morning_briefing(
            _config(ai_fallback_provider="anthropic", ai_fallback_api_key="sk"),
            dry_run=True,
            data_source=agent_source(),
            scan=_FakeScan(),
            provider=_FakeProvider(errors=[Exception("down")]),
            fallback_provider=fallback,
        )

        assert [r.model for r in fallback.requests] == [resolve_model("anthropic")]

    @pytest.mark.asyncio
    async def test_both_providers_failing_is_degraded(self, capsys, retry_sleep):
        # Transient errors: the primary spends its whole retry budget, the
        # fallback gets exactly one attempt even though the error is retryable.
        primary = _FakeProvider(errors=[TimeoutError("slow")] * AI_RETRY_ATTEMPTS)
        fallback = _FakeProvider(errors=[TimeoutError("also slow")] * AI_RETRY_ATTEMPTS)
        result = await run_morning_briefing(
            _config(ai_fallback_provider="anthropic", ai_fallback_api_key="sk"),
            dry_run=True,
            data_source=agent_source(),
            scan=_FakeScan(),
            provider=primary,
            fallback_provider=fallback,
        )

        assert result.degraded
        assert result.ai_provider is None
        assert "gemini (TimeoutError)" in result.reason
        assert "anthropic (TimeoutError)" in result.reason
        assert len(primary.requests) == AI_RETRY_ATTEMPTS == 4
        assert len(fallback.requests) == 1
        assert retry_sleep.call_count == AI_RETRY_ATTEMPTS - 1
        assert "Fallback Briefing (AI unavailable)" in capsys.readouterr().out

    @pytest.mark.asyncio
    async def test_default_fallback_is_the_configured_adapter(self, mocker, capsys):
        client = TestGenerateAnthropicAdapter._mock_client(mocker, text="# From anthropic")

        result = await run_morning_briefing(
            _config(ai_fallback_provider="anthropic", ai_fallback_api_key="sk"),
            dry_run=True,
            data_source=agent_source(),
            scan=_FakeScan(),
            provider=_FakeProvider(errors=[ValueError("down")]),
        )

        assert result.ai_provider == "anthropic"
        assert "# From anthropic" in capsys.readouterr().out
        assert client.messages.create.called

    @pytest.mark.asyncio
    async def test_regime_verdict_flags_picks_and_heads_email(self, fake_smtp):
        """PDE-66: a bearish tape flags bullish picks as counter-regime (keeping
        their high-conviction billing) and the regime verdict heads the email body."""
        bull = {"symbol": "AAPL", "composite_score": 4.5}
        # Fixed fixture window: 29 sessions at 600 then a close at 550 puts
        # SPY below its 20-day SMA -> bearish regime.
        spy_data = pd.DataFrame(
            {
                "Date": pd.bdate_range("2026-07-01", periods=30),
                "Close": [600.0] * 29 + [550.0],
            }
        )
        provider = _FakeProvider(text="# Briefing")

        result = await run_morning_briefing(
            _config(max_deep_analysis=1),
            dry_run=False,
            no_ai=False,
            data_source=agent_source(["AAPL"], spy=spy_data),
            scan=_FakeScan(_scan_result(top_bullish=[bull], high_conviction=[bull])),
            analyze=_FakeAnalyze({"AAPL": _analysis("AAPL", 4.5)}),
            provider=provider,
        )

        assert result.regime["regime"] == "bearish"
        annotated_scan = _prompt_scan(provider.user_content)
        assert annotated_scan["market_regime"]["regime"] == "bearish"
        # Annotation only: the pick keeps its high-conviction billing and count.
        assert [c["symbol"] for c in annotated_scan["high_conviction_setups"]] == ["AAPL"]
        assert annotated_scan["high_conviction_setups"][0]["regime_conflict"]
        assert annotated_scan["summary"]["high_conviction"] == 1

        # Delivery only; the body's layout is pinned in tests/test_briefing.py.
        assert "## Pick Summary" in _sent_plain_body(fake_smtp)

    @pytest.mark.asyncio
    async def test_earnings_from_source_warn_the_analysis_and_the_prompt(self, fake_smtp):
        """The earnings guard runs end-to-end against the injected data source."""
        bull = {"symbol": "AAPL", "composite_score": 4.5}
        analysis = _analysis("AAPL", 4.5)
        provider = _FakeProvider(text="# Briefing")
        source = agent_source(["AAPL"], earnings={"AAPL": datetime.now(UTC) + timedelta(days=5)})

        await run_morning_briefing(
            _config(max_deep_analysis=1),
            dry_run=False,
            no_ai=False,
            data_source=source,
            scan=_FakeScan(_scan_result(top_bullish=[bull])),
            analyze=_FakeAnalyze({"AAPL": analysis}),
            provider=provider,
        )

        prompt = provider.user_content
        assert "EARNINGS EVENT RISK" in prompt
        assert "- AAPL: EARNINGS in" in prompt
        # The warning is grafted onto the deep analysis the run produced.
        assert "EARNINGS" in analysis["earnings_warning"]


class TestDeepAnalysisException:
    """A failing per-symbol deep analysis is logged and the run continues."""

    @pytest.mark.asyncio
    async def test_exception_in_fetch_is_caught_and_logged(self, capsys):
        """When the data source fetch raises, the exception is caught and analysis continues."""
        analyze = _FakeAnalyze({})

        # Should NOT raise despite the fetch failing for every symbol
        result = await run_morning_briefing(
            _config(max_deep_analysis=2),
            dry_run=True,
            data_source=agent_source(
                errors=dict.fromkeys(["AAPL", "TSLA"], ValueError("Yahoo Finance unavailable"))
            ),
            scan=_FakeScan(
                _scan_result(top_bullish=[{"symbol": "AAPL"}], top_bearish=[{"symbol": "TSLA"}])
            ),
            analyze=analyze,
            provider=_FakeProvider(text="# Briefing with no deep data"),
        )

        captured = capsys.readouterr()
        assert "Briefing with no deep data" in captured.out
        assert analyze.calls == []
        assert result.symbols_analyzed == []

    @pytest.mark.asyncio
    async def test_exception_in_options_analysis_is_caught(self, capsys):
        """When the analysis raises, the exception is caught and analysis continues."""
        result = await run_morning_briefing(
            _config(max_deep_analysis=1),
            dry_run=True,
            data_source=agent_source(["AAPL"]),
            scan=_FakeScan(_scan_result(top_bullish=[{"symbol": "AAPL"}])),
            analyze=_FakeAnalyze({"AAPL": ValueError("Bad data")}),
            provider=_FakeProvider(text="# Briefing after analysis error"),
        )

        captured = capsys.readouterr()
        assert "Briefing after analysis error" in captured.out
        assert result.symbols_analyzed == []


class TestDryRunNoAi:
    """dry_run=True + no_ai=True prints the raw-data body."""

    @pytest.mark.asyncio
    async def test_prints_json_to_stdout(self, capsys):
        """dry_run + no_ai prints scan JSON and deep analyses JSON to stdout."""
        await run_morning_briefing(
            _config(max_deep_analysis=1),
            dry_run=True,
            no_ai=True,
            data_source=agent_source(["MSFT"]),
            scan=_FakeScan(_scan_result(top_bullish=[{"symbol": "MSFT"}])),
            analyze=_FakeAnalyze({"MSFT": _analysis("MSFT", 4.0)}),
        )

        captured = capsys.readouterr()
        # The raw-data body is what dry run prints in --no-ai mode.
        assert "# Morning Market Scan Results" in captured.out
        assert "total_candidates" in captured.out
        assert "MSFT" in captured.out
        assert "composite_signal" in captured.out

    @pytest.mark.asyncio
    async def test_prints_json_with_no_candidates(self, capsys):
        """dry_run + no_ai with no candidates still prints scan JSON."""
        await run_morning_briefing(
            _config(), dry_run=True, no_ai=True, data_source=agent_source(), scan=_FakeScan()
        )

        captured = capsys.readouterr()
        assert "total_candidates" in captured.out


class TestMain:
    """Test the main() entry point (lines 212-252, 256)."""

    def test_main_dry_run_no_ai_succeeds(self, mocker):
        """main() with --dry-run --no-ai parses args and runs briefing."""
        mocker.patch("sys.argv", ["morning-briefing", "--dry-run", "--no-ai"])
        mocker.patch(
            "volume_price_analysis.agent.morning_agent.AgentConfig.from_env",
            return_value=AgentConfig(
                ai_provider="gemini",
                ai_provider_api_key="test-key",
                email_from="a@b.com",
                email_password="pass",
                email_to="c@d.com",
            ),
        )
        mock_run = mocker.patch(
            "volume_price_analysis.agent.morning_agent.asyncio.run",
            return_value=_briefing_result(),
        )

        main()

        mock_run.assert_called_once()
        # Close the real coroutine main() handed to the mocked asyncio.run,
        # else it warns "coroutine was never awaited" at GC time.
        mock_run.call_args[0][0].close()

    def test_main_config_validation_failure_exits(self, mocker):
        """Config validation errors cause sys.exit(1)."""
        mocker.patch("sys.argv", ["morning-briefing"])
        mocker.patch(
            "volume_price_analysis.agent.morning_agent.AgentConfig.from_env",
            return_value=AgentConfig(
                ai_provider="gemini",
                ai_provider_api_key="",
                email_from="",
                email_password="",
                email_to="",
            ),
        )

        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1

    def test_main_no_ai_skips_api_key_errors(self, mocker):
        """--no-ai filters out API_KEY validation errors."""
        mocker.patch("sys.argv", ["morning-briefing", "--no-ai"])
        mocker.patch(
            "volume_price_analysis.agent.morning_agent.AgentConfig.from_env",
            return_value=AgentConfig(
                ai_provider="gemini",
                ai_provider_api_key="",
                email_from="a@b.com",
                email_password="pass",
                email_to="c@d.com",
            ),
        )
        mock_run = mocker.patch(
            "volume_price_analysis.agent.morning_agent.asyncio.run",
            return_value=_briefing_result(),
        )

        main()

        mock_run.assert_called_once()
        # Close the real coroutine main() handed to the mocked asyncio.run,
        # else it warns "coroutine was never awaited" at GC time.
        mock_run.call_args[0][0].close()

    def test_main_dry_run_with_ai_needs_api_key(self, mocker):
        """--dry-run without --no-ai still validates AI config."""
        mocker.patch("sys.argv", ["morning-briefing", "--dry-run"])
        mocker.patch(
            "volume_price_analysis.agent.morning_agent.AgentConfig.from_env",
            return_value=AgentConfig(
                ai_provider="gemini",
                ai_provider_api_key="",
                email_from="",
                email_password="",
                email_to="",
            ),
        )

        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1

    def test_main_dry_run_no_ai_skips_all_validation(self, mocker):
        """--dry-run + --no-ai skips all config validation."""
        mocker.patch("sys.argv", ["morning-briefing", "--dry-run", "--no-ai"])
        mocker.patch(
            "volume_price_analysis.agent.morning_agent.AgentConfig.from_env",
            return_value=AgentConfig(
                ai_provider="gemini",
                ai_provider_api_key="",
                email_from="",
                email_password="",
                email_to="",
            ),
        )
        mock_run = mocker.patch(
            "volume_price_analysis.agent.morning_agent.asyncio.run",
            return_value=_briefing_result(),
        )

        main()

        mock_run.assert_called_once()
        # Close the real coroutine main() handed to the mocked asyncio.run,
        # else it warns "coroutine was never awaited" at GC time.
        mock_run.call_args[0][0].close()

    def test_main_dry_run_with_valid_ai_config_succeeds(self, mocker):
        """--dry-run with valid AI config passes validation."""
        mocker.patch("sys.argv", ["morning-briefing", "--dry-run"])
        mocker.patch(
            "volume_price_analysis.agent.morning_agent.AgentConfig.from_env",
            return_value=AgentConfig(
                ai_provider="gemini",
                ai_provider_api_key="valid-key",
                email_from="",
                email_password="",
                email_to="",
            ),
        )
        mock_run = mocker.patch(
            "volume_price_analysis.agent.morning_agent.asyncio.run",
            return_value=_briefing_result(),
        )

        main()

        mock_run.assert_called_once()
        # Close the real coroutine main() handed to the mocked asyncio.run,
        # else it warns "coroutine was never awaited" at GC time.
        mock_run.call_args[0][0].close()

    def test_main_critical_failure_sends_error_email(self, mocker, fake_smtp):
        """Critical exception sends the error report and exits 1."""
        mocker.patch("sys.argv", ["morning-briefing"])
        mocker.patch(
            "volume_price_analysis.agent.morning_agent.AgentConfig.from_env",
            return_value=AgentConfig(
                ai_provider="gemini",
                ai_provider_api_key="test-key",
                email_from="a@b.com",
                email_password="pass",
                email_to="c@d.com",
            ),
        )
        mock_run = mocker.patch(
            "volume_price_analysis.agent.morning_agent.asyncio.run",
            side_effect=RuntimeError("Critical failure"),
        )

        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1

        assert _sent_message(fake_smtp)["Subject"] == "Morning Briefing - ERROR"
        assert "Critical failure" in _sent_plain_body(fake_smtp)
        # Close the real coroutine main() handed to the mocked asyncio.run.
        mock_run.call_args[0][0].close()

    def test_main_error_email_failure_is_logged_and_exit_code_kept(self, mocker, caplog):
        """A failing error-report send is logged; main still exits 1."""
        mocker.patch("sys.argv", ["morning-briefing"])
        mocker.patch(
            "volume_price_analysis.agent.morning_agent.AgentConfig.from_env",
            return_value=AgentConfig(
                ai_provider="gemini",
                ai_provider_api_key="test-key",
                email_from="a@b.com",
                email_password="pass",
                email_to="c@d.com",
            ),
        )
        mock_run = mocker.patch(
            "volume_price_analysis.agent.morning_agent.asyncio.run",
            side_effect=RuntimeError("Critical failure"),
        )
        mocker.patch(
            "volume_price_analysis.agent.email_sender.smtplib.SMTP",
            FakeSmtp(sendmail_error=smtplib.SMTPException("SMTP down")),
        )

        with caplog.at_level(logging.ERROR, logger="volume_price_analysis.agent.morning_agent"):
            with pytest.raises(SystemExit) as exc_info:
                main()
        assert exc_info.value.code == 1
        assert "Failed to send error email" in caplog.text
        mock_run.call_args[0][0].close()

    def test_main_critical_failure_dry_run_no_error_email(self, mocker, fake_smtp):
        """dry-run critical failure does NOT send error email."""
        mocker.patch("sys.argv", ["morning-briefing", "--dry-run", "--no-ai"])
        mocker.patch(
            "volume_price_analysis.agent.morning_agent.AgentConfig.from_env",
            return_value=AgentConfig(
                ai_provider="gemini",
                ai_provider_api_key="test-key",
                email_from="a@b.com",
                email_password="pass",
                email_to="c@d.com",
            ),
        )
        mock_run = mocker.patch(
            "volume_price_analysis.agent.morning_agent.asyncio.run",
            side_effect=RuntimeError("Critical failure"),
        )

        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1

        assert fake_smtp.sent == []
        # Close the real coroutine main() handed to the mocked asyncio.run.
        mock_run.call_args[0][0].close()

    def test_main_critical_failure_missing_email_password_skips_error_email(self, mocker):
        """Missing email_password means error email is not sent on failure."""
        mocker.patch("sys.argv", ["morning-briefing", "--no-ai"])
        mocker.patch(
            "volume_price_analysis.agent.morning_agent.AgentConfig.from_env",
            return_value=AgentConfig(
                ai_provider="gemini",
                ai_provider_api_key="test-key",
                email_from="a@b.com",
                email_password="",
                email_to="c@d.com",
            ),
        )

        # email_password is empty, validation will fail at lines 225-228
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 1

    def test_main_degraded_briefing_exits_code_2(self, mocker):
        """A degraded BriefingRunResult makes main() exit with code 2."""
        mocker.patch("sys.argv", ["morning-briefing"])
        mocker.patch(
            "volume_price_analysis.agent.morning_agent.AgentConfig.from_env",
            return_value=AgentConfig(
                ai_provider="gemini",
                ai_provider_api_key="test-key",
                email_from="a@b.com",
                email_password="pass",
                email_to="c@d.com",
            ),
        )
        mock_run = mocker.patch(
            "volume_price_analysis.agent.morning_agent.asyncio.run",
            return_value=_briefing_result(degraded=True, reason="AI provider unavailable"),
        )

        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 2
        # Close the real coroutine main() handed to the mocked asyncio.run.
        mock_run.call_args[0][0].close()


class TestEmailFormatValidation:
    """Test email address format validation in AgentConfig.validate()."""

    def test_invalid_email_from_format(self):
        config = AgentConfig(
            ai_provider="gemini",
            ai_provider_api_key="key",
            email_from="not-an-email",
            email_password="pass",
            email_to="valid@example.com",
        )
        errors = config.validate()
        assert any("EMAIL_FROM" in e and "not a valid email" in e for e in errors)

    def test_invalid_email_to_format(self):
        config = AgentConfig(
            ai_provider="gemini",
            ai_provider_api_key="key",
            email_from="valid@example.com",
            email_password="pass",
            email_to="bad-address,also-bad",
        )
        errors = config.validate()
        assert any("EMAIL_TO" in e and "not a valid email" in e for e in errors)

    def test_valid_emails_pass_validation(self):
        config = AgentConfig(
            ai_provider="gemini",
            ai_provider_api_key="key",
            email_from="user@example.com",
            email_password="pass",
            email_to="a@b.co,c@d.org",
        )
        errors = config.validate()
        assert not errors

    def test_missing_dot_after_at(self):
        config = AgentConfig(
            ai_provider="gemini",
            ai_provider_api_key="key",
            email_from="user@localhost",
            email_password="pass",
            email_to="valid@example.com",
        )
        errors = config.validate()
        assert any("not a valid email" in e for e in errors)


class TestRunMorningBriefingDegradedReturn:
    """run_morning_briefing reports degradation (and why) via BriefingRunResult."""

    @pytest.mark.asyncio
    async def test_ai_failure_returns_degraded_result(self, fake_smtp):
        result = await run_morning_briefing(
            _config(max_deep_analysis=1),
            dry_run=False,
            no_ai=False,
            data_source=agent_source(["AAPL"]),
            scan=_FakeScan(_scan_result(top_bullish=[{"symbol": "AAPL"}])),
            analyze=_FakeAnalyze({"AAPL": _analysis("AAPL", 3.0)}),
            provider=_FakeProvider(errors=[Exception("API Error")]),
        )
        assert result.degraded is True
        assert result.reason is not None
        assert "gemini" in result.reason
        assert result.symbols_analyzed == ["AAPL"]
        assert result.email_sent is True
        assert "regime" in result.regime

    @pytest.mark.asyncio
    async def test_successful_briefing_returns_healthy_result(self, fake_smtp):
        result = await run_morning_briefing(
            _config(),
            dry_run=False,
            no_ai=False,
            data_source=agent_source(),
            scan=_FakeScan(),
            provider=_FakeProvider(text="# Briefing"),
        )
        assert result.degraded is False
        assert result.reason is None
        assert result.symbols_analyzed == []
        assert result.email_sent is True


class TestSystemPromptVolatilityLabeling:
    """The briefing prompt must label volatility honestly as an HV proxy (HOM-39)."""

    def test_prompt_flags_volatility_as_hv_proxy(self):
        lowered = SYSTEM_PROMPT.lower()
        assert "historical volatility" in lowered
        assert "hv" in lowered

    def test_prompt_warns_against_implied_volatility_framing(self):
        """The prompt must tell the model the metric is not options-implied vol."""
        lowered = SYSTEM_PROMPT.lower()
        assert "implied volatility" in lowered


class TestSystemPromptGrounding:
    """HOM-45: SYSTEM_PROMPT must instruct the model to only use provided data."""

    def test_prompt_has_grounding_clause(self):
        lowered = SYSTEM_PROMPT.lower()
        assert "use only" in lowered
        assert "never invent" in lowered

    def test_prompt_mentions_tickers_must_come_from_data(self):
        lowered = SYSTEM_PROMPT.lower()
        assert "ticker" in lowered


class TestSystemPromptConsistency:
    """The prompt must forbid conflicting values and overstated target labels."""

    def test_prompt_requires_one_value_per_metric(self):
        lowered = SYSTEM_PROMPT.lower()
        assert "one value per metric" in lowered
        assert "deep-analysis values" in lowered

    def test_prompt_labels_targets_as_one_sigma_expected_move(self):
        lowered = SYSTEM_PROMPT.lower()
        assert "standard deviation" in lowered
        assert "not as predictions" in lowered

    def test_prompt_clarifies_hv_percentile_is_relative(self):
        lowered = SYSTEM_PROMPT.lower()
        assert "own recent history" in lowered


class TestFindUngroundedTickers:
    """HOM-45: flag ticker-like tokens that are absent from the scan/analysis input."""

    @staticmethod
    def _scan(*, bullish=(), bearish=(), high_conviction=(), errors=()):
        return {
            "summary": {},
            "high_conviction_setups": [{"symbol": s} for s in high_conviction],
            "top_bullish": [{"symbol": s} for s in bullish],
            "top_bearish": [{"symbol": s} for s in bearish],
            "errors": [{"symbol": s, "error": "boom"} for s in errors],
        }

    def test_grounded_briefing_returns_empty(self):
        scan = self._scan(bullish=["AAPL"], bearish=["TSLA"])
        briefing = "## Top Picks\n- AAPL looks bullish\n- TSLA looks bearish"
        assert find_ungrounded_tickers(briefing, scan, []) == []

    def test_detects_hallucinated_ticker(self):
        scan = self._scan(bullish=["AAPL"])
        briefing = "AAPL is great. Also consider ZZZZ for a play."
        assert find_ungrounded_tickers(briefing, scan, []) == ["ZZZZ"]

    def test_ignores_indicator_acronyms(self):
        scan = self._scan(bullish=["AAPL"])
        briefing = (
            "AAPL: ADX 31, RSI 62, VWAP above, POC/VAH/VAL aligned, "
            "HV percentile high, OBV rising, MFI 70, CMF positive, ATR wide, BB squeeze, "
            "14-day DTE, ROC up. VPA shows no supply on the pullback."
        )
        assert find_ungrounded_tickers(briefing, scan, []) == []

    def test_ignores_emphasis_and_common_words(self):
        scan = self._scan(bullish=["AAPL"])
        briefing = (
            "STRONG BULLISH on AAPL. NO TREND elsewhere. VOLUME BREAKOUT, "
            "EXTREME OVERBOUGHT. WARNING: IMPORTANT risk. US markets, ETF flows, AI theme."
        )
        assert find_ungrounded_tickers(briefing, scan, []) == []

    def test_recognizes_symbols_from_deep_analyses(self):
        scan = self._scan()
        deep = [{"symbol": "NVDA"}]
        briefing = "NVDA shows accumulation into the close."
        assert find_ungrounded_tickers(briefing, scan, deep) == []

    def test_recognizes_symbols_from_error_list(self):
        scan = self._scan(errors=["GOOGL"])
        briefing = "Note: GOOGL failed to fetch but was in scope."
        assert find_ungrounded_tickers(briefing, scan, []) == []

    def test_cashtag_grounded(self):
        scan = self._scan(bullish=["AAPL"])
        assert find_ungrounded_tickers("Buy $AAPL calls.", scan, []) == []

    def test_cashtag_hallucinated_is_flagged(self):
        scan = self._scan(bullish=["AAPL"])
        assert find_ungrounded_tickers("Rotate into $ZM here.", scan, []) == ["ZM"]

    def test_ignores_bare_single_letters(self):
        scan = self._scan(bullish=["AAPL"])
        briefing = "Plan B is fine; option A too; F was not analyzed."
        assert find_ungrounded_tickers(briefing, scan, []) == []

    def test_handles_class_share_symbol(self):
        scan = self._scan(bullish=["BRK-B"])
        briefing = "BRK.B is consolidating near its POC."
        assert find_ungrounded_tickers(briefing, scan, []) == []

    def test_dedupes_and_sorts(self):
        scan = self._scan(bullish=["AAPL"])
        briefing = "WXYZ and MNOP and WXYZ again, plus AAPL."
        assert find_ungrounded_tickers(briefing, scan, []) == ["MNOP", "WXYZ"]

    def test_handles_empty_briefing(self):
        scan = self._scan(bullish=["AAPL"])
        assert find_ungrounded_tickers("", scan, []) == []

    def test_handles_empty_scan_data(self):
        assert find_ungrounded_tickers("Consider ZZZZ today.", {}, []) == ["ZZZZ"]


class TestFindUngroundedLevels:
    @pytest.mark.parametrize(
        ("briefing", "level"),
        [
            ("Stop below 182 low", "182"),
            ("Break above the 182.50 high", "182.50"),
            ("Target at 210 high", "210"),
            ("Retest of the 174.25 low", "174.25"),
        ],
    )
    def test_flags_bare_levels_before_high_or_low(self, briefing, level):
        assert find_ungrounded_levels(briefing, {}) == [level]

    @pytest.mark.parametrize(
        ("briefing", "expected"),
        [
            ("Stop at 182 — 3.5% risk", ["182"]),
            ("Stop at $176.40 — 3.5% risk", []),
            ("$176.40 — 5 contracts", []),
            ("November 26, 2026 — $176.40 is the stop", []),
            ("Stop at 182 - 3.5% risk", ["182"]),
            ("Entry 182 – contracts are thin", ["182"]),
            ("Target 210 – bars show no supply", ["210"]),
            ("Level 182 – shares rallied", ["182"]),
            ("Stop at 182 - trades above VWAP", ["182"]),
            ("$176.40 – 5 contracts", []),
            ("Watch $120–$125", ["$125"]),
            ("Watch $120 - $125", ["$125"]),
        ],
    )
    def test_distinguishes_ranges_from_clause_dashes(self, briefing, expected):
        assert find_ungrounded_levels(briefing, {"stop": 176.40, "support": 120}) == expected

    def test_grounded_negative_metrics(self):
        inputs = {"composite_score": -4.10, "rs_20d": -0.78, "net_new_highs": -22}
        briefing = "Score -4.10, relative strength -0.78, net new highs -22."
        assert find_ungrounded_levels(briefing, inputs) == []

    def test_grounded_values_in_strings(self):
        inputs = {
            "atr_daily_range": "±$7.19",
            "stop_loss": "$177.37 to $180.97",
            "liquidity_flags": ["Low open interest (<100 per leg)"],
            "resistance": "$1,234.50",
        }
        briefing = "ATR range ±$7.19, stop zone $177.37–$180.97, OI below 100 per leg."
        briefing += " Resistance at $1,234.50, with the next level at $1,245.50."
        assert find_ungrounded_levels(briefing, inputs) == ["$1,245.50"]

    @pytest.mark.parametrize("hallucinated", [False, True], ids=["clean", "hallucinated"])
    def test_golden_briefing(self, hallucinated):
        inputs = {"entry": 184.40, "stop": 176.40, "target": 200.40}
        stop = "$182" if hallucinated else "$176.40"
        target = "$210" if hallucinated else "$200.40"
        briefing = f"""## 1. Executive Summary
The S&P 500 backdrop is bullish, with selective strength in technology.

## 2. Top Picks
- **AAPL** — Conviction: HIGH, bullish, score +4.2/10. Entry $184.40.
- Stop at {stop} with a target of {target}. The plan uses ATR(14) and 2:1 reward/risk.

## 3. Market Context
Technology led the scan, with 42 candidates across the universe.

## 4. Risk Warnings
Use defined-risk structures ahead of earnings. Avoid chasing a gap above entry.
"""
        expected = ["$182", "$210"] if hallucinated else []
        assert find_ungrounded_levels(briefing, inputs) == expected

    def test_includes_exact_absolute_tolerance_boundary(self):
        assert find_ungrounded_levels("Pivot $3.15, support $3.14.", {"pivot": 3.20}) == ["$3.14"]

    def test_bool_and_nonfinite_values_do_not_ground_prices(self):
        inputs = [True, False, float("nan"), float("inf"), float("-inf")]
        assert find_ungrounded_levels("Levels at $0, $1, and $42.", inputs) == ["$0", "$1", "$42"]

    def test_grounded_briefing_returns_empty(self):
        inputs = {
            "candidates": [{"stop": 176.40, "target": 195, "atr_multiple": 2}],
            "analysis": {"vwap": 123.45, "value_area": [120, 125], "pivot": 3.20},
        }
        briefing = (
            "Stop at $176.40 and target 195. VWAP is 123.45. "
            "Value area is 120-125 and the pivot is $3.24."
        )
        assert find_ungrounded_levels(briefing, inputs) == []

    def test_flags_hallucinated_levels_and_each_range_endpoint(self):
        inputs = {"stop": 176.40, "value_area_low": 120, "poc": 100, "pivot": 3.20}
        briefing = (
            "Stop at $182, resistance at 100.51, and watch 120–125 or 118-120. "
            "The pivot is $3.26. Keep the stop at $182."
        )
        assert find_ungrounded_levels(briefing, inputs) == [
            "$182",
            "$3.26",
            "100.51",
            "118",
            "125",
        ]

    def test_skips_percentages_dates_and_counts(self):
        briefing = (
            "1. On 11/26, November 26, 2026 (2026-11-26), the scan found 42 candidates. "
            "Use 14-day calls or 0–5 DTE. Breadth rose 3.5 % with a 2–4% expected move."
        )
        assert find_ungrounded_levels(briefing, {}) == []


class TestGenerateBriefingGrounding:
    """HOM-45: generate_briefing reports tickers the briefing invented."""

    @staticmethod
    def _scan():
        return {
            "summary": {"total_candidates": 1},
            "high_conviction_setups": [],
            "top_bullish": [{"symbol": "AAPL"}],
            "top_bearish": [],
            "errors": [],
        }

    def test_reports_and_logs_hallucinated_ticker(self, caplog):
        import logging

        provider = _FakeProvider(text="AAPL is bullish. Also buy ZZZZ calls.")

        with caplog.at_level(logging.WARNING, logger="volume_price_analysis.agent.ai_client"):
            result = generate_briefing(
                scan_results=self._scan(),
                deep_analyses=[],
                provider=provider,
                model="m",
                api_key="k",
            )

        assert "ZZZZ" in result.text
        assert result.ungrounded_tickers == ["ZZZZ"]
        assert "ZZZZ" in caplog.text
        assert "hallucination" in caplog.text.lower()

    def test_reports_levels_against_projected_inputs_and_pick_exits(self, caplog):
        from volume_price_analysis.agent.picks import build_picks

        scan = {
            "top_bullish": [
                {
                    "symbol": "AAPL",
                    "latest_price": 180,
                    "composite_score": 4,
                    "atr": 2,
                    "key_levels": {"upper_target": 182},
                }
            ]
        }
        deep = [{"symbol": "AAPL", "volume_profile": {"point_of_control": 174}}]
        prose = "AAPL stop at $176, target $188, and POC at 174. Watch resistance at $182."
        provider = _FakeProvider(text=prose)

        result = generate_briefing(
            scan, deep, provider, "m", "k", picks=iter(build_picks(scan, deep))
        )

        assert result.text == prose
        assert result.ungrounded_levels == ["$182"]
        assert (
            "volume_price_analysis.agent.ai_client",
            logging.WARNING,
            "Briefing references 1 price level(s) absent from prompt data "
            "(possible hallucination): $182",
        ) in caplog.record_tuples

    def test_no_warning_when_grounded(self, caplog):
        import logging

        provider = _FakeProvider(text="AAPL is bullish today; watch the VWAP.")

        with caplog.at_level(logging.WARNING, logger="volume_price_analysis.agent.ai_client"):
            result = generate_briefing(
                scan_results=self._scan(),
                deep_analyses=[],
                provider=provider,
                model="m",
                api_key="k",
            )

        assert result.ungrounded_tickers == []
        assert result.ungrounded_levels == []
        assert "hallucination" not in caplog.text.lower()

    def test_grounds_projected_breadth_counts(self):
        scan = self._scan()
        scan["summary"]["breadth"] = {"new_highs": 9, "new_lows": 31, "net_new_highs": -22}
        provider = _FakeProvider(text="There were 9 new highs, with net new 20-day highs -22.")

        result = generate_briefing(scan, [], provider, "m", "k")

        assert result.ungrounded_levels == []


# ---------------------------------------------------------------------------
# Earnings guard tests
# ---------------------------------------------------------------------------

NOW_UTC = datetime(2026, 6, 28, 12, 0, tzinfo=UTC)


class TestCheckEarnings:
    """Unit tests for _check_earnings against an injected data source.

    Parsing Yahoo's raw ``.info`` payload now lives in YFinanceDataSource, so
    those cases are covered in test_data_fetcher.py; here the source hands back
    a datetime (or nothing) and only the 14-day window logic is under test.
    """

    def _source(self, earnings_dt):
        return InMemoryDataSource(earnings={"AAPL": earnings_dt})

    def test_no_earnings_date_returns_none(self):
        assert _check_earnings("AAPL", NOW_UTC, self._source(None)) is None

    def test_unknown_symbol_returns_none(self):
        assert _check_earnings("AAPL", NOW_UTC, InMemoryDataSource()) is None

    def test_earnings_within_14_days_returns_warning(self):
        result = _check_earnings("AAPL", NOW_UTC, self._source(NOW_UTC + timedelta(days=7)))
        assert result is not None
        assert "EARNINGS" in result
        assert "7 day" in result

    def test_earnings_in_past_returns_none(self):
        past = NOW_UTC - timedelta(days=3)
        assert _check_earnings("AAPL", NOW_UTC, self._source(past)) is None

    def test_earnings_more_than_14_days_out_returns_none(self):
        far_future = NOW_UTC + timedelta(days=30)
        assert _check_earnings("AAPL", NOW_UTC, self._source(far_future)) is None

    def test_boundary_exactly_14_days_out_warns(self):
        """The window is inclusive at both ends."""
        edge = NOW_UTC + timedelta(days=AgentConfig().scan_holding_period)
        assert _check_earnings("AAPL", NOW_UTC, self._source(edge)) is not None

    def test_after_hours_earnings_uses_market_calendar_day(self):
        now = datetime(2026, 8, 3, 12, 0, tzinfo=UTC)
        earnings = datetime(2026, 8, 18, 0, 30, tzinfo=UTC)  # August 17 at 20:30 ET
        result = _check_earnings("AAPL", now, self._source(earnings))
        assert result == "EARNINGS in 14 day(s) (2026-08-17)"

    def test_naive_datetime_uses_calendar_day_as_is(self):
        """A naive earnings date keeps its calendar day without timezone conversion."""
        naive_upcoming = datetime(2026, 7, 3)  # naive midnight, 5 days out
        result = _check_earnings("AAPL", NOW_UTC, self._source(naive_upcoming))
        assert result == "EARNINGS in 5 day(s) (2026-07-03)"

    def test_data_source_failure_propagates_to_the_batch(self):
        with pytest.raises(EarningsDateUnknownError):
            _check_earnings(
                "AAPL", NOW_UTC, self._source(EarningsDateUnknownError("provider down"))
            )


class TestFetchEarningsWarnings:
    """Tests for the concurrent batch fetch helper."""

    def test_empty_symbols_returns_empty_dict(self):
        assert _fetch_earnings_warnings([], NOW_UTC, InMemoryDataSource()) == ({}, set())

    def test_returns_only_symbols_with_warnings(self):
        source = InMemoryDataSource(earnings={"NVDA": NOW_UTC + timedelta(days=5)})

        result, unknown = _fetch_earnings_warnings(["AAPL", "NVDA", "MSFT"], NOW_UTC, source)

        assert set(result) == {"NVDA"}
        assert "EARNINGS in 5 day(s)" in result["NVDA"]
        assert unknown == set()

    def test_unknown_lookups_log_one_warning_listing_every_symbol(self, caplog):
        source = InMemoryDataSource(
            earnings={
                "TSLA": EarningsDateUnknownError("outage"),
                "AAPL": RuntimeError("unexpected"),
                "NVDA": NOW_UTC + timedelta(days=5),
            }
        )

        result, unknown = _fetch_earnings_warnings(
            ["TSLA", "AAPL", "NVDA", "MSFT"], NOW_UTC, source
        )

        assert set(result) == {"NVDA"}
        assert unknown == {"AAPL", "TSLA"}
        warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert warnings == ["Earnings date unknown for 2 symbol(s): AAPL, TSLA"]

    def test_no_unknowns_logs_no_warning(self, caplog):
        _fetch_earnings_warnings(["AAPL"], NOW_UTC, InMemoryDataSource())
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_slow_lookup_times_out_and_keeps_other_symbols(self, mocker, caplog):
        release = Event()
        finished = Event()

        class SlowSource(InMemoryDataSource):
            def earnings_date(self, symbol):
                if symbol == "AAPL":
                    try:
                        release.wait()
                    finally:
                        finished.set()
                return NOW_UTC + timedelta(days=5)

        mocker.patch(
            "volume_price_analysis.agent.morning_agent.EARNINGS_TIMEOUT_SECONDS",
            0.01,
        )
        caller = ThreadPoolExecutor(max_workers=1)
        try:
            with caplog.at_level(logging.DEBUG):
                future = caller.submit(
                    _fetch_earnings_warnings, ["AAPL", "NVDA"], NOW_UTC, SlowSource()
                )
                result, unknown = future.result(timeout=2)
            assert not finished.is_set(), "briefing waited for the timed-out lookup"
            assert set(result) == {"NVDA"}
            assert unknown == {"AAPL"}
            assert "Earnings date unknown for 1 symbol(s): AAPL" in caplog.text
            assert "Earnings lookup failed for AAPL" in caplog.text
            assert any(
                record.exc_info and isinstance(record.exc_info[1], TimeoutError)
                for record in caplog.records
            )
        finally:
            release.set()
            caller.shutdown(wait=True)
            assert finished.wait(timeout=2)

    def test_thread_pool_is_bounded(self):
        from concurrent.futures import ThreadPoolExecutor

        from volume_price_analysis.agent.morning_agent import _EARNINGS_MAX_WORKERS

        symbols = [f"SYM{i}" for i in range(_EARNINGS_MAX_WORKERS * 5)]
        with patch(
            "volume_price_analysis.agent.morning_agent.ThreadPoolExecutor",
            wraps=ThreadPoolExecutor,
        ) as mock_pool:
            _fetch_earnings_warnings(symbols, NOW_UTC, InMemoryDataSource())

        mock_pool.assert_called_once_with(max_workers=_EARNINGS_MAX_WORKERS)


# ---------------------------------------------------------------------------
# Ticker linkify tests
# ---------------------------------------------------------------------------


class TestLinkifyTickers:
    """Tests for _linkify_tickers in email_sender."""

    def test_wraps_ticker_in_tradingview_link(self):
        html = "<p><strong>AAPL</strong> looks bullish.</p>"
        result = _linkify_tickers(html, {"AAPL"})
        assert 'href="https://www.tradingview.com/chart/?symbol=AAPL"' in result
        assert ">AAPL<" in result

    def test_no_symbols_returns_unchanged(self):
        html = "<p>AAPL and NVDA look bullish.</p>"
        assert _linkify_tickers(html) == html
        assert _linkify_tickers(html, set()) == html

    def test_only_links_whitelisted_symbols(self):
        html = "<p>AAPL is up but NVDA is down.</p>"
        result = _linkify_tickers(html, {"AAPL"})
        assert 'symbol=AAPL"' in result
        assert 'symbol=NVDA"' not in result

    def test_skips_indicator_acronyms(self):
        html = "<p>RSI is 26.7 and ADX is 47.0 with HV at 21.5%.</p>"
        result = _linkify_tickers(html, {"BSX"})
        assert "<a " not in result

    def test_does_not_truncate_long_caps_words(self):
        html = "<p>EXTREME OVERSOLD CONDITION.</p>"
        result = _linkify_tickers(html, {"EXTRE", "OVERS", "CONDI"})
        assert "<a " not in result

    def test_does_not_link_option_strikes(self):
        html = "<p>Buy the 430C and sell the 475C.</p>"
        result = _linkify_tickers(html, {"C"})
        assert "<a " not in result

    def test_links_common_word_ticker_when_candidate(self):
        html = "<p><strong>HAS</strong> shows a bullish divergence.</p>"
        result = _linkify_tickers(html, {"HAS"})
        assert 'symbol=HAS"' in result

    def test_longest_symbol_wins_overlap(self):
        html = "<p>GOOGL broke out.</p>"
        result = _linkify_tickers(html, {"GOOG", "GOOGL"})
        assert 'symbol=GOOGL"' in result
        assert 'symbol=GOOG"' not in result

    def test_does_not_double_link(self):
        html = '<p><a href="https://example.com">TSLA</a> is volatile.</p>'
        result = _linkify_tickers(html, {"TSLA"})
        assert result.count("<a ") == 1

    def test_skips_html_tag_content(self):
        html = '<div CLASS="foo">NVDA is up</div>'
        result = _linkify_tickers(html, {"CLASS", "NVDA"})
        assert 'symbol=CLASS"' not in result
        assert 'symbol=NVDA"' in result

    def test_hyphenated_symbol(self):
        html = "<p>BRK-B is consolidating.</p>"
        result = _linkify_tickers(html, {"BRK-B"})
        assert 'symbol=BRK-B"' in result

    def test_empty_string(self):
        assert _linkify_tickers("", {"AAPL"}) == ""


class TestBuildEarningsPreamble:
    """build_earnings_preamble renders the AI prompt's earnings-risk block."""

    def test_empty_warnings_render_nothing(self):
        assert build_earnings_preamble({}) == ""

    def test_warnings_are_sorted_and_labelled(self):
        preamble = build_earnings_preamble(
            {"MSFT": "EARNINGS in 3 day(s)", "AAPL": "EARNINGS in 7 day(s)"}
        )
        assert "EARNINGS EVENT RISK" in preamble
        assert "within 14 days" in preamble
        assert preamble.index("AAPL") < preamble.index("MSFT")
        assert "  - AAPL: EARNINGS in 7 day(s)" in preamble
        assert preamble.startswith("\n\n")
        assert preamble.endswith("\n")


class TestConfigErrors:
    """_config_errors keeps only the errors that can actually block a run mode."""

    @staticmethod
    def _config(**overrides):
        base = {
            "ai_provider": "gemini",
            "ai_provider_api_key": "",
            "email_from": "",
            "email_password": "",
            "email_to": "",
        }
        base.update(overrides)
        return AgentConfig(**base)

    def test_dry_run_no_ai_ignores_provider_and_email_errors(self):
        assert _config_errors(self._config(), dry_run=True, no_ai=True) == []

    def test_dry_run_with_ai_keeps_only_ai_errors(self):
        errors = _config_errors(self._config(), dry_run=True, no_ai=False)
        assert errors == ["AI_PROVIDER_API_KEY is required"]

    def test_no_ai_keeps_only_email_errors(self):
        errors = _config_errors(self._config(), dry_run=False, no_ai=True)
        assert all("API_KEY" not in e and "AI_PROVIDER" not in e for e in errors)
        assert "EMAIL_FROM is required" in errors

    def test_full_run_keeps_all_errors(self):
        errors = _config_errors(self._config(), dry_run=False, no_ai=False)
        assert "AI_PROVIDER_API_KEY is required" in errors
        assert "EMAIL_FROM is required" in errors

    def test_valid_config_has_no_errors(self):
        config = self._config(
            ai_provider_api_key="k", email_from="a@b.com", email_password="p", email_to="c@d.com"
        )
        assert _config_errors(config, dry_run=False, no_ai=False) == []


# ---------------------------------------------------------------------------
# PDE-69: fixed conviction vocabulary and programmatic date
# ---------------------------------------------------------------------------


class TestSystemPromptDateAndConviction:
    def test_prompt_forbids_date_placeholders(self):
        assert "[Today's Date]" in SYSTEM_PROMPT
        assert "do NOT write" in SYSTEM_PROMPT

    def test_prompt_fixes_conviction_vocabulary(self):
        assert '"conviction" field' in SYSTEM_PROMPT
        assert "HIGH, MEDIUM, or LOW" in SYSTEM_PROMPT
        assert "Signal Quality" in SYSTEM_PROMPT  # named as a forbidden scale


class TestFormatBriefingDate:
    def test_no_zero_padding(self):
        assert format_briefing_date(date(2026, 9, 4)) == "Friday, September 4, 2026"

    def test_two_digit_day(self):
        assert format_briefing_date(date(2026, 12, 25)) == "Friday, December 25, 2026"


class TestStripDatePlaceholders:
    def test_removes_bracketed_placeholder_lines(self):
        text = (
            "# Briefing\n"
            "Date: [Today's Date]\n"
            "**Date:** [Insert Date]\n"
            "*Date*: [DATE]\n"
            "**Date: [Insert Date]**\n"
            "## Date: [Today's Date]\n"
            "- Date: [Today's Date]\n"
            "Real content\n"
        )
        assert strip_date_placeholders(text) == "# Briefing\nReal content\n"

    def test_keeps_real_dates_and_other_brackets(self):
        text = "Date: September 4, 2026\nSee [link](x) for the date\n"
        assert strip_date_placeholders(text) == text

    def test_leaves_links_and_trailing_prose_intact(self):
        # A bracket that is a markdown link or is followed by prose is not a
        # placeholder line; stripping a prefix would leave debris behind.
        text = (
            "Date: [September 4, 2026](https://example.com/calendar) — earnings\n"
            "Date: [Today's Date] - Market Open\n"
        )
        assert strip_date_placeholders(text) == text

    def test_empty(self):
        assert strip_date_placeholders("") == ""


class TestBriefingDateInPrompt:
    def test_date_is_stated_up_front(self):
        prompt = build_briefing_prompt({"summary": {}}, [], briefing_date=date(2026, 9, 4))
        assert "Briefing date: Friday, September 4, 2026 (2026-09-04, US/Eastern)." in prompt
        assert prompt.index("Briefing date:") < prompt.index("## Scan Results")

    def test_omitted_when_unknown(self):
        assert "Briefing date" not in build_briefing_prompt({"summary": {}}, [])

    def test_generate_briefing_passes_date_and_scrubs_output(self):
        provider = _FakeProvider(text="Date: [Today's Date]\n# Briefing\nBody")
        result = generate_briefing(
            scan_results={"summary": {}},
            deep_analyses=[],
            provider=provider,
            model="m",
            api_key="k",
            briefing_date=date(2026, 9, 4),
        )
        assert "Briefing date: Friday, September 4, 2026" in provider.user_content
        assert result.text == "# Briefing\nBody"


class TestConvictionReachesTheModel:
    def test_deep_projection_carries_conviction(self):
        assert _project_deep_analysis({"symbol": "A", "conviction": "HIGH"})["conviction"] == "HIGH"
        assert "conviction" not in _project_deep_analysis({"symbol": "A"})

    def test_prompt_contains_conviction_for_scan_candidates(self):
        scan = {
            "summary": {},
            "high_conviction_setups": [{"symbol": "AAPL", "composite_score": 5.0}],
            "top_bullish": [{"symbol": "AAPL", "composite_score": 5.0}],
        }
        prompt = build_briefing_prompt(scan, [], picks=build_picks(scan))
        assert '"conviction": "HIGH"' in prompt


class TestRunMorningBriefingDateAndPicks:
    @pytest.mark.asyncio
    async def test_date_is_eastern_and_body_is_templated(self, fake_smtp):
        scan = _scan_result(
            top_bullish=[{"symbol": "AAPL", "composite_score": 4.4, "latest_price": 10.0}],
            scan_parameters={"symbols_scanned": 10},
        )
        provider = _FakeProvider(text="## Executive Summary\nok")
        # 01:30 UTC on the 5th is still the evening of the 4th in New York.
        now = datetime(2026, 9, 5, 1, 30, tzinfo=UTC)

        await run_morning_briefing(
            _config(max_deep_analysis=1),
            data_source=agent_source(["AAPL"]),
            now=now,
            scan=_FakeScan(scan),
            analyze=_FakeAnalyze({"AAPL": _analysis("AAPL", 4.4, latest_price=10.5)}),
            provider=provider,
        )

        prompt = provider.user_content
        assert "Briefing date: Friday, September 4, 2026 (2026-09-04, US/Eastern)" in prompt
        # One derivation, three readers (PDE-150): the Pick list, the deep
        # analysis grafted from it, and the prompt projection fed from it.
        assert _prompt_scan(prompt)["top_bullish"][0]["conviction"] == "MEDIUM"
        assert _prompt_deep(prompt, "AAPL")["conviction"] == "MEDIUM"
        assert "| AAPL | bullish | MEDIUM |" in _sent_plain_body(fake_smtp)

        assert _sent_message(fake_smtp)["Subject"] == "Morning Market Briefing - 2026-09-04"
        # The Eastern date reaches the rendered title; the layout itself is
        # pinned in tests/test_briefing.py.
        body = _sent_plain_body(fake_smtp)
        assert body.startswith("# Morning Market Briefing — Friday, September 4, 2026\n")

    @pytest.mark.asyncio
    async def test_fallback_briefing_gets_the_same_template(self, capsys):
        config = AgentConfig(ai_provider="gemini", ai_provider_api_key="k")

        result = await run_morning_briefing(
            config,
            dry_run=True,
            data_source=agent_source(),
            now=datetime(2026, 9, 4, 12, 30, tzinfo=UTC),
            scan=_FakeScan(),
            provider=_FakeProvider(errors=[RuntimeError("down")]),
        )

        out = capsys.readouterr().out
        assert result.degraded
        # The fallback renderer ran (layout pinned in tests/test_briefing.py).
        assert "## Fallback Briefing (AI unavailable)" in out

    @pytest.mark.asyncio
    async def test_naive_now_is_rejected(self):
        config = AgentConfig(ai_provider="gemini", ai_provider_api_key="k")
        with pytest.raises(ValueError, match="aware"):
            await run_morning_briefing(
                config, dry_run=True, data_source=agent_source(), now=datetime(2026, 9, 4)
            )

    @pytest.mark.asyncio
    async def test_regime_check_uses_the_briefing_date(self):
        """The regime's causal cutoff is the injected briefing date, not the wall clock."""
        # SPY sessions run past the briefing date; the wall clock would admit them all.
        spy = pd.DataFrame(
            {
                "Date": pd.bdate_range(end="2026-09-10", periods=30),
                "Close": [600.0] * 30,
            }
        )
        config = AgentConfig(ai_provider="gemini", ai_provider_api_key="k")

        result = await run_morning_briefing(
            config,
            dry_run=True,
            data_source=agent_source(spy=spy),
            # 01:30 UTC on the 5th is the evening of Friday the 4th in New York.
            now=datetime(2026, 9, 5, 1, 30, tzinfo=UTC),
            scan=_FakeScan(),
            provider=_FakeProvider(text="ok"),
        )

        assert result.regime["regime"] == "bullish"
        assert result.regime["as_of"] == "2026-09-03"


@pytest.fixture(autouse=True)
def retry_sleep(mocker):
    return mocker.patch("volume_price_analysis.retry._sleep")


@pytest.mark.parametrize("failures, status", [(3, None), (4, None), (1, 400), (1, 401)])
async def test_ai_failures_before_fallback(mocker, capsys, retry_sleep, failures, status):
    error = TimeoutError()
    if status is not None:
        import anthropic
        import httpx2

        error = anthropic.APIStatusError(
            "test error",
            response=httpx2.Response(
                status, request=httpx2.Request("POST", "https://example.test")
            ),
            body=None,
        )
    provider = mocker.Mock(side_effect=[error] * failures + ["Recovered model prose"])
    result = await run_morning_briefing(
        AgentConfig(ai_provider="anthropic"),
        dry_run=True,
        data_source=agent_source(),
        scan=_FakeScan(),
        provider=provider,
    )
    body = capsys.readouterr().out
    # The briefing call gets its own, longer budget: 4 attempts, 15s/30s/60s.
    calls = 1 if status is not None else min(failures + 1, 4)
    assert provider.call_count == calls
    assert retry_sleep.call_args_list == [mocker.call(d) for d in (15, 30, 60)[: calls - 1]]
    recovered = status is None and failures < 4
    assert result.degraded is (not recovered)
    assert ("## Fallback Briefing (AI unavailable)" in body) is (not recovered)
    if recovered:
        assert "Recovered model prose" in body
        assert result.reason is None
    else:
        assert "Recovered model prose" not in body
        assert "used fallback briefing" in result.reason
        # The run log names the failure, so a fallback can be diagnosed later.
        expected = "TimeoutError" if status is None else f"APIStatusError {status}"
        assert f"({expected})" in result.reason


@pytest.mark.parametrize(
    "error",
    [
        smtplib.SMTPServerDisconnected("lost connection"),
        smtplib.SMTPDataError(451, b"try later"),
        OSError("connection failed"),
        TimeoutError(),
    ],
)
def test_email_recovers_from_transient_failure(mocker, retry_sleep, error):
    smtp = FakeSmtp()
    factory = mocker.Mock(side_effect=[error, smtp])
    creds = SmtpCreds.from_parts("a@b.com", "test", "c@d.com")
    send_email(build_error_message(creds, "boom"), creds, smtp_factory=factory)
    assert len(smtp.sent) == 1
    assert factory.call_count == 2
    retry_sleep.assert_called_once_with(2)


@pytest.mark.parametrize(
    "error",
    [
        smtplib.SMTPResponseException(421, b"closing connection"),
        smtplib.SMTPServerDisconnected("lost connection"),
        OSError("connection dropped"),
    ],
)
def test_email_cleanup_failure_after_send_is_success(mocker, retry_sleep, caplog, error):
    class CleanupFailureSmtp(FakeSmtp):
        def __exit__(self, *exc_info):
            raise error

    smtp = CleanupFailureSmtp()
    factory = mocker.Mock(return_value=smtp)
    creds = SmtpCreds.from_parts("a@b.com", "test", "c@d.com")
    with caplog.at_level(logging.WARNING):
        send_email(build_error_message(creds, "boom"), creds, smtp_factory=factory)
    assert len(smtp.sent) == 1
    factory.assert_called_once()
    retry_sleep.assert_not_called()
    assert "SMTP cleanup failed after successful send" in caplog.text


@pytest.mark.parametrize(
    "error",
    [
        smtplib.SMTPAuthenticationError(454, b"auth failed"),
        smtplib.SMTPDataError(550, b"rejected"),
        smtplib.SMTPNotSupportedError("no TLS"),
    ],
)
def test_email_permanent_failure_is_not_retried(mocker, retry_sleep, error):
    factory = mocker.Mock(side_effect=error)
    creds = SmtpCreds.from_parts("a@b.com", "test", "c@d.com")
    with pytest.raises(type(error)) as raised:
        send_email(build_error_message(creds, "boom"), creds, smtp_factory=factory)
    assert raised.value is error
    factory.assert_called_once()
    retry_sleep.assert_not_called()


@pytest.mark.parametrize("provider_name", ["anthropic", "gemini"])
@pytest.mark.parametrize(
    "status, retryable",
    [(408, True), (409, True), (429, True), (503, True), (400, False), (401, False), (403, False)],
)
def test_ai_provider_status_retry_policy(provider_name, status, retryable):
    import anthropic
    import httpx2
    from google.genai.errors import APIError

    from volume_price_analysis.agent.ai_client import is_transient_ai_error

    if provider_name == "anthropic":
        error = anthropic.APIStatusError(
            "test error",
            response=httpx2.Response(
                status, request=httpx2.Request("POST", "https://example.test")
            ),
            body=None,
        )
    else:
        error = APIError(status, {"error": {"message": "test error"}})
    assert is_transient_ai_error(error) is retryable


def test_ai_error_without_status_code_is_not_retried():
    from google.genai.errors import APIError

    from volume_price_analysis.agent.ai_client import is_transient_ai_error

    error = APIError(500, {"error": {"message": "test error"}})
    error.code = None  # type: ignore[assignment]
    assert is_transient_ai_error(error) is False


@pytest.mark.parametrize("error_cls", ["ConnectError", "ReadTimeout", "RemoteProtocolError"])
def test_gemini_httpx2_transport_errors_are_retried(error_cls):
    # google-genai v3 sends requests through httpx2 and lets its transport errors propagate.
    import httpx2

    from volume_price_analysis.agent.ai_client import is_transient_ai_error

    error = getattr(httpx2, error_cls)(
        "boom", request=httpx2.Request("POST", "https://example.test")
    )
    assert is_transient_ai_error(error) is True


@pytest.mark.parametrize(
    "error",
    [
        smtplib.SMTPServerDisconnected("disconnected"),
        smtplib.SMTPDataError(451, b"try later"),
        smtplib.SMTPRecipientsRefused({"c@d.com": (450, b"busy")}),
        OSError("connection failed"),
        TimeoutError("timed out"),
        ssl.SSLError("TLS failed"),
        ConnectionError("connection lost"),
    ],
)
def test_email_send_exhaustion_reraises_last_error(mocker, retry_sleep, caplog, error):
    smtp = FakeSmtp(sendmail_error=error)
    factory = mocker.Mock(return_value=smtp)
    creds = SmtpCreds.from_parts("a@b.com", "test", "c@d.com")
    with pytest.raises(type(error)) as raised:
        send_email(build_error_message(creds, "boom"), creds, smtp_factory=factory)
    assert raised.value is error
    assert factory.call_count == 3
    assert smtp.sent == []
    assert retry_sleep.call_args_list == [mocker.call(2), mocker.call(4)]

    records = [r for r in caplog.records if r.message == "Failed to send email"]
    assert len(records) == 1
    assert records[0].levelno == logging.ERROR
    assert records[0].exc_info[1] is error


@pytest.mark.parametrize("provider_name", ["anthropic", "gemini"])
@pytest.mark.parametrize("text", ["", " \n\t", "Date: [Today's Date]\n"])
@pytest.mark.parametrize("truncated", [False, True])
async def test_empty_model_text_emails_fallback_without_retry(
    mocker, fake_smtp, retry_sleep, provider_name, text, truncated
):
    if provider_name == "anthropic":
        client = TestGenerateAnthropicAdapter._mock_client(
            mocker, text=text, stop_reason="max_tokens" if truncated else "end_turn"
        )
        request = client.messages.create
    else:
        client = TestGenerateGeminiAdapter._mock_client(
            mocker, text=text, finish_reason="MAX_TOKENS" if truncated else None
        )
        request = client.models.generate_content
    config = _config(ai_provider=provider_name)

    # No provider argument: the production adapter for ai_provider runs
    # against the mocked SDK client.
    result = await run_morning_briefing(config, data_source=agent_source(), scan=_FakeScan())

    assert result.degraded
    assert "used fallback briefing" in result.reason
    assert result.email_sent
    assert "## Fallback Briefing (AI unavailable)" in _sent_plain_body(fake_smtp)
    request.assert_called_once()
    retry_sleep.assert_not_called()


def test_gemini_safety_block_is_non_transient_failure(mocker):
    client = TestGenerateGeminiAdapter._mock_client(mocker, text=None, finish_reason="SAFETY")

    with pytest.raises(ValueError, match="empty briefing") as raised:
        generate_briefing({}, [], generate_gemini, "model", "key")

    assert not is_transient_ai_error(raised.value)
    client.models.generate_content.assert_called_once()


async def test_earnings_failure_warns_and_briefing_continues(mocker, caplog, capsys):
    class FailingEarningsSource(InMemoryDataSource):
        def earnings_date(self, symbol):
            raise ValueError("unexpected earningsDate shape")

    provider = _FakeProvider(text="Morning briefing prose")

    result = await run_morning_briefing(
        AgentConfig(ai_provider="gemini"),
        dry_run=True,
        data_source=FailingEarningsSource(frames={"AAPL": _STUB_FRAME}),
        scan=_FakeScan(_scan_result(top_bullish=[{"symbol": "AAPL", "composite_score": 3.0}])),
        analyze=_FakeAnalyze({"AAPL": _analysis("AAPL", 3.0)}),
        provider=provider,
    )

    assert not result.degraded
    assert "Morning briefing prose" in capsys.readouterr().out
    assert "EARNINGS" not in provider.user_content
    records = [r for r in caplog.records if r.message.startswith("Earnings")]
    assert [(r.levelno, r.message) for r in records if r.levelno >= logging.WARNING] == [
        (logging.WARNING, "Earnings date unknown for 1 symbol(s): AAPL")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("score", [5.0, -5.0])
@pytest.mark.parametrize("placement", ["high_only", "both", "regular_only"])
@pytest.mark.parametrize("analysis_status", ["capped", "failed", "success"])
async def test_tjx_earnings_demoted_in_prompt_and_briefing(
    capsys, score, placement, analysis_status
):
    candidate = {"symbol": "TJX", "composite_score": score, "adx": 35, "hv_percentile": 20}
    direction = "bullish" if score > 0 else "bearish"
    safe = {"symbol": "SAFE", "composite_score": 5.0}
    scan = {
        "summary": {
            "total_candidates": 2,
            "bullish_setups": 1,
            "bearish_setups": 0,
            "high_conviction": 2,
        },
        "high_conviction_setups": [safe] if placement == "regular_only" else [candidate, safe],
        "top_bullish": [],
        "top_bearish": [],
    }
    if placement != "high_only":
        scan[f"top_{direction}"] = [candidate]
    provider = _FakeProvider(text="Briefing prose")
    source = agent_source(
        ["TJX"] if analysis_status == "success" else [],
        earnings={"TJX": datetime(2026, 8, 6)},
    )
    await run_morning_briefing(
        AgentConfig(max_deep_analysis=0 if analysis_status == "capped" else 2),
        dry_run=True,
        data_source=source,
        now=datetime(2026, 8, 3, 12, tzinfo=UTC),
        scan=_FakeScan(scan),
        analyze=_FakeAnalyze({"TJX": _analysis("TJX", score)}),
        provider=provider,
    )

    prompt = provider.user_content
    projected_scan = _prompt_scan(prompt)
    assert [c["symbol"] for c in projected_scan["high_conviction_setups"]] == ["SAFE"]
    assert projected_scan["high_conviction_setups"][0]["conviction"] == "HIGH"
    assert projected_scan["summary"]["high_conviction"] == 1
    tjx = projected_scan[f"top_{direction}"][0]
    assert tjx["symbol"] == "TJX"
    assert tjx["conviction"] == "MEDIUM"
    assert "2026-08-06" in tjx["earnings_warning"]
    assert "never present them as high conviction" in prompt
    body = capsys.readouterr().out
    assert f"| TJX | {direction} | MEDIUM |" in body
    assert "2026-08-06" in body
    if analysis_status == "success":
        assert _prompt_deep(prompt, "TJX")["conviction"] == "MEDIUM"
    assert scan["high_conviction_setups"] == (
        [safe] if placement == "regular_only" else [candidate, safe]
    )
    assert "earnings_warning" not in candidate


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("earnings", "expected"),
    [
        (datetime(2026, 8, 3), "MEDIUM"),  # date-only, same day
        (datetime(2026, 8, 17, 23, tzinfo=UTC), "MEDIUM"),  # final holding day
        (datetime(2026, 8, 18), "HIGH"),  # date-only, just outside
        (datetime(2026, 8, 2, tzinfo=UTC), "HIGH"),  # past
        (None, "HIGH"),
        (ValueError("lookup unavailable"), "HIGH"),
    ],
)
async def test_earnings_holding_window_and_missing_dates(capsys, earnings, expected):
    class EarningsSource(InMemoryDataSource):
        def earnings_date(self, symbol):
            if isinstance(earnings, Exception):
                raise earnings
            return super().earnings_date(symbol)

    candidate = {"symbol": "TJX", "composite_score": 5.0, "adx": 35, "hv_percentile": 20}
    provider = _FakeProvider(errors=[ValueError("AI unavailable")])
    source = EarningsSource(earnings={"TJX": None if isinstance(earnings, Exception) else earnings})
    await run_morning_briefing(
        AgentConfig(max_deep_analysis=0),
        dry_run=True,
        data_source=source,
        now=datetime(2026, 8, 3, 12, tzinfo=UTC),
        scan=_FakeScan(_scan_result(top_bullish=[candidate], high_conviction=[candidate])),
        provider=provider,
    )
    projected_scan = _prompt_scan(provider.user_content)
    assert projected_scan["top_bullish"][0]["conviction"] == expected
    assert bool(projected_scan["high_conviction_setups"]) == (expected == "HIGH")
    body = capsys.readouterr().out
    assert f"| TJX | bullish | {expected} |" in body
    assert f"**High conviction:** {1 if expected == 'HIGH' else 0}" in body


def test_prompt_carries_pick_entry_stop_and_target_without_mutating_candidates():
    from copy import deepcopy

    from volume_price_analysis.agent.picks import build_picks

    candidate = {"symbol": "TEST", "latest_price": 100.0, "composite_score": -4.0, "atr": 3.0}
    scan = {"top_bearish": [candidate]}
    original = deepcopy(scan)
    deep = [{"symbol": "TEST", "latest_price": 999.0}]
    prompt = build_briefing_prompt(scan, deep, picks=build_picks(scan, deep))
    projected = json.loads(prompt.split("```json\n", 1)[1].split("```", 1)[0])
    row = projected["top_bearish"][0]
    assert (row["entry"], row["stop"], row["target"]) == (100.0, 106.0, 88.0)
    assert scan == original


async def test_briefing_uses_configured_scan_parameters():
    config = _config()
    config.scan_period = "6mo"
    config.scan_holding_period = 30
    config.scan_min_score = 3.5
    config.scan_min_adx = 25
    config.scan_max_iv_percentile = 60
    config.scan_min_avg_daily_volume = 750_000
    config.scan_max_results = 8
    scan = _FakeScan()
    await run_morning_briefing(
        config, dry_run=True, no_ai=True, data_source=agent_source(), scan=scan
    )
    args = scan.calls[0]
    assert {
        key: args[key]
        for key in (
            "period",
            "holding_period",
            "min_score",
            "min_adx",
            "max_iv_percentile",
            "min_avg_daily_volume",
            "max_results",
        )
    } == {
        "period": "6mo",
        "holding_period": 30,
        "min_score": 3.5,
        "min_adx": 25,
        "max_iv_percentile": 60,
        "min_avg_daily_volume": 750_000,
        "max_results": 8,
    }


@pytest.mark.parametrize("holding_period,expected", [(7, "HIGH"), (30, "MEDIUM")])
async def test_configured_holding_period_reaches_earnings_window(capsys, holding_period, expected):
    candidate = {"symbol": "TJX", "composite_score": 5.0, "adx": 35, "hv_percentile": 20}
    provider = _FakeProvider()
    await run_morning_briefing(
        AgentConfig(scan_holding_period=holding_period),
        dry_run=True,
        data_source=InMemoryDataSource(earnings={"TJX": datetime(2026, 8, 23)}),
        now=datetime(2026, 8, 3, 12, tzinfo=UTC),
        scan=_FakeScan(_scan_result(top_bullish=[candidate], high_conviction=[candidate])),
        analyze=lambda symbol, data, **kwargs: {"symbol": symbol},
        provider=provider,
    )
    projected_scan = _prompt_scan(provider.user_content)
    assert projected_scan["top_bullish"][0]["conviction"] == expected
    if expected == "MEDIUM":
        assert f"within {holding_period} days" in provider.user_content
    else:
        assert "EARNINGS EVENT RISK" not in provider.user_content


_GATE_CANDIDATE = {"symbol": "BLK", "composite_score": 5.0, "adx": 35, "hv_percentile": 20}


async def _earnings_briefing(info, *, now=datetime(2026, 12, 30, 13, tzinfo=UTC)):
    """Run a briefing whose earnings guard reads ``info`` through the production adapter."""
    adapter = YFinanceDataSource(wall_clock=lambda: now)

    class YahooEarningsSource(InMemoryDataSource):
        def earnings_date(self, symbol):
            return adapter.earnings_date(symbol)

    provider = _FakeProvider()
    ticker = MagicMock()
    if isinstance(info, Exception):
        ticker.side_effect = info
    else:
        ticker.return_value.info = info
    with patch("volume_price_analysis.data_fetcher.yf.Ticker", ticker):
        await run_morning_briefing(
            AgentConfig(max_deep_analysis=0),
            dry_run=True,
            data_source=YahooEarningsSource(),
            now=now,
            scan=_FakeScan(
                _scan_result(top_bullish=[_GATE_CANDIDATE], high_conviction=[_GATE_CANDIDATE])
            ),
            provider=provider,
        )
    return provider.user_content


def _epoch(*args) -> int:
    return int(datetime(*args, tzinfo=UTC).timestamp())


@pytest.mark.parametrize(
    ("info", "days"),
    [
        pytest.param(
            {
                "marketState": "CLOSED",
                "earningsTimestamp": _epoch(2026, 10, 14, 10),
                "earningsTimestampStart": _epoch(2027, 1, 13, 13),
                "isEarningsDateEstimate": True,
            },
            14,
            id="estimated-next-date",
        ),
        pytest.param({"earningsTimestamp": _epoch(2026, 12, 30, 12)}, 0, id="today"),
    ],
)
async def test_yahoo_next_date_warns_and_bars_high(capsys, info, days):
    prompt = await _earnings_briefing(info)

    body = capsys.readouterr().out
    assert "| BLK | bullish | MEDIUM |" in body
    assert f"EARNINGS in {days} day(s)" in body
    assert "earnings unknown" not in body
    assert _prompt_scan(prompt)["high_conviction_setups"] == []


@pytest.mark.parametrize(
    "info",
    [
        pytest.param(
            {"marketState": "CLOSED", "earningsTimestamp": _epoch(2026, 10, 14)}, id="only-past"
        ),
        pytest.param({}, id="empty"),
        pytest.param({"trailingPegRatio": None}, id="near-empty"),
        pytest.param(RuntimeError("outage"), id="exception"),
        pytest.param({"marketState": "CLOSED", "earningsDate": []}, id="empty-list"),
    ],
)
async def test_unknown_earnings_only_adds_a_flag(capsys, info):
    baseline_prompt = await _earnings_briefing({"marketState": "CLOSED"})
    baseline = capsys.readouterr().out

    prompt = await _earnings_briefing(info)
    body = capsys.readouterr().out

    assert "| BLK | bullish | HIGH | +5.00 | — | earnings unknown |" in body
    assert "| BLK | bullish | HIGH | +5.00 | — | — |" in baseline
    assert prompt == baseline_prompt


class TestLedger:
    """PDE-195: picks are appended to LEDGER_PATH only after a successful send."""

    NOW = datetime(2026, 9, 8, 12, 30, tzinfo=UTC)
    SCAN = (
        {"symbol": "AAPL", "composite_score": 5.2, "latest_price": 190.1, "atr": 3.0},
        {"symbol": "TSLA", "composite_score": -2.5, "latest_price": 240.5},
    )

    async def _run(self, ledger_path, **kwargs):
        config = _config(max_deep_analysis=1, ledger_path=str(ledger_path) if ledger_path else "")
        return await run_morning_briefing(
            config,
            **{
                "data_source": agent_source(["AAPL"]),
                "now": self.NOW,
                "scan": _FakeScan(
                    _scan_result(top_bullish=[self.SCAN[0]], top_bearish=[self.SCAN[1]])
                ),
                "analyze": _FakeAnalyze({"AAPL": _analysis("AAPL", 5.2)}),
                "provider": _FakeProvider(text="# Briefing"),
                **kwargs,
            },
        )

    @staticmethod
    def _seed_due_pick(path) -> InMemoryDataSource:
        """Seed a month-old pick row; return the source whose history grades it.

        OLD closes +5% at 5 sessions and flat at 10 and 14.
        """
        row = {
            "schema": 1,
            "kind": "pick",
            "briefing_date": "2026-08-10",
            "symbol": "OLD",
            "direction": "bullish",
            "conviction": "HIGH",
            "price": 100.0,
            "stop": None,
            "target": None,
            "holding_period": 14,
            "regime_conflict": False,
        }
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        closes = [100.0] * 25
        closes[9] = 105.0
        history = pd.DataFrame(
            {
                "Date": pd.bdate_range("2026-08-03", periods=25),
                "Open": closes,
                "High": [c + 1 for c in closes],
                "Low": [c - 1 for c in closes],
                "Close": closes,
                "Volume": [1_000_000] * 25,
            }
        )
        return InMemoryDataSource(frames={"AAPL": _STUB_FRAME, "OLD": history})

    @staticmethod
    def _rows(path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    @pytest.mark.asyncio
    async def test_successful_send_appends_one_row_per_pick(self, fake_smtp, tmp_path):
        path = tmp_path / "picks.jsonl"

        await self._run(path)

        aapl, tsla = self._rows(path)
        assert aapl == {
            "schema": 1,
            "kind": "pick",
            "briefing_date": "2026-09-08",
            "symbol": "AAPL",
            "direction": "bullish",
            "conviction": "MEDIUM",
            "score": 5.2,
            "price": 190.1,
            "stop": pytest.approx(184.1),
            "target": pytest.approx(202.1),
            "holding_period": 14,
            "regime": "unknown",
            "regime_conflict": False,
            "earnings_warning": None,
        }
        assert (tsla["symbol"], tsla["direction"], tsla["stop"]) == ("TSLA", "bearish", None)

    @pytest.mark.asyncio
    async def test_rerunning_the_same_date_writes_nothing_new(self, fake_smtp, tmp_path):
        path = tmp_path / "picks.jsonl"
        await self._run(path)
        before = path.read_bytes()

        await self._run(path)

        assert len(fake_smtp.sent) == 2
        assert path.read_bytes() == before

    @pytest.mark.asyncio
    async def test_row_carries_the_configured_holding_period_and_flags(self, fake_smtp, tmp_path):
        path = tmp_path / "picks.jsonl"
        await run_morning_briefing(
            _config(ledger_path=str(path), scan_holding_period=7),
            data_source=agent_source(earnings={"AAPL": datetime(2026, 9, 10, 16, tzinfo=UTC)}),
            now=self.NOW,
            scan=_FakeScan(_scan_result(top_bullish=[self.SCAN[0]])),
            provider=_FakeProvider(),
        )

        (row,) = self._rows(path)
        assert row["holding_period"] == 7
        assert row["earnings_warning"] == "EARNINGS in 2 day(s) (2026-09-10)"

    @pytest.mark.asyncio
    async def test_unknown_earnings_leaves_the_row_unchanged(self, fake_smtp, tmp_path):
        rows = {}
        for name, earnings in {
            "known": None,
            "unknown": EarningsDateUnknownError("outage"),
        }.items():
            path = tmp_path / f"{name}.jsonl"
            await run_morning_briefing(
                _config(ledger_path=str(path)),
                data_source=agent_source(earnings={"AAPL": earnings}),
                now=self.NOW,
                scan=_FakeScan(_scan_result(top_bullish=[self.SCAN[0]])),
                provider=_FakeProvider(),
            )
            rows[name] = self._rows(path)

        assert rows["unknown"] == rows["known"]
        assert rows["unknown"][0]["earnings_warning"] is None

    @pytest.mark.asyncio
    async def test_unset_ledger_path_writes_nothing_and_logs_once(
        self, fake_smtp, tmp_path, monkeypatch, caplog
    ):
        monkeypatch.chdir(tmp_path)

        with caplog.at_level(logging.INFO):
            await self._run(None)

        assert list(tmp_path.iterdir()) == []
        mentions = [r.getMessage() for r in caplog.records if "LEDGER_PATH" in r.getMessage()]
        assert mentions == [
            "LEDGER_PATH is not set: picks are not recorded and no scorecard is rendered"
        ]

    @pytest.mark.parametrize("mode", [{"dry_run": True}, {"no_ai": True}])
    @pytest.mark.asyncio
    async def test_dry_run_and_no_ai_leave_the_ledger_untouched(
        self, fake_smtp, tmp_path, capsys, mode
    ):
        # A grade is due and today has picks: a real send would write both.
        path = tmp_path / "picks.jsonl"
        source = self._seed_due_pick(path)
        before = path.read_bytes()

        await self._run(path, data_source=source, **mode)

        assert path.read_bytes() == before
        if "dry_run" in mode:
            # The dry run still previews the scorecard from grades held in memory.
            assert "| HIGH | 100% / +5.00% (n=1) |" in capsys.readouterr().out

    @pytest.mark.asyncio
    async def test_dry_run_does_not_create_a_missing_ledger(self, tmp_path, capsys):
        path = tmp_path / "picks.jsonl"
        await self._run(path, dry_run=True)
        assert not path.exists()

    @pytest.mark.asyncio
    async def test_due_grades_reach_the_scorecard_and_the_ledger(self, fake_smtp, tmp_path):
        path = tmp_path / "picks.jsonl"
        source = self._seed_due_pick(path)

        await self._run(path, data_source=source)

        body = _sent_plain_body(fake_smtp)
        assert "## Scorecard" in body
        assert "| HIGH | 100% / +5.00% (n=1) | 0% / +0.00% (n=1) | 0% / +0.00% (n=1) |" in body
        rows = self._rows(path)
        assert [(r["kind"], r["symbol"], r.get("horizon")) for r in rows] == [
            ("pick", "OLD", None),
            ("grade", "OLD", 5),
            ("grade", "OLD", 10),
            ("grade", "OLD", 14),
            ("pick", "AAPL", None),
            ("pick", "TSLA", None),
        ]

    @pytest.mark.asyncio
    async def test_no_scorecard_without_graded_rows(self, fake_smtp, tmp_path):
        await self._run(tmp_path / "picks.jsonl")
        assert "Scorecard" not in _sent_plain_body(fake_smtp)

    @pytest.mark.asyncio
    async def test_failed_send_writes_nothing(self, fake_smtp, tmp_path):
        path = tmp_path / "picks.jsonl"
        fake_smtp.sendmail_error = smtplib.SMTPException("relay refused")

        with pytest.raises(smtplib.SMTPException):
            await self._run(path)

        assert not path.exists()

    @pytest.mark.asyncio
    async def test_unusable_ledger_path_never_fails_the_briefing(self, fake_smtp, tmp_path, caplog):
        # A directory can be neither read nor appended to, on any platform.
        result = await self._run(tmp_path)

        assert result.email_sent
        assert len(fake_smtp.sent) == 1
        assert "Ledger grading failed" in caplog.text
        assert "Ledger write failed" in caplog.text


def _option_chain(expiry=date(2026, 9, 18), *, open_interest=500.0, bid=2.9):
    from volume_price_analysis.option_market import OptionChain

    legs = pd.DataFrame(
        {
            "strike": [95.0, 100.0, 105.0],
            "bid": [6.0, bid, 1.0],
            "ask": [6.2, 3.1, 1.1],
            "impliedVolatility": [0.31, 0.30, 0.29],
            "openInterest": [200.0, open_interest, 300.0],
        }
    )
    return OptionChain(expiry=expiry, calls=legs, puts=legs.copy())


class TestOptionMarketInBriefing:
    """PDE-247: each deep analysis gains an option_market block; failures degrade."""

    NOW = datetime(2026, 9, 4, 12, 30, tzinfo=UTC)

    async def _run(self, source, provider=None, **config):
        analysis = _analysis("AAPL", 4.2, latest_price=100.0)
        provider = provider or _FakeProvider()
        await run_morning_briefing(
            _config(ai_provider="anthropic", **config),
            dry_run=True,
            data_source=source,
            now=self.NOW,
            scan=_FakeScan(
                _scan_result(
                    top_bullish=[
                        {"symbol": "AAPL", "composite_score": 4.2, "latest_price": 100.0, "atr": 2}
                    ]
                )
            ),
            analyze=_FakeAnalyze({"AAPL": analysis}),
            provider=provider,
        )
        return analysis, provider

    @pytest.mark.asyncio
    async def test_chain_is_fetched_for_the_holding_period_and_reaches_prompt_and_table(
        self, capsys
    ):
        closes = [100.0 + (i % 3) for i in range(30)]
        frame = pd.DataFrame(
            {
                "Date": pd.date_range("2026-07-01", periods=30),
                "Open": closes,
                "High": closes,
                "Low": closes,
                "Close": closes,
                "Volume": [1_000_000] * 30,
            }
        )
        source = InMemoryDataSource(
            frames={"AAPL": frame}, option_chains={"AAPL": _option_chain(open_interest=10.0)}
        )

        analysis, provider = await self._run(source)

        assert source.option_chain_calls == [
            ("AAPL", AgentConfig().scan_holding_period, date(2026, 9, 4))
        ]
        market = analysis["option_market"]
        assert market["available"] is True
        assert market["atm_iv"] == pytest.approx(0.30)
        assert market["iv_hv20_ratio"] is not None
        assert market["liquid"] is False
        assert _prompt_deep(provider.user_content, "AAPL")["option_market"] == market
        out = capsys.readouterr().out
        assert "illiquid options" in out
        assert "- AAPL: 2026-09-18 (14 DTE) · ATM IV 30.0%" in out

    @pytest.mark.asyncio
    async def test_no_chain_is_flagged_unavailable(self):
        analysis, provider = await self._run(agent_source(["AAPL"]))
        assert analysis["option_market"] == {
            "available": False,
            "reason": "no option chain available",
        }
        assert _prompt_deep(provider.user_content, "AAPL")["option_market"]["available"] is False

    @pytest.mark.asyncio
    async def test_stale_pre_market_quotes_are_flagged_unavailable(self):
        source = InMemoryDataSource(
            frames={"AAPL": _STUB_FRAME}, option_chains={"AAPL": _option_chain(bid=0.0)}
        )
        analysis, _ = await self._run(source)
        assert analysis["option_market"]["available"] is False
        assert "atm_iv" not in analysis["option_market"]

    @pytest.mark.asyncio
    async def test_raising_chain_fetch_never_breaks_the_briefing(self, capsys):
        class BrokenChains(InMemoryDataSource):
            def fetch_option_chain(self, symbol, **kwargs):
                raise RuntimeError("Yahoo options endpoint down")

        analysis, provider = await self._run(BrokenChains(frames={"AAPL": _STUB_FRAME}))

        assert analysis["option_market"] == {
            "available": False,
            "reason": "option chain fetch failed",
        }
        assert provider.requests, "the briefing still reached the model"
        assert "| AAPL |" in capsys.readouterr().out

    def test_prompt_explains_the_block(self):
        assert '"option_market"' in SYSTEM_PROMPT
        assert "never a reason to drop or demote" in SYSTEM_PROMPT
        assert "ATM not traded in N" in SYSTEM_PROMPT

    def test_null_verdict_leaves_options_unclassified(self):
        block = SYSTEM_PROMPT.split("OPTIONS MARKET:", 1)[1].split("\n\n", 1)[0]
        assert '"iv_vs_hv" /\n"iv_hv20_ratio" is null' in block
        assert "leave the options unclassified" in block

    def test_hv_inference_framing_applies_only_without_option_data(self):
        honesty = SYSTEM_PROMPT.split("VOLATILITY HONESTY:", 1)[1].split("\n\n", 1)[0]
        assert 'no available "option_market"' in honesty
        assert "measured IV/HV verdict" in honesty

    def test_non_14_dte_block_reaches_the_prompt_with_its_own_expiry_framing(self):
        market = {"available": True, "expiry": "2026-09-25", "days_to_expiry": 21}
        provider = _FakeProvider()
        generate_briefing(
            scan_results={"summary": {"total_candidates": 1}},
            deep_analyses=[_analysis("AAPL", 4.2, option_market=market)],
            provider=provider,
            model="m",
            api_key="k",
        )
        projected = _prompt_deep(provider.user_content, "AAPL")["option_market"]
        assert projected["days_to_expiry"] == 21
        assert 'framed on that block\'s sampled "expiry"' in SYSTEM_PROMPT
        assert 'framed\n     on its "expiry" / "days_to_expiry"; otherwise with 14-day DTE' in (
            SYSTEM_PROMPT
        )


class TestSectorContextInPrompt:
    """PDE-248: the sector RS table and sector conflicts reach the model."""

    def test_sector_strength_and_conflict_reach_the_prompt(self):
        from volume_price_analysis.agent.picks import build_picks

        strength = [
            {"sector": "Information Technology", "etf": "XLK", "rs_20d": 3.0, "rank": 1},
            {"sector": "Energy", "etf": "XLE", "rs_20d": -2.0, "rank": 2},
        ]
        scan = {
            "summary": {"total_candidates": 1, "sector_strength": strength},
            "top_bullish": [{"symbol": "XOM", "composite_score": 3.0, "sector": "Energy"}],
        }
        prompt = build_briefing_prompt(scan, [], picks=build_picks(scan, []))
        projected = json.loads(prompt.split("```json\n")[1].split("```")[0])
        assert projected["summary"]["sector_strength"] == strength
        candidate = projected["top_bullish"][0]
        assert candidate["sector"] == "Energy"
        assert candidate["sector_conflict"] == "bullish setup in the weakest sector (Energy, XLE)"

    def test_aligned_pick_carries_no_sector_conflict(self):
        from volume_price_analysis.agent.picks import build_picks

        scan = {"top_bullish": [{"symbol": "NVDA", "composite_score": 3.0}]}
        prompt = build_briefing_prompt(scan, [], picks=build_picks(scan, []))
        assert "sector_conflict" not in prompt

    def test_system_prompt_grounds_sector_themes_in_data(self):
        assert "sector_strength" in SYSTEM_PROMPT
        assert "sector_conflict" in SYSTEM_PROMPT

    def test_sector_etfs_and_benchmark_are_grounded(self):
        scan = {
            "summary": {
                "sector_strength": [
                    {"sector": "Information Technology", "etf": "XLK", "rs_20d": 3.0},
                    {"sector": "Energy", "etf": "XLE", "rs_20d": -2.0},
                ]
            },
            "top_bullish": [{"symbol": "XOM", "composite_score": 3.0}],
        }
        briefing = "XLK leads SPY while XLE lags; XOM fights its sector. ZZZZ is invented."
        assert find_ungrounded_tickers(briefing, scan, []) == ["ZZZZ"]
        assert "SPY" in find_ungrounded_tickers("SPY", {"top_bullish": []}, [])
