"""Pytest configuration and fixtures."""

import pandas as pd
import pytest

pytest_plugins = ["pytester"]


def pytest_addoption(parser):
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run tests marked `integration` against real upstream services.",
    )


def pytest_collection_modifyitems(config, items):
    """Skip `integration` tests unless opted in; opted-in ones get real network."""
    run_integration = config.getoption("--run-integration")
    skip = pytest.mark.skip(reason="integration test: needs --run-integration")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(pytest.mark.enable_socket if run_integration else skip)


# Environment keys read by app configuration, healthcheck, and the data source.
_APP_ENV_VARS = (
    "DATA_CACHE_TTL_SECONDS",
    "AI_PROVIDER",
    "AI_PROVIDER_API_KEY",
    "AI_MODEL",
    "AI_FALLBACK_PROVIDER",
    "AI_FALLBACK_API_KEY",
    "AI_FALLBACK_MODEL",
    "EMAIL_FROM",
    "EMAIL_PASSWORD",
    "EMAIL_TO",
    "EMAIL_SMTP_HOST",
    "EMAIL_SMTP_PORT",
    "SCAN_UNIVERSE",
    "SCAN_PERIOD",
    "SCAN_HOLDING_PERIOD",
    "SCAN_MIN_SCORE",
    "SCAN_MIN_ADX",
    "SCAN_MAX_IV_PERCENTILE",
    "SCAN_MIN_AVG_DAILY_VOLUME",
    "SCAN_MAX_RESULTS",
    "LOG_LEVEL",
    "MAX_DEEP_ANALYSIS",
    "SCHEDULER_HEARTBEAT_FILE",
    "LEDGER_PATH",
    "SCAN_ARCHIVE_PATH",
)


@pytest.fixture(autouse=True)
def clear_app_config_env(monkeypatch):
    """Keep app configuration independent of the developer's shell."""
    for key in _APP_ENV_VARS:
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def sample_stock_data():
    """Create sample stock data for testing."""
    dates = pd.date_range(start="2024-01-01", periods=30, freq="D")

    # Create realistic-looking price data
    base_price = 100.0
    prices = []
    volumes = []

    for i in range(30):
        # Add some randomness but keep it realistic
        price_change = (i % 5 - 2) * 2  # Oscillating pattern
        current_price = base_price + price_change + i * 0.5

        prices.append(
            {
                "Open": current_price - 1,
                "High": current_price + 2,
                "Low": current_price - 2,
                "Close": current_price,
            }
        )

        # Volume inversely correlated with price for some divergence testing
        volumes.append(1000000 + (30 - i) * 50000)

    data = pd.DataFrame(
        {
            "Date": dates,
            "Open": [p["Open"] for p in prices],
            "High": [p["High"] for p in prices],
            "Low": [p["Low"] for p in prices],
            "Close": [p["Close"] for p in prices],
            "Volume": volumes,
        }
    )

    return data


@pytest.fixture
def uptrend_data():
    """Create data with clear uptrend and increasing volume."""
    dates = pd.date_range(start="2024-01-01", periods=20, freq="D")

    data = pd.DataFrame(
        {
            "Date": dates,
            "Open": [100 + i * 2 for i in range(20)],
            "High": [102 + i * 2 for i in range(20)],
            "Low": [99 + i * 2 for i in range(20)],
            "Close": [101 + i * 2 for i in range(20)],
            "Volume": [1000000 + i * 100000 for i in range(20)],
        }
    )

    return data


@pytest.fixture
def downtrend_data():
    """Create data with clear downtrend and increasing volume."""
    dates = pd.date_range(start="2024-01-01", periods=20, freq="D")

    data = pd.DataFrame(
        {
            "Date": dates,
            "Open": [200 - i * 2 for i in range(20)],
            "High": [202 - i * 2 for i in range(20)],
            "Low": [199 - i * 2 for i in range(20)],
            "Close": [201 - i * 2 for i in range(20)],
            "Volume": [1000000 + i * 100000 for i in range(20)],
        }
    )

    return data


@pytest.fixture
def flat_price_data():
    """Create data with flat price but varying volume."""
    dates = pd.date_range(start="2024-01-01", periods=20, freq="D")

    data = pd.DataFrame(
        {
            "Date": dates,
            "Open": [100.0] * 20,
            "High": [101.0] * 20,
            "Low": [99.0] * 20,
            "Close": [100.0] * 20,
            "Volume": [1000000 + (i % 5) * 200000 for i in range(20)],
        }
    )

    return data


@pytest.fixture(autouse=True)
def clear_history_cache():
    """Keep the shared production history cache isolated between tests."""
    from volume_price_analysis.data_fetcher import get_default_data_source

    source = get_default_data_source()
    source.clear_cache()
    yield
    source.clear_cache()
