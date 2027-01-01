"""Stock data fetching: the single seam between this package and Yahoo Finance.

All market data enters the package through the :class:`DataSource` protocol.
``YFinanceDataSource`` is the production adapter (yfinance); ``InMemoryDataSource``
is the test adapter, so tests can inject data instead of patching import paths.
"""

import datetime
import logging
import os
import re
import threading
import time
from collections.abc import Callable
from typing import Protocol, runtime_checkable

import pandas as pd
import yfinance as yf

from .option_market import OptionChain, select_expiry
from .sessions import MARKET_TZ, session_state

logger = logging.getLogger(__name__)

# Default timeout for yfinance requests (in seconds)
DEFAULT_TIMEOUT = 30

# Valid symbol pattern: starts with letter (e.g., AAPL, BRK-B) or ^ for indices (e.g., ^GSPC)
SYMBOL_PATTERN = re.compile(r"^(?:[A-Za-z][A-Za-z0-9.^-]{0,9}|\^[A-Za-z][A-Za-z0-9.-]{0,8})$")

# Valid period values accepted by yfinance
VALID_PERIODS = {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"}

# Date format: YYYY-MM-DD
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Yahoo `.info` fields that can carry the next earnings date. `earningsTimestamp`
# is often the last report, so `earningsTimestampStart` is read alongside it.
_EARNINGS_FIELDS = ("earningsTimestampStart", "earningsDate", "earningsTimestamp")


class EarningsDateUnknownError(Exception):
    """The next earnings date could not be determined (not the same as none scheduled)."""


def validate_symbol_format(symbol: str) -> bool:
    """
    Validate that a stock symbol has a valid format.

    Args:
        symbol: Stock ticker symbol to validate

    Returns:
        True if the symbol format is valid, False otherwise
    """
    if not symbol or not isinstance(symbol, str):
        return False
    return bool(SYMBOL_PATTERN.match(symbol))


def _parse_earnings_value(raw: object) -> datetime.datetime | None:
    """One earnings field as a market-time datetime, or None when unparseable."""
    if isinstance(raw, list):
        raw = raw[0] if raw else None
    try:
        if isinstance(raw, (int, float)):
            return datetime.datetime.fromtimestamp(raw, tz=MARKET_TZ)
        if isinstance(raw, datetime.datetime):
            aware = raw if raw.tzinfo else raw.replace(tzinfo=datetime.UTC)
            return aware.astimezone(MARKET_TZ)
    except OverflowError, OSError, ValueError:
        return None
    return None


@runtime_checkable
class DataSource(Protocol):
    """The one seam through which market data enters this package.

    Every module that needs prices or earnings dates depends on this protocol,
    never on yfinance directly. Production code gets ``YFinanceDataSource``;
    tests get ``InMemoryDataSource``.

    DataFrame contract for :meth:`fetch` — every implementation must honour it,
    because every downstream indicator assumes it:

    - Columns are exactly ``Date, Open, High, Low, Close, Volume``, in that
      order. ``Date`` is a promoted index column (yfinance returns the date as
      the index; the adapter calls ``reset_index()``), so rows are addressed
      positionally (``.iloc``), never by date label.
    - Rows are ascending by date, one row per trading session; the last row is
      the most recent session. Non-trading days are absent, not zero-filled.
    - ``Open/High/Low/Close`` are floats and ``Volume`` is numeric. Values are
      split- and dividend-adjusted exactly as yfinance returns them.
    - The frame is never empty: an empty result is an error, not a value.
    - Every failure — bad symbol, network error, missing OHLCV columns, no
      data — surfaces as ``ValueError``. Callers catch ``ValueError`` alone and
      never see provider-specific exception types.
    - No retries. Production history may be cached briefly; returned frames
      are independent copies so callers can safely mutate them.

    :meth:`earnings_date` returns a timezone-aware ``datetime`` for the next
    earnings event (today or later by market day), or ``None`` when the lookup
    worked and nothing is scheduled (normal for ETFs). When the date cannot be
    determined it raises :class:`EarningsDateUnknownError`, so a provider failure
    never reads as "no earnings".

    :meth:`fetch_option_chain` returns the :class:`OptionChain` for the listed
    expiry closest to ``target_dte`` days after ``today`` (within ``MIN_DTE``..
    ``MAX_DTE``), or ``None`` when no expiry qualifies or the fetch fails. It
    reports "unavailable" rather than raising, and it is never cached.
    """

    def fetch(
        self,
        symbol: str,
        *,
        period: str = "1mo",
        start: str | None = None,
        end: str | None = None,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> pd.DataFrame:
        """Fetch OHLCV history for ``symbol``. See the class docstring contract."""
        ...

    def earnings_date(self, symbol: str) -> datetime.datetime | None:
        """Return the next earnings datetime, or None if nothing is scheduled.

        Raises :class:`EarningsDateUnknownError` when the date cannot be determined.
        """
        ...

    def fetch_option_chain(
        self, symbol: str, *, target_dte: int, today: datetime.date
    ) -> OptionChain | None:
        """Return the chain for the expiry nearest ``target_dte``, or None if unavailable."""
        ...


class YFinanceDataSource:
    """Production ``DataSource`` backed by yfinance."""

    def __init__(
        self,
        *,
        cache_ttl: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime.datetime] | None = None,
    ) -> None:
        """Cache history for DATA_CACHE_TTL_SECONDS (default 900; zero disables it)."""
        if cache_ttl is None:
            raw = os.environ.get("DATA_CACHE_TTL_SECONDS", "900")
            try:
                cache_ttl = float(raw)
                if not 0 <= cache_ttl < float("inf"):
                    raise ValueError
            except ValueError:
                logger.warning(
                    "DATA_CACHE_TTL_SECONDS=%r must be a finite non-negative number, "
                    "using default 900",
                    raw,
                )
                cache_ttl = 900
        elif not 0 <= cache_ttl < float("inf"):
            raise ValueError("cache_ttl must be a finite non-negative number")
        self._cache_ttl = cache_ttl
        self._clock = clock
        self._wall_clock = wall_clock
        self._cache: dict[
            tuple[str, str, str | None, str | None, datetime.date, bool],
            tuple[float, pd.DataFrame],
        ] = {}
        self._cache_lock = threading.Lock()
        # Bounded lock stripes coalesce identical requests without serializing all symbols.
        self._fetch_locks = [threading.Lock() for _ in range(64)]

    def clear_cache(self) -> None:
        """Discard cached history, waiting for in-flight fetches to finish."""
        for lock in self._fetch_locks:
            lock.acquire()
        try:
            with self._cache_lock:
                self._cache.clear()
        finally:
            for lock in reversed(self._fetch_locks):
                lock.release()

    def fetch(
        self,
        symbol: str,
        *,
        period: str = "1mo",
        start: str | None = None,
        end: str | None = None,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> pd.DataFrame:
        """Return independent OHLCV history, reusing successful fetches within the TTL."""
        state = session_state(self._wall_clock() if self._wall_clock is not None else None)
        # Fold session completeness (and Eastern date) into the key so a pre-close
        # intraday entry is never served after the NYSE session settles.
        key = (symbol, period, start, end, state.today, state.session_complete)
        with self._fetch_locks[hash(key) % len(self._fetch_locks)]:
            with self._cache_lock:
                cached = self._cache.get(key)
                if cached is not None and self._clock() < cached[0]:
                    return cached[1].copy()
            data = self._fetch_uncached(
                symbol, period=period, start=start, end=end, timeout=timeout
            )
            if self._cache_ttl > 0:
                with self._cache_lock:
                    now = self._clock()
                    self._cache = {k: v for k, v in self._cache.items() if now < v[0]}
                    # Bound memory even when callers request many date ranges.
                    if len(self._cache) >= 1024:
                        del self._cache[next(iter(self._cache))]
                    self._cache[key] = (now + self._cache_ttl, data.copy())
            return data

    def _fetch_uncached(
        self,
        symbol: str,
        *,
        period: str = "1mo",
        start: str | None = None,
        end: str | None = None,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> pd.DataFrame:
        """
        Fetch historical stock data for a given symbol.

        Args:
            symbol: Stock ticker symbol (e.g., 'AAPL', 'MSFT')
            period: Period to fetch if dates not specified (e.g., '1mo', '3mo', '1y')
            start: Start date in 'YYYY-MM-DD' format
            end: End date in 'YYYY-MM-DD' format
            timeout: Request timeout in seconds (default: 30)

        Returns:
            DataFrame with columns: Date, Open, High, Low, Close, Volume

        Raises:
            ValueError: If symbol format is invalid or no data found
        """
        # Validate symbol format
        if not validate_symbol_format(symbol):
            logger.warning("Invalid symbol format rejected: %s", symbol)
            raise ValueError(
                f"Invalid symbol format: '{symbol}'. "
                "Symbols must be 1-10 alphanumeric characters (may include . - ^)"
            )

        # Validate that both dates are provided together
        if bool(start) != bool(end):
            raise ValueError("Both start_date and end_date must be provided together")

        # Validate date formats and calendar validity
        if start and not DATE_PATTERN.match(start):
            raise ValueError(f"Invalid start_date format: '{start}'. Must be YYYY-MM-DD")
        if end and not DATE_PATTERN.match(end):
            raise ValueError(f"Invalid end_date format: '{end}'. Must be YYYY-MM-DD")

        if start and end:
            try:
                parsed_start = datetime.date.fromisoformat(start)
            except ValueError:
                raise ValueError(f"Invalid calendar date for start_date: '{start}'") from None
            try:
                parsed_end = datetime.date.fromisoformat(end)
            except ValueError:
                raise ValueError(f"Invalid calendar date for end_date: '{end}'") from None
            if parsed_end < parsed_start:
                raise ValueError("end_date must be on or after start_date")

        # Validate period only when date range is not provided
        if not (start and end) and period not in VALID_PERIODS:
            raise ValueError(
                f"Invalid period: '{period}'. Must be one of: {', '.join(sorted(VALID_PERIODS))}"
            )

        logger.debug("Fetching data for %s (period=%s, timeout=%ds)", symbol, period, timeout)
        ticker = yf.Ticker(symbol)

        try:
            if start and end:
                logger.debug("Using date range: %s to %s", start, end)
                data = ticker.history(start=start, end=end, timeout=timeout)
            else:
                data = ticker.history(period=period, timeout=timeout)
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Failed to fetch data for {symbol}: {e}") from e

        if data.empty:
            logger.warning("No data returned for symbol: %s", symbol)
            raise ValueError(f"No data found for symbol {symbol}")

        logger.debug("Fetched %d rows for %s", len(data), symbol)

        # Reset index to make Date a column
        data = data.reset_index()

        # Keep only the columns we need
        columns_to_keep = ["Date", "Open", "High", "Low", "Close", "Volume"]
        critical_columns = {"Open", "High", "Low", "Close", "Volume"}
        missing_critical = critical_columns - set(data.columns)
        if missing_critical:
            raise ValueError(
                f"Data for {symbol} is missing critical columns: {sorted(missing_critical)}"
            )
        data = data[[c for c in columns_to_keep if c in data.columns]]

        return data

    def earnings_date(self, symbol: str) -> datetime.datetime | None:
        """Return the next earnings datetime for ``symbol``, or None if none is scheduled.

        Takes the earliest of Yahoo's earnings fields whose market day is today
        or later (a list is an estimated range: its first entry is taken).
        Naive datetimes are assumed to be UTC.

        Raises:
            EarningsDateUnknownError: The lookup failed, the payload is unusable, or
                it holds only past or unparseable dates.
        """
        try:
            info = yf.Ticker(symbol).info
            values = [info[f] for f in _EARNINGS_FIELDS if info.get(f) is not None]
            # Heuristic: `marketState` marks a payload the quote endpoint answered, which
            # is where live checks saw the earnings fields. yfinance swallows HTTP errors,
            # so without it a failed lookup could look like "nothing scheduled".
            quoted = "marketState" in info
        except Exception as e:
            raise EarningsDateUnknownError(f"Earnings lookup failed for {symbol}") from e

        now = (
            self._wall_clock()
            if self._wall_clock is not None
            else datetime.datetime.now(datetime.UTC)
        )
        today = now.astimezone(MARKET_TZ).date()
        upcoming = [
            when
            for raw in values
            if (when := _parse_earnings_value(raw)) is not None and when.date() >= today
        ]
        if upcoming:
            return min(upcoming)
        if values:
            raise EarningsDateUnknownError(f"Only past or unparseable earnings dates for {symbol}")
        if not quoted:
            raise EarningsDateUnknownError(f"Unusable quote payload for {symbol}")
        return None

    def fetch_option_chain(
        self, symbol: str, *, target_dte: int, today: datetime.date
    ) -> OptionChain | None:
        """Fetch the chain for the listed expiry closest to ``target_dte`` days out.

        Only expiries within ``MIN_DTE``..``MAX_DTE`` qualify (see ``select_expiry``).

        Two yfinance calls: ``Ticker.options`` (expiry list) and
        ``Ticker.option_chain(expiry)``. Any failure or an empty chain is
        reported as ``None``, never raised.
        """
        if not validate_symbol_format(symbol):
            return None
        try:
            ticker = yf.Ticker(symbol)
            expiries = [datetime.date.fromisoformat(e) for e in ticker.options]
            expiry = select_expiry(expiries, today=today, target_dte=target_dte)
            if expiry is None:
                return None
            chain = ticker.option_chain(expiry.isoformat())
            calls, puts = chain.calls, chain.puts
        except Exception as e:
            # An outage or 429 must be visible: it reads as "no option chain" downstream.
            logger.warning("Option chain fetch failed for %s: %s", symbol, e)
            return None
        if not isinstance(calls, pd.DataFrame) or not isinstance(puts, pd.DataFrame):
            return None
        if calls.empty or puts.empty:
            return None
        return OptionChain(expiry=expiry, calls=calls.copy(), puts=puts.copy())


class InMemoryDataSource:
    """Test ``DataSource`` backed by in-memory dicts.

    Lives in ``src`` (not ``tests``) so it ships with the package and any test
    module can import it. Inject one wherever a ``DataSource`` is accepted
    instead of patching yfinance.

    Args:
        frames: symbol -> OHLCV DataFrame honouring the ``DataSource`` contract.
        earnings: symbol -> next earnings datetime (tz-aware by convention), or
            an exception (normally ``EarningsDateUnknownError``) for ``earnings_date``
            to raise. Unconfigured symbols have nothing scheduled.
        errors: symbol -> exception raised by ``fetch`` instead of returning
            data, for exercising failure paths.
        option_chains: symbol -> the chain ``fetch_option_chain`` returns
            (whatever ``target_dte`` is asked for); unconfigured symbols get None.
    """

    def __init__(
        self,
        frames: dict[str, pd.DataFrame] | None = None,
        earnings: dict[str, datetime.datetime | Exception | None] | None = None,
        errors: dict[str, Exception] | None = None,
        option_chains: dict[str, OptionChain | None] | None = None,
    ) -> None:
        self.frames: dict[str, pd.DataFrame] = dict(frames or {})
        self.earnings: dict[str, datetime.datetime | Exception | None] = dict(earnings or {})
        self.errors: dict[str, Exception] = dict(errors or {})
        self.option_chains: dict[str, OptionChain | None] = dict(option_chains or {})
        self.fetch_calls: list[str] = []
        self.earnings_calls: list[str] = []
        self.option_chain_calls: list[tuple[str, int, datetime.date]] = []

    def fetch(
        self,
        symbol: str,
        *,
        period: str = "1mo",
        start: str | None = None,
        end: str | None = None,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> pd.DataFrame:
        """Return the configured frame for ``symbol``.

        Mirrors production by raising ``ValueError`` for an unknown symbol.
        A symbol configured in ``errors`` raises that exception instead.
        """
        self.fetch_calls.append(symbol)
        if symbol in self.errors:
            raise self.errors[symbol]
        if symbol not in self.frames:
            raise ValueError(f"No data found for symbol {symbol}")
        return self.frames[symbol].copy()

    def earnings_date(self, symbol: str) -> datetime.datetime | None:
        """Return the configured earnings datetime, or None when unconfigured.

        A symbol configured with an exception raises it instead.
        """
        self.earnings_calls.append(symbol)
        configured = self.earnings.get(symbol)
        if isinstance(configured, Exception):
            raise configured
        return configured

    def fetch_option_chain(
        self, symbol: str, *, target_dte: int, today: datetime.date
    ) -> OptionChain | None:
        """Return the configured chain for ``symbol``, or None when unconfigured."""
        self.option_chain_calls.append((symbol, target_dte, today))
        return self.option_chains.get(symbol)


# Module-level production adapter, shared so its history cache is process-wide.
_DEFAULT_DATA_SOURCE = YFinanceDataSource()


def get_default_data_source() -> DataSource:
    """Return the production ``DataSource``, used when a caller passes None."""
    return _DEFAULT_DATA_SOURCE
