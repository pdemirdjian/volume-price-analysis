# CONTEXT

Domain glossary for volume-price-analysis. One entry per concept the code already
uses, named the way the code names it. When writing issues, tests, comments, or
docs, use these terms and avoid the synonyms marked _Avoided_.

Single-context repo: this file plus `docs/adr/`. See `docs/agents/domain.md`.

## symbol

The identifier of a tradable instrument, e.g. `"AAPL"`. It is the key everything
else hangs off: universes are lists of symbols (`analysis.get_universes`), the
data source fetches per symbol (`data_fetcher.DataSource.fetch`), and every
candidate, pick, and MCP
tool argument carries a `symbol` field.

_Avoided:_ **ticker** and **stock** as the domain term — say symbol in new code,
tests, issues, and docs. Both words survive in places that are not free to
change: the MCP tool name `get_stock_data` and the tool descriptions in
`server.py` and `analysis.py` ("Stock ticker symbol") are part of the client
contract, and the `for stock in pts.get_stocks_by_index(...)` loop in
`analysis._build_sp500_symbols` is a legacy identifier iterating a third-party
payload. Existing names stay;
new ones say symbol.

## scan

The universe-wide run that scores every symbol in a universe and returns ranked
candidates: `analysis.run_scan`. It fans out over symbols with bounded
concurrency (`MAX_CONCURRENT_SCANS`), buckets each symbol as scanned, skipped
(insufficient history, `MIN_SCAN_HISTORY`), or errored, sorts survivors by
absolute composite score, and returns a dict of `scan_parameters`, `summary`,
`high_conviction_setups`, `top_bullish`, `top_bearish`, and `errors`; `summary`
carries the scan's breadth under `summary.breadth`. The scan result dict is the contract every downstream consumer reads.
The keys consumers read are pinned by `output_schemas.SCAN_RESULT_SCHEMA`, which
`scan_candidates` advertises as its MCP `outputSchema` and the registry test enforces.
The optional `on_outcome` keyword (off by default) is called once per symbol in the
universe after a successful scan with an `analysis.SymbolOutcome` (status, and for
a scored symbol its scores and whether the filters kept it); it never changes the
result dict and is what the scan archive is built from.

## candidate

One symbol the scan scored and kept — a plain dict with at least `symbol`,
`composite_score`, `adx`, and the volatility percentile, produced by
`analysis.score_symbol` and collected in `analysis.run_scan`. Candidate dicts are
shared between the scan's result lists, so annotators copy rather than mutate
them (`agent/picks.annotate_conviction`, `agent/regime.annotate_regime_conflicts`).

_Avoided:_ **signal** and **setup** as names for the thing itself. `signal_quality`
is a field on a candidate and `high_conviction_setups` is a result-list key, but
the entity is a candidate.

## briefing

The morning document delivered by email: `agent/morning_agent.run_morning_briefing`,
which fetches the regime, runs the scan, deep-analyses the top symbols, annotates
conviction, asks the AI client for prose, and sends the result. Its outcome is a
`BriefingRunResult` (`degraded`, `reason`, `regime`, `symbols_analyzed`,
`email_sent`); `regime` is the verdict the run actually used. The run's steps are
keyword-only seams with production defaults: `scan` (`analysis.run_scan`),
`analyze` (`analysis.run_options_analysis`), and `provider` (None resolves to
`PROVIDERS[config.ai_provider]`), alongside `data_source` and `now`. Tests pass
fakes there instead of patching. What the reader sees is rendered by the
Briefing module.

## briefing request

What one AI provider call receives: the frozen `agent/ai_client.BriefingRequest`
(`system_prompt`, `user_content`, `model`, `api_key`, `max_tokens`).
`generate_briefing` builds it; a briefing provider (`BriefingProvider`, e.g.
`generate_anthropic` / `generate_gemini`) takes exactly one and reads the system
prompt and token budget off it, never from module globals. The key is excluded
from its `repr`.

_Avoided:_ **prompt** for the whole request — the prompt is its `user_content`
(built by `build_briefing_prompt`); `system_prompt` is the separate instruction.

## Briefing module

The one owner of the delivered document: `agent/briefing.py`. The orchestrator
gathers a frozen `BriefingInputs` (scan results, deep analyses, regime, briefing
date, elapsed seconds, and the model's text or None) and makes one call.
`render` returns the complete markdown: dated title, regime header, pick table,
the model's prose (or the fallback body when `model_text` is None), and the
stats footer; the scorecard section sits under the pick table once the ledger
holds grade rows (`BriefingInputs.ledger_rows`). `render_raw` returns the `--no-ai` raw-data body (regime header
plus the JSON dumps). The regime header's conflict count is the number of
counter-regime rows in the pick table, so the header and the table agree.
`email_sender` is only the markdown-to-HTML transport adapter;
`tests/golden/briefing_body.md` pins `render`'s layout.

## pick

A candidate rendered as a row of the briefing's pick table: the frozen
`agent/picks.Pick` dataclass (`symbol`, `direction`, `conviction`, `score`,
`price`, `regime_conflict`, `earnings_warning`, `stop`, `target`, `option_market`,
`sector`, `sector_conflict`, `earnings_unknown`). `build_picks` collects every
scan candidate once in briefing priority order; `render_picks_table` renders them
under the fixed `PICK_TABLE_HEADER` column order, which audits parse. An illiquid
option market adds an `illiquid options` flag, and an earnings date that could
not be determined adds an `earnings unknown` flag (`earnings_unknown`, advisory:
conviction is unchanged and the ledger does not record it);
`render_options_footnote` lists each deep-analysed pick's option market under
the table.

## option market

The real option-chain snapshot attached to each deep analysis as `option_market`
(PDE-247): `option_market.option_market_snapshot` over the chain that
`DataSource.fetch_option_chain` returns for the expiry nearest the holding period.
It carries ATM implied volatility (`atm_iv`), `iv_hv20_ratio` / `iv_vs_hv`
(rich / fair / cheap against 20-day realised volatility), the ATM straddle's
expected move to expiry, and liquidity (`atm_open_interest`, `atm_spread_pct`,
`liquid`, `liquidity_flags`). A missing, failed, or stale chain (zero bids
pre-market, crossed quotes, placeholder IV) is `{"available": false, "reason": ...}`.
It informs the strategy only: illiquidity is flagged, never used to demote or drop
a pick, and the high-conviction gate stays on the HV percentile.

## ledger

The append-only record of the picks a briefing actually delivered and how they
turned out: `agent/ledger.py`. It is a JSONL file at `LEDGER_PATH` (unset: nothing
is recorded, logged once per run) whose lines are never rewritten. Every line
carries `schema: 1`; later fields are additive. There are two kinds of row.

A **pick row** (`kind: "pick"`) is one pick on one briefing date, appended only
after a successful send (never on `--dry-run` or `--no-ai`), once per
(`briefing_date`, `symbol`):

| Field | Type | Meaning |
|---|---|---|
| `schema` | int | `1` |
| `kind` | string | `"pick"` |
| `briefing_date` | string | the briefing's Eastern calendar day, `YYYY-MM-DD` |
| `symbol` | string | the pick's symbol |
| `direction` | string | `bullish` or `bearish` |
| `conviction` | string | `HIGH`, `MEDIUM`, or `LOW` |
| `score` | number | composite score, signed |
| `price` | number or null | entry reference: the close the scan priced the pick at |
| `stop`, `target` | number or null | the pick's exit levels |
| `holding_period` | int | the run's `SCAN_HOLDING_PERIOD`, in trading sessions |
| `regime` | string | the run's regime verdict |
| `regime_conflict` | bool | the pick is counter-regime |
| `earnings_warning` | string or null | the pick's earnings note |

Pick rows written before the estimated-date fix (PET-254) may lack an `earnings_warning` they
should have carried.

A **grade row** (`kind: "grade"`) is one pick row's outcome at one horizon,
appended once per (`briefing_date`, `symbol`, `horizon`) when that horizon has
elapsed. A pick row whose `price` is null is never graded. Horizons are 5 and 10 trading sessions plus the pick row's
`holding_period`, counted from the briefing date: the entry bar is the last
session before it, and horizon N exits at the close of the N-th session on or
after it.

| Field | Type | Meaning |
|---|---|---|
| `schema`, `kind` | int, string | `1`, `"grade"` |
| `briefing_date`, `symbol` | string | the pick row being graded |
| `horizon` | int | trading sessions held |
| `exit_date` | string | date of the exit bar |
| `signed_return` | number | close-to-close return from the entry bar (`backtest.forward_returns`), direction-signed: positive means the pick was right |
| `stop_hit`, `target_hit` | bool or null | which level daily Low/High touched first within the horizon; a bar touching both counts as the stop; null when the pick row has no such level |
| `benchmark_return` | number, optional | SPY's close-to-close return over the same entry and exit bars, signed like `signed_return` (negated for bearish picks) |
| `excess_return` | number, optional | `signed_return - benchmark_return`; positive means the pick beat SPY in its predicted direction (for a bearish pick, it fell more than SPY did) |

`benchmark_return` and `excess_return` are append-only additions (`schema` stays 1).
`grade_ledger` fetches SPY once per run, only when there is a grade to write; if that fetch fails
or SPY lacks either bar, the grade row is still written without the two fields (never
zeros). A due SPY pick shares that one fetch, so if it fails the SPY pick is graded on a
later run instead. Older grade rows without them are left out of excess aggregates, not
counted as zero.

`grade_ledger` computes the grade rows now due through the `DataSource` and
writes nothing; `append_rows` is the only writer and is idempotent. The briefing
grades on every AI-path run and appends the new grade rows together with the
day's pick rows after the send. `scorecard_table` aggregates grade rows into hit
rate (share of positive `signed_return`) and mean `signed_return` per horizon, by
conviction and by regime alignment, plus the mean excess vs SPY (`xs`) where grade rows
carry it, whose `n` counts only those rows; the Briefing module renders it as the
scorecard over the trailing `SCORECARD_WINDOW_DAYS` (90).
`python -m volume_price_analysis.agent.ledger grade [--dry-run]` grades on
demand and `... ledger report` dumps the whole ledger.

_Avoided:_ **journal**, **trade log**, and **outcome** for a grade row. A grade
row is not a trade: nothing was executed, and `signed_return` ignores the stop
and target.

## scan archive

The append-only record of every symbol's scan score per briefing date (PET-35):
`agent/scan_archive.py`, a JSONL file at `SCAN_ARCHIVE_PATH` (unset: no archive
work at all). It exists to calibrate the composite score on live data, so unlike
the ledger it includes the symbols the scan filters rejected. A briefing run
appends one row per universe symbol right after the scan succeeds, on normal and
`--no-ai` runs whether or not the email later sends, never on `--dry-run`. An
archive failure is logged and does not affect the briefing. Rows are idempotent on
(`briefing_date`, `symbol`, `status`) and existing lines are never rewritten, so a
symbol that errored and then scored on a re-run has both rows. Overlapping writers
are serialized by a lock on the file; one that cannot get it within 10 seconds
gives up as an archive failure. `SCAN_ARCHIVE_PATH` and `LEDGER_PATH` must be
different files: when they are one (by any path or link) the run logs an archive
failure, archives nothing, and records its picks as usual.

| Field | Type | Meaning |
|---|---|---|
| `schema` | int | `1` |
| `kind` | string | `"scan"`; the ledger ignores it |
| `briefing_date` | string | the briefing's Eastern calendar day, `YYYY-MM-DD` |
| `symbol` | string | the scanned symbol |
| `status` | string | `scored`, `skipped` (insufficient history), or `error` |

A `skipped` or `error` row carries only those five fields (no error text). A
`scored` row adds the following; a non-finite number is null.

| Field | Type | Meaning |
|---|---|---|
| `composite_score` | number or null | composite score, signed |
| `adx` | number or null | the composite's adaptive-period ADX |
| `hv_percentile` | number or null | HV percentile |
| `signal_quality` | string | the composite's signal quality |
| `direction` | string | `bullish` when the score is >= 0, else `bearish` |
| `price` | number or null | the close the scan priced the symbol at, as in a pick row |
| `holding_period` | int | the run's `SCAN_HOLDING_PERIOD`, which affects the score |
| `passed_filters` | bool | the scan filters kept it as a candidate |

`python -m volume_price_analysis.agent.ledger report --calibration` reads it (no
`LEDGER_PATH` needed), grades the `scored` rows of kind `scan` with the ledger's `grade_pick` at
5 and 10 sessions (a horizon not yet elapsed on the NYSE calendar costs no fetch)
with one fetch per symbol, and prints hit rate, mean
`signed_return` and `n` per decile of the signed score (1 most bearish, 10 most
bullish). Deciles are cut once over every row with at least one grade; equal
scores share a decile, so some may be empty. It writes nothing.

## conviction

The programmatic label on a pick: `HIGH`, `MEDIUM`, or `LOW`
(`agent/picks.Conviction` / `CONVICTIONS`), derived by `agent/picks.conviction_for`.
`HIGH` means the candidate clears the high-conviction gate (or the scan already
listed it under `high_conviction_setups`); `MEDIUM` means absolute composite score
at or above `STRONG_SCORE` or `signal_quality == "high"`; otherwise `LOW`.
`annotate_conviction` stamps the field onto every candidate before the AI prompt
is built, so the model echoes the label rather than inventing one.

## regime

The market-wide trend verdict computed from SPY daily data:
`agent/regime.compute_market_regime` compares the last close against the SMA of
the final `REGIME_SMA_PERIOD` (20) closes and returns `bullish`, `bearish`, or
`unknown` with a `reason`. `annotate_regime_conflicts` attaches the verdict under
`market_regime` and adds a `regime_conflict` note to any high-conviction candidate
whose direction opposes the verdict ("bullish setup against a bearish tape");
`format_regime_header` renders the header line with the conflict count and,
when the scan's breadth allows, a breadth qualifier on the verdict.

_Avoided:_ **tape** as a term of its own — it appears only inside the conflict
note's wording.

## breadth

How widely the market participates in a move, measured over the sp500 members of
whatever universe the scan covered — never ETFs, leveraged or inverse ones
included — from bars the scan already fetched. Each scan worker reduces its
`as_of`-cut frame to a `breadth.BreadthObservation` (`breadth.observe_breadth`:
close above SMA20 / SMA50, up close, last-session volume, new 20-day high / low),
returned with its candidate by `analysis.scan_symbol`; no frame outlives the
worker. `run_scan` reduces the observations of scanned symbols once with
`breadth.summarize_breadth` into `summary.breadth`: `universe` (`"sp500"`),
`symbols_counted`, `pct_above_sma20`, `pct_above_sma50`, `up_volume`,
`down_volume`, `up_down_volume_ratio` (null without down volume), `new_highs`,
`new_lows`, and `net_new_highs`. A new 20-day high (low) is a last-session High
(Low) strictly beyond every one of the prior 19 sessions; ties, flat series, and
symbols with under 20 bars are neither. Each symbol counts once, and only
observations dated on the latest session among the counted members count (a
symbol whose data ends a session early is dropped). Skipped and errored symbols
are not counted.

Breadth only qualifies the regime: `agent/regime.breadth_qualifier` labels a
decided verdict `broad`, `mixed`, or `narrow` from the share of counted symbols
on the verdict's side of their SMA20 (`BREADTH_BROAD_PCT` 60 /
`BREADTH_NARROW_PCT` 40; none below `BREADTH_MIN_SYMBOLS` 20), and the header
reads e.g. `BULLISH (narrow)`. It never changes the verdict or `regime_conflict`.
The backtest has no breadth.

_Avoided:_ **participation** and **market internals** as names for the summary.

## sector strength

Where the market is moving (PDE-248), from bars the scan already fetched. Every
candidate carries `sector`: the GICS sector read from the pytickersymbols
payload's `industries` list (`sectors.sector_from_industries`: the last
case-exact, Title Case GICS name wins; aliases such as "Technology" or the
sentence-case "Information technology" count only when none appears; known
residual mislabels from the payload's tags: Garmin, Moody's, MSCI read
Industrials and Steris (STE) reads Utilities), or None for ETFs and unmapped symbols. Each scan worker's
`BreadthObservation` also carries the symbol's trailing 5- and 20-session returns;
`sectors.sector_relative_strength` turns the SPY and SPDR sector-ETF observations
(`sectors.SECTOR_ETFS`) into `summary.sector_strength`: one row per sector ETF
(`sector`, `etf`, `return_5d`, `return_20d`, `rs_5d`, `rs_20d`, `rank`), its return
minus SPY's, ranked on `rs_20d` (rank 1 strongest). Empty when the universe lacks
SPY or the sector ETFs; an ETF with under 21 closes or a stale last session is
skipped. The briefing renders a "Leading / lagging sectors" line under the regime
header (`agent/regime.format_sector_line`), and a pick whose direction fights its
sector's rank (bullish in the weakest, bearish in the strongest;
`sectors.sector_conflict`) carries a `counter-sector` flag and a `sector_conflict`
note in the prompt. Advisory only, like `regime_conflict` minus the conviction
effect: no score, conviction, or filter changes.

## high-conviction gate

The three-threshold predicate on a candidate, `analysis.passes_high_conviction_gate`.
A candidate qualifies only when all three hold, as the constants have them today:
absolute `composite_score` >= `HIGH_CONVICTION_MIN_ABS_SCORE` (4.0), `adx` >=
`HIGH_CONVICTION_MIN_ADX` (28.0), and the HV percentile (`hv_percentile`, falling
back to `iv_percentile`, an HV-based proxy) <= `HIGH_CONVICTION_MAX_HV_PERCENTILE`
(50.0). Missing or non-numeric fields fail the gate rather than raise. The `adx`
read is the composite's adaptive-period ADX from
`indicators.composite_adx_period`: ADX(10) for `holding_period <= 14`, else
ADX(14); the scan reports the period it used as `scan_parameters.adx_period`. The
gate is shared by the scan (`analysis.run_scan`), the briefing picks
(`agent/picks.py`), and the backtest (`backtest.py`, whose `_HC_*` constants and
`_ADX_PERIOD` follow production).

## tool registry

The record list that drives both MCP list and call dispatch: `tools.TOOLS`, a
tuple of `tools.ToolSpec` (`name`, `description`, `input_schema`, `run`,
`default_period`). `server.handle_list_tools` maps it to `Tool()` objects and
`server.dispatch` looks a record up by name and awaits its `run` — there is no
per-tool branching anywhere in `server.py`, which is only the MCP adapter and
that one dispatcher. Adding a tool means appending one record. Numeric argument
ranges are the schema's `minimum`/`maximum`, enforced for every tool by
`tools.validate_arguments` before `run`; tool bodies never range-check. Tools
with real analysis behind them (`comprehensive_analysis`, `options_analysis`)
keep it in `analysis.py`, and their `run` is a thin call.

_Avoided:_ **handler** for the per-tool callable — it is a registry record's
`run`. "Handler" is reserved for the MCP protocol wrappers (`_on_list_tools`,
`_on_call_tool`, `handle_call_tool`).

## tool context

What one tool invocation is allowed to touch: `tools.ToolContext`, carrying the
parsed `args`, the `data_source` to read market data through, and a `fetch()`
that lazily resolves the standard symbol/period/start/end arguments into an
OHLCV frame. `fetch()` is memoised (one invocation is one fetch) and hands out a
copy, so no tool can mutate the frame the data source owns. `scan_candidates` is
the one tool that never calls `fetch()` — it fetches per symbol inside
`analysis.run_scan`.
