"""PET-35: the scan archive and its calibration report."""

import functools
import json
import logging
import os
import smtplib
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime

import pytest

from tests.test_agent import FakeSmtp, _config, _FakeProvider, _FakeScan
from tests.test_backtest_contract import _frame
from tests.test_ledger import AS_OF, BRIEFING_DATE, EXIT_5, EXIT_10, _grade_row, _pick_row
from tests.test_ledger import _frame as _flat_frame
from volume_price_analysis.agent import jsonl, scan_archive
from volume_price_analysis.agent.ledger import (
    append_rows,
    grade_ledger,
    main,
    read_ledger,
    scorecard_table,
)
from volume_price_analysis.agent.morning_agent import run_morning_briefing
from volume_price_analysis.agent.scan_archive import (
    append_scan_rows,
    archive_rows,
    calibration_report,
)
from volume_price_analysis.analysis import SymbolOutcome, run_scan, score_symbol
from volume_price_analysis.data_fetcher import InMemoryDataSource

NOW = datetime(2022, 12, 1, 13, 30, tzinfo=UTC)  # after every bar of `_frame(201, ...)`
UNIVERSE = ["PASS", "THIN", "SHORT", "BROKEN"]
SCORED_FIELDS = [
    "schema",
    "kind",
    "briefing_date",
    "symbol",
    "status",
    "composite_score",
    "adx",
    "hv_percentile",
    "signal_quality",
    "direction",
    "price",
    "holding_period",
    "passed_filters",
]


def _source(**frames) -> InMemoryDataSource:
    """PASS clears the filters; THIN fails only the volume floor."""
    thin = _frame(201, 26, 0.5, 1.5)
    thin["Volume"] = 1_000.0
    return InMemoryDataSource(
        frames={
            "PASS": _frame(201, 1, 0.5, 1.5),
            "THIN": thin,
            "SHORT": _frame(20, 18, 0.3, 1.0),
            **frames,
        },
        errors={} if "BROKEN" in frames else {"BROKEN": RuntimeError("secret upstream detail")},
    )


def _briefing_config(path, **overrides):
    return _config(
        scan_archive_path=str(path),
        scan_min_score=0.0,
        scan_min_adx=0.0,
        scan_max_iv_percentile=100.0,
        **overrides,
    )


async def _brief(config, source=None, *, universe=UNIVERSE, **kwargs):
    return await run_morning_briefing(
        config,
        **{
            "data_source": source or _source(),
            "now": NOW,
            "scan": functools.partial(run_scan, universes={"full_market": list(universe)}),
            "provider": _FakeProvider(text="# Briefing"),
            **kwargs,
        },
    )


def _rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def smtp(mocker) -> FakeSmtp:
    fake = FakeSmtp()
    mocker.patch("volume_price_analysis.agent.email_sender.smtplib.SMTP", fake)
    return fake


class TestRunScanOutcomes:
    async def test_every_symbol_is_reported_and_the_result_is_unchanged(self):
        outcomes: list[SymbolOutcome] = []
        arguments = {
            "symbols": UNIVERSE,
            "min_score": 0,
            "min_adx": 0,
            "min_avg_daily_volume": 500_000,
        }

        plain = await run_scan(data_source=_source(), **arguments)
        observed = await run_scan(data_source=_source(), on_outcome=outcomes.append, **arguments)

        assert observed == plain
        assert [(o.symbol, o.status, o.passed_filters) for o in outcomes] == [
            ("PASS", "scored", True),
            ("THIN", "scored", False),
            ("SHORT", "skipped", None),
            ("BROKEN", "error", None),
        ]
        assert plain["summary"]["total_candidates"] == 1

    async def test_an_error_with_an_empty_message_is_still_an_error(self):
        outcomes: list[SymbolOutcome] = []
        source = InMemoryDataSource(errors={"BROKEN": RuntimeError()})

        await run_scan(symbols=["BROKEN"], data_source=source, on_outcome=outcomes.append)

        assert [o.status for o in outcomes] == ["error"]


class TestBriefingArchive:
    async def test_one_row_per_universe_symbol(self, smtp, tmp_path):
        path = tmp_path / "nested" / "scan.jsonl"

        await _brief(_briefing_config(path))

        rows = {row["symbol"]: row for row in _rows(path)}
        assert list(rows) == UNIVERSE
        passing, rejected = rows["PASS"], rows["THIN"]
        assert list(passing) == list(rejected) == SCORED_FIELDS
        assert (passing["passed_filters"], rejected["passed_filters"]) == (True, False)
        for symbol in ("PASS", "THIN"):
            expected = score_symbol(_source().frames[symbol], symbol, 14, 0, 0, 100, "any")
            row = rows[symbol]
            assert row["composite_score"] == expected["composite_score"]
            assert row["adx"] == expected["adx"]
            assert row["hv_percentile"] == expected["hv_percentile"]
            assert row["signal_quality"] == expected["signal_quality"]
            assert row["price"] == expected["latest_price"]
            assert row["direction"] == ("bullish" if row["composite_score"] >= 0 else "bearish")
            assert row["holding_period"] == 14
            assert (row["schema"], row["briefing_date"]) == (1, "2022-12-01")
        assert passing["kind"] == rejected["kind"] == "scan"
        base = {"schema": 1, "kind": "scan", "briefing_date": "2022-12-01"}
        assert rows["SHORT"] == {**base, "symbol": "SHORT", "status": "skipped"}
        assert rows["BROKEN"] == {**base, "symbol": "BROKEN", "status": "error"}
        assert "secret upstream detail" not in path.read_text(encoding="utf-8")

    async def test_rerunning_a_date_appends_only_what_changed(self, smtp, tmp_path):
        path = tmp_path / "scan.jsonl"
        config = _briefing_config(path)

        await _brief(config)
        first = path.read_bytes()
        await _brief(config)
        assert path.read_bytes() == first

        await _brief(config, _source(BROKEN=_frame(201, 3, 0.5, 1.5)))
        assert path.read_bytes().startswith(first)
        added = _rows(path)[len(UNIVERSE) :]
        assert [(r["symbol"], r["status"]) for r in added] == [("BROKEN", "scored")]

    @pytest.mark.parametrize("no_ai", [False, True])
    async def test_dry_run_writes_nothing(self, tmp_path, no_ai):
        path = tmp_path / "scan.jsonl"
        scan = _FakeScan()

        await _brief(_briefing_config(path), dry_run=True, no_ai=no_ai, scan=scan)

        assert not path.exists()
        assert "on_outcome" not in scan.calls[0]

    async def test_no_ai_writes_the_archive(self, smtp, tmp_path):
        path = tmp_path / "scan.jsonl"

        await _brief(_briefing_config(path), no_ai=True)

        assert len(_rows(path)) == len(UNIVERSE)

    async def test_written_even_when_the_send_fails(self, smtp, tmp_path):
        path = tmp_path / "scan.jsonl"
        smtp.sendmail_error = smtplib.SMTPException("relay refused")

        with pytest.raises(smtplib.SMTPException):
            await _brief(_briefing_config(path))

        assert len(_rows(path)) == len(UNIVERSE)

    async def test_unusable_path_logs_and_the_briefing_still_sends(self, smtp, tmp_path, caplog):
        result = await _brief(_briefing_config(tmp_path))  # a directory

        assert result.email_sent
        assert not result.degraded
        assert len(smtp.sent) == 1
        assert "Scan archive write failed" in caplog.text

    async def test_a_held_lock_does_not_stop_the_briefing(
        self, smtp, tmp_path, monkeypatch, caplog
    ):
        path = tmp_path / "scan.jsonl"
        monkeypatch.setattr(jsonl, "LOCK_TIMEOUT_SECONDS", 0.1)

        with jsonl.exclusive_writer(path):
            result = await _brief(_briefing_config(path))

        assert result.email_sent
        assert not result.degraded
        assert len(smtp.sent) == 1
        assert "Scan archive write failed" in caplog.text
        assert "is locked by another writer" in caplog.text
        assert path.read_bytes() == b""

    @pytest.mark.parametrize(
        "alias", ["same path", "dot-dot path", "relative path", "symlink", "hard link"]
    )
    async def test_the_ledger_file_is_never_used_as_the_archive(
        self, smtp, tmp_path, monkeypatch, caplog, alias
    ):
        ledger = tmp_path / "picks.jsonl"
        archive = ledger
        if alias == "dot-dot path":
            (tmp_path / "sub").mkdir()
            archive = tmp_path / "sub" / ".." / "picks.jsonl"
        elif alias == "relative path":
            monkeypatch.chdir(tmp_path)
            archive = "picks.jsonl"
        elif alias == "symlink":
            archive = tmp_path / "scan.jsonl"
            try:
                archive.symlink_to(ledger)  # dangling until the run creates the file
            except OSError:
                pytest.skip("symlinks are not permitted here")
        elif alias == "hard link":
            ledger.touch()
            archive = tmp_path / "scan.jsonl"
            os.link(ledger, archive)

        result = await _brief(_briefing_config(archive, ledger_path=str(ledger)))

        assert result.email_sent
        assert [(row["kind"], row["symbol"]) for row in _rows(ledger)] == [("pick", "PASS")]
        assert "SCAN_ARCHIVE_PATH and LEDGER_PATH are the same file" in caplog.text

    async def test_a_separate_ledger_and_archive_are_both_written(self, smtp, tmp_path):
        ledger, archive = tmp_path / "picks.jsonl", tmp_path / "scan.jsonl"

        await _brief(_briefing_config(archive, ledger_path=str(ledger)))

        assert [row["symbol"] for row in _rows(ledger)] == ["PASS"]
        assert len(_rows(archive)) == len(UNIVERSE)

    async def test_unset_path_leaves_the_scan_call_and_disk_alone(
        self, smtp, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        scan = _FakeScan()

        await _brief(_config(), scan=scan)

        assert set(scan.calls[0]) == {
            "universe",
            "period",
            "holding_period",
            "min_score",
            "min_adx",
            "max_iv_percentile",
            "min_avg_daily_volume",
            "direction",
            "max_results",
            "data_source",
            "as_of",
        }
        assert list(tmp_path.iterdir()) == []


def _scored(symbol, score, briefing_date=BRIEFING_DATE, price=100.0) -> dict:
    outcome = SymbolOutcome(
        symbol,
        "scored",
        composite_score=score,
        adx=25.0,
        hv_percentile=40.0,
        signal_quality="medium",
        price=price,
        passed_filters=False,
    )
    return archive_rows([outcome], briefing_date=briefing_date, holding_period=14)[0]


class TestArchiveFile:
    def test_non_finite_numbers_become_null(self):
        nan, inf = float("nan"), float("inf")
        outcome = SymbolOutcome(
            "X", "scored", composite_score=nan, adx=inf, hv_percentile=-inf, price=nan
        )

        (row,) = archive_rows([outcome], briefing_date=BRIEFING_DATE, holding_period=14)

        assert [row[k] for k in ("composite_score", "adx", "hv_percentile", "price")] == [None] * 4
        json.dumps(row, allow_nan=False)

    def test_a_torn_last_line_does_not_corrupt_the_next_row(self, tmp_path, caplog):
        path = tmp_path / "scan.jsonl"
        path.write_text('{"schema": 1, "brief', encoding="utf-8")

        with caplog.at_level(logging.WARNING):
            assert append_scan_rows(path, [_scored("AAA", 1.0)]) == 1

        lines = path.read_text(encoding="utf-8").splitlines()
        assert json.loads(lines[1]) == _scored("AAA", 1.0)
        assert "line 1 is not valid JSON" in caplog.text

    def test_the_same_symbol_on_another_date_is_a_new_row(self, tmp_path):
        path = tmp_path / "scan.jsonl"
        append_scan_rows(path, [_scored("AAA", 1.0)])

        assert append_scan_rows(path, [_scored("AAA", 1.0, date(2026, 8, 11))]) == 1
        assert append_scan_rows(path, [_scored("AAA", 9.0)]) == 0


class TestOverlappingWriters:
    def test_two_writers_never_append_the_same_row(self, tmp_path, monkeypatch):
        path = tmp_path / "scan.jsonl"
        append = scan_archive.append_lines

        def slow_append(*args):
            time.sleep(0.2)  # long enough for the other writer to read first, unlocked
            append(*args)

        monkeypatch.setattr(scan_archive, "append_lines", slow_append)
        rows = [_scored("AAA", 1.0)]

        with ThreadPoolExecutor(max_workers=2) as pool:
            written = list(pool.map(lambda _: append_scan_rows(path, rows), range(2)))

        assert sorted(written) == [0, 1]
        assert _rows(path) == rows

    def test_a_stuck_writer_times_out_instead_of_hanging(self, tmp_path, monkeypatch):
        path = tmp_path / "scan.jsonl"
        monkeypatch.setattr(jsonl, "LOCK_TIMEOUT_SECONDS", 0.1)

        with jsonl.exclusive_writer(path), pytest.raises(TimeoutError):
            append_scan_rows(path, [_scored("AAA", 1.0)])

        assert append_scan_rows(path, [_scored("AAA", 1.0)]) == 1


class TestOneFileTwoKinds:
    def test_the_ledger_ignores_scan_rows(self, tmp_path, monkeypatch, capsys):
        path = tmp_path / "shared.jsonl"
        append_scan_rows(path, [_scored("AAPL", 5.2), _scored("MSFT", -3.0)])

        assert append_rows(path, [_pick_row()]) == 1

        source = InMemoryDataSource(frames={"AAPL": _flat_frame(closes={EXIT_5: 105.0})})
        grades = grade_ledger(read_ledger(path), source, as_of=AS_OF)
        assert [(g["symbol"], g["horizon"]) for g in grades] == [
            ("AAPL", 5),
            ("AAPL", 10),
            ("AAPL", 14),
        ]
        assert "MSFT" not in source.fetch_calls
        append_rows(path, grades)
        assert "| HIGH | 100% / +5.00% (n=1) |" in scorecard_table(read_ledger(path))

        monkeypatch.setenv("LEDGER_PATH", str(path))
        assert main(["report"]) == 0
        out = capsys.readouterr().out
        assert "AAPL bullish HIGH: 5d +5.00%" in out
        assert "MSFT" not in out

    def test_calibration_reads_only_scan_rows(self, archive):
        append_rows(
            archive,
            [
                _pick_row(symbol="PICKED"),
                _grade_row(5, 0.5, symbol="PICKED"),
                {**_scored("OTHER", -9.0), "kind": "pick"},
            ],
        )
        source = _calibration_source()

        report = calibration_report(archive, source, as_of=AS_OF)

        assert _table_rows(report) == TestCalibrationReport.EXPECTED
        assert sorted(source.fetch_calls) == sorted(CALIBRATION)


# symbol -> (score, close after 5 sessions, close after 10); every entry close is 100.
CALIBRATION = {
    "A": (-6.0, 90.0, 80.0),
    "B": (-6.0, 105.0, 96.0),
    "C": (-2.0, 102.0, 110.0),
    "D": (-2.0, 104.0, 90.0),
    "E": (3.0, 103.0, 99.0),
    "F": (3.0, 101.0, 98.0),
    "G": (8.0, 100.0, 110.0),
    "H": (8.0, 108.0, 130.0),
}


def _calibration_source(**kwargs) -> InMemoryDataSource:
    return InMemoryDataSource(
        frames={
            symbol: _flat_frame(closes={EXIT_5: five, EXIT_10: ten})
            for symbol, (_, five, ten) in CALIBRATION.items()
        },
        **kwargs,
    )


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "scan.jsonl"
    append_scan_rows(path, [_scored(symbol, score) for symbol, (score, *_) in CALIBRATION.items()])
    return path


def _table_rows(report: str) -> list[str]:
    return [line for line in report.splitlines() if line.startswith("|")][2:]


class TestCalibrationReport:
    EXPECTED = [
        "| 2 | -6.00 to -6.00 | 50% / +2.50% (n=2) | 100% / +12.00% (n=2) |",
        "| 4 | -2.00 to -2.00 | 0% / -3.00% (n=2) | 50% / +0.00% (n=2) |",
        "| 7 | +3.00 to +3.00 | 100% / +2.00% (n=2) | 0% / -1.50% (n=2) |",
        "| 9 | +8.00 to +8.00 | 50% / +4.00% (n=2) | 100% / +20.00% (n=2) |",
    ]

    def test_hand_checked_deciles_for_both_directions(self, archive):
        source = _calibration_source()

        report = calibration_report(archive, source, as_of=AS_OF)

        assert report.splitlines()[0] == "| Decile | Score range | 5d | 10d |"
        assert _table_rows(report) == self.EXPECTED
        assert "signed_return is positive when the score's direction was right" in report
        assert sorted(source.fetch_calls) == sorted(CALIBRATION)

    def test_ten_distinct_scores_fill_ten_deciles(self, tmp_path):
        path = tmp_path / "scan.jsonl"
        append_scan_rows(path, [_scored(f"S{i}", i - 4.5) for i in range(10)])
        source = InMemoryDataSource(frames={f"S{i}": _flat_frame() for i in range(10)})

        rows = _table_rows(calibration_report(path, source, as_of=AS_OF))

        assert [row.split("|")[1].strip() for row in rows] == [str(d) for d in range(1, 11)]

    def test_tied_scores_never_split_across_deciles(self, tmp_path):
        path = tmp_path / "scan.jsonl"
        scores = [1.0] * 7 + [2.0, 3.0, 4.0]
        append_scan_rows(path, [_scored(f"S{i}", s) for i, s in enumerate(scores)])
        source = InMemoryDataSource(frames={f"S{i}": _flat_frame() for i in range(10)})

        rows = _table_rows(calibration_report(path, source, as_of=AS_OF))

        assert len(rows) == 4
        assert rows[0].startswith("| 4 | +1.00 to +1.00 |")
        assert "(n=7)" in rows[0]

    def test_one_fetch_covers_all_of_a_symbols_dates(self, tmp_path):
        path = tmp_path / "scan.jsonl"
        append_scan_rows(
            path, [_scored("A", 2.0), _scored("A", 2.0, briefing_date=date(2026, 8, 11))]
        )
        source = _calibration_source()

        report = calibration_report(path, source, as_of=AS_OF)

        assert source.fetch_calls == ["A"]
        assert "(n=2)" in report

    def test_a_failed_symbol_is_logged_and_left_out_of_the_cut(self, archive, caplog):
        append_scan_rows(archive, [_scored("GONE", -9.0)])

        with caplog.at_level(logging.WARNING):
            report = calibration_report(archive, _calibration_source(), as_of=AS_OF)

        assert _table_rows(report) == self.EXPECTED
        assert "Calibration grading failed for GONE" in caplog.text

    def test_unelapsed_horizon_shows_a_dash(self, archive):
        # Five sessions from Monday 2026-08-10 are complete on the 17th; ten are not.
        report = calibration_report(archive, _calibration_source(), as_of=date(2026, 8, 17))

        assert all(row.endswith("| — |") for row in _table_rows(report))

    def test_nothing_elapsed_costs_no_fetch(self, archive):
        source = _calibration_source()

        report = calibration_report(archive, source, as_of=date(2026, 8, 12))

        assert report.startswith("Nothing to calibrate yet")
        assert source.fetch_calls == []

    def test_a_market_holiday_is_not_an_elapsed_session(self, tmp_path):
        # Five weekdays from Monday 2026-11-23 to the 30th, four sessions: Thanksgiving.
        path = tmp_path / "scan.jsonl"
        append_scan_rows(path, [_scored("A", 2.0, briefing_date=date(2026, 11, 23))])
        source = _calibration_source()

        report = calibration_report(path, source, as_of=date(2026, 11, 30))

        assert report.startswith("Nothing to calibrate yet")
        assert source.fetch_calls == []

        calibration_report(path, source, as_of=date(2026, 12, 1))
        assert source.fetch_calls == ["A"]

    def test_sessions_are_counted_once_per_briefing_date(self, archive, monkeypatch):
        count = scan_archive._sessions_before
        starts = []

        def counting(start, end, **kwargs):
            starts.append(start)
            return count(start, end, **kwargs)

        monkeypatch.setattr(scan_archive, "_sessions_before", counting)

        calibration_report(archive, _calibration_source(), as_of=AS_OF)

        assert starts == [BRIEFING_DATE]

    def test_rows_without_a_price_or_score_are_left_out(self, tmp_path):
        path = tmp_path / "scan.jsonl"
        append_scan_rows(
            path, [_scored("A", 2.0, price=None), _scored("B", float("nan"), price=100.0)]
        )
        source = _calibration_source()

        assert calibration_report(path, source, as_of=AS_OF).startswith("Nothing to calibrate")
        assert source.fetch_calls == []


class TestCalibrationCli:
    ARGS = ["report", "--calibration"]

    def test_prints_the_table_and_writes_nothing(self, archive, monkeypatch, capsys):
        monkeypatch.setenv("SCAN_ARCHIVE_PATH", str(archive))
        before = archive.read_bytes()

        assert main(self.ARGS, data_source=_calibration_source(), today=AS_OF) == 0

        assert "| 9 | +8.00 to +8.00 |" in capsys.readouterr().out
        assert archive.read_bytes() == before
        assert list(archive.parent.iterdir()) == [archive]

    def test_unset_path_is_an_error(self, capsys):
        assert main(self.ARGS) == 2
        assert "SCAN_ARCHIVE_PATH is not set" in capsys.readouterr().err

    def test_invalid_briefing_settings_do_not_matter(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv("SCAN_HOLDING_PERIOD", "invalid")
        assert main(self.ARGS) == 2

        monkeypatch.setenv("SCAN_ARCHIVE_PATH", str(tmp_path / "absent.jsonl"))
        assert main(self.ARGS, data_source=InMemoryDataSource(), today=AS_OF) == 0
        assert "No scan archive" in capsys.readouterr().out

    @pytest.mark.parametrize("content", [None, ""])
    def test_missing_or_empty_archive_is_not_an_error(self, tmp_path, monkeypatch, capsys, content):
        path = tmp_path / "scan.jsonl"
        if content is not None:
            path.write_text(content, encoding="utf-8")
        monkeypatch.setenv("SCAN_ARCHIVE_PATH", str(path))

        assert main(self.ARGS, data_source=InMemoryDataSource(), today=AS_OF) == 0

        assert capsys.readouterr().out.strip()
        assert path.exists() == (content is not None)
