import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.helpers import bars, utc

from volatilitylab import MarketData
from volatilitylab.core import (
    AssumptionWarning,
    DataError,
    DataQualityWarning,
    SnapshotError,
    TimestampError,
    TradingCalendar,
)
from volatilitylab.market_data import SnapshotStore
from volatilitylab.market_data.sample import SAMPLE_PATH

WEEK = {"2024-01-02": 100.0, "2024-01-03": 101.0, "2024-01-04": 99.0, "2024-01-05": 102.0}


def load(frame: pd.DataFrame, **options: object) -> MarketData:
    return MarketData.from_frame(frame, **{"symbol": "X", "calendar": "XNYS", **options})


def test_returns_are_log_returns_with_their_annualisation() -> None:
    returns = load(bars(WEEK)).returns
    np.testing.assert_allclose(returns, np.diff(np.log(list(WEEK.values()))), rtol=1e-12)
    assert returns.attrs["periods_per_year"] == 252


def test_every_bar_has_its_times() -> None:
    bar = load(bars(WEEK)).bars.loc["2024-01-02"]
    assert bar["event_time"] == utc("2024-01-02 21:00")
    assert bar["available_at"] == utc("2024-01-02 22:00")
    assert bar["availability"] == "assumed"
    assert pd.isna(bar["published_at"])


def test_missing_calendar_is_assumed_with_a_warning() -> None:
    with pytest.warns(AssumptionWarning, match="XNYS") as caught:
        data = MarketData.from_frame(bars(WEEK), symbol="X")
    assert caught[0].filename == __file__
    assert "calendar assumed to be XNYS" in data.provenance.assumptions


def test_as_of_hides_what_was_not_available() -> None:
    data = load(bars(WEEK))
    assert len(data.as_of(utc("2024-01-03 21:59")).bars) == 1
    assert len(data.as_of(utc("2024-01-03 22:00")).bars) == 2
    with pytest.raises(DataError, match="nothing was available"):
        data.as_of(utc("2023-01-01"))
    with pytest.raises(TimestampError):
        data.as_of("2024-01-03")


def test_revision_is_visible_only_after_its_import() -> None:
    first = load(bars(WEEK), ingested_at=utc("2024-01-06"))
    corrected = {**WEEK, "2024-01-03": 100.5, "2024-01-08": 103.0}
    second = load(bars(corrected), ingested_at=utc("2024-01-10"))
    data = first.revise(second)
    assert data.as_of(utc("2024-01-09")).bars.loc["2024-01-03", "close"] == 101.0
    assert data.as_of(utc("2024-01-10")).bars.loc["2024-01-03", "close"] == 100.5
    assert data.bars.loc["2024-01-08", "availability"] == "assumed"
    assert len(data.bars) == 5
    with pytest.raises(DataError, match="after the current"):
        second.revise(first)
    third = load(bars({**corrected, "2024-01-03": 100.7}), ingested_at=utc("2024-01-12"))
    closes = {"2024-01-09": 101.0, "2024-01-11": 100.5, "2024-01-13": 100.7}
    for date, close in closes.items():
        assert data.revise(third).as_of(utc(date)).bars.loc["2024-01-03", "close"] == close
    with pytest.raises(DataError, match="from the oldest to the newest"):
        first.revise(second.revise(third))


def test_a_session_added_by_a_later_import_was_not_known_before() -> None:
    partial = {day: close for day, close in WEEK.items() if day != "2024-01-03"}
    with pytest.warns(DataQualityWarning, match="missing_session"):
        first = load(bars(partial), ingested_at=utc("2024-01-06"))
    second = load(bars(WEEK, split=[0, 2.0, 0, 0]), ingested_at=utc("2024-01-10"))
    data = first.revise(second)
    before, after = data.as_of(utc("2024-01-09")), data.as_of(utc("2024-01-10"))
    pd.testing.assert_series_equal(before.returns, first.returns)
    assert before.actions.empty
    pd.testing.assert_series_equal(after.returns, second.returns)
    assert data.bars.loc["2024-01-03", "availability"] == "observed"


def test_split_and_dividend_give_total_returns() -> None:
    closes = {"2024-01-02": 100.0, "2024-01-03": 51.0, "2024-01-04": 50.0}
    data = load(bars(closes, Dividends=[0, 0, 1.0], **{"Stock Splits": [0, 2.0, 0]}))
    np.testing.assert_allclose(data.returns, np.log([102 / 100, 51 / 51]), atol=1e-12)
    assert data.quality.ok
    assert data.adjusted_close.iloc[-1] == 50.0
    np.testing.assert_allclose(np.diff(np.log(data.adjusted_close)), data.returns, atol=1e-12)


@pytest.mark.parametrize("missing", [np.nan, 0.0])
def test_the_adjusted_close_keeps_the_move_over_a_missing_close(missing: float) -> None:
    """A split and a dividend during the halt are part of the move."""
    days = pd.bdate_range("2024-01-02", periods=6).strftime("%Y-%m-%d")
    closes = dict(zip(days, [100.0, 101.0, missing, missing, 39.4, 40.4], strict=True))
    columns = {"Stock Splits": [0, 0, 2.0, 0, 0, 0], "Dividends": [0, 0, 0, 1.0, 0, 0]}
    with pytest.warns(DataQualityWarning):
        adjusted = load(bars(closes, **columns)).adjusted_close
    assert adjusted.isna().tolist() == [False, False, True, True, False, False]
    assert adjusted.iloc[-1] == 40.4
    assert adjusted.iloc[4] / adjusted.iloc[1] == pytest.approx(2 * (39.4 + 1) / 101)
    assert adjusted.iloc[1] / adjusted.iloc[0] == pytest.approx(1.01)


def test_without_a_last_close_the_others_keep_their_adjusted_close() -> None:
    with pytest.warns(DataQualityWarning):
        adjusted = load(bars({**WEEK, "2024-01-05": np.nan})).adjusted_close
    assert adjusted.iloc[:3].tolist() == pytest.approx([100.0, 101.0, 99.0])
    assert np.isnan(adjusted.iloc[3])


def test_split_is_unknown_before_its_ex_date() -> None:
    closes = {"2024-01-02": 100.0, "2024-01-03": 51.0}
    data = load(bars(closes, **{"Stock Splits": [0, 2.0]}))
    before = data.as_of(utc("2024-01-03 14:00"))
    assert before.actions.empty
    assert before.adjusted_close.iloc[-1] == 100.0


def test_revision_with_different_splits_is_refused() -> None:
    first = load(bars(WEEK), ingested_at=utc("2024-01-06"))
    second = load(bars(WEEK, split=[0, 2.0, 0, 0]), ingested_at=utc("2024-01-10"))
    with pytest.raises(DataError, match="splits or dividends changed"):
        first.revise(second)


def test_unfinished_session_is_left_out_and_reported() -> None:
    with pytest.warns(DataQualityWarning, match="incomplete_bar"):
        data = load(bars(WEEK), ingested_at=utc("2024-01-05 18:00"))
    assert data.bars.index.max() == pd.Timestamp("2024-01-04")


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda f: f.drop(index=1), "missing_session"),
        (
            lambda f: f.assign(date=["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-06"]),
            "unexpected_session",
        ),
        (lambda f: f.assign(open=[1.0, np.nan, 1.0, 1.0], low=1.0), "missing_value"),
        (lambda f: f.assign(low=[-1.0, 1.0, 1.0, 1.0]), "nonpositive_price"),
        (lambda f: f.assign(high=1.0), "inconsistent_bar"),
        (lambda f: f.assign(volume=-1), "negative_volume"),
    ],
)
def test_anomalies_are_reported_not_fixed(change, code: str) -> None:
    frame = change(bars(WEEK))
    with pytest.warns(DataQualityWarning, match=code):
        data = load(frame)
    assert any(found.startswith(code) for found in data.quality.codes)
    np.testing.assert_array_equal(data.bars["low"], frame["low"])


def test_unrecorded_split_is_flagged() -> None:
    frame = pd.read_csv(SAMPLE_PATH)
    frame.loc[1000:, ["open", "high", "low", "close"]] /= 4
    with pytest.warns(DataQualityWarning, match="extreme_return"):
        data = load(frame)
    assert data.quality.issues[-1].sessions == (frame.loc[1000, "date"],)


def test_missing_close_stays_missing_in_returns() -> None:
    with pytest.warns(DataQualityWarning):
        data = load(bars({**WEEK, "2024-01-03": np.nan}))
    assert data.returns.isna().sum() == 2


@pytest.mark.parametrize(
    ("change", "options", "message"),
    [
        (lambda f: f.iloc[:0], {}, "empty"),
        (lambda f: f.drop(columns="close"), {}, "missing columns"),
        (lambda f: f.drop(columns="date"), {}, "date column"),
        (lambda f: pd.concat([f, f]), {}, "several rows"),
        (lambda f: f.assign(close="n/a"), {}, "not a number"),
        (lambda f: f.assign(close=np.inf), {}, "infinite"),
        (lambda f: f.assign(date="02/01/2024"), {}, "ISO 8601"),
        (lambda f: f.assign(date=20240102), {}, "timestamp_unit"),
        (lambda f: f, {"timestamp_unit": "ms"}, "numeric dates"),
        (lambda f: f, {"columns": {"nope": "close"}}, "columns not found"),
        (lambda f: f.assign(date=f["date"] + " 16:00"), {}, "no timezone"),
        (lambda f: f, {"stamped": "end"}, "no timezone"),
        (lambda f: f, {"stamped": "middle"}, "stamped must be"),
        (lambda f: f.assign(Close=1.0), {}, "same name"),
        (lambda f: f.assign(split=-1.0), {}, "negative"),
        (lambda f: f, {"availability_delay": pd.Timedelta(-1)}, "negative"),
        (lambda f: f, {"ingested_at": utc("2024-01-02 03:00")}, "outside"),
    ],
)
def test_bad_input_is_refused(change, options: dict, message: str) -> None:
    with pytest.raises(DataError, match=message):
        load(change(bars(WEEK)), **options)


def test_sessions_follow_the_exchange_timezone() -> None:
    frame = bars(WEEK)
    local = frame.assign(date=frame["date"] + " 23:30")
    assert load(local, timezone="America/New_York").bars.index[0] == pd.Timestamp("2024-01-02")
    offset = frame.assign(date=frame["date"] + "T00:00:00-05:00")
    assert load(offset).bars.index[0] == pd.Timestamp("2024-01-02")


@pytest.mark.parametrize("calendar", ["XNYS", "XTKS", "XASX", "CMES", "IEPA"])
@pytest.mark.parametrize(
    ("side", "stamped"), [("opens", None), ("opens", "start"), ("closes", None), ("closes", "end")]
)
def test_a_bar_belongs_to_the_session_of_its_date(calendar, side, stamped) -> None:
    """The futures open the evening before, and Sydney opens on the day before in UTC."""
    market = TradingCalendar(calendar)
    sessions = market.sessions(pd.Timestamp("2024-03-04"), pd.Timestamp("2024-04-12"))
    times = getattr(market, side)(sessions)
    data = load(bars(dict.fromkeys(times, 100.0)), calendar=calendar, stamped=stamped)
    assert list(data.bars.index) == list(sessions)
    assert (data.bars["available_at"] > market.closes(sessions)).all()


def test_midnight_can_be_the_start_or_the_end_of_a_day() -> None:
    days = pd.date_range("2024-01-02", periods=4, tz="UTC")
    frame = bars(dict(zip(days, WEEK.values(), strict=True)))
    with pytest.warns(AssumptionWarning, match="pass stamped='start' or stamped='end'") as caught:
        guessed = load(frame, calendar="24/7").bars
    assert caught[0].filename == __file__
    assert list(guessed.index) == list(days.tz_localize(None))
    started = load(frame, calendar="24/7", stamped="start").bars
    assert list(started.index) == list(guessed.index)
    ended = load(frame, calendar="24/7", stamped="end").bars
    assert list(ended["event_time"]) == list(days)
    # The daily bars of a stock can also be dated by the midnight that follows them.
    stock = load(frame, stamped="end").bars
    assert list(stock.index) == [pd.Timestamp("2023-12-29"), *days[:3].tz_localize(None)]


@pytest.mark.parametrize("calendar", ["24/7", "24/5"])
@pytest.mark.parametrize("timezone", [None, "UTC"])
@pytest.mark.parametrize("written", ["%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M", None])
def test_a_midnight_without_an_offset_is_as_doubtful(calendar, timezone, written) -> None:
    """It used to be read as the start of a day without a word."""
    days = pd.date_range("2024-01-02", periods=3)
    dates = days if written is None else days.strftime(written)
    frame = bars(dict.fromkeys(dates, 100.0))
    chosen = {"calendar": calendar, "timezone": timezone}
    with pytest.warns(AssumptionWarning, match="pass stamped='start' or stamped='end'") as caught:
        guessed = load(frame, **chosen)
    assert caught[0].filename == __file__
    assert any("start of a session" in text for text in guessed.provenance.assumptions)
    assert list(guessed.bars.index) == list(days)
    started = load(frame, stamped="start", **chosen)
    assert not any("start of a session" in text for text in started.provenance.assumptions)
    ended = load(frame, stamped="end", calendar=calendar, timezone="UTC").bars
    assert list(ended["event_time"]) == list(days.tz_localize("UTC"))


def test_the_name_of_a_day_is_not_a_midnight() -> None:
    days = pd.date_range("2024-01-02", periods=3)
    for dates in (days.strftime("%Y-%m-%d"), days.date):
        data = load(bars(dict.fromkeys(dates, 100.0)), calendar="24/7")
        assert list(data.bars.index) == list(days)
        assert not any("start of a session" in text for text in data.provenance.assumptions)
    # A stock exchange is closed at midnight, so its days cannot be mistaken.
    assert not any(
        "start" in text for text in load(bars(dict.fromkeys(days, 1.0))).provenance.assumptions
    )


@pytest.mark.parametrize(
    ("zone", "hour"), [("America/New_York", 17), ("America/New_York", 0), ("Asia/Tokyo", 0)]
)
@pytest.mark.parametrize("calendar", ["24/7", "24/5"])
def test_a_day_that_starts_inside_a_session_is_refused(calendar, zone, hour) -> None:
    """Such a bar ends in the next session. In the one where it starts, it would be known early."""
    starts = pd.date_range("2024-01-08", periods=3, tz=zone) + pd.Timedelta(hours=hour)
    frame = bars(dict.fromkeys(starts, 100.0))
    for stamped in (None, "start"):
        with pytest.raises(DataError, match=f"inside the {calendar} session of 2024-01-0"):
            load(frame, calendar=calendar, stamped=stamped)
    ends = [start + pd.Timedelta(days=1) for start in starts]
    known = load(bars(dict.fromkeys(ends, 100.0)), calendar=calendar, stamped="end").bars
    assert (known["available_at"].to_numpy() > pd.DatetimeIndex(ends).tz_convert("UTC")).all()


def test_a_day_dated_by_its_last_moment() -> None:
    ends = pd.date_range("2024-01-08", periods=3, tz="UTC") + pd.Timedelta("23:59:59.999")
    frame = bars(dict.fromkeys(ends, 100.0))
    for stamped in (None, "end"):
        data = load(frame, calendar="24/7", stamped=stamped)
        assert list(data.bars.index) == list(ends.tz_localize(None).normalize())
    with pytest.raises(DataError, match="inside the 24/7 session"):
        load(frame, calendar="24/7", stamped="start")


def test_a_day_that_starts_after_the_close_is_the_next_session() -> None:
    """At 17:00 in New York the futures of the CME have just closed."""
    starts = pd.date_range("2024-01-08 17:00", periods=3, tz="America/New_York")
    frame = bars(dict.fromkeys(starts, 100.0))
    days = [f"2024-01-{day:02}" for day in (9, 10, 11)]
    assert list(load(frame, calendar="CMES", stamped="start").bars.index.strftime("%Y-%m-%d")) == (
        days
    )


def test_epoch_file_in_the_wrong_unit_is_refused(tmp_path: Path) -> None:
    frame = bars(WEEK)
    micro = pd.to_datetime(frame["date"], utc=True).map(lambda day: int(day.timestamp()) * 10**6)
    path = tmp_path / "btc.csv"
    frame.assign(date=micro).rename(columns={"date": "open_time"}).to_csv(path, index=False)
    with pytest.raises(TimestampError, match="look like 'us'"):
        MarketData.from_csv(path, calendar="24/7", timestamp_unit="ms")
    data = MarketData.from_csv(path, calendar="24/7", timestamp_unit="us", stamped="start")
    assert list(data.bars.index.strftime("%Y-%m-%d")) == list(WEEK)
    assert data.symbol == "BTC"


def test_csv_and_parquet_give_the_same_data(tmp_path: Path) -> None:
    frame = bars(WEEK)
    frame.to_csv(tmp_path / "x.csv", index=False)
    frame.assign(date=pd.to_datetime(frame["date"])).set_index("date").to_parquet(
        tmp_path / "x.parquet"
    )
    moment = utc("2024-02-01")
    csv = MarketData.from_csv(tmp_path / "x.csv", calendar="XNYS", ingested_at=moment)
    parquet = MarketData.from_parquet(tmp_path / "x.parquet", calendar="XNYS", ingested_at=moment)
    pd.testing.assert_frame_equal(csv.bars, parquet.bars)
    assert csv.provenance.source_sha256 is not None


def test_views_do_not_expose_internal_state() -> None:
    data = load(bars(WEEK))
    view = data.bars
    view["close"] = 0.0
    assert data.bars["close"].iloc[0] == 100.0


def test_snapshot_round_trip(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    data = load(bars(WEEK, split=[0, 1.0, 0, 0], dividends=[0, 0, 0.5, 0]))
    identifier = store.save(data)
    assert store.save(data) == identifier
    loaded = store.load(identifier)
    pd.testing.assert_frame_equal(loaded.bars, data.bars)
    pd.testing.assert_frame_equal(loaded.actions, data.actions)
    pd.testing.assert_series_equal(loaded.returns, data.returns)
    assert loaded.provenance == data.provenance
    assert loaded.quality == data.quality
    assert [path.name for path in tmp_path.iterdir()] == [identifier]


@pytest.mark.parametrize("name", ["bars.parquet", "actions.parquet", "manifest.json"])
def test_modified_snapshot_is_refused(tmp_path: Path, name: str) -> None:
    store = SnapshotStore(tmp_path)
    identifier = store.save(load(bars(WEEK)))
    file = tmp_path / identifier / name
    file.write_bytes(file.read_bytes() + b" ")
    with pytest.raises(SnapshotError, match="modified"):
        store.load(identifier)


def test_unknown_snapshots_are_refused(tmp_path: Path) -> None:
    with pytest.raises(SnapshotError, match="invalid"):
        SnapshotStore(tmp_path).load("../secret")
    with pytest.raises(SnapshotError, match="not found"):
        SnapshotStore(tmp_path).load("0" * 64)


def test_manifest_records_provenance(tmp_path: Path) -> None:
    identifier = SnapshotStore(tmp_path).save(load(bars(WEEK), license_note="test data"))
    manifest = json.loads((tmp_path / identifier / "manifest.json").read_text())
    assert manifest["provenance"]["license_note"] == "test data"
    assert manifest["quality"]["rows"] == 4


@pytest.mark.parametrize("name", ["manifest.json", "bars.parquet", "actions.parquet"])
def test_a_damaged_snapshot_is_reported_then_repaired(tmp_path: Path, name: str) -> None:
    data, store = load(bars(WEEK)), SnapshotStore(tmp_path)
    folder = tmp_path / store.save(data)
    (folder / name).unlink()
    with pytest.raises(SnapshotError, match=f"{name} is missing"):
        store.load(folder.name)
    assert store.save(data) == folder.name
    pd.testing.assert_frame_equal(store.load(folder.name).bars, data.bars)
    (folder / name).write_bytes(b"cut")
    store.save(data)
    pd.testing.assert_frame_equal(store.load(folder.name).bars, data.bars)
    assert [path.name for path in tmp_path.iterdir()] == [folder.name]
