import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.helpers import utc

from volatilitylab import IntradayData, MarketData
from volatilitylab.core import DataError, DataQualityWarning, TimestampError
from volatilitylab.forecasting import realized_variance, walk_forward
from volatilitylab.volatility import GARCHModel, HARModel

LATER = utc("2026-01-01")


def bars(path: list[float] | np.ndarray, start: str, width: str = "1h", **extra) -> pd.DataFrame:
    """Bars that follow a price, each one dated by its start."""
    path = np.asarray(path, dtype=float)
    opens, closes = path[:-1], path[1:]
    return pd.DataFrame(
        {
            "time": pd.date_range(start, periods=len(closes), freq=width, tz="UTC"),
            "open": opens,
            "high": np.maximum(opens, closes),
            "low": np.minimum(opens, closes),
            "close": closes,
            "volume": 1.0,
            **extra,
        }
    )


def load(frame: pd.DataFrame, **options: object) -> IntradayData:
    settings = {"symbol": "X", "calendar": "24/7", "stamped": "start", "ingested_at": LATER}
    return IntradayData.from_frame(frame, **{**settings, **options})


def walk(size: int, seed: int = 0, scale: float = 0.01) -> np.ndarray:
    steps = np.random.default_rng(seed).normal(scale=scale, size=size)
    return 100 * np.exp(np.concatenate([[0.0], np.cumsum(steps)]))


def night(day: str, path: np.ndarray, width: str = "30min") -> pd.DataFrame:
    """Bars of one New York session in winter."""
    return bars(path, f"{day} 14:30", width)


def test_returns_follow_the_price_through_each_session() -> None:
    path = walk(72)
    returns = load(bars(path, "2024-01-01")).returns("4h")
    np.testing.assert_allclose(returns, np.diff(np.log(path[::4])), atol=1e-14)
    assert returns.index.names == ["session", "time"]
    assert returns.index[0] == (pd.Timestamp("2024-01-01"), utc("2024-01-01 04:00"))
    assert returns.index[-1] == (pd.Timestamp("2024-01-03"), utc("2024-01-04"))


def test_a_realized_variance_sums_the_squared_returns_of_a_session() -> None:
    path = walk(72)
    variance = realized_variance(load(bars(path, "2024-01-01")), step="4h")
    squares = np.diff(np.log(path[::4])) ** 2
    np.testing.assert_allclose(variance, squares.reshape(3, 6).sum(axis=1), rtol=1e-12)
    assert list(variance.index) == list(pd.date_range("2024-01-01", periods=3))
    assert variance.name == "realized variance (4 h)"


@pytest.mark.parametrize(
    ("step", "name"), [("1h", "1 h"), ("90min", "90 min"), (pd.Timedelta("2h"), "2 h")]
)
def test_the_name_tells_the_step(step: object, name: str) -> None:
    data = load(bars(walk(24), "2024-01-01"))
    assert realized_variance(data, step=step).name == f"realized variance ({name})"


def test_dates_can_be_the_start_or_the_end_of_a_bar() -> None:
    first = bars(walk(72), "2024-01-01")
    second = first.assign(time=first["time"] + pd.Timedelta("1h"))
    pd.testing.assert_frame_equal(load(first).bars, load(second, stamped="end").bars)


def test_the_night_is_left_out() -> None:
    first, second = walk(13, seed=1), 2 * walk(13, seed=2)
    table = pd.concat([night("2024-01-02", first), night("2024-01-03", second)])
    data = load(table, calendar="XNYS")
    returns = data.returns("30min").groupby(level="session").sum()
    np.testing.assert_allclose(
        returns, [np.log(first[-1] / first[0]), np.log(second[-1] / second[0])], atol=1e-14
    )
    assert data.quality.ok


def test_bars_outside_the_sessions_are_left_out() -> None:
    """3 July 2024 closes at 17:00 UTC, and 4 July is a holiday."""
    path = walk(24 * 4 * 2, seed=3)
    data = load(bars(path, "2024-07-02", "30min"), calendar="XNYS")
    counts = data.bars.groupby("session").size()
    days = ["2024-07-02", "2024-07-03", "2024-07-05"]
    assert counts.to_dict() == dict(zip(map(pd.Timestamp, days), [13, 7, 13], strict=True))
    assert "159 bars outside the sessions of XNYS left out" in data.provenance.assumptions
    assert data.quality.ok
    closes = data.returns("30min").groupby(level="session").sum()
    first = 48 + 34  # from 3 July at midnight to the early close, in half hours
    assert closes["2024-07-03"] == pytest.approx(np.log(path[first] / path[first - 7]))


def test_sessions_follow_local_time() -> None:
    """New York changed its clocks on 10 March 2024."""
    days = ["2024-03-08", "2024-03-11"]
    times = [f"{day} {hour:02d}:30" for day in days for hour in range(9, 16)]
    table = bars(walk(len(times), seed=4), "2024-01-01").assign(time=times)
    data = load(table, calendar="XNYS", timezone="America/New_York")
    ends = data.bars.index
    assert (ends[0], ends[7]) == (utc("2024-03-08 15:30"), utc("2024-03-11 14:30"))
    assert (ends[6], ends[13]) == (utc("2024-03-08 21:00"), utc("2024-03-11 20:00"))
    returns = data.returns("1h")
    assert returns.groupby(level="session").size().tolist() == [7, 7]
    assert returns.index[6] == (pd.Timestamp("2024-03-08"), utc("2024-03-08 21:00"))


@pytest.mark.parametrize(("first", "last"), [("08:30", "15:30"), ("09:00", "16:00")])
def test_a_file_that_ends_at_the_close_hides_no_price_of_the_night(first: str, last: str) -> None:
    """The bar over an edge of the first or last session mixes prices there as everywhere else."""
    times = pd.DatetimeIndex([])
    for day in ("2024-01-02", "2024-01-03", "2024-01-04"):
        start = pd.Timestamp(f"{day} {first}", tz="America/New_York") - pd.Timedelta(hours=2)
        times = times.append(pd.date_range(start, periods=13, freq="1h"))
    table = bars(walk(39, seed=4), "2024-01-01").assign(time=times)
    begins, ends = (pd.Timestamp(text, tz="America/New_York") for text in (first, last))
    clock = times.hour * 60 + times.minute
    stop = (times.normalize() == times[-1].normalize()) & (clock > ends.hour * 60 + ends.minute)
    start = (times.normalize() == times[0].normalize()) & (clock < begins.hour * 60 + begins.minute)
    with pytest.warns(DataQualityWarning, match="crossing_bar"):
        whole = load(table, calendar="XNYS")
    with pytest.warns(DataQualityWarning, match="crossing_bar"):
        trimmed = load(table[~stop & ~start], calendar="XNYS")
    pd.testing.assert_frame_equal(trimmed.bars, whole.bars)


@pytest.mark.parametrize("stamped", ["start", "end"])
def test_a_short_bar_at_the_edge_belongs_to_the_session(stamped: str) -> None:
    """Hourly bars of New York: the last one starts at 15:30 and ends at the close."""
    path = walk(14, seed=4)
    clock = ["10:30", "11:30", "12:30", "13:30", "14:30", "15:30", "16:00"]
    if stamped == "start":
        clock = ["09:30", *clock[:-1]]
    times = [f"{day} {time}" for day in ("2024-01-02", "2024-01-03") for time in clock]
    table = bars(path, "2024-01-01").assign(time=times)
    options = {"calendar": "XNYS", "timezone": "America/New_York", "stamped": stamped}
    data = load(table, **options)
    assert data.quality.ok
    assert data.bars.index[6] == utc("2024-01-02 21:00")
    total = data.returns("1h").groupby(level="session").sum()
    np.testing.assert_allclose(total, np.log([path[7] / path[0], path[14] / path[7]]))


@pytest.mark.parametrize("stamped", ["start", "end"])
def test_bars_on_the_hour_are_cut_at_the_open(stamped: str) -> None:
    """pandas dates the first hourly bar of New York at 9:00, though trading starts at 9:30."""
    path = walk(14, seed=4)
    shift = 1 if stamped == "end" else 0
    times = [
        f"{day} {hour + shift:02d}:00"
        for day in ("2024-01-02", "2024-01-03")
        for hour in range(9, 16)
    ]
    table = bars(path, "2024-01-01").assign(time=times)
    options = {"calendar": "XNYS", "timezone": "America/New_York"}
    data = load(table, stamped=stamped, **options)
    assert data.quality.ok
    total = data.returns("1h").groupby(level="session").sum()
    np.testing.assert_allclose(total, np.log([path[7] / path[0], path[14] / path[7]]))
    other = "end" if stamped == "start" else "start"
    with pytest.raises(DataError, match=f"pass stamped='{stamped}'"):
        load(table, stamped=other, **options)


@pytest.mark.parametrize("stamped", ["start", "end"])
def test_bars_can_be_split_at_the_open(stamped: str) -> None:
    """Some brokers have a bar from 9:00 to 9:30, then one from 9:30 to 10:00."""
    clock = ["08:00", "09:00", "09:30", *(f"{hour:02d}:00" for hour in range(10, 19))]
    clock = clock[:-1] if stamped == "start" else clock[1:]
    path = walk(11, seed=4)
    table = bars(path, "2024-01-01").assign(time=[f"2024-01-02 {time}" for time in clock])
    options = {"calendar": "XNYS", "timezone": "America/New_York", "stamped": stamped}
    data = load(table, **options)
    assert data.quality.ok
    assert data.bars.index[0] == utc("2024-01-02 15:00")
    assert data.returns("1h").sum() == pytest.approx(np.log(path[9] / path[2]))


@pytest.mark.parametrize(("minute", "first", "last"), [("00", 15, 21), ("30", 14, 20)])
def test_a_bar_that_mixes_two_periods_is_left_out(minute: str, first: int, last: int) -> None:
    """With trades around the clock, a bar over the open or the close has prices of the night."""
    path = walk(24 * 2 + 18, seed=4)
    with pytest.warns(DataQualityWarning, match="crossing_bar"):
        data = load(bars(path, f"2024-01-02 00:{minute}"), calendar="XNYS")
    found = {issue.code: issue.sessions for issue in data.quality.issues}
    assert found == {
        "incomplete_session": ("2024-01-04",),
        "crossing_bar": ("2024-01-02", "2024-01-03"),
    }
    assert data.bars.groupby("session").size().tolist() == [6, 6]
    returns = data.returns("1h").loc["2024-01-02"]
    assert returns.sum() == pytest.approx(np.log(path[last] / path[first]))
    inside = 7 * 2 + 4  # the bars that share some time with a session
    assert f"{66 - inside} bars outside" in data.provenance.assumptions[0]


def test_a_bar_over_midnight_is_left_out_when_the_market_never_closes() -> None:
    with pytest.warns(DataQualityWarning, match="crossing_bar"):
        data = load(bars(walk(24, seed=4), "2024-01-01", "5h"))
    assert data.quality.issues[0].code == "crossing_bar"
    assert data.bars.groupby("session").size().tolist() == [4, 4, 4, 4, 4]


def test_a_closing_auction_does_not_look_like_the_wrong_side() -> None:
    """Many sources have one more bar at 16:00, so both sides are possible."""
    days = ["2024-01-02", "2024-01-03", "2024-01-04"]
    table = pd.concat([night(day, walk(14, seed)) for seed, day in enumerate(days)])
    for size in (14, 28, 42):
        for stamped in ("start", "end"):
            data = load(table.iloc[:size], calendar="XNYS", stamped=stamped)
            assert data.bars.groupby("session").size().tolist() == [13] * (size // 14)


def test_the_lunch_break_is_not_a_gap() -> None:
    clock = ["09:30", "10:00", "10:30", "11:00", "13:00", "13:30", "14:00", "14:30"]
    table = bars(walk(8), "2024-01-01").assign(time=[f"2024-01-02 {time}" for time in clock])
    assert load(table, calendar="XSHG", timezone="Asia/Shanghai").quality.ok


def test_a_session_can_start_the_day_before() -> None:
    """The Chicago futures session of a Wednesday opens on Tuesday evening."""
    with pytest.warns(DataQualityWarning) as caught:
        data = load(bars(walk(26), "2024-01-02 23:00"), calendar="CMES")
    assert "incomplete_session" in str(caught[0].message)
    assert data.quality.issues[0].sessions == ("2024-01-04",)
    assert data.bars["session"].tolist() == [pd.Timestamp("2024-01-03")] * 23


def test_a_bar_can_end_with_the_closed_hour() -> None:
    """The futures close for one hour a day, so the last bar of four hours covers three."""
    path = walk(12, seed=4)
    data = load(bars(path, "2024-01-02 23:00", "4h"), calendar="CMES")
    assert data.quality.ok
    assert data.bars.index[5] == utc("2024-01-03 22:00")
    total = data.returns("4h").groupby(level="session").sum()
    np.testing.assert_allclose(total, np.log([path[6] / path[0], path[12] / path[6]]))


def test_a_missing_bar_keeps_the_last_price() -> None:
    path = walk(48, seed=5)
    table = bars(path, "2024-01-01")
    with pytest.warns(DataQualityWarning, match="long_gap"):
        data = load(table.drop(index=[2, 3]))
    returns = data.returns("1h").to_numpy()
    assert returns[2] == returns[3] == 0
    assert returns[4] == pytest.approx(np.log(path[5] / path[2]))
    assert returns.sum() == pytest.approx(np.log(path[-1] / path[0]))


def test_a_late_first_bar_does_not_bring_the_night_in() -> None:
    first, second = walk(13, seed=1), 2 * walk(13, seed=2)
    table = pd.concat([night("2024-01-02", first), night("2024-01-03", second).iloc[1:]])
    with pytest.warns(DataQualityWarning, match="quiet_edge"):
        data = load(table, calendar="XNYS")
    returns = data.returns("30min").loc["2024-01-03"]
    assert returns.iloc[0] == 0
    assert returns.sum() == pytest.approx(np.log(second[-1] / second[1]))


def test_a_market_that_never_closes_has_no_night() -> None:
    """The first trade after midnight can be far from the last one before."""
    path = walk(72, seed=5)
    table = bars(path, "2024-01-01")
    table.loc[24, ["open", "low"]] = 0.9 * path[24]
    returns = load(table).returns("1h")
    np.testing.assert_allclose(returns, np.diff(np.log(path)), atol=1e-14)
    # Without the day before, only the first trade is known.
    with pytest.warns(DataQualityWarning, match="missing_session"):
        returns = load(table.drop(index=range(24, 48))).returns("1h")
    assert returns.loc["2024-01-03"].iloc[0] == pytest.approx(np.log(path[49] / path[48]))
    assert len(returns) == 48


def test_sessions_cut_by_the_file_are_left_out() -> None:
    table = bars(walk(24 * 3), "2024-01-01 05:00")
    table.loc[2, "close"] = np.nan
    with pytest.warns(DataQualityWarning, match="incomplete_session") as caught:
        data = load(table)
    assert caught[0].filename == __file__
    assert data.quality.codes == ("incomplete_session",)
    assert data.quality.issues[0].sessions == ("2024-01-01", "2024-01-04")
    assert list(data.bars["session"].unique()) == [
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-03"),
    ]


def test_a_bar_in_progress_is_left_out() -> None:
    table = bars(walk(48), "2024-01-01")
    with pytest.warns(DataQualityWarning, match="incomplete_session"):
        data = load(table, ingested_at=utc("2024-01-02 23:59"))
    assert set(data.bars["session"]) == {pd.Timestamp("2024-01-01")}


def test_problems_are_reported_by_session() -> None:
    table = bars(walk(24 * 11, seed=6), "2024-01-01")
    prices = ["open", "high", "low", "close"]
    table.loc[24 * 1 + 3, "high"] = table.loc[24 * 1 + 3, ["open", "close"]].min()
    table.loc[24 * 2 + 3, "low"] = table.loc[24 * 2 + 3, ["open", "close"]].max()
    table.loc[24 * 3 + 3, prices] = 0.0
    table.loc[24 * 4 + 3, prices] = -1.0
    table.loc[24 * 5 + 3, "close"] = np.nan
    table.loc[24 * 6 : 24 * 7 - 1, prices] = table["close"][24 * 6 - 1]
    table.loc[24 * 7 + 3 : 24 * 7 + 4, "volume"] = 0
    table.loc[24 * 8 + 3, "volume"] = -1
    table = table.drop(index=range(24 * 9, 24 * 10))
    with pytest.warns(DataQualityWarning):
        data = load(table)
    found = {issue.code: issue.sessions for issue in data.quality.issues}
    assert found == {
        "inconsistent_bar": ("2024-01-02", "2024-01-03"),
        "nonpositive_price": ("2024-01-04", "2024-01-05"),
        "missing_value": ("2024-01-06",),
        "flat_session": ("2024-01-07",),
        "long_gap": ("2024-01-08",),
        "negative_volume": ("2024-01-09",),
        "missing_session": ("2024-01-10",),
    }
    unknown = data.returns("1h").isna().groupby(level="session").sum()
    assert unknown[unknown > 0].tolist() == [2, 2]
    variance = realized_variance(data, step="1h")
    assert list(variance.index[variance.isna()].strftime("%d")) == ["04", "05"]
    assert list(variance.index[variance == 0].strftime("%d")) == ["07"]


def test_an_hour_without_trades_at_the_edges_is_a_gap() -> None:
    table = bars(walk(96 * 4, seed=7), "2024-01-01", "15min")
    table.loc[96 - 5 : 95, "volume"] = 0  # the last 75 minutes of the first day
    table.loc[96 * 2 : 96 * 2 + 4, "volume"] = 0  # the first 75 minutes of the third day
    table.loc[96 * 4 - 4 :, "volume"] = 0  # exactly the last hour of the fourth day
    with pytest.warns(DataQualityWarning):
        data = load(table)
    assert data.quality.codes == ("long_gap",)
    assert data.quality.issues[0].sessions == ("2024-01-01", "2024-01-03")


def test_a_market_that_closes_trades_at_its_open_and_at_its_close() -> None:
    days = [night(f"2024-01-{day:02}", walk(13, day)) for day in (2, 3, 4, 5)]
    table = pd.concat([days[0], days[1].iloc[1:], days[2].iloc[:-1], days[3]])
    with pytest.warns(DataQualityWarning, match="no trade in the first or the last 15 min"):
        data = load(table, calendar="XNYS")
    assert data.quality.codes == ("quiet_edge",)
    assert data.quality.issues[0].sessions == ("2024-01-03", "2024-01-04")


@pytest.mark.parametrize("stamped", ["start", "end"])
def test_sessions_with_longer_bars_are_left_out(stamped: str) -> None:
    """Read as a bar of one minute, an hourly bar would show its close 59 minutes too early."""
    minutes = bars(walk(4 * 1440, 1), "2024-01-01", "1min")
    hours = bars(walk(24), "2024-01-02")
    if stamped == "end":
        minutes["time"] += pd.Timedelta("1min")
        hours["time"] += pd.Timedelta("1h")
    # Bars of one minute that are rare are not long.
    rare = np.sort(np.random.default_rng(0).choice(1440, 300, replace=False)) + 2 * 1440
    table = pd.concat([minutes[:1440], hours, minutes.iloc[rare], minutes[3 * 1440 :]])
    with pytest.warns(DataQualityWarning, match="longer_bars"):
        data = load(table, stamped=stamped)
    assert data.width == pd.Timedelta("1min")
    assert data.quality.codes == ("longer_bars",)
    assert data.quality.issues[0].sessions == ("2024-01-02",)
    assert list(realized_variance(data).index.day) == [1, 3, 4]


@pytest.mark.parametrize(
    ("width", "stamped"),
    [("90min", "start"), ("2h", "start"), ("130min", "start"), ("65min", "end")],
)
def test_a_few_long_bars_are_enough_to_leave_a_session_out(width: str, stamped: str) -> None:
    """New York is open for 6.5 hours, so it only has four to six of these bars."""
    days = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    parts = [night(day, walk(78, seed), "5min") for seed, day in enumerate(days)]
    count = -(-pd.Timedelta("6.5h") // pd.Timedelta(width))
    parts[1] = night(days[1], walk(count, 9), width)
    # Four trades that are far from each other are not long bars.
    parts[2] = parts[2].iloc[[0, 20, 50, 77]]
    if stamped == "end":
        for part, length in zip(parts, ["5min", width, "5min", "5min"], strict=True):
            part["time"] += pd.Timedelta(length)
    with pytest.warns(DataQualityWarning, match="longer_bars"):
        data = load(pd.concat(parts), calendar="XNYS", stamped=stamped)
    issues = {issue.code: issue.sessions for issue in data.quality.issues}
    assert issues["longer_bars"] == ("2024-01-03",)
    assert data.bars["session"].nunique() == 3


@pytest.mark.parametrize(("actual", "declared"), [("start", "end"), ("end", "start")])
def test_the_wrong_side_of_the_bars_is_noticed(actual: str, declared: str) -> None:
    days = ["2024-01-02", "2024-01-03", "2024-01-04"]
    table = pd.concat([night(day, walk(13, seed)) for seed, day in enumerate(days)])
    if actual == "end":
        table["time"] += pd.Timedelta("30min")
    assert load(table, calendar="XNYS", stamped=actual).quality.ok
    with pytest.raises(DataError, match=f"pass stamped='{actual}'"):
        load(table, calendar="XNYS", stamped=declared)


def test_extended_hours_do_not_look_like_the_wrong_side() -> None:
    table = bars(walk(24 * 3 * 2, seed=8), "2024-01-02", "30min")
    for stamped in ("start", "end"):
        data = load(table, calendar="XNYS", stamped=stamped)
        assert data.bars.groupby("session").size().tolist() == [13, 13, 13]


def test_epoch_dates_need_the_right_unit() -> None:
    table = bars(walk(48), "2024-01-01")
    seconds = table.assign(time=table["time"].astype("datetime64[s, UTC]").astype("int64"))
    data = load(seconds, timestamp_unit="s")
    pd.testing.assert_frame_equal(data.bars, load(table).bars)
    with pytest.raises(TimestampError, match="look like 's'"):
        load(seconds, timestamp_unit="ms")
    with pytest.raises(DataError, match="timestamp_unit"):
        load(seconds)


def test_unusable_tables_are_refused() -> None:
    table = bars(walk(48), "2024-01-01")
    naive = table.assign(time=table["time"].dt.tz_localize(None))
    cases = [
        ({"frame": naive}, "no timezone, pass timezone"),
        ({"frame": pd.concat([table, table.iloc[[5]]])}, "two bars at 2024-01-01 05:00"),
        ({"frame": table.iloc[:1]}, "at least two bars"),
        ({"frame": table.iloc[:20]}, "no complete session"),
        ({"frame": table, "stamped": "middle"}, "stamped must be 'start' or 'end'"),
        ({"frame": table.drop(columns="open")}, "missing columns"),
        ({"frame": table, "timezone": "Europe/Paris"}, "already have a timezone"),
        ({"frame": table, "ingested_at": utc("2023-06-01")}, "fall outside 1800-01-01 to 2023"),
    ]
    for options, message in cases:
        with pytest.raises(DataError, match=re.escape(message)):
            load(**options)


def test_rows_can_come_in_any_order() -> None:
    table = bars(walk(48), "2024-01-01")
    shuffled = table.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(load(shuffled).bars, load(table).bars)


@pytest.mark.parametrize(
    ("step", "message"),
    [("30min", "shorter than the bars"), ("0h", "positive"), ("soon", "not a duration")],
)
def test_unusable_steps_are_refused(step: str, message: str) -> None:
    data = load(bars(walk(24), "2024-01-01"))
    with pytest.raises(DataError, match=message):
        realized_variance(data, step=step)


def test_daily_bars_keep_the_source() -> None:
    path = walk(72, seed=9)
    data = load(bars(path, "2024-01-01"), license_note="CC BY 4.0", source_sha256="abc")
    daily = data.daily()
    assert isinstance(daily, MarketData)
    np.testing.assert_allclose(daily.returns, np.log(path[48::24] / path[24:-1:24]), atol=1e-14)
    second = daily.bars.loc["2024-01-02"]
    assert second["high"] == path[24:49].max()
    assert second["low"] == path[24:49].min()
    assert (second["open"], second["close"], second["volume"]) == (path[24], path[48], 24)
    assert daily.provenance.license_note == "CC BY 4.0"
    assert daily.provenance.source_sha256 == "abc"
    assert daily.provenance.ingested_at == LATER
    assert "daily bars built from intraday bars" in daily.provenance.assumptions
    assert daily.returns.attrs["periods_per_year"] == 365


@pytest.mark.parametrize("kind", ["csv", "parquet"])
def test_files_keep_their_name_and_hash(tmp_path: Path, kind: str) -> None:
    table = bars(walk(48), "2024-01-01")
    file = tmp_path / f"btc.{kind}"
    if kind == "csv":
        table.to_csv(file, index=False)
    else:
        table.to_parquet(file)
    read = getattr(IntradayData, f"from_{kind}")
    data = read(file, calendar="24/7", stamped="start", ingested_at=LATER)
    pd.testing.assert_frame_equal(data.bars, load(table).bars)
    assert data.symbol == "BTC"
    assert data.provenance.source == kind
    assert dict(data.provenance.request) == {"file": file.name}
    assert data.provenance.source_sha256 == hashlib.sha256(file.read_bytes()).hexdigest()


def test_the_bars_cannot_be_changed_by_mistake() -> None:
    data = load(bars(walk(48), "2024-01-01"))
    table = data.bars
    table["close"] = 0.0
    assert (data.bars["close"] > 0).all()


def test_later_prices_never_change_a_past_variance() -> None:
    table = bars(walk(24 * 6, seed=10), "2024-01-01")
    changed = table.copy()
    changed.loc[24 * 4 :, ["open", "high", "low", "close"]] *= 1.7
    first, second = (realized_variance(load(frame), step="1h") for frame in (table, changed))
    pd.testing.assert_series_equal(first.iloc[:4], second.iloc[:4], check_exact=True)


def simulated(days: int, seed: int = 0) -> tuple[IntradayData, pd.Series]:
    """Hourly prices whose daily variance changes slowly, with the true variance of each day."""
    rng = np.random.default_rng(seed)
    level = np.empty(days)
    level[0] = 0.0
    for day in range(1, days):
        level[day] = 0.95 * level[day - 1] + 0.25 * rng.standard_normal()
    variance = 4e-4 * np.exp(level)
    shocks = rng.standard_normal((days, 24)) * np.sqrt(variance / 24)[:, None]
    path = 100 * np.exp(np.concatenate([[0.0], shocks.ravel().cumsum()]))
    data = load(bars(path, "2020-01-01"))
    return data, pd.Series(variance, index=pd.date_range("2020-01-01", periods=days))


def test_a_realized_variance_is_unbiased_and_precise() -> None:
    data, truth = simulated(1500)
    measured = realized_variance(data, step="1h")
    ratio = measured / truth
    assert ratio.mean() == pytest.approx(1, abs=0.03)
    assert ratio.std() == pytest.approx(np.sqrt(2 / 24), rel=0.1)
    squares = data.daily().returns ** 2 / truth.iloc[1:]
    assert squares.std() > 4 * ratio.std()


def test_har_on_a_realized_variance_beats_garch() -> None:
    data, truth = simulated(1500, seed=1)
    returns = data.daily().returns
    models = [GARCHModel(), HARModel(realized_variance(data, step="1h"))]
    forecasts = walk_forward(models, returns, expanding=False, refit_every=100)
    result = forecasts.evaluate(truth.rename("true variance"))
    assert result.scores().index[0] == "HAR(1,5,22) on realized variance (1 h)"
    assert result.diebold_mariano(*result.scores().index[:2]).p_value < 0.01
