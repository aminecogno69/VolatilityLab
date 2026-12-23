import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.helpers import utc

from volatilitylab import IntradayData, MarketData
from volatilitylab.core import TimestampError, TradingCalendar
from volatilitylab.core.timestamps import parse_epoch
from volatilitylab.volatility import EWMA, HistoricalVolatility

SECONDS = st.integers(int(utc("1990-01-01").timestamp()), int(utc("2026-01-01").timestamp()))
UNITS = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}


def series(seed: int, size: int = 80) -> pd.Series:
    values = np.random.default_rng(seed).normal(scale=0.01, size=size)
    return pd.Series(values, index=pd.date_range("2020-01-01", periods=size))


@given(seed=st.integers(0, 10**6), factor=st.floats(1e-3, 1e3), sign=st.sampled_from([-1, 1]))
@pytest.mark.parametrize("model", [HistoricalVolatility(), EWMA()], ids=str)
def test_volatility_scales_with_returns(model, seed: int, factor: float, sign: int) -> None:
    returns = series(seed)
    base = model.fit(returns).forecast(1).annualized_vol(252)
    scaled = model.fit(returns * factor * sign).forecast(1).annualized_vol(252)
    assert scaled == pytest.approx(factor * base, rel=1e-9)


@given(seconds=SECONDS, actual=st.sampled_from(list(UNITS)), declared=st.sampled_from(list(UNITS)))
def test_only_the_right_epoch_unit_is_accepted(seconds: int, actual: str, declared: str) -> None:
    values = pd.Series([seconds * UNITS[actual]])
    if actual == declared:
        assert parse_epoch(values, declared).iloc[0].timestamp() == seconds
    else:
        with pytest.raises(TimestampError):
            parse_epoch(values, declared)


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 10**6), cut=st.integers(25, 55))
def test_the_future_never_changes_the_past(seed: int, cut: int) -> None:
    """Rewriting every bar and adding a split after a date changes nothing before it."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", periods=60)
    close = 100 * np.exp(np.cumsum(rng.normal(scale=0.01, size=60)))
    altered = close.copy()
    altered[cut:] *= np.exp(rng.normal(scale=0.01, size=60 - cut)) / 2
    splits = np.zeros(60)
    splits[cut] = 2.0

    def known(prices: np.ndarray, split: np.ndarray) -> MarketData:
        columns = dict.fromkeys(("open", "high", "low", "close"), prices)
        frame = pd.DataFrame({"date": days, **columns, "split": split})
        data = MarketData.from_frame(
            frame, symbol="X", calendar="24/7", stamped="start", ingested_at=utc("2024-06-01")
        )
        return data.as_of(days[cut].tz_localize("UTC"))

    before, after = known(close, np.zeros(60)), known(altered, splits)
    assert before.bars.index.max() < days[cut]
    pd.testing.assert_series_equal(before.returns, after.returns, check_exact=True)
    pd.testing.assert_series_equal(before.adjusted_close, after.adjusted_close, check_exact=True)
    first = EWMA().fit(before.returns).forecast(1)
    second = EWMA().fit(after.returns).forecast(1)
    assert first.variance.iloc[0] == second.variance.iloc[0]


def slow_returns(
    table: pd.DataFrame, calendar: str, width: pd.Timedelta, step: pd.Timedelta
) -> dict[tuple[pd.Timestamp, pd.Timestamp], float]:
    """Intraday returns, one session, one step and one bar at a time."""
    market = TradingCalendar(calendar)
    first, last = table["time"].iloc[0], table["time"].iloc[-1] + width
    returns, price, previous_close = {}, math.nan, None
    for session in market.sessions(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-10")):
        day = pd.DatetimeIndex([session])
        opening, closing = market.opens(day).iloc[0], market.closes(day).iloc[0]
        bars = [
            bar for bar in table.itertuples() if bar.time >= opening and bar.time + width <= closing
        ]
        if opening < first or closing > last or not bars:
            continue
        if previous_close != opening:
            price = bars[0].open
        time = opening
        while time < closing:
            time = min(time + step, closing)
            latest = [bar.close for bar in bars if bar.time + width <= time][-1:] or [price]
            returns[session, time] = math.log(latest[0] / price)
            price = latest[0]
        previous_close = closing
    return returns


@pytest.mark.filterwarnings("ignore::volatilitylab.core.errors.DataQualityWarning")
@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(0, 10**6),
    calendar=st.sampled_from(["24/7", "XNYS", "CMES", "XTKS"]),
    width=st.sampled_from(["10min", "15min", "30min"]),
    step=st.sampled_from(["30min", "45min", "1h", "100min", "1D"]),
    stamped=st.sampled_from(["start", "end"]),
)
def test_intraday_returns_match_a_slow_calculation(
    seed: int, calendar: str, width: str, step: str, stamped: str
) -> None:
    """Prices around the clock, with one bar in five missing."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2024-01-02 04:00", "2024-01-05 23:00", freq=width, tz="UTC")
    path = 100 * np.exp(np.cumsum(rng.normal(scale=0.01, size=(len(times), 2)).ravel()))
    opens, closes = path[::2], path[1::2]
    table = pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": np.maximum(opens, closes),
            "low": np.minimum(opens, closes),
            "close": closes,
        }
    )[rng.random(len(times)) > 0.2]
    length = pd.Timedelta(width)
    dated = table if stamped == "start" else table.assign(time=table["time"] + length)
    data = IntradayData.from_frame(dated, symbol="X", calendar=calendar, stamped=stamped)
    expected = slow_returns(table, calendar, length, pd.Timedelta(step))
    found = data.returns(step).to_dict()
    assert found.keys() == expected.keys()
    assert found == pytest.approx(expected, abs=1e-12)
