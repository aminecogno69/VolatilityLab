import pandas as pd
import pytest
from tests.helpers import utc

from volatilitylab.core import DataError, TradingCalendar


def close(calendar: str, day: str) -> pd.Timestamp:
    return TradingCalendar(calendar).closes(pd.DatetimeIndex([day])).iloc[0]


def test_holiday_is_not_a_session() -> None:
    days = TradingCalendar("XNYS").sessions(pd.Timestamp("2024-07-03"), pd.Timestamp("2024-07-05"))
    assert list(days.strftime("%d")) == ["03", "05"]


def test_half_day_closes_early() -> None:
    assert close("XNYS", "2024-07-03") == utc("2024-07-03 17:00")
    assert close("XNYS", "2024-07-05") == utc("2024-07-05 20:00")


def test_close_follows_daylight_saving() -> None:
    assert close("XNYS", "2024-03-08") == utc("2024-03-08 21:00")
    assert close("XNYS", "2024-03-11") == utc("2024-03-11 20:00")


def test_continuous_market_has_every_day_and_closes_at_midnight() -> None:
    market = TradingCalendar("24/7")
    assert len(market.sessions(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31"))) == 366
    assert close("24/7", "2024-01-06") == utc("2024-01-07")
    assert market.periods_per_year == 365


def test_closed_day_gets_the_end_of_the_local_day() -> None:
    assert close("XNYS", "2024-07-04") == utc("2024-07-05 04:00")


def test_the_lunch_break_has_a_length() -> None:
    day = pd.DatetimeIndex(["2024-01-02"])
    lengths = {name: TradingCalendar(name).breaks(day).iloc[0] for name in ("XSHG", "XNYS")}
    assert lengths == {"XSHG": pd.Timedelta("90min"), "XNYS": pd.Timedelta(0)}


def test_old_sessions_are_known() -> None:
    days = TradingCalendar("XNYS").sessions(pd.Timestamp("1987-10-16"), pd.Timestamp("1987-10-20"))
    assert len(days) == 3


@pytest.mark.parametrize(
    ("name", "first"), [("XTKS", 1997), ("XBOM", 1997), ("XSAU", 2021), ("AIXK", 2017)]
)
def test_a_market_known_from_a_later_year_has_no_session_before(name: str, first: int) -> None:
    calendar = TradingCalendar(name)
    sessions = calendar.sessions(pd.Timestamp("1990-01-01"), pd.Timestamp("2022-12-31"))
    assert sessions[0].year == first
    assert calendar.sessions(pd.Timestamp("1990-01-01"), pd.Timestamp("1990-12-31")).empty


def test_unknown_calendar() -> None:
    with pytest.raises(DataError, match="unknown calendar"):
        TradingCalendar("NOPE")
