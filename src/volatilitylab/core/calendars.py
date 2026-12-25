"""Trading calendars: which sessions exist, and when each one closes."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from volatilitylab.core.errors import DataError

CONTINUOUS = "24/7"


@lru_cache(maxsize=32)
def _load(name: str, start_year: int) -> Any:
    try:
        return xcals.get_calendar(name, start=f"{start_year}-01-01")
    except xcals.errors.InvalidCalendarName as error:
        raise DataError(
            f"unknown calendar {name!r}, use a code such as 'XNYS' or {CONTINUOUS!r}"
        ) from error
    except ValueError:  # the sessions of some markets are only known from a later date
        return xcals.get_calendar(name, start=xcals.get_calendar(name).bound_min())


@dataclass(frozen=True, slots=True)
class TradingCalendar:
    """Sessions of one market, named by its ISO 10383 code or ``24/7``.

    A session is identified by a naive midnight timestamp, as in pandas. The sessions of some
    markets are only known from a year on, such as 1997 for Tokyo: before, there are none.
    """

    name: str

    def __post_init__(self) -> None:
        _load(self.name, 2000)

    @property
    def periods_per_year(self) -> int:
        """365 for a market that never closes, 252 for an exchange."""
        return 365 if self.name == CONTINUOUS else 252

    @property
    def timezone(self) -> str:
        """Local timezone of the market."""
        return str(_load(self.name, 2000).tz)

    def sessions(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
        """Every session from ``start`` to ``end``, both included."""
        calendar = _load(self.name, start.year)
        first = max(start, calendar.first_session)
        last = min(end, calendar.last_session)
        if first > last:
            return pd.DatetimeIndex([], dtype="datetime64[ns]")
        found = calendar.sessions[(calendar.sessions >= first) & (calendar.sessions <= last)]
        return pd.DatetimeIndex(found).as_unit("ns")

    def opens(self, sessions: pd.DatetimeIndex) -> pd.Series:
        """UTC opening time of each session, or midnight local time if it is not one."""
        return self._times(sessions, "opens", fallback_days=0)

    def closes(self, sessions: pd.DatetimeIndex) -> pd.Series:
        """UTC closing time of each session, early closes included.

        A date that is not a session gets the end of that local day, so its bar is
        never considered known too early.
        """
        return self._times(sessions, "closes", fallback_days=1)

    def breaks(self, sessions: pd.DatetimeIndex) -> pd.Series:
        """Length of the lunch break of each session, zero when there is none."""
        index = pd.DatetimeIndex(sessions)
        if index.empty:
            return pd.Series([], index=index, dtype="timedelta64[ns]")
        calendar = _load(self.name, index.min().year)
        lengths = (calendar.break_ends - calendar.break_starts).reindex(index)
        filled: pd.Series = lengths.fillna(pd.Timedelta(0)).astype("timedelta64[ns]")
        return filled

    def _times(self, sessions: pd.DatetimeIndex, column: str, fallback_days: int) -> pd.Series:
        index = pd.DatetimeIndex(sessions)
        if index.empty:
            return pd.Series([], index=index, dtype="datetime64[ns, UTC]")
        calendar = _load(self.name, index.min().year)
        times = getattr(calendar, column).reindex(index).astype("datetime64[ns, UTC]")
        local_days = (index + pd.Timedelta(days=fallback_days)).tz_localize(
            self.timezone,
            nonexistent="shift_forward",
            ambiguous=np.zeros(len(index), dtype=bool),
        )
        fallback = pd.Series(local_days.tz_convert("UTC"), index=index)
        filled: pd.Series = times.fillna(fallback).astype("datetime64[ns, UTC]")
        return filled
