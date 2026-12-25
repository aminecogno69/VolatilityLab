"""Intraday bars, cut into the sessions of a market."""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from volatilitylab.core.calendars import TradingCalendar
from volatilitylab.core.callers import caller_level
from volatilitylab.core.errors import DataError, DataQualityWarning
from volatilitylab.core.timestamps import (
    check_range,
    duration_text,
    ensure_duration,
    ensure_utc,
    parse_epoch,
    utc_now,
)
from volatilitylab.market_data.data import MarketData
from volatilitylab.market_data.provenance import Provenance
from volatilitylab.market_data.quality import PRICES, QualityReport, issue
from volatilitylab.market_data.tables import (
    VALUES,
    Side,
    check_side,
    nanoseconds,
    numbers,
    parsed_dates,
    renamed,
)

Integers = npt.NDArray[np.int64]
Booleans = npt.NDArray[np.bool_]

LONG_GAP = pd.Timedelta(hours=1)
QUIET_EDGE = pd.Timedelta(minutes=15)
FEWEST_GAPS = 5  # to tell long bars from bars that are rare
ONE_DAY = pd.Timedelta(days=1)
NEVER = np.iinfo(np.int64).max


@dataclass(frozen=True, eq=False)
class IntradayData:
    """Bars shorter than a session, for one instrument.

    Only the sessions that the source covers from the open to the close are kept, because half
    a session would look calm.
    """

    symbol: str
    calendar: TradingCalendar
    width: pd.Timedelta
    provenance: Provenance
    quality: QualityReport
    _bars: pd.DataFrame = field(repr=False)
    _hours: pd.DataFrame = field(repr=False)

    # Constructors

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        calendar: str,
        stamped: Side,
        symbol: str | None = None,
        timestamp_unit: str | None = None,
        timezone: str | None = None,
        columns: Mapping[str, str] | None = None,
        license_note: str = "not declared",
        ingested_at: pd.Timestamp | None = None,
    ) -> IntradayData:
        """Read intraday bars from a CSV file. See :meth:`from_frame` for the options."""
        file = Path(path)
        return cls.from_frame(
            pd.read_csv(file),
            symbol=symbol or file.stem.upper(),
            calendar=calendar,
            stamped=stamped,
            timestamp_unit=timestamp_unit,
            timezone=timezone,
            columns=columns,
            license_note=license_note,
            ingested_at=ingested_at,
            source="csv",
            request={"file": file.name},
            source_sha256=_sha256(file),
        )

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        *,
        calendar: str,
        stamped: Side,
        symbol: str | None = None,
        timestamp_unit: str | None = None,
        timezone: str | None = None,
        columns: Mapping[str, str] | None = None,
        license_note: str = "not declared",
        ingested_at: pd.Timestamp | None = None,
    ) -> IntradayData:
        """Read intraday bars from a Parquet file. See :meth:`from_frame` for the options."""
        file = Path(path)
        frame = pd.read_parquet(file)
        if not isinstance(frame.index, pd.RangeIndex):
            frame = frame.reset_index()
        return cls.from_frame(
            frame,
            symbol=symbol or file.stem.upper(),
            calendar=calendar,
            stamped=stamped,
            timestamp_unit=timestamp_unit,
            timezone=timezone,
            columns=columns,
            license_note=license_note,
            ingested_at=ingested_at,
            source="parquet",
            request={"file": file.name},
            source_sha256=_sha256(file),
        )

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        *,
        symbol: str,
        calendar: str,
        stamped: Side,
        timestamp_unit: str | None = None,
        timezone: str | None = None,
        columns: Mapping[str, str] | None = None,
        license_note: str = "not declared",
        ingested_at: pd.Timestamp | None = None,
        source: str = "frame",
        request: Mapping[str, str] | None = None,
        source_sha256: str | None = None,
        assumptions: tuple[str, ...] = (),
    ) -> IntradayData:
        """Build intraday data from a table of bars.

        All bars must have the same length, which is read from the most common gap between two
        rows. Bars outside the sessions of the calendar are left out, and counted in the
        provenance.

        Args:
            frame: One row per bar with a date column, ``open``, ``high``, ``low``, ``close``,
                and optionally ``volume``. Column names are case-insensitive.
            symbol: Name of the instrument.
            calendar: Exchange code such as ``XNYS``, or ``24/7``.
            stamped: ``start`` if each date is the time its bar opens, ``end`` if it is the
                time its bar closes. The wrong one shows prices before they were known.
            timestamp_unit: ``s``, ``ms``, ``us`` or ``ns``. Required for epoch numbers.
            timezone: Timezone of dates without an offset.
            columns: Names to replace, as ``{"name in the table": "expected name"}``.
            license_note: Terms that apply to the data.
            ingested_at: Time of the import. Defaults to now.
            source: Kind of source, stored in the provenance.
            request: Parameters of the request, stored in the provenance.
            source_sha256: Hash of the original file, stored in the provenance.
            assumptions: Assumptions already made by a connector.

        Raises:
            DataError: The table is malformed, or its dates are ambiguous.
            TimestampError: A date is missing or outside the plausible range.
        """
        check_side(stamped)
        now = utc_now() if ingested_at is None else ensure_utc(ingested_at, "ingested_at")
        market = TradingCalendar(calendar)
        table = renamed(frame, columns)
        stamps = _stamps(table["date"], timestamp_unit, timezone, now)
        bars = numbers(table)[VALUES]
        if (np.diff(stamps) < 0).any():
            order = np.argsort(stamps, kind="stable")
            stamps, bars = stamps[order], bars.iloc[order]
        width = _width(stamps)
        hours = _hours(market, stamps[0] - width.value, stamps[-1] + width.value)
        places = _placed(stamps, width.value, stamped, hours)
        other: Side = "end" if stamped == "start" else "start"
        # On the wrong side, every bar moves by its own length and one falls out of each session.
        if places.nights > len(hours) / 2 + _placed(stamps, width.value, other, hours).nights:
            raise DataError(
                f"bars fall outside most sessions when each date is the {stamped} of a bar, "
                f"and not when it is the {other}: pass stamped='{other}'"
            )

        session, inside = places.session, places.inside
        finished = places.ends <= now.value
        opens, closes = nanoseconds(hours["open"]), nanoseconds(hours["close"])
        covered = (opens >= places.starts[0]) & (closes <= places.ends[finished].max(initial=0))
        priced = bars[PRICES].notna().all(axis=1).to_numpy()
        longer = covered & _longer(places, stamps, width.value, closes - opens)
        covered &= ~longer
        kept = inside & covered[session] & priced
        if not kept.any():
            raise DataError(
                "no complete session to import, check the calendar, the dates and 'stamped'"
            )
        known = np.isin(np.arange(len(hours)), session[kept])
        found = {
            ("incomplete_session", "left out, the source starts or stops during the session"): (
                session[inside & ~(covered | longer)[session]]
            ),
            ("longer_bars", "left out, its bars last longer than the others"): (
                np.flatnonzero(longer)
            ),
            ("missing_session", "the market was open but there is no bar"): (
                np.flatnonzero(covered & ~known)
            ),
            ("crossing_bar", "left out, a bar spans the open or the close"): (
                session[places.crossing & covered[session]]
            ),
            ("missing_value", "left out, a bar has no price"): (
                session[inside & covered[session] & ~priced]
            ),
        }
        bars = bars[kept].set_axis(pd.DatetimeIndex(places.ends[kept], tz="UTC", name="time"))
        bars.insert(0, "session", hours.index[session[kept]])
        found |= _problems(bars, places, kept, hours, market)
        issues = tuple(
            issue(code, text, hours.index[np.unique(ranks)])
            for (code, text), ranks in found.items()
            if len(ranks)
        )
        outside = len(stamps) - int((inside | places.crossing).sum())
        if outside:
            assumptions += (f"{outside} bars outside the sessions of {calendar} left out",)
        assumptions += (f"each date is the {stamped} of a bar of {duration_text(width)}",)

        data = cls(
            symbol=symbol,
            calendar=market,
            width=width,
            provenance=Provenance(
                source=source,
                request=tuple(sorted((request or {}).items())),
                ingested_at=now,
                license_note=license_note,
                source_sha256=source_sha256,
                assumptions=assumptions,
            ),
            quality=QualityReport(len(bars), issues),
            _bars=bars,
            _hours=hours[known],
        )
        if not data.quality.ok:
            warnings.warn(
                f"{symbol}: {data.quality}", DataQualityWarning, stacklevel=caller_level()
            )
        return data

    # Views

    @property
    def bars(self) -> pd.DataFrame:
        """Bars of the complete sessions, indexed by the time they end."""
        return self._bars.copy(deep=False)

    def returns(self, step: str | timedelta | pd.Timedelta = "5min") -> pd.Series:
        """Log returns over each ``step`` of each session, indexed by session and time.

        The price at a time is the close of the last bar that ended by then, never a later one.
        A session starts at the open of its first bar, so the night is left out. When the market
        did not close before the session, it starts at the last price instead.
        """
        length = ensure_duration(step, "step")
        if length < self.width:
            raise DataError(
                f"a step of {duration_text(length)} is shorter than the bars, "
                f"which last {duration_text(self.width)}"
            )
        opens, closes = nanoseconds(self._hours["open"]), nanoseconds(self._hours["close"])
        counts = -((opens - closes) // length.value)
        session = np.repeat(np.arange(len(opens)), counts)
        firsts = np.cumsum(counts) - counts
        rank = np.arange(counts.sum()) - firsts[session]
        times = np.minimum(opens[session] + (rank + 1) * length.value, closes[session])

        ends = nanoseconds(self._bars.index)
        first_bar = np.searchsorted(ends, opens, side="right")
        last_bar = np.searchsorted(ends, times, side="right") - 1
        first, close = (self._bars[name].to_numpy() for name in ("open", "close"))
        follows = np.append(False, opens[1:] == closes[:-1])
        start = np.where(follows, close[first_bar - 1], first[first_bar])
        price = np.where(last_bar >= first_bar[session], close[last_bar], start[session])
        previous = np.concatenate([[np.nan], price[:-1]])
        previous[firsts] = start
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.log(np.where(price > 0, price, np.nan) / previous)
        index = pd.MultiIndex.from_arrays(
            [self._hours.index[session], pd.DatetimeIndex(times, tz="UTC")],
            names=["session", "time"],
        )
        return pd.Series(np.where(previous > 0, values, np.nan), index=index, name="returns")

    def daily(self) -> MarketData:
        """One bar per session. It knows no split and no dividend, so stocks need daily data."""
        table = self._bars.groupby("session").agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
        )
        table["volume"] = self._bars.groupby("session")["volume"].sum(min_count=1)
        return MarketData.from_frame(
            table.reset_index(),
            symbol=self.symbol,
            calendar=self.calendar.name,
            stamped="start",
            license_note=self.provenance.license_note,
            ingested_at=self.provenance.ingested_at,
            source=self.provenance.source,
            request=dict(self.provenance.request),
            source_sha256=self.provenance.source_sha256,
            assumptions=(*self.provenance.assumptions, "daily bars built from intraday bars"),
        )


def _sha256(file: Path) -> str:
    with file.open("rb") as content:
        return hashlib.file_digest(content, "sha256").hexdigest()


def _stamps(
    dates: pd.Series, unit: str | None, timezone: str | None, now: pd.Timestamp
) -> Integers:
    """Turn a date column into UTC nanoseconds."""
    latest = now + ONE_DAY
    if pd.api.types.is_numeric_dtype(dates.dtype):
        if unit is None:
            raise DataError("numeric dates need timestamp_unit='s', 'ms', 'us' or 'ns'")
        return nanoseconds(parse_epoch(dates, unit, latest=latest))
    if unit is not None:
        raise DataError("timestamp_unit only applies to numeric dates")
    stamps = parsed_dates(dates)
    if stamps.dt.tz is None:
        if timezone is None:
            raise DataError("dates have no timezone, pass timezone='...'")
        try:
            stamps = stamps.dt.tz_localize(timezone)
        except ValueError as error:
            raise DataError(f"a date is ambiguous in {timezone}, use UTC: {error}") from error
    elif timezone is not None:
        raise DataError("dates already have a timezone, leave timezone out")
    stamps = stamps.dt.tz_convert("UTC")
    check_range(stamps, latest=latest)
    return nanoseconds(stamps)


def _width(stamps: Integers) -> pd.Timedelta:
    """Length of a bar: the most common gap between two rows."""
    if len(stamps) < 2:
        raise DataError("at least two bars are needed")
    gaps, counts = np.unique(np.diff(stamps), return_counts=True)
    if gaps[0] == 0:
        time = pd.Timestamp(stamps[np.diff(stamps).argmin()], tz="UTC")
        raise DataError(f"two bars at {time:%Y-%m-%d %H:%M:%S}")
    width: pd.Timedelta = pd.Timedelta(gaps[counts.argmax()], unit="ns")
    return width


def _hours(calendar: TradingCalendar, first: int, last: int) -> pd.DataFrame:
    """Open and close of each session that shares some time with the source."""
    days = [
        pd.Timestamp(moment, tz="UTC").tz_convert(calendar.timezone).tz_localize(None).normalize()
        for moment in (first, last)
    ]
    # The futures session of a Wednesday opens on Tuesday evening.
    sessions = calendar.sessions(days[0], days[1] + ONE_DAY)
    hours = pd.DataFrame({"open": calendar.opens(sessions), "close": calendar.closes(sessions)})
    shared = (nanoseconds(hours["open"]) < last) & (nanoseconds(hours["close"]) > first)
    if not shared.any():
        raise DataError(f"no session of {calendar.name} between the first and the last bar")
    selected: pd.DataFrame = hours[shared]
    return selected


@dataclass(frozen=True)
class _Places:
    """Session of each bar, by its rank in the calendar, and the part of the bar inside it."""

    session: Integers
    starts: Integers
    ends: Integers
    inside: Booleans
    crossing: Booleans
    nights: int
    """Closed periods in which the source has bars of its own."""


def _placed(stamps: Integers, width: int, side: Side, hours: pd.DataFrame) -> _Places:
    """Find the session of each bar, for dates on one side of the bars.

    A bar that spans the open or the close is cut there when the source has nothing else in the
    closed period. So the last hourly bar of New York, from 15:30, ends at 16:00. When the source
    has bars of the closed period, or when the market never closes, such a bar mixes the prices
    of two periods and cannot be used. At the two ends of the source, which show no closed period,
    it is left out as soon as the source has bars of another one.
    """
    # A bar can be shorter than the others, so it stops at its neighbour.
    if side == "start":
        starts, ends = stamps, np.minimum(stamps + width, np.append(stamps[1:], NEVER))
    else:
        starts, ends = np.maximum(stamps - width, np.append(0, stamps[:-1])), stamps
    opens = np.append(nanoseconds(hours["open"]), NEVER)
    closes = np.append(nanoseconds(hours["close"]), NEVER)
    session = np.searchsorted(closes, starts, side="right")
    touching = ends > opens[session]
    busy = np.bincount(session[~touching], minlength=len(opens)) > 0

    # Nothing shows what the source would have before its first bar and after its last one.
    mixing = busy.copy()
    mixing[[0, -1]] |= busy.any()

    spans = np.flatnonzero(touching & ((starts < opens[session]) | (ends > closes[session])))
    rank, begin, finish = session[spans], starts[spans], ends[spans]
    mixed = ((begin < opens[rank]) & mixing[rank]) | (
        (finish > closes[rank]) & (mixing[rank + 1] | (finish > opens[rank + 1]))
    )
    crossing = np.zeros(len(stamps), dtype=np.bool_)
    crossing[spans[mixed]] = True
    inside = touching & ~crossing
    return _Places(
        session=np.minimum(session, len(hours) - 1),
        starts=np.where(inside, np.maximum(starts, opens[session]), starts),
        ends=np.where(inside, np.minimum(ends, closes[session]), ends),
        inside=inside,
        crossing=crossing,
        nights=int(busy.sum()),
    )


def _longer(places: _Places, stamps: Integers, width: int, lengths: Integers) -> Booleans:
    """Sessions whose bars last longer than ``width``: longer steps separate all of them.

    Bars that are rare are also far from each other, but they do not follow a longer step. With
    only a few bars, the steps must also cover the whole session, whose ``lengths`` are given.
    """
    session, inside = places.session, places.inside
    follows = inside[1:] & inside[:-1] & (session[1:] == session[:-1])
    ranks, gaps = session[1:][follows], np.diff(stamps)[follows]
    found = np.zeros(len(lengths), dtype=np.bool_)
    if len(ranks):
        firsts = np.flatnonzero(np.append(True, ranks[1:] != ranks[:-1]))
        numbers_of_gaps = np.diff(np.append(firsts, len(ranks)))
        steps = np.gcd.reduceat(gaps, firsts)
        covering = (numbers_of_gaps > 1) & ((numbers_of_gaps + 1) * steps >= lengths[ranks[firsts]])
        found[ranks[firsts]] = ((numbers_of_gaps >= FEWEST_GAPS) | covering) & (steps > width)
    return found


def _problems(
    bars: pd.DataFrame,
    places: _Places,
    kept: Booleans,
    hours: pd.DataFrame,
    calendar: TradingCalendar,
) -> dict[tuple[str, str], Integers]:
    """Sessions that need attention among the bars that are kept, for each kind of problem."""
    session, starts, ends = places.session[kept], places.starts[kept], places.ends[kept]
    prices = bars[PRICES].to_numpy()
    top, bottom = prices.max(axis=1), prices.min(axis=1)
    high, low, volume = (bars[name].to_numpy() for name in ("high", "low", "volume"))
    highest, lowest = np.full(len(hours), -np.inf), np.full(len(hours), np.inf)
    np.maximum.at(highest, session, top)
    np.minimum.at(lowest, session, bottom)

    # Longest time without a trade in each session. A bar without volume repeats a past price.
    opens, closes = nanoseconds(hours["open"]), nanoseconds(hours["close"])
    longest = np.where(np.isin(np.arange(len(hours)), session), closes - opens, 0)
    edge = np.zeros_like(longest)
    traded = ~(volume == 0)
    if traded.any():
        rank, begin, finish = session[traded], starts[traded], ends[traded]
        first = np.append(True, rank[1:] != rank[:-1])
        last = np.append(first[1:], True)
        longest[rank[first]] = (closes[rank] - finish)[last]
        since = np.where(first, opens[rank], np.append(0, finish[:-1]))
        if not (opens[1:] == closes[:-1]).any():  # otherwise, the last price is still known
            edge[rank[first]] = np.maximum(longest[rank[first]], (begin - since)[first])
            edge[places.session[places.crossing]] = 0  # the bars left out explain them
        np.maximum.at(longest, rank, begin - since)
    normal = pd.Timedelta(LONG_GAP) + calendar.breaks(pd.DatetimeIndex(hours.index))
    silent = longest > normal.to_numpy("timedelta64[ns]").astype(np.int64)

    return {
        ("nonpositive_price", "a price is zero or negative"): session[bottom <= 0],
        ("inconsistent_bar", "high or low does not contain the other prices"): session[
            (high < top) | (low > bottom)
        ],
        ("negative_volume", "volume is negative"): session[volume < 0],
        ("long_gap", f"no trade for more than {duration_text(LONG_GAP)}"): np.flatnonzero(silent),
        ("quiet_edge", f"no trade in the first or the last {duration_text(QUIET_EDGE)}"): (
            np.flatnonzero(~silent & (edge > QUIET_EDGE.value))
        ),
        ("flat_session", "the price never moved"): np.flatnonzero(highest == lowest),
    }
