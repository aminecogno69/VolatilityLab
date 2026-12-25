"""Daily market data that knows when each value became available."""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from volatilitylab.core.calendars import TradingCalendar
from volatilitylab.core.callers import caller_level
from volatilitylab.core.errors import AssumptionWarning, DataError, DataQualityWarning
from volatilitylab.core.forecasts import PERIODS_PER_YEAR
from volatilitylab.core.timestamps import (
    TimeLike,
    check_range,
    ensure_utc,
    parse_epoch,
    utc_now,
)
from volatilitylab.market_data.provenance import Provenance
from volatilitylab.market_data.quality import QualityIssue, QualityReport, check_bars, issue
from volatilitylab.market_data.tables import (
    VALUES,
    Side,
    check_side,
    names_days,
    nanoseconds,
    numbers,
    parsed_dates,
    renamed,
)

BAR_COLUMNS = [
    "session",
    "event_time",
    "published_at",
    "available_at",
    "ingested_at",
    "availability",
    *VALUES,
]
ACTION_COLUMNS = ["session", "kind", "value", "available_at"]
DEFAULT_DELAY = pd.Timedelta(hours=1)


@dataclass(frozen=True, eq=False)
class MarketData:
    """Daily bars, splits and dividends of one instrument.

    Prices are kept as traded. Corrections are added as new rows, so :meth:`as_of` can
    rebuild what was known at any date.
    """

    symbol: str
    calendar: TradingCalendar
    provenance: Provenance
    quality: QualityReport
    _bars: pd.DataFrame = field(repr=False)
    _actions: pd.DataFrame = field(repr=False)

    # Constructors

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        symbol: str | None = None,
        calendar: str | None = None,
        timestamp_unit: str | None = None,
        timezone: str | None = None,
        stamped: Side | None = None,
        columns: Mapping[str, str] | None = None,
        availability_delay: pd.Timedelta = DEFAULT_DELAY,
        license_note: str = "not declared",
        ingested_at: pd.Timestamp | None = None,
    ) -> MarketData:
        """Read daily bars from a CSV file. See :meth:`from_frame` for the options."""
        file = Path(path)
        content = file.read_bytes()
        return cls.from_frame(
            pd.read_csv(file),
            symbol=symbol or file.stem.upper(),
            calendar=calendar,
            timestamp_unit=timestamp_unit,
            timezone=timezone,
            stamped=stamped,
            columns=columns,
            availability_delay=availability_delay,
            license_note=license_note,
            ingested_at=ingested_at,
            source="csv",
            request={"file": file.name},
            source_sha256=hashlib.sha256(content).hexdigest(),
        )

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        *,
        symbol: str | None = None,
        calendar: str | None = None,
        timestamp_unit: str | None = None,
        timezone: str | None = None,
        stamped: Side | None = None,
        columns: Mapping[str, str] | None = None,
        availability_delay: pd.Timedelta = DEFAULT_DELAY,
        license_note: str = "not declared",
        ingested_at: pd.Timestamp | None = None,
    ) -> MarketData:
        """Read daily bars from a Parquet file. See :meth:`from_frame` for the options."""
        file = Path(path)
        frame = pd.read_parquet(file)
        if not isinstance(frame.index, pd.RangeIndex):
            frame = frame.reset_index()
        return cls.from_frame(
            frame,
            symbol=symbol or file.stem.upper(),
            calendar=calendar,
            timestamp_unit=timestamp_unit,
            timezone=timezone,
            stamped=stamped,
            columns=columns,
            availability_delay=availability_delay,
            license_note=license_note,
            ingested_at=ingested_at,
            source="parquet",
            request={"file": file.name},
            source_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        )

    @classmethod
    def from_yahoo(
        cls,
        symbol: str,
        *,
        start: str,
        end: str | None = None,
        calendar: str | None = None,
        availability_delay: pd.Timedelta = DEFAULT_DELAY,
    ) -> MarketData:
        """Download daily bars from Yahoo Finance (extra ``yahoo``, personal use only)."""
        from volatilitylab.market_data import yahoo

        download = yahoo.download(symbol, start=start, end=end)
        return cls.from_frame(
            download.frame,
            symbol=symbol,
            calendar=calendar,
            stamped="start",  # Yahoo dates a daily bar by the midnight that starts its day
            availability_delay=availability_delay,
            license_note=yahoo.LICENSE_NOTE,
            source="yahoo",
            request={"symbol": symbol, "start": start, "end": end or "latest"},
            assumptions=download.assumptions,
        )

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        *,
        symbol: str,
        calendar: str | None = None,
        timestamp_unit: str | None = None,
        timezone: str | None = None,
        stamped: Side | None = None,
        columns: Mapping[str, str] | None = None,
        availability_delay: pd.Timedelta = DEFAULT_DELAY,
        license_note: str = "not declared",
        ingested_at: pd.Timestamp | None = None,
        source: str = "frame",
        request: Mapping[str, str] | None = None,
        source_sha256: str | None = None,
        assumptions: tuple[str, ...] = (),
    ) -> MarketData:
        """Build daily market data from a table of unadjusted bars.

        Args:
            frame: One row per session with a date column, ``open``, ``high``, ``low``,
                ``close``, and optionally ``volume``, ``dividends``, ``stock splits``.
                Column names are case-insensitive.
            symbol: Name of the instrument.
            calendar: Exchange code such as ``XNYS``, or ``24/7``. Without it, ``XNYS``
                is assumed, with a warning.
            timestamp_unit: ``s``, ``ms``, ``us`` or ``ns``. Required for epoch numbers.
            timezone: Timezone of dates that have a time of day but no offset.
            stamped: ``start`` or ``end`` if each date is the time its session opens or
                closes. Without it, a date belongs to the session it falls in, and midnight
                UTC is read as the start of a day. On a market that does not close every
                night, a bar that starts inside a session ends in the next one: it is refused.
            columns: Names to replace, as ``{"name in the table": "expected name"}``.
            availability_delay: Time after the close before a bar can be used.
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
        if availability_delay < pd.Timedelta(0):
            raise DataError("availability_delay cannot be negative")
        if stamped is not None:
            check_side(stamped)
        now = utc_now() if ingested_at is None else ensure_utc(ingested_at, "ingested_at")
        assumed = list(assumptions)
        if calendar is None:
            calendar = "XNYS"
            assumed.append("calendar assumed to be XNYS")
            warnings.warn(
                "no calendar given, assuming XNYS (use calendar='24/7' for crypto)",
                AssumptionWarning,
                stacklevel=caller_level(),
            )
        market = TradingCalendar(calendar)

        table = renamed(frame, columns)
        sessions = _sessions(table["date"], market, timestamp_unit, timezone, stamped, now, assumed)
        if sessions.duplicated().any():
            day = sessions[sessions.duplicated()].iloc[0]
            raise DataError(
                f"several rows for {day.date()}, use IntradayData for bars shorter than a day"
            )
        if "adj close" in table or "adj_close" in table:
            assumed.append("adjusted close ignored, returns are rebuilt from raw prices")

        bars = numbers(table)
        bars.index = pd.DatetimeIndex(sessions, name="session")
        bars = bars.sort_index()
        closes = market.closes(pd.DatetimeIndex(bars.index))
        assumed.append(f"available_at assumed to be the close plus {availability_delay}")
        dated = pd.DataFrame(
            {
                "session": bars.index,
                "event_time": closes.to_numpy(),
                "published_at": pd.Series(pd.NaT, index=bars.index, dtype="datetime64[ns, UTC]"),
                "available_at": (closes + availability_delay).to_numpy(),
                "ingested_at": now,
                "availability": "assumed",
            },
            index=bars.index,
        )
        for name in ("event_time", "available_at"):
            dated[name] = pd.to_datetime(dated[name], utc=True)
        dated["ingested_at"] = dated["ingested_at"].astype("datetime64[ns, UTC]")
        dated[VALUES] = bars[VALUES]

        issues: list[QualityIssue] = []
        early = dated["available_at"] > now
        if early.any():
            issues.append(
                issue("incomplete_bar", "left out, the session was not over", dated.index[early])
            )
            dated = dated[~early]
        if dated.empty:
            raise DataError("no complete bar to import")
        actions = _actions(bars.loc[dated.index], market)

        data = cls(
            symbol=symbol,
            calendar=market,
            provenance=Provenance(
                source=source,
                request=tuple(sorted((request or {}).items())),
                ingested_at=now,
                license_note=license_note,
                source_sha256=source_sha256,
                assumptions=tuple(assumed),
            ),
            quality=QualityReport(len(dated)),
            _bars=dated.reset_index(drop=True)[BAR_COLUMNS],
            _actions=actions,
        )
        data = data._checked(tuple(issues))
        if not data.quality.ok:
            warnings.warn(
                f"{symbol}: {data.quality}", DataQualityWarning, stacklevel=caller_level()
            )
        return data

    # Views

    @property
    def bars(self) -> pd.DataFrame:
        """Latest version of each bar, as traded, indexed by session."""
        order = ["session", "available_at", "ingested_at"]
        ordered = self._bars.sort_values(order, kind="stable")
        return ordered.drop_duplicates("session", keep="last").set_index("session")

    @property
    def actions(self) -> pd.DataFrame:
        """Splits and dividends, dated by ex-date."""
        return self._actions.copy()

    @property
    def returns(self) -> pd.Series:
        """Total log returns, splits and dividends included.

        The return of a session only uses the actions of that session, so a later split
        never changes it. ``attrs`` carries the annualisation factor.
        """
        return self._returns().iloc[1:]

    @property
    def adjusted_close(self) -> pd.Series:
        """Close adjusted backwards, equal to the traded close on the last session that has one.

        A session without a close has no adjusted close either. The next one keeps the whole move
        since the last known close, with the splits and dividends in between.
        """
        close = self.bars["close"]
        shares = self._action("split", close.index, 1.0).cumprod()
        cash = (shares * self._action("dividend", close.index, 0.0)).cumsum()
        known = (close > 0).to_numpy()
        if not known.any():
            return pd.Series(np.nan, close.index, name="adjusted_close")
        value, received = (shares * close)[known], cash[known]
        growth = np.log((value + received.diff()) / value.shift(1)).fillna(0.0).cumsum()
        adjusted: pd.Series = close[known].iloc[-1] * np.exp(growth - growth.iloc[-1])
        return adjusted.reindex(close.index).rename("adjusted_close")

    def as_of(self, when: TimeLike) -> MarketData:
        """Return the dataset as it was known at ``when`` (timezone-aware)."""
        moment = ensure_utc(when, "when")
        bars = self._bars[self._bars["available_at"] <= moment]
        if bars.empty:
            raise DataError(f"{self.symbol}: nothing was available at {moment}")
        actions = self._actions[self._actions["available_at"] <= moment]
        view = replace(
            self,
            _bars=bars.reset_index(drop=True),
            _actions=actions.reset_index(drop=True),
        )
        return view._checked()

    def revise(self, newer: MarketData) -> MarketData:
        """Add the bars of a later import.

        A bar that changed becomes usable only from the later import, whatever its session. So
        does a bar that the current data could have had and did not. Splits and dividends must
        agree on the sessions both imports cover. Add several imports from the oldest to the
        newest, as in ``first.revise(second).revise(third)``.
        """
        if (newer.symbol, newer.calendar) != (self.symbol, self.calendar):
            raise DataError("a revision must have the same symbol and calendar")
        if newer.provenance.ingested_at <= self.provenance.ingested_at:
            raise DataError("a revision must be imported after the current data")
        if newer._bars["session"].duplicated().any():
            raise DataError(
                "the revision contains revisions itself, add each import to the current data, from "
                "the oldest to the newest"
            )
        current, latest = self.bars, newer.bars
        shared = latest.index.intersection(current.index)
        self._require_same_actions(newer, shared)

        before, after = current.loc[shared, VALUES], latest.loc[shared, VALUES]
        same = ((before == after) | (before.isna() & after.isna())).all(axis=1)
        changed = latest.loc[shared[~same.to_numpy()]].copy()
        changed["available_at"] = changed["ingested_at"]
        changed["availability"] = "observed"
        added = latest.loc[latest.index.difference(current.index)].copy()
        late = added["available_at"] <= self.provenance.ingested_at
        added.loc[late, "available_at"] = added.loc[late, "ingested_at"]
        added.loc[late, "availability"] = "observed"
        extra = pd.concat([changed, added]).reset_index()
        new_actions = newer._actions[~newer._actions["session"].isin(shared)].copy()
        unknown = new_actions["session"].isin(added.index[late])
        new_actions.loc[unknown, "available_at"] = newer.provenance.ingested_at
        merged = replace(
            self,
            provenance=newer.provenance,
            _bars=pd.concat([self._bars, extra[BAR_COLUMNS]], ignore_index=True),
            _actions=pd.concat([self._actions, new_actions], ignore_index=True)
            .sort_values(["session", "kind"])
            .reset_index(drop=True),
        )
        return merged._checked()

    # Internals

    def _returns(self) -> pd.Series:
        close = self.bars["close"]
        split = self._action("split", close.index, 1.0)
        dividend = self._action("dividend", close.index, 0.0)
        ratio = split * (close + dividend) / close.shift(1)
        valid = (close > 0) & (close.shift(1) > 0)
        returns: pd.Series = np.log(ratio.where(valid)).rename("returns")
        returns.attrs[PERIODS_PER_YEAR] = self.calendar.periods_per_year
        return returns

    def _action(self, kind: str, sessions: pd.Index, default: float) -> pd.Series:
        chosen = self._actions[self._actions["kind"] == kind]
        values: pd.Series = chosen.set_index("session")["value"].reindex(sessions).fillna(default)
        return values

    def _checked(self, extra: tuple[QualityIssue, ...] = ()) -> MarketData:
        bars = self.bars
        issues = extra + check_bars(bars, self._returns(), self.calendar)
        return replace(self, quality=QualityReport(len(bars), issues))

    def _require_same_actions(self, newer: MarketData, shared: pd.Index) -> None:
        def table(data: MarketData) -> set[tuple[object, ...]]:
            rows = data._actions[data._actions["session"].isin(shared)]
            return set(rows[["session", "kind", "value"]].itertuples(index=False, name=None))

        if table(self) != table(newer):
            raise DataError("splits or dividends changed for past sessions, import them again")


def _sessions(
    dates: pd.Series,
    calendar: TradingCalendar,
    unit: str | None,
    timezone: str | None,
    stamped: Side | None,
    now: pd.Timestamp,
    assumed: list[str],
) -> pd.Series:
    """Turn a date column into naive session dates."""
    latest = now + pd.Timedelta(days=1)
    if pd.api.types.is_numeric_dtype(dates.dtype):
        if unit is None:
            raise DataError("numeric dates need timestamp_unit='s', 'ms', 'us' or 'ns'")
        stamps = parse_epoch(dates, unit, latest=latest)
    elif unit is not None:
        raise DataError("timestamp_unit only applies to numeric dates")
    else:
        stamps = parsed_dates(dates)

    if stamps.dt.tz is None:
        midnight = (stamps == stamps.dt.normalize()) | stamps.isna()
        if midnight.all() and stamped != "end":
            check_range(stamps.dt.tz_localize("UTC"), latest=latest)
            named: pd.Series = stamps.astype("datetime64[ns]")
            if stamped is None and not names_days(dates) and _follow_each_other(named, calendar):
                _note_the_side(assumed)
            return named
        if timezone is None:
            raise DataError("dates have a time but no timezone, pass timezone='...'")
        stamps = stamps.dt.tz_localize(timezone)

    in_utc = stamps.dt.tz_convert("UTC")
    check_range(in_utc, latest=latest)
    labels = stamped != "end" and bool((in_utc == in_utc.dt.normalize()).all())
    if labels:
        assumed.append("midnight UTC timestamps read as session dates")
    local = in_utc if labels else in_utc.dt.tz_convert(calendar.timezone)
    days: pd.Series = local.dt.normalize().dt.tz_localize(None).astype("datetime64[ns]")

    # The session of the futures opens the evening before, and a holiday can last two weeks.
    known = calendar.sessions(
        days.min() - pd.Timedelta(days=20 if stamped == "end" else 1),
        days.max() + pd.Timedelta(days=20 if stamped == "start" else 1),
    )
    if known.empty:
        return days
    times = nanoseconds(in_utc)
    opens, closes = nanoseconds(calendar.opens(known)), nanoseconds(calendar.closes(known))
    begun = np.searchsorted(opens, times, side="left") - 1  # last session that began before
    if stamped == "end":
        return days.where(begun < 0, known[begun])
    ahead = np.minimum(np.searchsorted(closes, times, side="right"), len(known) - 1)
    inside = (opens[ahead] <= times) & (times < closes[ahead])
    # When a session follows another without a break, a bar that starts late ends in the next one.
    joined = np.append(closes[:-1] == opens[1:], False)[ahead]
    late = inside & joined & (opens[ahead] < times)
    if stamped is None:
        late &= closes[ahead] - times > pd.Timedelta(minutes=1).value  # else its last moment
    if late.any():
        first = int(late.argmax())
        raise DataError(
            f"a date is {in_utc.iloc[first]:%H:%M} UTC, inside the {calendar.name} session of "
            f"{known[ahead[first]].date()}: a daily bar that starts there ends in the next "
            "session, so give the end of each bar, with stamped='end'"
        )
    if stamped is None and (inside & (begun >= 0) & (closes[begun] == times)).any():
        _note_the_side(assumed)
    if labels:
        return days
    # A bar that starts after the close covers the next session, unless its date is only a day.
    timed = stamped == "start" and bool((stamps != stamps.dt.normalize()).any())
    return days.where(~(inside | (timed & (times < closes[ahead]))), known[ahead])


def _note_the_side(assumed: list[str]) -> None:
    """Say that a midnight was read as the start of a day, when it could be the end of another."""
    text = "each date read as the start of a session, and not as the end of the one before"
    assumed.append(text)
    warnings.warn(
        f"{text} (pass stamped='start' or stamped='end')",
        AssumptionWarning,
        stacklevel=caller_level(),
    )


def _follow_each_other(days: pd.Series, calendar: TradingCalendar) -> bool:
    """Tell whether a session closes at midnight UTC and another one opens then, on these days."""
    known = calendar.sessions(days.min() - pd.Timedelta(days=1), days.max())
    if known.empty:
        return False
    closes = nanoseconds(calendar.closes(known))
    opens = nanoseconds(calendar.opens(known))
    midnights = nanoseconds(days.dropna().dt.tz_localize("UTC"))
    return bool(np.isin(midnights, np.intersect1d(closes, opens)).any())


def _actions(bars: pd.DataFrame, calendar: TradingCalendar) -> pd.DataFrame:
    """Extract splits and dividends, usable from the open of their ex-date."""
    parts = []
    opens = calendar.opens(pd.DatetimeIndex(bars.index))
    for kind, neutral in (("dividend", (0.0,)), ("split", (0.0, 1.0))):
        if kind not in bars:
            continue
        values = bars[kind].dropna()
        values = values[~values.isin(neutral)]
        if (values < 0).any():
            raise DataError(f"a {kind} is negative")
        parts.append(
            pd.DataFrame(
                {
                    "session": values.index,
                    "kind": kind,
                    "value": values.to_numpy(),
                    "available_at": opens[values.index].array,
                }
            )
        )
    filled = [part for part in parts if len(part)]
    if not filled:
        return pd.DataFrame(
            {
                "session": pd.Series(dtype="datetime64[ns]"),
                "kind": pd.Series(dtype="str"),
                "value": pd.Series(dtype=float),
                "available_at": pd.Series(dtype="datetime64[ns, UTC]"),
            }
        )
    combined = pd.concat(filled, ignore_index=True)
    ordered = combined.sort_values(["session", "kind"]).reset_index(drop=True)
    selected: pd.DataFrame = ordered[ACTION_COLUMNS]
    return selected
