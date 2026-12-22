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

VALUES = ["open", "high", "low", "close", "volume"]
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
DATE_NAMES = ("date", "datetime", "timestamp", "time", "open_time", "session")
ACTION_NAMES = {"dividends": "dividend", "dividend": "dividend", "stock splits": "split"}
ACTION_NAMES |= {"stock_splits": "split", "split": "split", "splits": "split"}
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
        now = utc_now() if ingested_at is None else ensure_utc(ingested_at, "ingested_at")
        assumed = list(assumptions)
        if calendar is None:
            calendar = "XNYS"
            assumed.append("calendar assumed to be XNYS")
            warnings.warn(
                "no calendar given, assuming XNYS (use calendar='24/7' for crypto)",
                AssumptionWarning,
                stacklevel=_caller_level(),
            )
        market = TradingCalendar(calendar)

        table = _rename(frame, columns)
        sessions = _sessions(table["date"], market, timestamp_unit, timezone, now, assumed)
        if sessions.duplicated().any():
            day = sessions[sessions.duplicated()].iloc[0]
            raise DataError(
                f"several rows for {day.date()}: only daily bars are supported in this version"
            )
        if "adj close" in table or "adj_close" in table:
            assumed.append("adjusted close ignored, returns are rebuilt from raw prices")

        bars = _numbers(table)
        bars.index = pd.DatetimeIndex(sessions, name="session")
        bars = bars.sort_index()
        closes = market.closes(pd.DatetimeIndex(bars.index))
        assumed.append(f"available_at assumed to be the close plus {availability_delay}")
        stamped = pd.DataFrame(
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
            stamped[name] = pd.to_datetime(stamped[name], utc=True)
        stamped["ingested_at"] = stamped["ingested_at"].astype("datetime64[ns, UTC]")
        stamped[VALUES] = bars[VALUES]

        issues: list[QualityIssue] = []
        early = stamped["available_at"] > now
        if early.any():
            issues.append(
                issue("incomplete_bar", "left out, the session was not over", stamped.index[early])
            )
            stamped = stamped[~early]
        if stamped.empty:
            raise DataError("no complete bar to import")
        actions = _actions(bars.loc[stamped.index], market)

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
            quality=QualityReport(len(stamped)),
            _bars=stamped.reset_index(drop=True)[BAR_COLUMNS],
            _actions=actions,
        )
        data = data._checked(tuple(issues))
        if not data.quality.ok:
            warnings.warn(
                f"{symbol}: {data.quality}", DataQualityWarning, stacklevel=_caller_level()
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
        """Close adjusted backwards, equal to the traded close on the last session."""
        close = self.bars["close"]
        growth = self._returns().fillna(0.0).cumsum()
        adjusted: pd.Series = close.iloc[-1] * np.exp(growth - growth.iloc[-1])
        return adjusted.rename("adjusted_close")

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

        A changed bar becomes usable only from the later import, whatever its session.
        Splits and dividends must agree on the sessions both imports cover.
        """
        if (newer.symbol, newer.calendar) != (self.symbol, self.calendar):
            raise DataError("a revision must have the same symbol and calendar")
        if newer.provenance.ingested_at <= self.provenance.ingested_at:
            raise DataError("a revision must be imported after the current data")
        current, latest = self.bars, newer.bars
        shared = latest.index.intersection(current.index)
        self._require_same_actions(newer, shared)

        before, after = current.loc[shared, VALUES], latest.loc[shared, VALUES]
        same = ((before == after) | (before.isna() & after.isna())).all(axis=1)
        changed = latest.loc[shared[~same.to_numpy()]].copy()
        changed["available_at"] = changed["ingested_at"]
        changed["availability"] = "observed"
        added = latest.loc[latest.index.difference(current.index)]
        extra = pd.concat([changed, added]).reset_index()
        new_actions = newer._actions[~newer._actions["session"].isin(shared)]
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


def _caller_level() -> int:
    """Stack level of the first frame outside this package, for readable warnings."""
    import sys

    level, frame = 1, sys._getframe(1)
    while frame.f_back is not None and frame.f_globals.get("__name__", "").startswith(
        "volatilitylab."
    ):
        level, frame = level + 1, frame.f_back
    return level


def _rename(frame: pd.DataFrame, columns: Mapping[str, str] | None) -> pd.DataFrame:
    if frame.empty:
        raise DataError("the table is empty")
    unknown = set(columns or {}) - set(frame.columns)
    if unknown:
        raise DataError(f"columns not found: {sorted(unknown)}")
    table = frame.rename(columns=dict(columns or {}))
    table.columns = pd.Index([str(name).strip().lower() for name in table.columns])
    if table.columns.duplicated().any():
        raise DataError("two columns have the same name once case is ignored")
    if "date" not in table:
        dates = [name for name in DATE_NAMES if name in table]
        if len(dates) != 1:
            raise DataError(f"expected one date column among {DATE_NAMES}, found {dates}")
        table = table.rename(columns={dates[0]: "date"})
    missing = [name for name in ("open", "high", "low", "close") if name not in table]
    if missing:
        raise DataError(f"missing columns: {missing}")
    return table


def _sessions(
    dates: pd.Series,
    calendar: TradingCalendar,
    unit: str | None,
    timezone: str | None,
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
        stamps = _parse_dates(dates)

    if stamps.dt.tz is None:
        midnight = (stamps == stamps.dt.normalize()) | stamps.isna()
        if midnight.all():
            check_range(stamps.dt.tz_localize("UTC"), latest=latest)
            return stamps.astype("datetime64[ns]")
        if timezone is None:
            raise DataError("dates have a time but no timezone, pass timezone='...'")
        stamps = stamps.dt.tz_localize(timezone)

    in_utc = stamps.dt.tz_convert("UTC")
    check_range(in_utc, latest=latest)
    if (in_utc == in_utc.dt.normalize()).all():
        assumed.append("midnight UTC timestamps read as session dates")
        local = in_utc
    else:
        local = stamps.dt.tz_convert(calendar.timezone)
    days: pd.Series = local.dt.normalize().dt.tz_localize(None).astype("datetime64[ns]")
    return days


def _parse_dates(dates: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(dates.dtype):
        return dates
    text = dates.astype("string").str.strip()
    offset = text.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False) & (
        text.str.len() > 10
    )
    if offset.any() and not offset.all():
        raise DataError("some dates have a timezone offset and others do not")
    try:
        return pd.to_datetime(text, format="ISO8601", utc=bool(offset.any()))
    except (ValueError, OverflowError) as error:
        raise DataError(f"dates must follow ISO 8601, such as 2024-01-31: {error}") from error


def _numbers(table: pd.DataFrame) -> pd.DataFrame:
    names = {name: name for name in VALUES if name in table}
    names |= {old: new for old, new in ACTION_NAMES.items() if old in table}
    if len(set(names.values())) != len(names):
        raise DataError("dividends or splits appear in two columns")
    try:
        numbers = table[list(names)].rename(columns=names).apply(pd.to_numeric)
    except (ValueError, TypeError) as error:
        raise DataError(f"a price, volume or action is not a number: {error}") from error
    numbers = numbers.astype(float)
    if np.isinf(numbers.to_numpy()).any():
        raise DataError("a price, volume or action is infinite")
    if "volume" not in numbers:
        numbers["volume"] = np.nan
    result: pd.DataFrame = numbers
    return result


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
