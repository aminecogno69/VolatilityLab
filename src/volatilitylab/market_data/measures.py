"""Daily measures of variance that were computed elsewhere, read from a file."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from volatilitylab.core.errors import DataError
from volatilitylab.core.timestamps import check_range, ensure_utc, utc_now
from volatilitylab.market_data.provenance import Provenance
from volatilitylab.market_data.tables import dated, parsed_dates

SYMBOL_NAMES = ("symbol", "ticker", "asset")


@dataclass(frozen=True, eq=False)
class RealizedMeasures:
    """Daily measures of one instrument, such as realized variances, computed by their source.

    ``symbol`` is None when neither the caller nor the table gives it.
    """

    symbol: str | None
    provenance: Provenance
    _table: pd.DataFrame = field(repr=False)

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        symbol: str | None = None,
        columns: Mapping[str, str] | None = None,
        license_note: str = "not declared",
        ingested_at: pd.Timestamp | None = None,
    ) -> RealizedMeasures:
        """Read measures from a CSV file. See :meth:`from_frame` for the options."""
        file = Path(path)
        return cls.from_frame(
            pd.read_csv(file),
            symbol=symbol,
            columns=columns,
            license_note=license_note,
            ingested_at=ingested_at,
            source="csv",
            request={"file": file.name},
            source_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        )

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        *,
        symbol: str | None = None,
        columns: Mapping[str, str] | None = None,
        license_note: str = "not declared",
        ingested_at: pd.Timestamp | None = None,
    ) -> RealizedMeasures:
        """Read measures from a Parquet file. See :meth:`from_frame` for the options."""
        file = Path(path)
        frame = pd.read_parquet(file)
        if not isinstance(frame.index, pd.RangeIndex):
            frame = frame.reset_index()
        return cls.from_frame(
            frame,
            symbol=symbol,
            columns=columns,
            license_note=license_note,
            ingested_at=ingested_at,
            source="parquet",
            request={"file": file.name},
            source_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        )

    @classmethod
    def from_frame(
        cls,
        frame: pd.DataFrame,
        *,
        symbol: str | None = None,
        columns: Mapping[str, str] | None = None,
        license_note: str = "not declared",
        ingested_at: pd.Timestamp | None = None,
        source: str = "frame",
        request: Mapping[str, str] | None = None,
        source_sha256: str | None = None,
    ) -> RealizedMeasures:
        """Read a table with one row per day, or one row per day and instrument.

        Args:
            frame: A date column, then one column per measure. Column names are
                case-insensitive.
            symbol: Instrument to keep when the table has several, in a column named
                ``symbol``, ``ticker`` or ``asset``.
            columns: Names to replace, as ``{"name in the table": "expected name"}``.
            license_note: Terms that apply to the data.
            ingested_at: Time of the import. Defaults to now.
            source: Kind of source, stored in the provenance.
            request: Parameters of the request, stored in the provenance.
            source_sha256: Hash of the original file, stored in the provenance.

        Raises:
            DataError: The table is malformed, or has several rows for a day.
            TimestampError: A date is missing or outside the plausible range.
        """
        now = utc_now() if ingested_at is None else ensure_utc(ingested_at, "ingested_at")
        table, symbol = _one_instrument(dated(frame, columns), symbol)
        days = _days(table.pop("date"), now)
        if days.duplicated().any():
            raise DataError(
                f"several rows for {days[days.duplicated()].iloc[0].date()}. If the table has "
                "several instruments, name their column with columns={'its name': 'symbol'}"
            )
        values, others = _numbers(table)
        values.index = pd.DatetimeIndex(days, name="session")
        return cls(
            symbol=symbol,
            provenance=Provenance(
                source=source,
                request=tuple(sorted((request or {}).items())),
                ingested_at=now,
                license_note=license_note,
                source_sha256=source_sha256,
                assumptions=(
                    (f"columns without any number left out: {', '.join(others)}",) if others else ()
                ),
            ),
            _table=values.sort_index(),
        )

    @property
    def table(self) -> pd.DataFrame:
        """One column per measure, with its name in lower case, indexed by session."""
        return self._table.copy()


def _one_instrument(table: pd.DataFrame, symbol: str | None) -> tuple[pd.DataFrame, str | None]:
    """Keep the rows of one instrument, when a column names the instruments."""
    column = next((name for name in SYMBOL_NAMES if name in table), None)
    if column is None:
        return table, symbol
    symbols = table.pop(column).astype("string").fillna("")
    known = sorted(symbols.unique())
    listed = ", ".join(known[:10]) + (", ..." if len(known) > 10 else "")
    if symbol is None:
        if len(known) > 1:
            raise DataError(
                f"the table has {len(known)} instruments, pass symbol= with one of them: {listed}"
            )
        symbol = known[0]
    if symbol not in known:
        raise DataError(f"no instrument named {symbol!r}, the table has {listed}")
    return table[symbols == symbol], symbol


def _days(dates: pd.Series, now: pd.Timestamp) -> pd.Series:
    """Turn a date column into days without a time."""
    stamps = parsed_dates(dates)
    if stamps.dt.tz is not None:
        stamps = stamps.dt.tz_localize(None)
    check_range(stamps.dt.tz_localize("UTC"), latest=now + pd.Timedelta(days=1))
    days: pd.Series = stamps.dt.normalize().astype("datetime64[ns]")
    if (stamps != days).any():
        raise DataError("daily measures have one row per day, without a time")
    return days


def _numbers(table: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Columns of numbers, and the names of the columns without any number."""
    values = table.apply(pd.to_numeric, errors="coerce").astype(float)
    others = [name for name in values if values[name].isna().all()]
    values = values.drop(columns=others)
    if values.empty:
        raise DataError("no column of numbers next to the dates")
    for name, column in values.items():
        unread = table[name][column.isna() & table[name].notna()]
        if len(unread):
            raise DataError(
                f"{name} has {len(unread)} values that are not numbers, "
                f"the first is {unread.iloc[0]!r}"
            )
        if np.isinf(column).any():
            raise DataError(f"{name} is infinite on {int(np.isinf(column).sum())} days")
    return values, others
