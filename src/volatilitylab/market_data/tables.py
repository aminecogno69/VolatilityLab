"""Reading of tables, shared by daily prices, intraday prices and measures."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from volatilitylab.core.errors import DataError

Side = Literal["start", "end"]

VALUES = ["open", "high", "low", "close", "volume"]
DATE_NAMES = ("date", "datetime", "timestamp", "time", "open_time", "session")
ACTION_NAMES = {"dividends": "dividend", "dividend": "dividend", "stock splits": "split"}
ACTION_NAMES |= {"stock_splits": "split", "split": "split", "splits": "split"}


def caller_level() -> int:
    """Stack level of the first frame outside this package, for readable warnings."""
    level, frame = 1, sys._getframe(1)
    while frame.f_back is not None and frame.f_globals.get("__name__", "").startswith(
        "volatilitylab."
    ):
        level, frame = level + 1, frame.f_back
    return level


def check_side(stamped: str) -> None:
    """Refuse anything but the two sides of a bar."""
    if stamped not in ("start", "end"):
        raise DataError(f"stamped must be 'start' or 'end', got {stamped!r}")


def nanoseconds(times: pd.Series | pd.Index) -> npt.NDArray[np.int64]:
    """Times as whole numbers, to compare and search them quickly."""
    return pd.DatetimeIndex(times).as_unit("ns").asi8


def renamed(frame: pd.DataFrame, columns: Mapping[str, str] | None) -> pd.DataFrame:
    """Give their expected names to the columns of a table of prices, whatever their case."""
    table = dated(frame, columns)
    missing = [name for name in ("open", "high", "low", "close") if name not in table]
    if missing:
        raise DataError(f"missing columns: {missing}")
    return table


def dated(frame: pd.DataFrame, columns: Mapping[str, str] | None) -> pd.DataFrame:
    """Give lower-case names to the columns, and the name ``date`` to the one with the dates."""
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
            raise DataError(
                f"expected one date column among {DATE_NAMES}, found {dates}. "
                "Name yours with columns={'its name': 'date'}"
            )
        table = table.rename(columns={dates[0]: "date"})
    return table


def parsed_dates(dates: pd.Series) -> pd.Series:
    """Read dates written in ISO 8601, all with an offset or all without."""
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


def numbers(table: pd.DataFrame) -> pd.DataFrame:
    """Keep the prices, the volume and the actions, as floats."""
    names = {name: name for name in VALUES if name in table}
    names |= {old: new for old, new in ACTION_NAMES.items() if old in table}
    if len(set(names.values())) != len(names):
        raise DataError("dividends or splits appear in two columns")
    try:
        values = table[list(names)].rename(columns=names).apply(pd.to_numeric)
    except (ValueError, TypeError) as error:
        raise DataError(f"a price, volume or action is not a number: {error}") from error
    values = values.astype(float)
    if np.isinf(values.to_numpy()).any():
        raise DataError("a price, volume or action is infinite")
    if "volume" not in values:
        values["volume"] = np.nan
    result: pd.DataFrame = values
    return result
