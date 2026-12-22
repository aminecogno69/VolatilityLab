"""Timestamp parsing that refuses implausible dates.

pandas 3 converts microseconds read as milliseconds to the year 56971 without an
error, and milliseconds read as microseconds to January 1970. Epoch values are
therefore checked as integers, before any conversion.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Literal, cast, get_args

import numpy as np
import pandas as pd

from volatilitylab.core.errors import DataError, TimestampError

EpochUnit = Literal["s", "ms", "us", "ns"]

TimeLike = str | datetime | pd.Timestamp

_TICKS_PER_SECOND: dict[str, int] = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}

EARLIEST_EPOCH = pd.Timestamp("1971-01-01", tz="UTC")
"""Default floor for epoch values. A unit that is too fine lands in early 1970."""

EARLIEST_DATE = pd.Timestamp("1800-01-01", tz="UTC")
"""Default floor for dates written as text or stored as datetimes."""

FUTURE_TOLERANCE = pd.Timedelta(days=1)


def utc_now() -> pd.Timestamp:
    """Current time as a UTC timestamp."""
    return pd.Timestamp.now(tz="UTC")


def ensure_utc(value: TimeLike, name: str = "timestamp") -> pd.Timestamp:
    """Convert one timezone-aware value to UTC, and reject naive values."""
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise TimestampError(f"{name} is missing")
    if stamp.tzinfo is None:
        raise TimestampError(f"{name} must be timezone-aware, got {value!r}")
    converted: pd.Timestamp = stamp.tz_convert("UTC")
    return converted


def ensure_duration(value: str | timedelta | pd.Timedelta, name: str = "duration") -> pd.Timedelta:
    """Convert a value such as ``"5min"`` to a positive duration."""
    try:
        length = pd.Timedelta(value)
    except ValueError as error:
        raise DataError(f"{name} is not a duration, got {value!r}") from error
    if pd.isna(length) or length <= pd.Timedelta(0):
        raise DataError(f"{name} must be positive, got {value!r}")
    return length.as_unit("ns")


def duration_text(length: pd.Timedelta) -> str:
    """Write a duration in its largest whole unit, such as ``5 min``."""
    seconds = length.total_seconds()
    for unit, size in (("h", 3600), ("min", 60)):
        if seconds % size == 0:
            return f"{seconds / size:.0f} {unit}"
    return f"{seconds:g} s"


def parse_epoch(
    values: pd.Series,
    unit: str,
    *,
    earliest: pd.Timestamp | None = None,
    latest: pd.Timestamp | None = None,
) -> pd.Series:
    """Convert integer epoch values to UTC timestamps after a range check."""
    if unit not in get_args(EpochUnit):
        raise TimestampError(f"unknown epoch unit {unit!r}, expected one of s, ms, us, ns")
    low = EARLIEST_EPOCH if earliest is None else ensure_utc(earliest, "earliest")
    high = utc_now() + FUTURE_TOLERANCE if latest is None else ensure_utc(latest, "latest")
    if values.isna().any():
        raise TimestampError(f"{int(values.isna().sum())} timestamps are missing")

    integers = _as_integers(values)
    ticks = _TICKS_PER_SECOND[unit]
    outside = (integers < int(low.timestamp()) * ticks) | (
        integers > int(high.timestamp() + 1) * ticks
    )
    if outside.any():
        sample = int(integers[outside.argmax()])
        raise TimestampError(
            f"{int(outside.sum())} timestamps fall outside {low.date()} to {high.date()} "
            f"when read as {unit!r} (first: {sample}).{_unit_hint(sample, unit, low, high)}"
        )
    parsed = pd.to_datetime(
        pd.Series(integers, index=values.index), unit=cast(EpochUnit, unit), utc=True
    )
    result: pd.Series = parsed.astype("datetime64[ns, UTC]")
    return result


def check_range(
    values: pd.Series,
    *,
    earliest: pd.Timestamp | None = None,
    latest: pd.Timestamp | None = None,
) -> None:
    """Raise if any UTC timestamp is missing or outside the plausible range."""
    low = EARLIEST_DATE if earliest is None else ensure_utc(earliest, "earliest")
    high = utc_now() + FUTURE_TOLERANCE if latest is None else ensure_utc(latest, "latest")
    if values.isna().any():
        raise TimestampError(f"{int(values.isna().sum())} timestamps are missing")
    outside = (values < low) | (values > high)
    if outside.any():
        raise TimestampError(
            f"{int(outside.sum())} timestamps fall outside {low.date()} to {high.date()} "
            f"(first: {values[outside].iloc[0]})"
        )


def _as_integers(values: pd.Series) -> np.ndarray:
    if pd.api.types.is_integer_dtype(values.dtype):
        return values.to_numpy(dtype=np.int64)
    numbers = values.to_numpy(dtype=np.float64)
    if not np.isfinite(numbers).all() or (numbers != np.floor(numbers)).any():
        raise TimestampError("epoch timestamps must be whole numbers")
    if (np.abs(numbers) >= 2**53).any():
        raise TimestampError("epoch timestamps lost precision as floats, provide integers")
    return numbers.astype(np.int64)


def _unit_hint(value: int, unit: str, low: pd.Timestamp, high: pd.Timestamp) -> str:
    fitting = [
        other
        for other, ticks in _TICKS_PER_SECOND.items()
        if other != unit and low.timestamp() <= value / ticks <= high.timestamp()
    ]
    return f" The values look like {fitting[0]!r}." if fitting else ""
