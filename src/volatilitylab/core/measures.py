"""Variances measured each day, read by the models that do not only use returns."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from volatilitylab.core.errors import ModelError
from volatilitylab.core.returns import positive_integer


def check_measure(measure: pd.Series) -> None:
    """Raise if a measure has no name, or several values for a date."""
    if not isinstance(measure, pd.Series) or measure.name is None:
        raise ModelError("the measure must be a pandas Series with a name")
    if not measure.index.is_unique:
        raise ModelError(f"{measure.name} has two values for the same date")


def check_dates(measure: pd.Series, dates: pd.Index) -> None:
    """Raise if a measure cannot be read at the dates of the returns, whatever its values."""
    if not measure.index.is_unique:
        raise ModelError(f"{measure.name} has two values for the same date")
    zones = [getattr(index, "tz", None) for index in (measure.index, dates)]
    if (zones[0] is None) != (zones[1] is None):
        names = [str(measure.name), "the returns"]
        if zones[0] is None:
            names.reverse()
        raise ModelError(
            f"the dates of {names[0]} have a timezone and those of {names[1]} have none. "
            "Give the same dates to both, for example with tz_localize(None)"
        )


def check_lags(lags: tuple[int, ...]) -> None:
    """Raise unless the lags are positive integers in increasing order."""
    for lag in lags:
        positive_integer("lags", lag)
    if not lags or list(lags) != sorted({*lags}):
        raise ModelError(f"lags must increase, without repetition, got {lags}")


def measured(measure: pd.Series, dates: pd.Index) -> pd.Series:
    """Measure at some dates, or an error if a date has no positive value."""
    check_dates(measure, dates)
    values = measure.reindex(dates).astype(float)
    unusable = values.index[~(np.isfinite(values) & (values > 0))]
    if len(unusable):
        first = unusable[0].date() if isinstance(unusable[0], pd.Timestamp) else unusable[0]
        raise ModelError(
            f"{measure.name} has no positive value on {len(unusable)} dates, "
            f"the first is {first}. Leave them out of the returns"
        )
    return values


def windows(values: npt.NDArray[np.float64], size: int) -> npt.NDArray[np.float64]:
    """Every run of ``size`` consecutive values, one per row, the last one ending the series."""
    return np.lib.stride_tricks.sliding_window_view(values, size)
