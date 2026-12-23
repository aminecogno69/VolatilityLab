"""Checks applied to returns before any model reads them."""

from __future__ import annotations

import warnings
from numbers import Integral
from typing import get_args

import numpy as np
import pandas as pd

from volatilitylab.core.callers import caller_level
from volatilitylab.core.errors import ModelError, ModelWarning
from volatilitylab.core.forecasts import PERIODS_PER_YEAR

# A deviation of 30% per period: returns in percent and prices are above it on most markets.
LARGEST_DEVIATION = 0.3


def checked(returns: pd.Series, minimum: int) -> pd.Series:
    """Return a float copy of ``returns``, or raise if a model cannot use it."""
    if not isinstance(returns, pd.Series):
        raise ModelError("returns must be a pandas Series of decimal log returns")
    if not returns.index.is_monotonic_increasing or not returns.index.is_unique:
        raise ModelError("returns must be sorted by date, without duplicates")
    values = returns.astype(float)
    invalid = int((~np.isfinite(values)).sum())
    if invalid:
        raise ModelError(f"{invalid} returns are missing or infinite, fix or drop them first")
    if len(values) < minimum:
        raise ModelError(f"at least {minimum} returns are needed, got {len(values)}")
    if np.ptp(values.to_numpy()) == 0:
        raise ModelError("returns are constant, there is no volatility to model")
    if values.std() > LARGEST_DEVIATION:
        warnings.warn(
            f"the standard deviation of the returns is {values.std():.3g}: decimal log returns are "
            "expected, not percentages or prices",
            ModelWarning,
            stacklevel=caller_level(),
        )
    return values


def annualisation(returns: pd.Series) -> int | None:
    """Annualisation factor carried by the returns, if any."""
    value = returns.attrs.get(PERIODS_PER_YEAR)
    return None if value is None else int(value)


def positive_integer(name: str, value: int) -> int:
    """Return ``value``, or raise if it is not a positive integer."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ModelError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def one_of(name: str, value: object, choices: object) -> None:
    """Raise if ``value`` is not one of the values of a ``Literal`` type."""
    known = get_args(choices)
    if value not in known:
        raise ModelError(f"{name} must be {' or '.join(map(repr, known))}, got {value!r}")


def steps(horizon: int) -> pd.RangeIndex:
    """Index of forecast steps, starting at 1."""
    return pd.RangeIndex(1, horizon + 1, name="step")
