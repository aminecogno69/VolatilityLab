"""Contracts between volatility models and everything that uses them."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from volatilitylab.core.errors import ModelError

PERIODS_PER_YEAR = "periods_per_year"
"""Key used in ``Series.attrs`` to carry the annualisation factor of returns."""


@dataclass(frozen=True, slots=True, eq=False)
class VarianceForecast:
    """Variance of each future period, in squared decimal log returns.

    ``variance`` is indexed by horizon step, starting at 1. ``origin`` is the label of
    the last observation used.
    """

    model: str
    origin: Hashable
    variance: pd.Series
    periods_per_year: int | None = None
    method: str = "analytic"
    seed: int | None = None
    simulations: int | None = None

    def __post_init__(self) -> None:
        values = self.variance.to_numpy(dtype=float)
        if values.size == 0 or not np.isfinite(values).all() or (values <= 0).any():
            raise ModelError(f"{self.model} produced a variance that is not positive and finite")

    @property
    def horizon(self) -> int:
        """Number of periods ahead."""
        return len(self.variance)

    def total_variance(self) -> float:
        """Variance of the cumulated return over the whole horizon."""
        return float(self.variance.sum())

    def annualized_vol(self, periods_per_year: int | None = None) -> float:
        """Average annualised volatility over the horizon, as a decimal."""
        periods = periods_per_year if periods_per_year is not None else self.periods_per_year
        if periods is None:
            raise ModelError("pass periods_per_year: the returns do not say how to annualise them")
        if periods <= 0:
            raise ModelError("periods_per_year must be positive")
        return float(np.sqrt(self.variance.mean() * periods))

    def __str__(self) -> str:
        lines = [f"{self.model} forecast from {self.origin} ({self.method})"]
        lines += [f"  step {step}: variance {value:.6e}" for step, value in self.variance.items()]
        if self.periods_per_year is not None:
            lines.append(f"  annualised volatility: {self.annualized_vol():.2%}")
        return "\n".join(lines)


@runtime_checkable
class FittedVolatilityModel(Protocol):
    """Immutable result of a fit."""

    @property
    def conditional_variance(self) -> pd.Series:
        """Variance of each period given the periods before it."""
        ...

    def forecast(self, horizon: int = 1) -> VarianceForecast:
        """Forecast the variance of the next ``horizon`` periods."""
        ...

    def rolling_forecast(self, horizon: int = 1, dates: int = 1) -> pd.DataFrame:
        """Forecast from each of the last ``dates`` dates, with one column per step.

        A row only depends on the returns up to its date and on the parameters. The last row
        is the same as :meth:`forecast`, up to simulation error. A simulation draws the same
        shocks at every call.
        """
        ...

    def apply(self, returns: pd.Series) -> FittedVolatilityModel:
        """Run the model over other returns, with the parameters already estimated."""
        ...


@runtime_checkable
class VolatilityModel(Protocol):
    """Configuration of a model, separate from anything it learns."""

    @property
    def name(self) -> str:
        """Name of this configuration."""
        ...

    def fit(self, returns: pd.Series) -> FittedVolatilityModel:
        """Estimate the model on decimal log returns, without changing ``self``."""
        ...
