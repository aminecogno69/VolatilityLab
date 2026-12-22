"""Historical and exponentially weighted volatility."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from volatilitylab.core.errors import ModelError
from volatilitylab.core.forecasts import VarianceForecast
from volatilitylab.volatility._returns import annualisation, checked, checked_horizon, steps


@dataclass(frozen=True, slots=True, eq=False)
class FlatVarianceFit:
    """Fit of a model whose forecast is the same at every horizon.

    ``conditional_variance`` at a date only uses the returns before that date.
    """

    model: str
    origin: Hashable
    next_variance: float
    periods_per_year: int | None
    _conditional: pd.Series = field(repr=False)

    @property
    def conditional_variance(self) -> pd.Series:
        """Variance of each period given the periods before it."""
        return self._conditional.copy()

    def forecast(self, horizon: int = 1) -> VarianceForecast:
        """Repeat the latest variance over the horizon."""
        index = steps(checked_horizon(horizon))
        return VarianceForecast(
            model=self.model,
            origin=self.origin,
            variance=pd.Series(self.next_variance, index=index, name="variance"),
            periods_per_year=self.periods_per_year,
        )


@dataclass(frozen=True, slots=True)
class HistoricalVolatility:
    """Sample variance of the last ``window`` returns (divisor ``window - 1``)."""

    window: int = 21

    def __post_init__(self) -> None:
        if self.window < 2:
            raise ModelError("window must be at least 2")

    def variance(self, returns: pd.Series) -> pd.Series:
        """Variance over the window ending at each date, that date included."""
        values = checked(returns, self.window)
        windows = np.lib.stride_tricks.sliding_window_view(values.to_numpy(), self.window)
        return pd.Series(
            windows.var(axis=1, ddof=1), index=values.index[self.window - 1 :], name="variance"
        )

    def fit(self, returns: pd.Series) -> FlatVarianceFit:
        """Use the latest window as the forecast."""
        rolling = self.variance(returns)
        return FlatVarianceFit(
            model=f"HistoricalVolatility({self.window})",
            origin=returns.index[-1],
            next_variance=float(rolling.iloc[-1]),
            periods_per_year=annualisation(returns),
            _conditional=rolling.shift(1).iloc[1:],
        )


@dataclass(frozen=True, slots=True)
class EWMA:
    """Exponentially weighted variance of zero-mean returns.

    ``variance[t+1] = decay * variance[t] + (1 - decay) * returns[t] ** 2``, started from
    the mean square of the first ``warmup`` returns. No later return is used to start it.
    """

    decay: float = 0.94
    warmup: int = 20

    def __post_init__(self) -> None:
        if not 0 < self.decay < 1:
            raise ModelError("decay must be strictly between 0 and 1")
        if self.warmup < 1:
            raise ModelError("warmup must be at least 1")

    def fit(self, returns: pd.Series) -> FlatVarianceFit:
        """Run the recursion over the returns."""
        values = checked(returns, self.warmup + 1)
        squares = values.to_numpy() ** 2
        path = np.empty(len(squares) - self.warmup + 1)
        path[0] = squares[: self.warmup].mean()
        for step, square in enumerate(squares[self.warmup :]):
            path[step + 1] = self.decay * path[step] + (1 - self.decay) * square
        return FlatVarianceFit(
            model=f"EWMA({self.decay})",
            origin=values.index[-1],
            next_variance=float(path[-1]),
            periods_per_year=annualisation(returns),
            _conditional=pd.Series(path[:-1], index=values.index[self.warmup :], name="variance"),
        )
