"""Historical and exponentially weighted volatility."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from volatilitylab.core.errors import ModelError
from volatilitylab.core.forecasts import VarianceForecast
from volatilitylab.core.returns import annualisation, checked, positive_integer, steps


@dataclass(frozen=True, slots=True, eq=False)
class FlatVarianceFit:
    """Fit of a model whose forecast is the same at every horizon.

    ``conditional_variance`` at a date only uses the returns before that date.
    """

    model: str
    origin: Hashable
    next_variance: float
    periods_per_year: int | None
    _model: HistoricalVolatility | EWMA = field(repr=False)
    _next: pd.Series = field(repr=False)

    @property
    def conditional_variance(self) -> pd.Series:
        """Variance of each period given the periods before it."""
        return self._next.shift(1).iloc[1:]

    def forecast(self, horizon: int = 1) -> VarianceForecast:
        """Repeat the latest variance over the horizon."""
        return VarianceForecast(
            model=self.model,
            origin=self.origin,
            variance=self.rolling_forecast(horizon).iloc[-1].rename("variance"),
            periods_per_year=self.periods_per_year,
        )

    def rolling_forecast(self, horizon: int = 1, dates: int = 1) -> pd.DataFrame:
        """Forecast from each of the last ``dates`` dates, with one column per step."""
        columns = steps(positive_integer("horizon", horizon))
        if positive_integer("dates", dates) > len(self._next):
            raise ModelError(f"only {len(self._next)} dates have a forecast")
        latest = self._next.iloc[-dates:]
        values = np.repeat(latest.to_numpy()[:, None], horizon, axis=1)
        return pd.DataFrame(values, index=latest.index, columns=columns)

    def apply(self, returns: pd.Series) -> FlatVarianceFit:
        """Run the same model over other returns."""
        return self._model.fit(returns)


@dataclass(frozen=True, slots=True)
class HistoricalVolatility:
    """Sample variance of the last ``window`` returns (divisor ``window - 1``)."""

    window: int = 21

    def __post_init__(self) -> None:
        if self.window < 2:
            raise ModelError("window must be at least 2")

    @property
    def name(self) -> str:
        """Name of this configuration."""
        return f"HistoricalVolatility({self.window})"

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
            model=self.name,
            origin=returns.index[-1],
            next_variance=float(rolling.iloc[-1]),
            periods_per_year=annualisation(returns),
            _model=self,
            _next=rolling,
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

    @property
    def name(self) -> str:
        """Name of this configuration."""
        return f"EWMA({self.decay})"

    def fit(self, returns: pd.Series) -> FlatVarianceFit:
        """Run the recursion over the returns."""
        values = checked(returns, self.warmup + 1)
        squares = values.to_numpy() ** 2
        path = np.empty(len(squares) - self.warmup + 1)
        path[0] = squares[: self.warmup].mean()
        for step, square in enumerate(squares[self.warmup :]):
            path[step + 1] = self.decay * path[step] + (1 - self.decay) * square
        return FlatVarianceFit(
            model=self.name,
            origin=values.index[-1],
            next_variance=float(path[-1]),
            periods_per_year=annualisation(returns),
            _model=self,
            _next=pd.Series(path, index=values.index[self.warmup - 1 :], name="variance"),
        )
