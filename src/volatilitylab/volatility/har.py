"""Heterogeneous autoregressive (HAR) model of a measured variance."""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

import numpy as np
import pandas as pd

from volatilitylab.core.errors import ModelError, ModelWarning
from volatilitylab.core.forecasts import VarianceForecast
from volatilitylab.core.returns import annualisation, checked, positive_integer, steps

MINIMUM_DAYS = 100


@dataclass(frozen=True, slots=True)
class HARDiagnostics:
    """Quality of the regression. A persistence of 1 or more has no long-run variance."""

    persistence: float
    r_squared: float
    observations: int


@dataclass(frozen=True, slots=True, eq=False)
class HARFit:
    """Estimated HAR model.

    ``parameters`` holds ``const``, one ``beta[k]`` per mean over ``k`` periods, the ``scale``
    that brings the measure to the level of the squared returns, and the ``floor`` under every
    forecast.
    """

    model: str
    origin: Hashable
    parameters: Mapping[str, float]
    diagnostics: HARDiagnostics
    periods_per_year: int | None
    _model: HARModel = field(repr=False)
    _variance: pd.Series = field(repr=False)

    @property
    def conditional_variance(self) -> pd.Series:
        """Variance of each period given the periods before it.

        The parameters are estimated on the whole sample, so it is not an out-of-sample
        forecast.
        """
        table = self.rolling_forecast(1, len(self._variance) - max(self._model.lags) + 1)
        variance: pd.Series = table[1].shift(1).iloc[1:]
        return variance.rename("variance")

    def forecast(self, horizon: int = 1) -> VarianceForecast:
        """Forecast the variance of the next periods. Each step reads the forecasts before it."""
        return VarianceForecast(
            model=self.model,
            origin=self.origin,
            variance=self.rolling_forecast(horizon).iloc[-1].rename("variance"),
            periods_per_year=self.periods_per_year,
        )

    def rolling_forecast(self, horizon: int = 1, dates: int = 1) -> pd.DataFrame:
        """Forecast from each of the last ``dates`` dates, with one column per step."""
        columns = steps(positive_integer("horizon", horizon))
        lags = self._model.lags
        known = len(self._variance) - max(lags) + 1
        if positive_integer("dates", dates) > known:
            raise ModelError(f"only {known} dates have a forecast")
        past = _windows(self._variance.to_numpy(), max(lags))[-dates:]
        path = np.hstack([past, np.empty((dates, horizon))])
        for now in range(max(lags), path.shape[1]):
            following = np.full(dates, self.parameters["const"])
            for lag in lags:
                following += self.parameters[f"beta[{lag}]"] * path[:, now - lag : now].mean(axis=1)
            path[:, now] = np.maximum(following, self.parameters["floor"])
        return pd.DataFrame(
            path[:, max(lags) :], index=self._variance.index[-dates:], columns=columns
        )

    def apply(self, returns: pd.Series) -> HARFit:
        """Run the model over other returns without estimating it again."""
        values = checked(returns, max(self._model.lags))
        return replace(
            self,
            origin=values.index[-1],
            periods_per_year=annualisation(returns),
            _variance=self._model.at(values.index) * self.parameters["scale"],
        )


@dataclass(frozen=True, slots=True, eq=False)
class HARModel:
    """HAR model of Corsi (2009), a regression on past means of a measured variance.

    ``variance[t] = const + sum(beta[k] * mean(variance[t-k], ..., variance[t-1]))`` for each
    ``k`` in ``lags``: by default the last day, week and month of an exchange. It is called
    HAR-RV when ``measure`` is a realized variance.

    ``measure`` has a name, and one value for each date of the returns. ``fit`` and ``apply``
    only read it at the dates of the returns they receive. Within the estimation sample, it is
    multiplied by a constant so that its mean equals the mean squared return, because a measure
    of the session leaves out the night.
    """

    measure: pd.Series
    lags: tuple[int, ...] = (1, 5, 22)

    def __post_init__(self) -> None:
        if not isinstance(self.measure, pd.Series) or self.measure.name is None:
            raise ModelError("the measure must be a pandas Series with a name")
        if not self.measure.index.is_unique:
            raise ModelError(f"{self.measure.name} has two values for the same date")
        for lag in self.lags:
            positive_integer("lags", lag)
        if not self.lags or list(self.lags) != sorted({*self.lags}):
            raise ModelError(f"lags must increase, without repetition, got {self.lags}")

    @property
    def name(self) -> str:
        """Name of this configuration."""
        return f"HAR({','.join(map(str, self.lags))}) on {self.measure.name}"

    def at(self, dates: pd.Index) -> pd.Series:
        """Measure at some dates, or an error if a date has no positive value."""
        values = self.measure.reindex(dates).astype(float)
        unusable = values.index[~(np.isfinite(values) & (values > 0))]
        if len(unusable):
            first = unusable[0].date() if isinstance(unusable[0], pd.Timestamp) else unusable[0]
            raise ModelError(
                f"{self.measure.name} has no positive value on {len(unusable)} dates, "
                f"the first is {first}. Leave them out of the returns"
            )
        return values

    def fit(self, returns: pd.Series) -> HARFit:
        """Estimate the regression by least squares."""
        longest = max(self.lags)
        values = checked(returns, longest + MINIMUM_DAYS)
        measured = self.at(values.index)
        if np.ptp(measured.to_numpy()) == 0:
            raise ModelError(f"{self.measure.name} is constant, there is nothing to model")
        # Least squares on a mean of 1, whatever the unit of the returns.
        level = float((values**2).mean())
        relative = (measured / measured.mean()).to_numpy()
        past = _windows(relative[:-1], longest)
        design = np.column_stack(
            [np.ones(len(past)), *(past[:, -lag:].mean(axis=1) for lag in self.lags)]
        )
        target = relative[longest:]
        coefficients, *_ = np.linalg.lstsq(design, target)
        residuals = target - design @ coefficients
        betas = {
            f"beta[{lag}]": float(value)
            for lag, value in zip(self.lags, coefficients[1:], strict=True)
        }
        persistence = sum(betas.values())
        if persistence >= 1:
            warnings.warn(
                f"{self.name}: persistence is {persistence:.4f}, long horizons are unreliable",
                ModelWarning,
                stacklevel=2,
            )
        scale = level / float(measured.mean())
        return HARFit(
            model=self.name,
            origin=values.index[-1],
            parameters=MappingProxyType(
                {
                    "const": float(coefficients[0]) * level,
                    **betas,
                    "scale": scale,
                    "floor": float(relative.min()) * level,
                }
            ),
            diagnostics=HARDiagnostics(
                persistence=persistence,
                r_squared=1 - float(residuals.var() / target.var()),
                observations=len(target),
            ),
            periods_per_year=annualisation(returns),
            _model=self,
            _variance=measured * scale,
        )


def _windows(values: np.ndarray, size: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(values, size)
