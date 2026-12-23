"""Volatility models corrected by boosted trees."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from volatilitylab.core.errors import ModelError
from volatilitylab.core.forecasts import FittedVolatilityModel, VarianceForecast, VolatilityModel
from volatilitylab.core.measures import check_lags, check_measure, measured, windows
from volatilitylab.core.returns import annualisation, checked, positive_integer

TREES = 200
LEARNING_RATE = 0.1
SMALLEST_LEAF = 0.05
BLOCKS = 5
MINIMUM_DATES = 250
SMALLEST_RATIO = 1e-12

Values = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class BoostedDiagnostics:
    """What the trees add, for each part of the horizon, such as ``"1"`` or ``"2-5"``.

    ``trees`` counts the trees that were kept. ``gain`` is the mean QLIKE they saved on dates
    left out of their estimation. Without any gain there is no tree, and the forecasts are those
    of the base model. The same dates chose the number of trees, so this gain is optimistic:
    ``walk_forward`` measures the real one.
    """

    trees: Mapping[str, int]
    gain: Mapping[str, float]
    observations: int


@dataclass(frozen=True, slots=True, eq=False)
class BoostedFit:
    """Estimated model, with the fit of its ``base`` model."""

    model: str
    origin: Hashable
    base: FittedVolatilityModel
    diagnostics: BoostedDiagnostics
    periods_per_year: int | None
    _model: BoostedModel = field(repr=False)
    _past: _Past = field(repr=False)
    _corrections: Mapping[tuple[int, int], _Correction | None] = field(repr=False)

    @property
    def conditional_variance(self) -> pd.Series:
        """Variance of each period given the periods before it.

        The parameters and the trees are estimated on the whole sample, so it is not an
        out-of-sample forecast.
        """
        variance: pd.Series = self.rolling_forecast(1, self._past.dates)[1].shift(1).iloc[1:]
        return variance.rename("variance")

    def forecast(self, horizon: int = 1) -> VarianceForecast:
        """Forecast the variance of the next periods."""
        forecast = self.base.forecast(horizon)
        variance = forecast.variance * self._factors(horizon, 1)[0]
        return replace(forecast, model=self.model, variance=variance)

    def rolling_forecast(self, horizon: int = 1, dates: int = 1) -> pd.DataFrame:
        """Forecast from each of the last ``dates`` dates, with one column per step."""
        return self.base.rolling_forecast(horizon, dates) * self._factors(horizon, dates)

    def apply(self, returns: pd.Series) -> BoostedFit:
        """Run the model over other returns without estimating it again."""
        values = checked(returns, max(self._model.used_lags))
        base = self.base.apply(returns)
        return replace(
            self,
            origin=values.index[-1],
            base=base,
            periods_per_year=annualisation(returns),
            _past=self._model.past(base, values, self._past.level, self._past.scale),
        )

    def inputs(self, step: int = 1) -> pd.DataFrame:
        """Everything the trees of a step read at each date.

        - ``volatility[k]`` is the measured volatility of the last ``k`` periods, divided by the
          volatility that the base model forecasts.
        - ``return[k]`` is their total return, in units of the same forecast.
        - ``level`` is this forecast, divided by the volatility of the estimation sample.
        """
        first, last = self._part(step)
        dates = self._past.dates
        table = self._past.table(_mean_forecast(self.base, first, last, dates))
        index = self.base.rolling_forecast(1, dates).index
        return pd.DataFrame(table, index=index, columns=list(self._past.names))

    def effect(self, name: str, step: int = 1, at: Sequence[float] | None = None) -> pd.Series:
        """Show how one input moves the forecast of a step, the others being equal.

        Each value is the factor applied to the forecast, divided by the factor at the median of
        the input. As a tree reads a single input, the whole correction is the product of the
        effects, up to a constant.

        Args:
            name: Column of :meth:`inputs`.
            step: Step of the horizon.
            at: Values of the input. By default, all those of the returns of this fit.
        """
        inputs = self.inputs(step)
        if name not in inputs:
            raise ModelError(f"no input named {name!r}, use one of {list(inputs)}")
        values = np.sort(inputs[name]) if at is None else np.asarray(at, dtype=float)
        correction = self._corrections[self._part(step)]
        factors = np.ones(len(values))
        if correction is not None:
            median = inputs.median().to_frame().T
            table = pd.concat([median] * (len(values) + 1), ignore_index=True)
            table.loc[1:, name] = values
            reference, *moved = correction.factors(table.to_numpy())
            factors = np.array(moved) / reference
        return pd.Series(factors, index=pd.Index(values, name=name), name="factor")

    def _part(self, step: int) -> tuple[int, int]:
        """First and last steps of the part of the horizon that holds a step."""
        positive_integer("step", step)
        for first, last in self._corrections:
            if step <= last:
                return first, last
        raise ModelError(
            f"{self.model} was estimated for horizons up to {self._model.horizon}, "
            f"pass horizon={step} to BoostedModel"
        )

    def _factors(self, horizon: int, dates: int) -> Values:
        """Correction of the base forecast at each date and step."""
        _, reached = self._part(horizon)
        if dates > self._past.dates:
            raise ModelError(f"only {self._past.dates} dates have a forecast")
        factors = np.ones((dates, reached))
        for (first, last), correction in self._corrections.items():
            if last <= reached and correction is not None:
                table = self._past.table(_mean_forecast(self.base, first, last, dates))
                factors[:, first - 1 : last] = correction.factors(table)[:, None]
        return factors[:, :horizon]


@dataclass(frozen=True, slots=True, eq=False)
class BoostedModel:
    """Model whose forecasts are corrected by small decision trees, estimated by boosting.

    Each forecast of ``base`` is multiplied by a factor that depends on the variance and the
    returns of the last periods. Every tree asks one question about one of them.

    Args:
        base: Model to correct.
        horizon: Longest horizon to forecast. The next period, then the periods up to each lag,
            have their own trees.
        measure: Variance of each period, which the trees read and learn to forecast. The
            measure of ``base`` by default, or squared returns if it has none.
        lags: Numbers of past periods the trees look at. The lags of ``base`` by default, or 1, 5
            and 22 if it has none.
    """

    base: VolatilityModel
    horizon: int = 1
    measure: pd.Series | None = None
    lags: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        try:
            import sklearn.ensemble  # noqa: F401
        except ImportError as error:
            raise ImportError(
                "install the machine learning extra: pip install 'volatilitylab[ml]'"
            ) from error
        positive_integer("horizon", self.horizon)
        if self.measure is not None:
            check_measure(self.measure)
        check_lags(self.used_lags)

    @property
    def name(self) -> str:
        """Name of this configuration."""
        source = "" if self.measure is None else f" on {self.measure.name}"
        return f"{self.base.name} + trees{source}"

    @property
    def used_measure(self) -> pd.Series | None:
        """Measure given by the caller, or that of the base model."""
        measure: pd.Series | None = self.measure
        return measure if measure is not None else getattr(self.base, "measure", None)

    @property
    def used_lags(self) -> tuple[int, ...]:
        """Lags given by the caller, or those of the base model."""
        lags: tuple[int, ...] | None = self.lags
        return lags if lags is not None else getattr(self.base, "lags", (1, 5, 22))

    def fit(self, returns: pd.Series) -> BoostedFit:
        """Estimate the base model, then the trees."""
        values = checked(returns, 1)
        base = self.base.fit(returns)
        past = self.past(base, values, float((values**2).mean()))
        needed = MINIMUM_DATES + 4 * self.horizon
        if past.dates < needed:
            raise ModelError(
                f"at least {len(values) + needed - past.dates} returns are needed, "
                f"got {len(values)}"
            )
        corrections, trees, gain = {}, {}, {}
        ends = [lag for lag in self.used_lags if lag < self.horizon] + [self.horizon]
        for first, last in zip([1, *(end + 1 for end in ends[:-1])], ends, strict=True):
            name = f"{first}-{last}" if last > first else f"{first}"
            forecasts = _mean_forecast(base, first, last, past.dates)
            corrections[first, last], trees[name], gain[name] = _learn(past, forecasts, first, last)
        return BoostedFit(
            model=self.name,
            origin=values.index[-1],
            base=base,
            diagnostics=BoostedDiagnostics(
                trees=MappingProxyType(trees),
                gain=MappingProxyType(gain),
                observations=past.dates - 1,
            ),
            periods_per_year=annualisation(returns),
            _model=self,
            _past=past,
            _corrections=MappingProxyType(corrections),
        )

    def past(
        self,
        base: FittedVolatilityModel,
        values: pd.Series,
        level: float,
        scale: float | None = None,
    ) -> _Past:
        """Everything the trees read, except the forecasts of the base model."""
        measure, lags = self.used_measure, self.used_lags
        squares = values**2
        variance = squares if measure is None else measured(measure, values.index)
        scale = scale or level / float(variance.mean())
        return _Past(
            returns=values.to_numpy(),
            squares=squares.to_numpy(),
            variance=variance.to_numpy() * scale,
            lags=lags,
            level=level,
            scale=scale,
            dates=min(len(base.conditional_variance) + 1, len(values) - max(lags) + 1),
        )


@dataclass(frozen=True, slots=True, eq=False)
class _Past:
    """Returns and measured variances known at the last date."""

    returns: Values
    squares: Values
    variance: Values
    lags: tuple[int, ...]
    level: float
    scale: float
    dates: int

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the columns of the table."""
        kinds = ("volatility", "return")
        return (*(f"{kind}[{lag}]" for kind in kinds for lag in self.lags), "level")

    def table(self, forecasts: Values) -> Values:
        """What the trees read at each of the last dates, relative to the forecast they correct."""
        dates = len(forecasts)
        recent = [windows(self.variance, lag)[-dates:].mean(axis=1) for lag in self.lags]
        moves = [windows(self.returns, lag)[-dates:].sum(axis=1) / lag**0.5 for lag in self.lags]
        return np.column_stack(
            [
                *(np.sqrt(variance / forecasts) for variance in recent),
                *(move / np.sqrt(forecasts) for move in moves),
                np.sqrt(forecasts / self.level),
            ]
        )


@dataclass(frozen=True, slots=True, eq=False)
class _Correction:
    """Trees of one part of the horizon, then a line that brings them to the squared returns.

    In logarithms, and relative to the mean variance of the sample, the forecast is
    ``constant + slope * forecast of the trees``.
    """

    trees: Any
    constant: float = 0.0
    slope: float = 1.0

    def factors(self, table: Values) -> Values:
        """Factors that multiply the forecasts of the base model."""
        with _one_thread():
            factors = np.log(self.trees.predict(table))
        base = 2 * np.log(table[:, -1])
        exponent: Values = self.constant + self.slope * (base + factors) - base
        return np.asarray(np.exp(exponent), dtype=float)


def _mean_forecast(base: FittedVolatilityModel, first: int, last: int, dates: int) -> Values:
    """Mean forecast of the base model over some steps, at each of the last dates."""
    path = base.rolling_forecast(last, dates).to_numpy()
    mean: Values = path[:, first - 1 :].mean(axis=1)
    return mean


def _learn(
    past: _Past, forecasts: Values, first: int, last: int
) -> tuple[_Correction | None, int, float]:
    """Correction of the forecasts for some steps, its number of trees and the QLIKE they save."""
    known = past.dates - last
    table, forecasts = past.table(forecasts)[:known], forecasts[:known]
    outcomes, squares = (
        windows(values, last - first + 1)[-known:].mean(axis=1)
        for values in (past.variance, past.squares)
    )
    ratios = np.maximum(outcomes / forecasts, SMALLEST_RATIO)
    with _one_thread():
        count, gain = _best_count(table, ratios, last)
        if not count:
            return None, 0, 0.0
        correction = _Correction(_regressor(count, known).fit(table, ratios))
    if not np.array_equal(outcomes, squares):
        # The measure can be too low on calm days and too high on others. The trees learn it.
        corrected = forecasts * correction.factors(table) / past.level
        correction = _Correction(correction.trees, *_line(corrected, squares / past.level))
    return correction, count, gain


def _best_count(table: Values, ratios: Values, gap: int) -> tuple[int, float]:
    """Number of trees that does best on blocks of dates left out of the estimation.

    The dates closer than ``gap`` to a block are left out too, because their future overlaps
    with its own.
    """
    dates = np.arange(len(ratios))
    losses = np.zeros(TREES + 1)
    for block in np.array_split(dates, BLOCKS):
        others = (dates <= block[0] - gap) | (dates >= block[-1] + gap)
        fitted = _regressor(TREES, int(others.sum())).fit(table[others], ratios[others])
        losses[0] += ratios[block].sum()
        for count, factors in enumerate(fitted.staged_predict(table[block]), start=1):
            losses[count] += (np.log(factors) + ratios[block] / factors).sum()
    best = int(losses.argmin())
    return best, float(losses[0] - losses[best]) / len(ratios)


def _regressor(trees: int, rows: int) -> Any:
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        loss="gamma",  # the same as QLIKE, for a ratio to the base forecast
        learning_rate=LEARNING_RATE,
        max_iter=trees,
        max_leaf_nodes=2,
        min_samples_leaf=max(20, int(SMALLEST_LEAF * rows)),
        early_stopping=False,  # it would draw its validation dates at random
        random_state=0,
    )


def _line(forecasts: Values, squares: Values) -> tuple[float, float]:
    """Constant and slope, in logarithms, that give the lowest QLIKE."""
    from sklearn.linear_model import GammaRegressor

    line = GammaRegressor(alpha=0, solver="newton-cholesky", tol=1e-9, max_iter=100)
    line.fit(np.log(forecasts)[:, None], np.maximum(squares, SMALLEST_RATIO))
    return float(line.intercept_), float(line.coef_[0])


def _one_thread() -> AbstractContextManager[Any]:
    """Keep scikit-learn on one thread.

    More threads save nothing on tables of this size, and several programs that run at the same
    time would wait for each other.
    """
    from threadpoolctl import threadpool_limits

    limits: AbstractContextManager[Any] = threadpool_limits(limits=1, user_api="openmp")
    return limits
