"""GARCH whose level changes for good at a few dates that nobody announced."""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from itertools import product
from math import log
from typing import Literal, NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.optimize import Bounds, minimize
from scipy.signal import lfilter
from scipy.special import digamma, gammaln

from volatilitylab.core.errors import ConvergenceError, ModelError, ModelWarning
from volatilitylab.core.forecasts import VarianceForecast
from volatilitylab.core.mappings import read_only
from volatilitylab.core.returns import annualisation, checked, one_of, positive_integer, steps

FloatArray = npt.NDArray[np.float64]
Mean = Literal["constant", "zero"]

SHORTEST = 50  # returns of a period, below which its level means little
SHARES = (0.001, 0.999)
PERSISTENCES = (0.0, 0.9999)
NUS = (2.05, 500.0)
# The likelihood of returns that never move is infinite. Relative to the whole sample.
SMALLEST_VARIANCE, LARGEST_VARIANCE = 1e-6, 1e6
# Dynamics of the first, approximate search: share of the last shock, persistence and nu.
DYNAMICS = tuple(product((0.05, 0.15), (0.0, 0.8, 0.9, 0.95, 0.98, 0.99), (8.0,)))
LEVELS = 25  # possible levels in this search
MORE = 3  # breaks to try beyond the number that this search advises
NEAR = 5  # days between two dates that are worth trying
EVALUATIONS = 2000  # of the likelihood, before a climb gives up
ANCHORS = 12  # dates where the other parameters are estimated again, to judge every date
# Eo and Morley (2015): twice the log-likelihood that a date may lose in a 95% confidence set.
DATE_LIMIT = -2 * log(1 - 0.95**0.5)


@dataclass(frozen=True, slots=True)
class BreakDiagnostics:
    """Quality of an estimation, with the breaks and without them.

    ``bic_without_breaks`` and ``persistence_without_breaks`` are those of the same GARCH with one
    level. A break that is ignored makes a GARCH look more persistent than it is. Both persistences
    are those of the most likely parameters, before the ``factor`` of each period.
    """

    persistence: float
    persistence_without_breaks: float
    log_likelihood: float
    observations: int
    bic: float
    bic_without_breaks: float


@dataclass(frozen=True, slots=True, eq=False)
class BreakFit:
    """Periods between the breaks, and the GARCH that they share.

    ``periods`` gives the first and last date of each period, its number of returns, their
    ``variance``, and the ``level``: the long-run variance of the GARCH, which the forecasts go to.
    When the persistence is close to 1, the returns say little about the level, which can be far
    from their variance. It is infinite when the ``factor`` brings the persistence to 1 or more.
    ``parameters["level[1]"]`` is the most likely level of the first period, before its factor.

    ``breaks`` gives the first ``date`` of each new level, the ``earliest`` and ``latest`` dates
    that explain the returns almost as well, and the ``gain``: how much the BIC would rise without
    this break, if the others kept their dates. The gain of all of them is
    ``diagnostics.bic_without_breaks - diagnostics.bic``. Periods and breaks use the whole
    estimation, later returns included.
    """

    model: str
    origin: Hashable
    parameters: Mapping[str, float]
    periods: pd.DataFrame
    breaks: pd.DataFrame
    diagnostics: BreakDiagnostics
    periods_per_year: int | None
    _returns: pd.Series = field(repr=False)

    @property
    def conditional_variance(self) -> pd.Series:
        """Variance of each period given the periods before it."""
        level, factor, _, ahead = self._read()
        return pd.Series(level * factor * ahead, index=self._returns.index, name="variance")

    def forecast(self, horizon: int = 1) -> VarianceForecast:
        """Forecast the variance of the next periods, without any new break."""
        return VarianceForecast(
            model=self.model,
            origin=self.origin,
            variance=self.rolling_forecast(horizon).iloc[-1].rename("variance"),
            periods_per_year=self.periods_per_year,
        )

    def rolling_forecast(self, horizon: int = 1, dates: int = 1) -> pd.DataFrame:
        """Forecast from each of the last ``dates`` dates, with one column per step."""
        columns = steps(positive_integer("horizon", horizon))
        if positive_integer("dates", dates) > len(self._returns):
            raise ModelError(f"only {len(self._returns)} dates have a forecast")
        level, factor, squares, ahead = (values[-dates:] for values in self._read())
        alpha, beta = self.parameters["alpha"], self.parameters["beta"]
        rest, following = 1 - alpha - beta, [alpha * squares + beta * ahead]
        following[0] += rest
        for _ in range(horizon - 1):  # the factor is the mean of the squared shocks
            following.append(rest + (alpha * factor + beta) * following[-1])
        return pd.DataFrame(
            (level * factor)[:, None] * np.stack(following, axis=1),
            index=self._returns.index[-dates:],
            columns=columns,
        )

    def apply(self, returns: pd.Series) -> BreakFit:
        """Read other returns with the breaks and the parameters already estimated."""
        values = checked(returns, 1)
        fitted = replace(
            self,
            origin=values.index[-1],
            periods_per_year=annualisation(returns),
            _returns=values,
        )
        fitted._each("level")
        return fitted

    def _each(self, name: str) -> FloatArray:
        """Parameter of the period of each date."""
        try:
            period = pd.Index(self.breaks["date"]).searchsorted(self._returns.index, side="right")
        except TypeError as error:
            raise ModelError("the returns must have the same kind of labels") from error
        values = np.array([self.parameters[f"{name}[{i}]"] for i in self.periods.index])
        each: FloatArray = values[period]
        return each

    def _read(self) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Level and factor of each date, its squared return over the level, and its ``h``."""
        level, given = self._each("level"), self.parameters
        squares = (self._returns.to_numpy() - given["mu"]) ** 2 / level
        return level, self._each("factor"), squares, _filter(squares, given["alpha"], given["beta"])


@dataclass(frozen=True, slots=True)
class BreakModel:
    """GARCH(1,1) with Student t shocks, whose long-run variance changes at a few dates.

    Between two breaks, the variance goes back to the level of the period. The GARCH explains the
    clusters of volatility, so a cluster is not taken for a break. The number of breaks has the
    lowest BIC, where a break costs two parameters: its date and its new level.

    Args:
        maximum: Largest number of breaks.
        minimum: Shortest period, in returns. A shorter episode is not a break.
        mean: ``"constant"`` removes the mean of the returns, and ``"zero"`` does not.
    """

    maximum: int = 8
    minimum: int = 125
    mean: Mean = "constant"

    def __post_init__(self) -> None:
        positive_integer("maximum", self.maximum)
        if positive_integer("minimum", self.minimum) < SHORTEST:
            raise ModelError(f"minimum must be at least {SHORTEST}, got {self.minimum}")
        one_of("mean", self.mean, Mean)

    @property
    def name(self) -> str:
        """Name of this configuration."""
        return "GARCH(1,1)-t with breaks" + (", zero mean" if self.mean == "zero" else "")

    def fit(self, returns: pd.Series) -> BreakFit:
        """Find the best dates for each number of breaks, and keep the number with the best BIC."""
        values = checked(returns, 2 * self.minimum)
        mean = float(values.mean()) if self.mean == "constant" else 0.0
        size, squares = len(values), ((values - mean) ** 2).to_numpy()
        unit = float(squares.mean())
        search = _Search(squares / unit, self.minimum)
        found = search.run(self.maximum)
        alone, best = found[0], min(found, key=search.bic)
        if (np.abs(best.levels) >= -log(SMALLEST_VARIANCE) - 1e-9).any():
            raise ConvergenceError(f"{self.name} has no usable estimate: a period never moves")
        again = search.climb(best.breaks, best.point)
        if again.log_likelihood > best.log_likelihood + 0.01:
            raise ConvergenceError(f"{self.name} has no usable estimate: the search did not end")

        given = _Periods.of(size, best.breaks)
        share, persistence, nu = _dynamics(best.point)
        alpha, beta = share * persistence, (1 - share) * persistence
        shocks = squares / unit * np.exp(-best.levels)[given.period]
        # Student t shocks can put a level too high or too low: take each one from its returns.
        factors = given.means(shocks / _filter(shocks, alpha, beta))
        levels = np.exp(best.levels) * unit
        long_run = levels * factors * _long_run(factors, alpha, beta)
        if np.isinf(long_run[-1]):
            warnings.warn(
                f"{self.name}: persistence is {factors[-1] * alpha + beta:.4f} after the last "
                "break, long horizons are unreliable",
                ModelWarning,
                stacklevel=2,
            )
        dates = [search.dates(best, place) for place in range(len(best.breaks))]
        scale = size * log(unit) + (self.mean == "constant") * log(size)
        return BreakFit(
            model=self.name,
            origin=values.index[-1],
            parameters=read_only(
                {
                    "mu": mean,
                    "alpha": alpha,
                    "beta": beta,
                    "nu": nu,
                    **{f"level[{i}]": float(x) for i, x in enumerate(levels, start=1)},
                    **{f"factor[{i}]": float(x) for i, x in enumerate(factors, start=1)},
                }
            ),
            periods=pd.DataFrame(
                {
                    "start": values.index[given.starts],
                    "end": values.index[[*given.starts[1:] - 1, size - 1]],
                    "returns": given.lengths,
                    "variance": given.means(squares),
                    "level": long_run,
                },
                index=pd.RangeIndex(1, len(levels) + 1, name="period"),
            ),
            breaks=pd.DataFrame(
                {
                    "date": values.index[list(best.breaks)],
                    "earliest": values.index[[first for first, _ in dates]],
                    "latest": values.index[[last for _, last in dates]],
                    "gain": [search.gain(best, place) for place in range(len(best.breaks))],
                },
                index=pd.RangeIndex(1, len(best.breaks) + 1, name="break"),
            ),
            diagnostics=BreakDiagnostics(
                persistence=persistence,
                persistence_without_breaks=_dynamics(alone.point)[1],
                log_likelihood=best.log_likelihood - size / 2 * log(unit),
                observations=size,
                bic=search.bic(best) + scale,
                bic_without_breaks=search.bic(alone) + scale,
            ),
            periods_per_year=annualisation(returns),
            _returns=values,
        )


def _long_run(factors: FloatArray, alpha: float, beta: float) -> FloatArray:
    """Long-run mean of ``h`` in each period, where the squared shocks have this mean."""
    rest = 1 - factors * alpha - beta
    means: FloatArray = np.full(len(factors), np.inf)
    np.divide(1 - alpha - beta, rest, out=means, where=rest > 0)
    return means


class _Periods(NamedTuple):
    """Where each period starts, how long it is, and the period of each return."""

    starts: npt.NDArray[np.int64]
    lengths: npt.NDArray[np.int64]
    period: npt.NDArray[np.int64]

    @classmethod
    def of(cls, size: int, breaks: Iterable[int]) -> _Periods:
        starts = np.array([0, *breaks], dtype=np.int64)
        lengths = np.diff(starts, append=size)
        return cls(starts, lengths, np.repeat(np.arange(len(starts)), lengths))

    def means(self, values: FloatArray) -> FloatArray:
        """Mean of the values of each period."""
        means: FloatArray = np.add.reduceat(values, self.starts) / self.lengths
        return means


class _Peak(NamedTuple):
    """Most likely parameters for some breaks. See :func:`_point` for ``point``."""

    breaks: tuple[int, ...]
    point: FloatArray
    log_likelihood: float

    @property
    def levels(self) -> FloatArray:
        """Logarithm of the level of each period."""
        return self.point[3:]


class _Search:
    """Most likely breaks of returns whose ``squares`` have a mean of 1."""

    def __init__(self, squares: FloatArray, minimum: int) -> None:
        self.squares, self.minimum, self.size = squares, minimum, len(squares)

    def run(self, maximum: int) -> list[_Peak]:
        """Best estimate without a break, then with one more each time."""
        maximum = min(maximum, self.size // self.minimum - 1)
        plans = [self.plan(_point(*dynamics, []), maximum) for dynamics in DYNAMICS]
        advised = int(np.argmin([min(map(self.bic, same)) for same in zip(*plans, strict=True)]))
        found: list[_Peak] = []
        best = advised
        while len(found) <= min(maximum, best + MORE):
            number = len(found)
            rough = sorted((plan[number] for plan in plans), key=_height)
            if number:  # one start for each set of dates
                rough = list({peak.breaks: peak for peak in rough}.values())
            climbed = [self.climb(peak.breaks, peak.point) for peak in rough]
            found.append(self.adjust(max(climbed, key=_height)))
            best = max(advised, int(np.argmin([self.bic(peak) for peak in found])))
        return found

    def bic(self, peak: _Peak) -> float:
        """A break costs its date and its level."""
        return -2 * peak.log_likelihood + (4 + 2 * len(peak.breaks)) * log(self.size)

    def plan(self, point: FloatArray, maximum: int) -> list[_Peak]:
        """Best dates and levels for each number of breaks, when the dynamics are known.

        Dynamic programming over every date and a few levels. It reads each day as if the level had
        always been the same, so the first days after a break are approximate.
        """
        share, persistence, nu = _dynamics(point)
        sums = np.append(0.0, np.cumsum(self.squares))
        means = (sums[self.minimum :] - sums[: -self.minimum]) / self.minimum
        lowest = max(float(means.min()), SMALLEST_VARIANCE)
        levels = np.linspace(log(lowest), log(means.max()), LEVELS)
        shocks = self.squares * np.exp(-levels)[:, None]
        ahead = _filter(shocks, share * persistence, (1 - share) * persistence)
        daily = _likelihood(shocks, ahead, nu) - levels[:, None] / 2
        total = np.pad(np.cumsum(daily, axis=1), ((0, 0), (1, 0)))

        # best[level, day]: the last period has this level, and ends before this day.
        best = total.copy()
        best[:, : self.minimum] = -np.inf
        stages = [(best, best)]
        for _ in range(maximum):
            start = stages[-1][0].max(axis=0) - total
            best = np.full_like(total, -np.inf)
            reached = np.maximum.accumulate(start, axis=1)[:, : -self.minimum]
            best[:, self.minimum :] = total[:, self.minimum :] + reached
            stages.append((best, start))

        peaks = []
        for number in range(maximum + 1):
            end, breaks, chosen = self.size, [], []
            for best, start in reversed(stages[: number + 1]):
                level = int(best[:, end].argmax())
                chosen.append(levels[level])
                if len(chosen) <= number:
                    end = int(start[level, : end - self.minimum + 1].argmax())
                    breaks.append(end)
            height = float(stages[number][0][:, -1].max())
            guess = _point(share, persistence, nu, chosen[::-1])
            peaks.append(_Peak(tuple(breaks[::-1]), guess, height))
        return peaks

    def profile(self, peak: _Peak, place: int) -> tuple[npt.NDArray[np.int64], FloatArray]:
        """Log-likelihood for each date of one break, when nothing else changes."""
        share, persistence, nu = _dynamics(peak.point)
        alpha, beta = share * persistence, (1 - share) * persistence
        start, end = (0, *peak.breaks)[place], (*peak.breaks, self.size)[place + 1]
        given, levels = _Periods.of(self.size, peak.breaks), peak.levels[place : place + 2]
        first = _filter(self.squares * np.exp(-peak.levels)[given.period], alpha, beta)[start]
        shocks = self.squares[start:end] * np.exp(-levels)[:, None]
        old, new = ahead = _filter(shocks, alpha, beta, first)
        daily = _likelihood(shocks, ahead, nu) - levels[:, None] / 2
        days = np.arange(self.minimum, end - start - self.minimum + 1)
        heights = np.cumsum(daily[0])[days - 1] + np.cumsum(daily[1, ::-1])[::-1][days]

        # The variance does not start again after a break, so correct the days that come next.
        fades = beta ** np.arange(self.minimum)
        fades = fades[fades > 0.005]  # what is left out moves the total by less than 0.1
        after = days[:, None] + np.arange(len(fades))
        right = new[after] + (old - new)[days][:, None] * fades
        heights += _likelihood(shocks[1][after], right, nu).sum(axis=1)
        heights -= _likelihood(shocks[1][after], new[after], nu).sum(axis=1)
        days += start
        return days, peak.log_likelihood + heights - heights[days == peak.breaks[place]]

    def adjust(self, peak: _Peak) -> _Peak:
        """Move each break to a better date, until there is none."""
        before = None
        while peak is not before:
            before = peak
            for place in range(len(peak.breaks)):
                days, heights = self.profile(peak, place)
                for _ in range(3):
                    day = int(days[heights.argmax()])
                    heights[np.abs(days - day) < NEAR] = -np.inf
                    peak = max(peak, self.moved(peak, place, day), key=_height)
        return peak

    def moved(self, peak: _Peak, place: int, day: int) -> _Peak:
        """Most likely parameters when one break has another date."""
        if day == peak.breaks[place]:
            return peak
        return self.climb((*peak.breaks[:place], day, *peak.breaks[place + 1 :]), peak.point)

    def gain(self, peak: _Peak, place: int) -> float:
        """How much the BIC would rise without one break."""
        others = (*peak.breaks[:place], *peak.breaks[place + 1 :])
        return self.bic(self.climb(others, np.delete(peak.point, 3 + place))) - self.bic(peak)

    def dates(self, peak: _Peak, place: int) -> tuple[int, int]:
        """First and last date that explain the returns almost as well as the best one."""
        days, heights = self.profile(peak, place)
        for day in np.linspace(days[0], days[-1], ANCHORS).astype(int).tolist():
            heights = np.maximum(heights, self.profile(self.moved(peak, place, day), place)[1])
        close = days[2 * (peak.log_likelihood - heights) <= DATE_LIMIT]
        return int(close[0]), int(close[-1])

    def climb(self, breaks: tuple[int, ...], start: FloatArray) -> _Peak:
        """Most likely parameters for these breaks, from one start."""
        given = _Periods.of(self.size, breaks)
        count = len(given.starts)
        lowest = _point(SHARES[0], PERSISTENCES[0], NUS[1], [log(SMALLEST_VARIANCE)] * count)
        highest = _point(SHARES[1], PERSISTENCES[1], NUS[0], [log(LARGEST_VARIANCE)] * count)
        result = minimize(
            _objective,
            start,
            args=(self.squares, given),
            jac=True,
            # L-BFGS-B needs fewer steps, but wakes up every processor for each of them.
            method="TNC",
            bounds=Bounds(lowest, highest),
            options={"maxfun": EVALUATIONS, "ftol": 1e-10, "gtol": 1e-8, "xtol": 1e-9},
        )
        return _Peak(breaks, result.x, -float(result.fun) * self.size)


def _height(peak: _Peak) -> float:
    return peak.log_likelihood


def _point(share: float, persistence: float, nu: float, levels: Iterable[float]) -> FloatArray:
    """Parameters of a search, written so that a step of the same size means as much for each.

    ``share`` is the weight of the last shock in the persistence, ``alpha / (alpha + beta)``.
    """
    return np.array([10 * share, -log(1 - persistence), 5 / nu, *levels])


def _dynamics(point: FloatArray) -> tuple[float, float, float]:
    """Share of the last shock, persistence and ``nu``, from the parameters of a search."""
    return float(point[0]) / 10, -float(np.expm1(-point[1])), 5 / float(point[2])


def _filter(shocks: FloatArray, alpha: float, beta: float, first: float = 1.0) -> FloatArray:
    """Variance of each period given the periods before it, for a GARCH whose level is 1."""
    news = np.empty_like(shocks)
    news[..., 0] = first
    news[..., 1:] = (1 - alpha - beta) + alpha * shocks[..., :-1]
    ahead: FloatArray = lfilter([1.0], [1.0, -beta], news)
    return ahead


def _likelihood(shocks: FloatArray, ahead: FloatArray, nu: float) -> FloatArray:
    """Log-likelihood of each period, for a GARCH whose level is 1."""
    tails: FloatArray = np.log1p(shocks / ahead / (nu - 2))
    return _constant(nu) - 0.5 * np.log(ahead) - (nu + 1) / 2 * tails


def _constant(nu: float) -> float:
    return float(gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * log(np.pi * (nu - 2)))


def _objective(point: FloatArray, squares: FloatArray, given: _Periods) -> tuple[float, FloatArray]:
    """Minus the mean log-likelihood, and its slope.

    The slope needs one filter forward and one backward, whatever the number of periods. Sums are
    not dot products, whose last digits depend on the number of processor threads.
    """
    share, persistence, nu = _dynamics(point)
    alpha, beta, size = share * persistence, (1 - share) * persistence, len(squares)
    shocks = squares * np.exp(-point[3:])[given.period]
    ahead = _filter(shocks, alpha, beta)
    ratio = shocks / ahead
    tails, weights = np.log1p(ratio / (nu - 2)), (nu + 1) / (nu - 2 + ratio)
    likelihood = (
        size * _constant(nu)
        - (nu + 1) / 2 * tails.sum()
        - 0.5 * np.log(ahead).sum()
        - 0.5 * (given.lengths * point[3:]).sum()
    )
    push = 0.5 * (weights * ratio - 1)
    back = lfilter([1.0], [1.0, -beta], (push / ahead)[::-1])[::-1][1:]
    of_share = persistence * (back * (shocks[:-1] - ahead[:-1])).sum()
    of_persistence = (back * (share * shocks[:-1] + (1 - share) * ahead[:-1] - 1)).sum()
    of_nu = 0.5 * (
        size * (digamma((nu + 1) / 2) - digamma(nu / 2) - 1 / (nu - 2))
        - tails.sum()
        + (weights * ratio).sum() / (nu - 2)
    )
    push[:-1] -= alpha * back * shocks[:-1]
    of_levels = np.add.reduceat(push, given.starts)
    slope = np.array(
        [of_share / 10, (1 - persistence) * of_persistence, -nu * nu / 5 * of_nu, *of_levels]
    )
    return -likelihood / size, -slope / size
