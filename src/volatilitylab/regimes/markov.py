"""Hidden Markov model of volatility: a market that moves between a few regimes nobody sees."""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field, replace
from math import exp, log
from types import MappingProxyType
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, minimize
from scipy.special import digamma, softmax

from volatilitylab.core.errors import ConvergenceError, ModelError, ModelWarning
from volatilitylab.core.forecasts import VarianceForecast
from volatilitylab.core.returns import annualisation, checked, positive_integer, steps
from volatilitylab.regimes.chain import (
    Filtered,
    Parameters,
    Smoothed,
    run_filter,
    smooth,
    weight,
)

NAMES = {
    2: ("low", "high"),
    3: ("low", "normal", "high"),
    4: ("low", "normal", "high", "extreme"),
}
MINIMUM_RETURNS = 100  # for each regime
# The search starts from regimes whose variances differ by these ratios, and that last more or less.
SPREADS = (3.0, 10.0, 40.0)
STAYS = (0.6, 0.9, 0.98)
START_NU = 6.0
FIRST_STEPS = 10
FINALISTS = 5
# The likelihood of returns that repeat one value is infinite in a regime that never moves.
SMALLEST_VARIANCE = 1e-6
LARGEST_LOGIT = 20.0
STEEP = 0.1
# The limits of the arch package. A Student t has no variance below 2, and is almost normal at 500.
SMALLEST_NU, LARGEST_NU = 2.05, 500.0

Mean = Literal["constant", "zero"]
Distribution = Literal["normal", "t"]


@dataclass(frozen=True, slots=True)
class RegimeDiagnostics:
    """Quality of an estimation.

    ``bic`` compares numbers of regimes on the same returns, the lower the better, and
    ``constant_bic`` is the one of a constant variance with the same kind of shocks.
    ``persistence`` is the share of the gap with the long-run variance that remains one period
    later.
    """

    persistence: float
    log_likelihood: float
    observations: int
    bic: float
    constant_bic: float


@dataclass(frozen=True, slots=True, eq=False)
class RegimeFit:
    """Estimated regimes, from the calmest to the most volatile.

    ``regimes`` describes each regime: its ``variance``, its mean ``duration`` in periods, the
    ``share`` of the periods of the estimation that it explains, and how many times it began.
    The last two also use the returns that came later. With ``match_variance``, ``parameters``
    has one ``factor`` per regime, which multiplied its variance. The probabilities do not use it.
    """

    model: str
    origin: Hashable
    parameters: Mapping[str, float]
    regimes: pd.DataFrame
    transitions: pd.DataFrame
    diagnostics: RegimeDiagnostics
    periods_per_year: int | None
    _index: pd.Index = field(repr=False)
    _found: Filtered = field(repr=False)

    @property
    def probabilities(self) -> pd.DataFrame:
        """Probability of each regime at each date, given the returns up to this date.

        The parameters are estimated on the whole sample, so they use later returns. See
        :meth:`RegimeModel.known_probabilities` for what could be known at the time.
        """
        return self._table(self._found.now)

    @property
    def conditional_variance(self) -> pd.Series:
        """Variance of each period given the periods before it."""
        values = self._found.before[:, 0] @ self.regimes["variance"].to_numpy()
        return pd.Series(values, index=self._index, name="variance")

    def smoothed(self) -> pd.DataFrame:
        """Probability of each regime at each date, given every return, later ones included.

        This is the best description of the past, and it can never be a forecast.
        """
        return self._table(smooth(self._found, self.transitions.to_numpy()[None]).probabilities)

    def forecast(self, horizon: int = 1) -> VarianceForecast:
        """Forecast the variance of the next periods, whatever the regime will be."""
        return VarianceForecast(
            model=self.model,
            origin=self.origin,
            variance=self.rolling_forecast(horizon).iloc[-1].rename("variance"),
            periods_per_year=self.periods_per_year,
        )

    def rolling_forecast(self, horizon: int = 1, dates: int = 1) -> pd.DataFrame:
        """Forecast from each of the last ``dates`` dates, with one column per step."""
        ahead = self.forecast_by_regime(horizon)
        known = len(self._index)
        if positive_integer("dates", dates) > known:
            raise ModelError(f"only {known} dates have a forecast")
        return pd.DataFrame(
            self._found.now[-dates:, 0] @ ahead.to_numpy(),
            index=self._index[-dates:],
            columns=ahead.columns,
        )

    def forecast_by_regime(self, horizon: int = 1) -> pd.DataFrame:
        """Forecast the variance of the next periods if the market is in each regime today."""
        columns = steps(positive_integer("horizon", horizon))
        ahead, table = self.regimes["variance"].to_numpy(), []
        for _ in columns:
            ahead = self.transitions.to_numpy() @ ahead
            table.append(ahead)
        return pd.DataFrame(np.column_stack(table), index=self.regimes.index, columns=columns)

    def forecast_probabilities(self, horizon: int = 1) -> pd.DataFrame:
        """Forecast the probability of each regime, with one row per step."""
        rows = steps(positive_integer("horizon", horizon))
        now, table = self._found.now[-1, 0], []
        for _ in rows:
            now = now @ self.transitions.to_numpy()
            table.append(now)
        return pd.DataFrame(np.stack(table), index=rows, columns=self.regimes.index)

    def apply(self, returns: pd.Series) -> RegimeFit:
        """Read other returns with the parameters already estimated."""
        values = checked(returns, 1)
        factors = [self.parameters.get(f"factor[{name}]", 1.0) for name in self.regimes.index]
        given = Parameters(
            np.array([self.parameters["mu"]]),
            self.regimes["variance"].to_numpy()[None] / factors,
            self.transitions.to_numpy()[None],
            np.array([self.parameters["nu"]]) if "nu" in self.parameters else None,
        )
        return replace(
            self,
            origin=values.index[-1],
            periods_per_year=annualisation(returns),
            _index=values.index,
            _found=run_filter(values.to_numpy(), given),
        )

    def _table(self, probabilities: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            probabilities[:, 0], index=self._index, columns=self.regimes.index, copy=True
        )


@dataclass(frozen=True, slots=True)
class RegimeModel:
    """Hidden Markov model of Hamilton (1989), whose regimes only differ by their variance.

    Every return has the same mean. The shocks are normal, or follow a Student t distribution with
    the same degrees of freedom ``nu`` in every regime. The probability to change regime only
    depends on the regime of the day. ``regimes`` is 2, 3 or 4.

    With Student t shocks, the most likely variances can be wrong if the true shocks have another
    distribution. ``match_variance`` takes the variance of each regime from its returns instead.
    """

    regimes: int = 2
    mean: Mean = "constant"
    distribution: Distribution = "normal"
    match_variance: bool = False

    def __post_init__(self) -> None:
        if self.regimes not in NAMES:
            raise ModelError(f"regimes must be 2, 3 or 4, got {self.regimes!r}")
        if self.mean not in ("constant", "zero"):
            raise ModelError(f"mean must be 'constant' or 'zero', got {self.mean!r}")
        if self.distribution not in ("normal", "t"):
            raise ModelError(f"distribution must be 'normal' or 't', got {self.distribution!r}")
        if self.match_variance and self.distribution != "t":
            raise ModelError(
                "match_variance is for Student t shocks: normal shocks already match the variance"
            )

    @property
    def name(self) -> str:
        """Name of this configuration."""
        shocks = "-t" if self.distribution == "t" else ""
        mean = ", zero mean" if self.mean == "zero" else ""
        matched = ", matched variance" if self.match_variance else ""
        return f"HMM({self.regimes}){shocks}{mean}{matched}"

    def fit(self, returns: pd.Series) -> RegimeFit:
        """Search the most likely regimes from several points."""
        values = checked(returns, MINIMUM_RETURNS * self.regimes)
        middle = float(values.mean()) if self.mean == "constant" else 0.0
        level = float(((values - middle) ** 2).mean())
        size, relative = len(values), ((values - middle) / level**0.5).to_numpy()
        nu = START_NU if self.distribution == "t" else None
        best = _search(relative, self.regimes, free=self.mean == "constant", nu=nu)
        if isinstance(best, str):
            raise ConvergenceError(f"{self.name} has no usable estimate: {best}")

        factors = _factors(relative, best) if self.match_variance else np.ones(self.regimes)
        # Extreme shocks can make a regime more volatile than the next one.
        order = np.argsort(best.variances[0] * factors)
        best, factors = _sorted(best, order), factors[order]
        found = run_filter(relative, best)
        past = smooth(found, best.moves)
        likelihood = float(found.log_likelihood[0]) - size / 2 * log(level)
        alone = _climb(relative, _alone(nu), free=self.mean == "constant").log_likelihood
        others = (self.mean == "constant") + (self.distribution == "t")
        constant = -2 * alone + size * log(level) + (1 + others) * log(size)
        bic = -2 * likelihood + (self.regimes**2 + others) * log(size)
        if bic >= constant:
            warnings.warn(
                f"{self.name}: a constant variance explains these returns as well",
                ModelWarning,
                stacklevel=2,
            )
        names = pd.Index(NAMES[self.regimes], name="regime")
        table = _describe(best, past, names, level * factors)
        given = zip(names, factors, strict=True) if self.match_variance else ()
        transitions = pd.DataFrame(best.moves[0], names.rename("from"), names.rename("to"))
        mean = middle + float(best.mean[0]) * level**0.5
        return RegimeFit(
            model=self.name,
            origin=values.index[-1],
            parameters=MappingProxyType(
                {
                    "mu": mean,
                    **{f"variance[{name}]": float(table["variance"][name]) for name in names},
                    **{
                        f"p[{start},{end}]": float(best.moves[0, i, j])
                        for i, start in enumerate(names)
                        for j, end in enumerate(names)
                    },
                    **({} if best.nu is None else {"nu": float(best.nu[0])}),
                    **{f"factor[{name}]": float(factor) for name, factor in given},
                }
            ),
            regimes=table,
            transitions=transitions,
            diagnostics=RegimeDiagnostics(
                persistence=float(np.sort(np.abs(np.linalg.eigvals(best.moves[0])))[-2]),
                log_likelihood=likelihood,
                observations=size,
                bic=bic,
                constant_bic=constant,
            ),
            periods_per_year=annualisation(returns),
            _index=values.index,
            _found=found,
        )

    def known_probabilities(
        self,
        returns: pd.Series,
        *,
        train_size: int = 1000,
        expanding: bool = True,
        refit_every: int = 21,
    ) -> pd.DataFrame:
        """Probability of each regime at each date, as it could be known on that date.

        The parameters are estimated again every ``refit_every`` periods, on returns that are
        already known. The settings are those of :func:`volatilitylab.forecasting.walk_forward`,
        and the first row comes after ``train_size`` returns.
        """
        values = checked(returns, positive_integer("train_size", train_size))
        positive_integer("refit_every", refit_every)
        tables: list[pd.DataFrame] = []
        fitted: RegimeFit | None = None
        for end in range(train_size, len(values) + 1, refit_every):
            begin = 0 if expanding else end - train_size
            try:
                fitted = self.fit(values.iloc[begin:end])
            except ConvergenceError as error:
                if fitted is None:
                    raise
                warnings.warn(
                    f"{self.name}: the estimation on returns up to {values.index[end - 1]} "
                    f"failed and kept the previous parameters: {error}",
                    ModelWarning,
                    stacklevel=2,
                )
            latest = fitted.apply(values.iloc[begin : end + refit_every - 1])
            tables.append(latest.probabilities.iloc[end - begin - 1 :])
        return pd.concat(tables)


def _factors(values: np.ndarray, given: Parameters) -> np.ndarray:
    """Mean squared shock of each regime, which should be 1.

    Each return counts as much as it is likely to come from the regime.
    """
    weights = smooth(run_filter(values, given), given.moves).probabilities[:, 0]
    shocks: np.ndarray = (values - given.mean[0])[:, None] ** 2 / given.variances[0]
    mean: np.ndarray = (weights * shocks).sum(0) / weights.sum(0)
    return mean


def _describe(
    given: Parameters, past: Smoothed, names: pd.Index, level: np.ndarray
) -> pd.DataFrame:
    """Describe each regime of the estimation."""
    moves, leave = past.moves[0], given.moves[0] * (1 - np.eye(len(names)))
    return pd.DataFrame(
        {
            "variance": given.variances[0] * level,
            "duration": 1 / leave.sum(1),
            "share": past.probabilities[:, 0].mean(0),
            "began": past.probabilities[0, 0] + moves.sum(0) - np.diag(moves),
        },
        index=names,
    )


class _Peak(NamedTuple):
    """Where a search stopped."""

    given: Parameters
    log_likelihood: float
    slope: float
    """What one more standard error of a parameter would add to the log-likelihood."""


def _search(
    values: np.ndarray, regimes: int, *, free: bool, nu: float | None = None
) -> Parameters | str:
    """Return the most likely parameters, or what is wrong with every estimate.

    The likelihood has several peaks. A few steps from each start show which ones are promising.
    """
    given = _starts(regimes, nu=nu)
    for _ in range(FIRST_STEPS):
        given = _better(values, given, free=free)
    promising = np.argsort(-run_filter(values, given).log_likelihood)[:FINALISTS]
    peaks = [_climb(values, given.take([start]), free=free) for start in promising]
    flaws = [_flaw(peak) for peak in peaks]
    usable = [peak for peak, flaw in zip(peaks, flaws, strict=True) if flaw is None]
    if not usable:
        return next(flaw for flaw in flaws if flaw)
    best = max(usable, key=lambda peak: peak.log_likelihood).given
    if best.nu is not None and best.nu[0] < 1.001 * SMALLEST_NU:
        return "the shocks are so extreme that they have no variance"
    return _sorted(best, np.argsort(best.variances[0]))


def _sorted(given: Parameters, order: np.ndarray) -> Parameters:
    """Put the regimes in another order."""
    moves = given.moves[:, order][:, :, order]
    return given._replace(variances=given.variances[:, order], moves=moves)


def _starts(regimes: int, *, nu: float | None = None) -> Parameters:
    """Parameters to start from, for values with a mean of 0 and a variance of 1."""
    variances, moves = [], []
    for spread in SPREADS:
        for stay in STAYS:
            row = spread ** np.linspace(0, 1, regimes)
            variances.append(row / row.mean())
            leave = np.full((regimes, regimes), (1 - stay) / (regimes - 1))
            moves.append(leave + np.eye(regimes) * (stay - leave[0, 0]))
    every = None if nu is None else np.full(len(moves), nu)
    return Parameters(np.zeros(len(moves)), np.array(variances), np.array(moves), every)


def _alone(nu: float | None) -> Parameters:
    """One regime: a constant variance."""
    every = None if nu is None else np.array([nu])
    return Parameters(np.zeros(1), np.ones((1, 1)), np.ones((1, 1, 1)), every)


def _better(values: np.ndarray, given: Parameters, *, free: bool) -> Parameters:
    """One step of the algorithm of Baum and Welch, which never lowers the likelihood.

    The degrees of freedom of the shocks stay the same.
    """
    past = smooth(run_filter(values, given), given.moves)
    squares = (values[:, None, None] - given.mean[:, None]) ** 2 / given.variances
    weights = past.probabilities * weight(squares, given.nu)
    mean = given.mean
    if free:
        pulls = weights / given.variances
        mean = np.einsum("tsk,t->s", pulls, values) / pulls.sum((0, 2))
    gaps = (values[:, None] - mean) ** 2
    variances = np.einsum("tsk,ts->sk", weights, gaps) / past.probabilities.sum(0)
    return given._replace(
        mean=mean,
        variances=np.maximum(variances, SMALLEST_VARIANCE),
        moves=past.moves / past.moves.sum(-1, keepdims=True),
    )


def _climb(values: np.ndarray, given: Parameters, *, free: bool) -> _Peak:
    """Climb to the nearest peak, with the exact slope of the likelihood.

    Each parameter moves in units of its rough standard error, which makes the search faster.
    """
    regimes, size, student = given.variances.size, len(values), given.nu is not None
    logits = np.log(np.maximum(given.moves, exp(-LARGEST_LOGIT)))
    room = [] if given.nu is None else [log(given.nu[0] - 2)]
    first = np.concatenate([given.mean, np.log(given.variances[0]), logits.ravel(), room])
    last = 1 + regimes + regimes**2
    past = smooth(run_filter(values, given), given.moves)
    periods, left = past.probabilities[:, 0].sum(0), past.moves[0].sum(1, keepdims=True)
    information = np.concatenate(
        [
            [(periods / given.variances[0]).sum()],
            periods / 2,
            (left * given.moves[0] * (1 - given.moves[0])).ravel(),
            [size / 40] * student,
        ]
    )
    unit = 1 / np.sqrt(np.maximum(information, 1))

    def at(steps: np.ndarray) -> Parameters:
        point = first + steps * unit
        moves = softmax(point[1 + regimes : last].reshape(1, regimes, regimes), axis=-1)
        nu = 2 + np.exp(point[last:]) if student else None
        return Parameters(point[:1], np.exp(point[None, 1 : 1 + regimes]), moves, nu)

    def objective(steps: np.ndarray) -> tuple[float, np.ndarray]:
        here = at(steps)
        found = run_filter(values, here)
        past = smooth(found, here.moves)
        chances, gaps = past.probabilities[:, 0], values[:, None] - here.mean
        squares = gaps**2 / here.variances
        weights = chances * weight(squares, here.nu)
        slope = [
            [(weights * gaps / here.variances).sum()],
            (weights * squares - chances).sum(0) / 2,
            (past.moves - here.moves * past.moves.sum(-1, keepdims=True)).ravel(),
        ]
        if here.nu is not None:
            nu, room = here.nu, here.nu - 2
            level = size * (room * (digamma((nu + 1) / 2) - digamma(nu / 2)) - 1)
            tails = (weights * squares - room * chances * np.log1p(squares / room)).sum()
            slope.append((level + tails) / 2)
        return -float(found.log_likelihood[0]) / size, -np.concatenate(slope) * unit / size

    low, high = np.full((2, len(first)), [[-np.inf], [np.inf]])
    low[1 : 1 + regimes], high[1 : 1 + regimes] = log(SMALLEST_VARIANCE), 2 * log(np.ptp(values))
    low[1 + regimes : last], high[1 + regimes : last] = -LARGEST_LOGIT, LARGEST_LOGIT
    low[last:], high[last:] = log(SMALLEST_NU - 2), log(LARGEST_NU - 2)
    if not free:
        low[0] = high[0] = 0
    result = minimize(
        objective,
        np.zeros(len(first)),
        jac=True,
        method="L-BFGS-B",
        bounds=Bounds((low - first) / unit, (high - first) / unit),
        options={"maxiter": 1000, "ftol": 1e-11, "gtol": 1e-6},
    )
    peak, slopes = at(result.x), np.abs(result.jac)
    if not free:
        slopes[0] = 0
    if peak.nu is not None and not 1.001 * SMALLEST_NU < peak.nu[0] < 0.999 * LARGEST_NU:
        slopes[last] = 0
    return _Peak(peak, -float(result.fun) * size, float(slopes.max()) * size)


def _flaw(peak: _Peak) -> str | None:
    """Say why an estimate cannot be used, or return ``None``."""
    if peak.given.variances.min() < SMALLEST_VARIANCE * 1.01:
        return "one regime hardly moves, as when many returns are the same"
    if peak.slope > STEEP:
        return "the search stopped before it converged"
    return None
