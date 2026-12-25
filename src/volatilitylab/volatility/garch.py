"""Models of the GARCH family, estimated with the ``arch`` library.

``arch`` works best on returns with a variance of 1. The conversion stays inside this module:
every public value is in decimal returns.
"""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from math import exp, inf, lgamma, log, pi, sqrt
from typing import Any, Literal

import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate import APARCH, EGARCH
from arch.utility.exceptions import StartingValueWarning

from volatilitylab.core.callers import FILTERS
from volatilitylab.core.errors import ConvergenceError, ModelError, ModelWarning
from volatilitylab.core.forecasts import VarianceForecast
from volatilitylab.core.mappings import read_only
from volatilitylab.core.returns import annualisation, checked, one_of, positive_integer, steps

MINIMUM_RETURNS = 100
# SciPy stops after 100 by default, which is too early when volatility hardly varies.
MAXIMUM_ITERATIONS = 1000
# Log-likelihoods closer than this count as equal: the order of the searches then decides, and not
# rounding, which depends on the computer.
SAME_LIKELIHOOD = 0.1
# Searches that start beside the best estimate, as long as they find a better one.
CONFIRMATIONS = 3
LOWEST_POWER = 1.0  # of an APARCH, unless its power is free

Mean = Literal["constant", "zero"]
Distribution = Literal["normal", "t"]
Kind = Literal["garch", "egarch", "aparch"]

# A start is alpha, gamma, beta and delta, for returns with a variance of 1. The first search starts
# where ``arch`` proposes, and the next ones from these points. They were chosen by the likelihood
# only, on invented markets and on bitcoin: together, they often reach the highest one found from
# many more points. A slow start matters most: without it, the searches often agree on a lower peak.
_STARTS: Mapping[Kind, tuple[tuple[float, float, float, float], ...]] = {
    "garch": ((0.005, 0.0, 0.99, 2.0), (0.03, 0.10, 0.90, 2.0)),
    "egarch": ((0.02, 0.0, 0.995, 2.0), (0.15, -0.08, 0.96, 2.0)),
    "aparch": (
        (0.10, 0.0, 0.50, 2.0),
        (0.01, 0.0, 0.985, 1.2),
        (0.05, 0.9, 0.94, 1.2),
        (0.05, 0.9, 0.94, 0.5),  # for a free power only
    ),
}
# A shock fades within days. It is also the last resort when no estimate is usable.
_FADING = (0.10, 0.0, 0.50, 2.0)


@dataclass(frozen=True, slots=True)
class FitDiagnostics:
    """Quality of an estimation. A persistence of 1 or more has no long-run variance.

    ``log_likelihood`` is the one of the decimal returns, for the most likely parameters found.

    The likelihood can have several peaks, so the search starts from several points. ``searches``
    counts those that converged to a usable estimate, and ``agreeing`` those that ended within 0.1
    of the best log-likelihood. ``local_maximum`` tells whether a last search, from a point beside
    the estimate, came back to it. None of them proves that no better estimate exists.
    """

    persistence: float
    log_likelihood: float
    observations: int
    searches: int
    agreeing: int
    local_maximum: bool


class _StableEGARCH(EGARCH):
    """EGARCH whose estimation leaves out parameters that make the variance collapse or explode.

    The ``alpha`` add up to 0 or more, so that a larger shock does not lower the variance. The
    ``beta`` add up to ``1 - 1 / returns`` at most: a sample cannot show a longer memory than its
    own length.

    ``arch`` puts an upper limit on the variance of each period, but not on the one of the next
    period. After an extreme day, the forecast of that day would then change once the next return
    is known. So the limit only helps the search, while ``searching`` is true.
    """

    def __init__(self, lags: tuple[int, int, int], returns: int) -> None:
        super().__init__(*lags)
        self._returns = returns
        self.searching = False

    def constraints(self) -> tuple[np.ndarray, np.ndarray]:
        """Rows and limits, where each row times the parameters must reach its limit."""
        size = [0.0] + [1.0] * self.p + [0.0] * (self.o + self.q)
        memory = [0.0] * (1 + self.p + self.o) + [-1.0] * self.q
        return np.array([size, memory]), np.array([0.0, 1 / self._returns - 1])

    def variance_bounds(self, resids: Any, power: float = 2.0) -> np.ndarray:
        """Lowest and highest variance of each period."""
        limits: np.ndarray = super().variance_bounds(resids, power)
        if not self.searching:
            limits[:, 1] = inf
        return limits


class _SmoothAPARCH(APARCH):
    """APARCH whose power is 1 or more.

    Below 1, ``abs(return - mean) ** delta`` has an infinite slope where the mean equals a return.
    The likelihood then has a peak at almost every return, and rounding decides where a search ends.
    """

    def bounds(self, resids: Any) -> list[tuple[float, float]]:
        """Limits of each parameter, where the power comes last."""
        *others, (_, highest) = super().bounds(resids)
        return [*others, (LOWEST_POWER, highest)]


@dataclass(frozen=True, slots=True)
class _Specification:
    """Settings of one ``arch`` model, which reads the returns times ``scale``."""

    name: str
    kind: Kind
    lags: tuple[int, int, int]
    mean: Mean
    distribution: Distribution
    match_variance: bool = False
    free_power: bool = False
    scale: float = 1.0

    def on(self, returns: pd.Series) -> Any:
        p, o, q = self.lags
        model = arch_model(
            returns * self.scale,
            mean=self.mean,
            vol=self.kind,
            p=p,
            o=o,
            q=q,
            dist=self.distribution,
            rescale=False,
        )
        if self.kind == "egarch":
            model.volatility = _StableEGARCH(self.lags, len(returns))
        if self.kind == "aparch" and not self.free_power:
            model.volatility = _SmoothAPARCH(p, o, q)
        return model


@dataclass(frozen=True, slots=True, eq=False)
class GARCHFit:
    """Estimated model of the GARCH family.

    ``conditional_variance`` uses parameters estimated on the whole sample. It describes
    the past and is not an out-of-sample forecast. With ``match_variance``,
    ``parameters["factor"]`` is what multiplied the variance.
    """

    model: str
    kind: Kind
    origin: Hashable
    parameters: Mapping[str, float]
    diagnostics: FitDiagnostics
    periods_per_year: int | None
    _specification: _Specification = field(repr=False)
    _result: Any = field(repr=False)

    @property
    def conditional_variance(self) -> pd.Series:
        """In-sample variance of each period."""
        volatility = self._result.conditional_volatility / self._specification.scale
        variance: pd.Series = volatility**2
        return variance.rename("variance")

    def forecast(
        self, horizon: int = 1, *, seed: int = 0, simulations: int = 10_000
    ) -> VarianceForecast:
        """Forecast the variance of the next periods.

        EGARCH and APARCH have no closed form beyond one step, so longer horizons are
        simulated. ``seed`` and ``simulations`` only matter in that case, and are recorded.
        """
        table = self.rolling_forecast(horizon, seed=seed, simulations=simulations)
        simulated = self._simulated(horizon)
        return VarianceForecast(
            model=self.model,
            origin=self.origin,
            variance=table.iloc[-1].rename("variance"),
            periods_per_year=self.periods_per_year,
            method="simulation" if simulated else "analytic",
            seed=seed if simulated else None,
            simulations=simulations if simulated else None,
        )

    def rolling_forecast(
        self, horizon: int = 1, dates: int = 1, *, seed: int = 0, simulations: int = 10_000
    ) -> pd.DataFrame:
        """Forecast from each of the last ``dates`` dates, with one column per step.

        The parameters stay the same. See :meth:`forecast` for ``seed`` and ``simulations``. The
        variance starts from a mean of the first 75 squared returns, less their mean, where each
        one weighs 6% less than the one before. So the forecasts of the first 74 dates of the
        sample also depend on a few later returns.
        """
        columns = steps(positive_integer("horizon", horizon))
        known, unit = len(self._result.conditional_volatility), self._specification.scale**2
        if positive_integer("dates", dates) > known:
            raise ModelError(f"only {known} dates have a forecast")
        if not self._simulated(horizon):
            raw: pd.DataFrame = self._result.forecast(horizon=horizon, start=known - dates).variance
            return (raw / unit).set_axis(columns, axis=1)
        draws = _shocks(
            seed,
            self.parameters.get("nu"),
            (horizon - 1, positive_integer("simulations", simulations)),
        )
        past = max(self._specification.lags) - 1
        if dates > known - past:
            raise ModelError(f"only {known - past} dates have a forecast beyond one step")
        # The conditional volatility of ``arch`` starts from a mean that includes the later returns.
        # Its forecasts of step 1 only do so on the first dates (see the docstring), and they are
        # the variances of the next periods.
        first = self._result.forecast(horizon=1, start=known - dates - past).variance
        table = self._simulate(first.to_numpy(), past, draws) / unit
        return pd.DataFrame(table, index=first.index[past:], columns=columns)

    def _simulate(self, first: np.ndarray, past: int, draws: np.ndarray) -> np.ndarray:
        """Mean variance at each step, from the variance of step 1 and a row of shocks per step.

        ``first`` starts ``past`` periods before the first date, because the models with several
        lags read these variances too. Every date uses the same shocks, so two dates only differ
        by what was known.
        """
        raw = _raw(self._result)
        alphas, gammas, betas = (_values(raw, name) for name in ("alpha", "gamma", "beta"))
        logarithmic, delta = self.kind == "egarch", raw.get("delta", 0.0)

        def level(variance: np.ndarray) -> np.ndarray:
            return np.log(variance) if logarithmic else variance ** (delta / 2)

        # Column vectors hold what is known at each date, and row vectors the simulated shocks.
        dates = len(first) - past
        variances = [first[start : start + dates] for start in range(past + 1)]
        levels: list[Any] = [level(variance) for variance in variances]
        # A variance is known one period before the return that it describes.
        residuals = np.asarray(self._result.resid)[len(self._result.resid) - len(first) + 1 :, None]
        shocks = [
            residuals[start : start + dates] / np.sqrt(variance)
            for start, variance in enumerate(variances[:past])
        ] + [row[None, :] for row in draws]

        means = [variances[-1][:, 0]]
        for now in range(past, past + len(draws)):
            following = np.full((dates, 1), raw["omega"])
            for lag, beta in enumerate(betas):
                following = following + beta * levels[now - lag]
            for lag, (alpha, gamma) in enumerate(zip_longest(alphas, gammas, fillvalue=0.0)):
                z = shocks[now - lag]
                if logarithmic:
                    following = following + alpha * (np.abs(z) - sqrt(2 / pi)) + gamma * z
                else:
                    following = (
                        following + alpha * (np.abs(z) - gamma * z) ** delta * levels[now - lag]
                    )
            levels.append(following)
            levels[now - past] = None  # read for the last time, and large
            variance = np.exp(following) if logarithmic else following ** (2 / delta)
            means.append(variance.mean(axis=1))
        return np.stack(means, axis=1)

    def _simulated(self, horizon: int) -> bool:
        return self.kind != "garch" and horizon > 1

    def apply(self, returns: pd.Series) -> GARCHFit:
        """Run the model over other returns without estimating it again.

        ``parameters`` and ``diagnostics`` still describe the original estimation.
        """
        values = checked(returns, MINIMUM_RETURNS)
        return replace(
            self,
            origin=values.index[-1],
            periods_per_year=annualisation(returns),
            _result=self._specification.on(values).fix(self._result.params),
        )


@dataclass(frozen=True, slots=True)
class GARCHModel:
    """GARCH(p, q).

    ``variance[t] = omega + sum(alpha[i] * shock[t-i] ** 2) + sum(beta[j] * variance[t-j])``
    with ``p`` shock lags and ``q`` variance lags.

    With Student t shocks, the most likely level of the variance can be wrong if the true shocks
    have another distribution. ``match_variance`` takes it from the squared returns instead.
    """

    p: int = 1
    q: int = 1
    mean: Mean = "constant"
    distribution: Distribution = "normal"
    match_variance: bool = False

    def __post_init__(self) -> None:
        if self.p < 1 or self.q < 0:
            raise ModelError("GARCH needs p >= 1 and q >= 0")
        _check_choices(self.mean, self.distribution)
        _check_matching(self.match_variance, self.distribution)

    @property
    def name(self) -> str:
        """Name of this configuration."""
        base = f"GARCH({self.p},{self.q})"
        return _name(base, self.mean, self.distribution, self.match_variance)

    def fit(self, returns: pd.Series) -> GARCHFit:
        """Estimate the parameters by maximum likelihood."""
        lags = (self.p, 0, self.q)
        settings = (self.mean, self.distribution, self.match_variance)
        return _estimate(returns, _Specification(self.name, "garch", lags, *settings))


@dataclass(frozen=True, slots=True)
class GJRGARCHModel:
    """GJR-GARCH(p, o, q), where ``o`` counts the lags that react more to losses.

    It adds ``sum(gamma[k] * shock[t-k] ** 2)`` to the GARCH variance, only after negative
    shocks. A positive ``gamma`` means that losses raise volatility more than gains.
    ``match_variance`` is the option of :class:`GARCHModel`.
    """

    p: int = 1
    o: int = 1
    q: int = 1
    mean: Mean = "constant"
    distribution: Distribution = "normal"
    match_variance: bool = False

    def __post_init__(self) -> None:
        if self.p < 1 or self.o < 1 or self.q < 0:
            raise ModelError("GJR-GARCH needs p >= 1, o >= 1 and q >= 0")
        _check_choices(self.mean, self.distribution)
        _check_matching(self.match_variance, self.distribution)

    @property
    def name(self) -> str:
        """Name of this configuration."""
        base = f"GJR-GARCH({self.p},{self.o},{self.q})"
        return _name(base, self.mean, self.distribution, self.match_variance)

    def fit(self, returns: pd.Series) -> GARCHFit:
        """Estimate the parameters by maximum likelihood."""
        lags = (self.p, self.o, self.q)
        settings = (self.mean, self.distribution, self.match_variance)
        return _estimate(returns, _Specification(self.name, "garch", lags, *settings))


@dataclass(frozen=True, slots=True)
class EGARCHModel:
    """EGARCH(p, o, q), where ``o`` counts the asymmetric lags.

    With ``z = shock / volatility``: ``log variance[t] = omega
    + sum(alpha[i] * (abs(z[t-i]) - sqrt(2 / pi))) + sum(gamma[k] * z[t-k])
    + sum(beta[j] * log variance[t-j])``. A negative ``gamma`` means that losses raise
    volatility more than gains.
    """

    p: int = 1
    o: int = 1
    q: int = 1
    mean: Mean = "constant"
    distribution: Distribution = "normal"

    def __post_init__(self) -> None:
        if self.p < 1 or self.o < 0 or self.q < 0:
            raise ModelError("EGARCH needs p >= 1, o >= 0 and q >= 0")
        _check_choices(self.mean, self.distribution)

    @property
    def name(self) -> str:
        """Name of this configuration."""
        return _name(f"EGARCH({self.p},{self.o},{self.q})", self.mean, self.distribution)

    def fit(self, returns: pd.Series) -> GARCHFit:
        """Estimate the parameters by maximum likelihood."""
        lags = (self.p, self.o, self.q)
        return _estimate(
            returns, _Specification(self.name, "egarch", lags, self.mean, self.distribution)
        )


@dataclass(frozen=True, slots=True)
class APARCHModel:
    """APARCH(p, o, q), a GARCH whose power ``delta`` is estimated instead of fixed at 2.

    ``volatility[t] ** delta = omega
    + sum(alpha[i] * (abs(shock[t-i]) - gamma[i] * shock[t-i]) ** delta)
    + sum(beta[j] * volatility[t-j] ** delta)``, where the first ``o`` lags have a
    ``gamma``. A positive ``gamma`` means that losses raise volatility more than gains.

    The power is 1 or more. Below, the likelihood has a peak at almost every return, and the
    estimate can depend on the computer. ``free_power=True`` allows any power from 0.05 to 4, as in
    ``arch``.
    """

    p: int = 1
    o: int = 1
    q: int = 1
    mean: Mean = "constant"
    distribution: Distribution = "normal"
    free_power: bool = False

    def __post_init__(self) -> None:
        if self.p < 1 or not 0 <= self.o <= self.p or self.q < 0:
            raise ModelError("APARCH needs p >= 1, 0 <= o <= p and q >= 0")
        _check_choices(self.mean, self.distribution)

    @property
    def name(self) -> str:
        """Name of this configuration."""
        name = _name(f"APARCH({self.p},{self.o},{self.q})", self.mean, self.distribution)
        return name + (", free power" if self.free_power else "")

    def fit(self, returns: pd.Series) -> GARCHFit:
        """Estimate the parameters by maximum likelihood."""
        lags = (self.p, self.o, self.q)
        specification = _Specification(
            self.name, "aparch", lags, self.mean, self.distribution, free_power=self.free_power
        )
        return _estimate(returns, specification)


def _name(base: str, mean: Mean, distribution: Distribution, matched: bool = False) -> str:
    shocks = "-t" if distribution == "t" else ""
    options = (", zero mean" if mean == "zero" else "", ", matched variance" if matched else "")
    return base + shocks + "".join(options)


def _check_choices(mean: Mean, distribution: Distribution) -> None:
    """The simulations and the units of the parameters are only right for these choices."""
    one_of("mean", mean, Mean)
    one_of("distribution", distribution, Distribution)


def _check_matching(matched: bool, distribution: Distribution) -> None:
    if matched and distribution != "t":
        raise ModelError(
            "match_variance is for Student t shocks: normal shocks already match the variance"
        )


def _shocks(seed: int, degrees: float | None, size: tuple[int, int]) -> np.ndarray:
    """Draw unit-variance shocks, normal or Student t."""
    generator = np.random.default_rng(seed)
    if degrees is None:
        return generator.standard_normal(size)
    return generator.standard_t(degrees, size) * sqrt((degrees - 2) / degrees)


def _estimate(returns: pd.Series, specification: _Specification) -> GARCHFit:
    values = checked(returns, MINIMUM_RETURNS)
    name, kind = specification.name, specification.kind
    mean = float(values.mean()) if specification.mean == "constant" else 0.0
    scale = 1 / sqrt(float(((values - mean) ** 2).mean()))
    specification = replace(specification, scale=scale)
    model = specification.on(values)
    if kind == "egarch":
        model.volatility.searching = True
    result, searches, agreeing, confirmed = _most_likely(
        model, specification, mean * scale, len(values)
    )
    if kind == "egarch":
        model.volatility.searching = False
        result = model.fix(result.params)
    raw = _raw(result)
    likelihood = float(result.loglikelihood) + len(values) * log(scale)
    matching: dict[str, float] = {}
    if specification.match_variance:
        # The mean of the squared shocks should be 1. It has almost the lowest QLIKE.
        factor = float((np.asarray(result.std_resid) ** 2).mean())
        result, matching = model.fix(_multiplied(result.params, factor)), {"factor": factor}
        raw = _raw(result)
    persistence = _persistence(raw, kind)
    if persistence >= 1:
        warnings.warn(
            f"{name}: persistence is {persistence:.4f}, long horizons are unreliable",
            ModelWarning,
            stacklevel=3,
        )
    if not confirmed:
        warnings.warn(
            f"{name}: the last search did not confirm the estimate, a better one may exist",
            ModelWarning,
            stacklevel=3,
        )
    return GARCHFit(
        model=name,
        kind=kind,
        origin=values.index[-1],
        parameters=read_only(_decimal(raw, kind, scale) | matching),
        diagnostics=FitDiagnostics(
            persistence, likelihood, len(values), searches, agreeing, local_maximum=confirmed
        ),
        periods_per_year=annualisation(returns),
        _specification=specification,
        _result=result,
    )


def _most_likely(
    model: Any, specification: _Specification, mean: float, count: int
) -> tuple[Any, int, int, bool]:
    """Search from several starts, and keep the most likely usable estimate.

    Only the likelihood of the ``count`` returns given to ``fit`` chooses. The other values are the
    last three of :class:`FitDiagnostics`.
    """
    constant = -count / 2 * (log(2 * pi) + 1)
    found: list[Any] = []
    flaws = []

    def search(start: list[float] | None) -> Any:
        """Return a usable estimate, or None."""
        with FILTERS, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # ``arch`` replaces a start that breaks a limit by its own, already searched.
            warnings.simplefilter("error", StartingValueWarning)
            try:
                result = model.fit(
                    disp="off",
                    show_warning=False,
                    starting_values=start,
                    options={"maxiter": MAXIMUM_ITERATIONS},
                )
            except StartingValueWarning:
                flaws.append("a start is outside the limits of the parameters")
                return None
        flaw = _flaw(result, _raw(result), specification.kind, constant)
        if flaw is not None:
            flaws.append(flaw)
            return None
        return result

    fading = _start(specification, mean, count, _FADING)
    points = [
        point
        for point in _STARTS[specification.kind]
        if specification.free_power or point[-1] >= LOWEST_POWER
    ]
    for start in (None, *(_start(specification, mean, count, point) for point in points)):
        result = search(start)
        if result is not None:
            found.append(result)
    if not found:
        result = search(fading)
        if result is None:
            raise ConvergenceError(f"{specification.name} has no usable estimate: {flaws[-1]}")
        found.append(result)

    def close() -> list[Any]:
        """Estimates as likely as the best one, in the order of the searches."""
        top = max(result.loglikelihood for result in found)
        return [result for result in found if result.loglikelihood >= top - SAME_LIKELIHOOD]

    confirmed = False
    for _ in range(CONFIRMATIONS):
        best = close()[0]
        # ``arch`` refuses a start on a limit, so this one is 1% closer to a point inside.
        beside = [0.99 * x + 0.01 * y for x, y in zip(best.params, fading, strict=True)]
        result = search(beside)
        change = -inf if result is None else result.loglikelihood - best.loglikelihood
        confirmed = abs(change) <= SAME_LIKELIHOOD
        if change <= SAME_LIKELIHOOD:  # back to the estimate, or a search that ended lower
            break
        found.append(result)
    return close()[0], len(found), len(close()), confirmed


def _start(
    specification: _Specification,
    mean: float,
    count: int,
    point: tuple[float, float, float, float],
) -> list[float]:
    """Parameters of returns with a variance of 1, from a point of ``_STARTS``."""
    (alpha, gamma, beta, delta), (p, o, q) = point, specification.lags
    kind = specification.kind
    if kind == "garch" and not o:
        alpha += gamma / 2  # as much reaction, without a difference between losses and gains
    beta = beta if q else 0.0
    if kind == "egarch":
        beta = min(beta, 1 - 2 / count)  # inside the limit of ``_StableEGARCH``
    omega = max(1 - alpha - beta - (gamma / 2 if kind == "garch" and o else 0.0), 0.01)
    return [
        *([mean] if specification.mean == "constant" else []),
        0.0 if kind == "egarch" else omega,
        *[alpha / p] * p,
        *[gamma if kind == "aparch" else gamma / max(o, 1)] * o,
        *[beta / q for _ in range(q)],
        *([delta] if kind == "aparch" else []),
        *([8.0] if specification.distribution == "t" else []),
    ]


def _multiplied(parameters: pd.Series, factor: float) -> pd.Series:
    """Parameters of a GARCH whose variance is ``factor`` times larger."""
    changed = parameters.copy()
    changed[changed.index.str.match("omega|alpha|gamma")] *= factor
    return changed


def _raw(result: Any) -> dict[str, float]:
    """Parameters of the scaled returns."""
    return {str(key): float(value) for key, value in result.params.items()}


def _flaw(result: Any, raw: dict[str, float], kind: Kind, constant: float) -> str | None:
    """Say why an estimate cannot be used, if it cannot.

    ``constant`` is the log-likelihood of a constant variance, which every model can reproduce.
    """
    if result.convergence_flag != 0:
        return f"the optimiser stopped early (code {result.convergence_flag})"
    if not np.isfinite(list(raw.values())).all():
        return "a parameter is not finite"
    if not result.loglikelihood > constant - 1:
        return "a constant variance is more likely"
    if kind == "egarch" and _error_growth(raw, np.asarray(result.std_resid)) >= 0:
        return "its variance would collapse or explode on other returns"
    return None


def _error_growth(raw: dict[str, float], shocks: np.ndarray) -> float:
    """Average growth per period of an error on the log variance of an EGARCH.

    An error on a past variance also changes the shocks, which are divided by the volatility. If
    errors grow instead of fading, the forecasts depend on where the recursion starts. See
    Wintenberger (2013), https://arxiv.org/abs/1211.3292.
    """
    parameters = [_values(raw, name) for name in ("alpha", "gamma", "beta")]
    lags = max(map(len, parameters))
    alphas, gammas, betas = (np.pad(values, (0, lags - len(values))) for values in parameters)
    # The latest shock comes first, like the parameters.
    past = np.lib.stride_tricks.sliding_window_view(shocks, lags)[:, ::-1]
    weights = betas - (alphas * np.abs(past) + gammas * past) / 2
    errors, growth = [1.0] * lags, 0.0
    for row in weights.tolist():
        latest = sum(weight * error for weight, error in zip(row, errors, strict=True))
        errors = [latest, *errors[:-1]]
        size = max(map(abs, errors))
        if size == 0:
            return -inf
        errors = [error / size for error in errors]
        growth += log(size)
    return growth / len(weights)


def _values(raw: dict[str, float], name: str) -> list[float]:
    return [value for key, value in raw.items() if key.startswith(name)]


def _persistence(raw: dict[str, float], kind: Kind) -> float:
    """Expected share of a variance shock that remains after one period."""
    alphas, gammas, betas = (_values(raw, name) for name in ("alpha", "gamma", "beta"))
    if kind == "egarch":
        return sum(betas)
    if kind == "garch":
        return sum(alphas) + sum(gammas) / 2 + sum(betas)
    delta = raw["delta"]
    reactions: float = sum(
        alpha * ((1 + gamma) ** delta + (1 - gamma) ** delta) / 2
        for alpha, gamma in zip_longest(alphas, gammas, fillvalue=0.0)
    )
    if reactions == 0:  # the moment can be infinite
        return sum(betas)
    return reactions * _absolute_moment(delta, raw.get("nu")) + sum(betas)


def _absolute_moment(power: float, degrees: float | None) -> float:
    """Mean of ``abs(z) ** power`` for a unit-variance normal or Student t shock."""
    if degrees is None:
        return exp(power / 2 * log(2) + lgamma((power + 1) / 2)) / sqrt(pi)
    if degrees <= power:
        return inf
    ratio = lgamma((power + 1) / 2) + lgamma((degrees - power) / 2) - lgamma(degrees / 2)
    return exp(power / 2 * log(degrees - 2) + ratio) / sqrt(pi)


def _decimal(raw: dict[str, float], kind: Kind, scale: float) -> dict[str, float]:
    """Convert parameters estimated on returns times ``scale`` to decimal returns."""
    converted = dict(raw)
    if "mu" in converted:
        converted["mu"] /= scale
    if kind == "egarch":
        converted["omega"] -= (1 - sum(_values(raw, "beta"))) * log(scale**2)
    else:
        converted["omega"] /= scale ** raw.get("delta", 2.0)
    return converted
