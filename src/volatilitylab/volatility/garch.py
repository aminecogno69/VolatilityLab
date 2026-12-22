"""Models of the GARCH family, estimated with the ``arch`` library.

``arch`` works best on returns in percent. The conversion stays inside this module:
every public value is in decimal returns.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from math import exp, inf, lgamma, log, pi, sqrt
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import pandas as pd
from arch import arch_model

from volatilitylab.core.errors import ConvergenceError, ModelError, ModelWarning
from volatilitylab.core.forecasts import VarianceForecast
from volatilitylab.core.returns import annualisation, checked, positive_integer, steps

SCALE = 100.0
MINIMUM_RETURNS = 100

Mean = Literal["constant", "zero"]
Distribution = Literal["normal", "t"]
Kind = Literal["garch", "egarch", "aparch"]


@dataclass(frozen=True, slots=True)
class FitDiagnostics:
    """Quality of an estimation. A persistence of 1 or more has no long-run variance."""

    persistence: float
    log_likelihood: float
    observations: int


@dataclass(frozen=True, slots=True)
class _Specification:
    """Settings of one ``arch`` model."""

    name: str
    kind: Kind
    lags: tuple[int, int, int]
    mean: Mean
    distribution: Distribution

    def on(self, returns: pd.Series) -> Any:
        p, o, q = self.lags
        return arch_model(
            returns * SCALE,
            mean=self.mean,
            vol=self.kind,
            p=p,
            o=o,
            q=q,
            dist=self.distribution,
            rescale=False,
        )


@dataclass(frozen=True, slots=True, eq=False)
class GARCHFit:
    """Estimated model of the GARCH family.

    ``conditional_variance`` uses parameters estimated on the whole sample. It describes
    the past and is not an out-of-sample forecast.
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
        variance: pd.Series = (self._result.conditional_volatility / SCALE) ** 2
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

        The parameters stay the same. See :meth:`forecast` for ``seed`` and ``simulations``.
        """
        columns = steps(positive_integer("horizon", horizon))
        known = len(self._result.conditional_volatility)
        if positive_integer("dates", dates) > known:
            raise ModelError(f"only {known} dates have a forecast")
        if self._simulated(horizon):
            options = {
                "method": "simulation",
                "simulations": positive_integer("simulations", simulations),
                "rng": _shocks(seed, self.parameters.get("nu")),
            }
        else:
            options = {"method": "analytic"}
        raw = self._result.forecast(horizon=horizon, start=known - dates, **options)
        table: pd.DataFrame = raw.variance / SCALE**2
        return table.set_axis(columns, axis=1)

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
    """

    p: int = 1
    q: int = 1
    mean: Mean = "constant"
    distribution: Distribution = "normal"

    def __post_init__(self) -> None:
        if self.p < 1 or self.q < 0:
            raise ModelError("GARCH needs p >= 1 and q >= 0")

    @property
    def name(self) -> str:
        """Name of this configuration."""
        return _name(f"GARCH({self.p},{self.q})", self.mean, self.distribution)

    def fit(self, returns: pd.Series) -> GARCHFit:
        """Estimate the parameters by maximum likelihood."""
        lags = (self.p, 0, self.q)
        return _estimate(
            returns, _Specification(self.name, "garch", lags, self.mean, self.distribution)
        )


@dataclass(frozen=True, slots=True)
class GJRGARCHModel:
    """GJR-GARCH(p, o, q), where ``o`` counts the lags that react more to losses.

    It adds ``sum(gamma[k] * shock[t-k] ** 2)`` to the GARCH variance, only after negative
    shocks. A positive ``gamma`` means that losses raise volatility more than gains.
    """

    p: int = 1
    o: int = 1
    q: int = 1
    mean: Mean = "constant"
    distribution: Distribution = "normal"

    def __post_init__(self) -> None:
        if self.p < 1 or self.o < 1 or self.q < 0:
            raise ModelError("GJR-GARCH needs p >= 1, o >= 1 and q >= 0")

    @property
    def name(self) -> str:
        """Name of this configuration."""
        return _name(f"GJR-GARCH({self.p},{self.o},{self.q})", self.mean, self.distribution)

    def fit(self, returns: pd.Series) -> GARCHFit:
        """Estimate the parameters by maximum likelihood."""
        lags = (self.p, self.o, self.q)
        return _estimate(
            returns, _Specification(self.name, "garch", lags, self.mean, self.distribution)
        )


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
    """

    p: int = 1
    o: int = 1
    q: int = 1
    mean: Mean = "constant"
    distribution: Distribution = "normal"

    def __post_init__(self) -> None:
        if self.p < 1 or not 0 <= self.o <= self.p or self.q < 0:
            raise ModelError("APARCH needs p >= 1, 0 <= o <= p and q >= 0")

    @property
    def name(self) -> str:
        """Name of this configuration."""
        return _name(f"APARCH({self.p},{self.o},{self.q})", self.mean, self.distribution)

    def fit(self, returns: pd.Series) -> GARCHFit:
        """Estimate the parameters by maximum likelihood."""
        lags = (self.p, self.o, self.q)
        return _estimate(
            returns, _Specification(self.name, "aparch", lags, self.mean, self.distribution)
        )


def _name(base: str, mean: Mean, distribution: Distribution) -> str:
    return base + ("-t" if distribution == "t" else "") + (", zero mean" if mean == "zero" else "")


def _shocks(seed: int, degrees: float | None) -> Callable[[int | tuple[int, ...]], np.ndarray]:
    """Draw unit-variance shocks from a seeded generator.

    ``arch`` ignores its ``random_state`` argument when it simulates: only an explicit
    ``rng`` makes the forecast reproducible.
    """
    generator = np.random.default_rng(seed)
    if degrees is None:
        return generator.standard_normal
    scale = np.sqrt((degrees - 2) / degrees)
    return lambda size: generator.standard_t(degrees, size) * scale


def _estimate(returns: pd.Series, specification: _Specification) -> GARCHFit:
    values = checked(returns, MINIMUM_RETURNS)
    name, kind = specification.name, specification.kind
    model = specification.on(values)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.fit(disp="off", show_warning=False)
    if result.convergence_flag != 0:
        raise ConvergenceError(f"{name} did not converge (code {result.convergence_flag})")
    if not np.isfinite(result.params).all():
        raise ConvergenceError(f"{name} converged to invalid parameters")

    raw = {str(key): float(value) for key, value in result.params.items()}
    persistence = _persistence(raw, kind)
    if persistence >= 1:
        warnings.warn(
            f"{name}: persistence is {persistence:.4f}, long horizons are unreliable",
            ModelWarning,
            stacklevel=3,
        )
    return GARCHFit(
        model=name,
        kind=kind,
        origin=values.index[-1],
        parameters=MappingProxyType(_decimal(raw, kind)),
        diagnostics=FitDiagnostics(persistence, float(result.loglikelihood), len(values)),
        periods_per_year=annualisation(returns),
        _specification=specification,
        _result=result,
    )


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
    reactions = (
        alpha * ((1 + gamma) ** delta + (1 - gamma) ** delta) / 2
        for alpha, gamma in zip_longest(alphas, gammas, fillvalue=0.0)
    )
    return sum(reactions) * _absolute_moment(delta, raw.get("nu")) + sum(betas)


def _absolute_moment(power: float, degrees: float | None) -> float:
    """Mean of ``abs(z) ** power`` for a unit-variance normal or Student t shock."""
    if degrees is None:
        return exp(power / 2 * log(2) + lgamma((power + 1) / 2)) / sqrt(pi)
    if degrees <= power:
        return inf
    ratio = lgamma((power + 1) / 2) + lgamma((degrees - power) / 2) - lgamma(degrees / 2)
    return exp(power / 2 * log(degrees - 2) + ratio) / sqrt(pi)


def _decimal(raw: dict[str, float], kind: Kind) -> dict[str, float]:
    """Convert parameters estimated on percent returns to decimal returns."""
    converted = dict(raw)
    if "mu" in converted:
        converted["mu"] /= SCALE
    if kind == "egarch":
        converted["omega"] -= (1 - sum(_values(raw, "beta"))) * log(SCALE**2)
    else:
        converted["omega"] /= SCALE ** raw.get("delta", 2.0)
    return converted
