"""GARCH and EGARCH models, estimated with the ``arch`` library.

``arch`` works best on returns in percent. The conversion stays inside this module:
every public value is in decimal returns.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import pandas as pd
from arch import arch_model

from volatilitylab.core.errors import ConvergenceError, ModelError, ModelWarning
from volatilitylab.core.forecasts import VarianceForecast
from volatilitylab.volatility._returns import annualisation, checked, checked_horizon, steps

SCALE = 100.0
MINIMUM_RETURNS = 100

Mean = Literal["constant", "zero"]
Distribution = Literal["normal", "t"]
Kind = Literal["garch", "egarch"]


@dataclass(frozen=True, slots=True)
class FitDiagnostics:
    """Quality of an estimation. A persistence of 1 or more has no long-run variance."""

    persistence: float
    log_likelihood: float
    observations: int


@dataclass(frozen=True, slots=True, eq=False)
class GARCHFit:
    """Estimated GARCH or EGARCH model.

    ``conditional_variance`` uses parameters estimated on the whole sample. It describes
    the past and is not an out-of-sample forecast.
    """

    model: str
    kind: Kind
    origin: Hashable
    parameters: Mapping[str, float]
    diagnostics: FitDiagnostics
    periods_per_year: int | None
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

        EGARCH has no closed form beyond one step, so longer horizons are simulated.
        ``seed`` and ``simulations`` only matter in that case, and are recorded.
        """
        index = steps(checked_horizon(horizon))
        simulated = self.kind == "egarch" and horizon > 1
        if simulated:
            if simulations < 1:
                raise ModelError("simulations must be positive")
            raw = self._result.forecast(
                horizon=horizon,
                method="simulation",
                simulations=simulations,
                rng=_shocks(seed, self.parameters.get("nu")),
            )
        else:
            raw = self._result.forecast(horizon=horizon, method="analytic")
        values = raw.variance.iloc[-1].to_numpy(dtype=float) / SCALE**2
        return VarianceForecast(
            model=self.model,
            origin=self.origin,
            variance=pd.Series(values, index=index, name="variance"),
            periods_per_year=self.periods_per_year,
            method="simulation" if simulated else "analytic",
            seed=seed if simulated else None,
            simulations=simulations if simulated else None,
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

    def fit(self, returns: pd.Series) -> GARCHFit:
        """Estimate the parameters by maximum likelihood."""
        name = f"GARCH({self.p},{self.q})"
        return _estimate(returns, "garch", name, (self.p, 0, self.q), self.mean, self.distribution)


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

    def fit(self, returns: pd.Series) -> GARCHFit:
        """Estimate the parameters by maximum likelihood."""
        name = f"EGARCH({self.p},{self.o},{self.q})"
        lags = (self.p, self.o, self.q)
        return _estimate(returns, "egarch", name, lags, self.mean, self.distribution)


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


def _estimate(
    returns: pd.Series,
    kind: Kind,
    name: str,
    lags: tuple[int, int, int],
    mean: Mean,
    distribution: Distribution,
) -> GARCHFit:
    values = checked(returns, MINIMUM_RETURNS)
    p, o, q = lags
    specification = arch_model(
        values * SCALE, mean=mean, vol=kind, p=p, o=o, q=q, dist=distribution, rescale=False
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = specification.fit(disp="off", show_warning=False)
    if result.convergence_flag != 0:
        raise ConvergenceError(f"{name} did not converge (code {result.convergence_flag})")
    if not np.isfinite(result.params).all():
        raise ConvergenceError(f"{name} converged to invalid parameters")

    raw = {str(key): float(value) for key, value in result.params.items()}
    betas = sum(value for key, value in raw.items() if key.startswith("beta"))
    alphas = sum(value for key, value in raw.items() if key.startswith("alpha"))
    persistence = betas if kind == "egarch" else alphas + betas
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
        parameters=MappingProxyType(_decimal(raw, kind, betas)),
        diagnostics=FitDiagnostics(persistence, float(result.loglikelihood), len(values)),
        periods_per_year=annualisation(returns),
        _result=result,
    )


def _decimal(raw: dict[str, float], kind: Kind, betas: float) -> dict[str, float]:
    """Convert parameters estimated on percent returns to decimal returns."""
    converted = dict(raw)
    if "mu" in converted:
        converted["mu"] /= SCALE
    if kind == "garch":
        converted["omega"] /= SCALE**2
    else:
        converted["omega"] -= (1 - betas) * float(np.log(SCALE**2))
    return converted
