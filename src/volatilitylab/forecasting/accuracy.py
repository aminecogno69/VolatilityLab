"""Losses that rank variance forecasts, and tests of the gaps between models."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import sqrt
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.fft
import scipy.stats

from volatilitylab.core.errors import ModelError
from volatilitylab.core.returns import positive_integer

Loss = Literal["qlike", "mse"]
FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

MINIMUM_DEGREES = 4


def qlike(realized: Any, forecast: Any) -> Any:
    """``log(forecast) + realized / forecast``, the loss of a Gaussian likelihood.

    It punishes a variance that is too low more than one that is too high.
    """
    return np.log(forecast) + realized / forecast


def squared_error(realized: Any, forecast: Any) -> Any:
    """``(realized - forecast) ** 2``, dominated by the most volatile periods."""
    return (realized - forecast) ** 2


LOSSES: dict[str, Callable[[Any, Any], Any]] = {"qlike": qlike, "mse": squared_error}


@dataclass(frozen=True, slots=True)
class DieboldMariano:
    """Test that two models have the same expected loss.

    A negative ``mean_difference`` favours the first model. ``degrees`` is the degrees of
    freedom of the Student t distribution that gives ``p_value``.
    """

    first: str
    second: str
    loss: str
    mean_difference: float
    statistic: float
    p_value: float
    observations: int
    degrees: int

    def __str__(self) -> str:
        probability = "p < 0.001" if self.p_value < 0.001 else f"p = {self.p_value:.3f}"
        return (
            f"{self.first} against {self.second}: {self.loss.upper()} difference "
            f"{self.mean_difference:+.4g}, t = {self.statistic:.2f}, {probability}, "
            f"{self.observations} forecasts"
        )


def diebold_mariano(
    first_losses: npt.ArrayLike,
    second_losses: npt.ArrayLike,
    *,
    horizon: int = 1,
    first: str = "first",
    second: str = "second",
    loss: str = "loss",
) -> DieboldMariano:
    """Test whether two series of losses, one per forecast date, have the same mean.

    Forecasts with overlapping horizons have autocorrelated losses. The long-run variance of the
    ``n`` gaps is the mean square of their ``B`` slowest cosine components. ``B`` is the smaller
    of ``0.4 * n ** (2 / 3)``, the rule of Lazarus, Lewis, Stock and Watson (2018), and
    ``n / (2 * horizon)``, which leaves out the waves that the overlap flattens. The p-value comes
    from a Student t distribution with ``B`` degrees of freedom, and is 1 for models with the same
    losses.

    The test needs losses with a finite variance. With very extreme returns, a p-value just below
    5% is weak evidence.

    Args:
        first_losses: Losses of the first model, in time order.
        second_losses: Losses of the second model, on the same dates.
        horizon: Number of periods covered by each forecast.
        first: Name of the first model.
        second: Name of the second model.
        loss: Name of the loss.

    Raises:
        ModelError: The losses cannot be compared, or there are too few of them.
    """
    one, two = (np.asarray(values, dtype=float) for values in (first_losses, second_losses))
    if one.ndim != 1 or one.shape != two.shape:
        raise ModelError("both models need one loss per forecast, on the same dates")
    difference = one - two
    if not np.isfinite(difference).all():
        raise ModelError("losses must be finite")
    cosines = _cosines(difference, horizon)
    count, degrees = len(difference), len(cosines)
    mean = float(difference.mean())
    error = sqrt(float(np.mean(cosines**2)) / count)
    statistic = mean / error if difference.any() else 0.0
    return DieboldMariano(
        first=first,
        second=second,
        loss=loss,
        mean_difference=mean,
        statistic=statistic,
        p_value=float(2 * scipy.stats.t.sf(abs(statistic), degrees)),
        observations=count,
        degrees=degrees,
    )


@dataclass(frozen=True, slots=True)
class ModelConfidenceSet:
    """Models that could be the best one.

    The set contains the best model with probability ``level``. ``p_values`` lists every model,
    best first, and a model leaves the set when its value is below ``1 - level``.
    """

    loss: str
    level: float
    p_values: Mapping[str, float]
    observations: int
    degrees: int

    @property
    def models(self) -> tuple[str, ...]:
        """Models in the set, best first."""
        return tuple(name for name, value in self.p_values.items() if value >= 1 - self.level)

    def __str__(self) -> str:
        return (
            f"{self.level:.0%} confidence set, {self.loss.upper()}, {self.observations} forecasts: "
            + ", ".join(self.models)
        )


def model_confidence_set(
    losses: pd.DataFrame,
    *,
    horizon: int = 1,
    level: float = 0.90,
    loss: str = "loss",
    seed: int = 0,
    simulations: int = 10_000,
) -> ModelConfidenceSet:
    """Find the models that could be the best one, as Hansen, Lunde and Nason (2011).

    While the largest gap between two models is too large to be luck, the worse one leaves.
    Gaps are measured as in :func:`diebold_mariano`. What luck can do is simulated from the
    same cosines, because a bootstrap excludes good models too often when horizons overlap.
    Models with the same losses stay or leave together.

    Args:
        losses: One column per model and one row per forecast, in time order.
        horizon: Number of periods covered by each forecast.
        level: Probability that the set contains the best model.
        loss: Name of the loss.
        seed: Seed of the simulation.
        simulations: Number of simulated samples.

    Raises:
        ModelError: The losses cannot be compared, or there are too few of them.
    """
    if not 0 < level < 1:
        raise ModelError("level must be strictly between 0 and 1")
    values = losses.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ModelError("losses must be finite")
    count, models = values.shape
    same = (values[:, :, None] == values[:, None, :]).all(axis=0)
    cosines = _cosines(values - values.mean(axis=1, keepdims=True), horizon)
    degrees = len(cosines)
    covariance = cosines.T @ cosines / degrees
    observed = _gaps(sqrt(count) * values.mean(axis=0), covariance, same)

    # Without any real gap, the mean and the cosines are draws of the same normal distribution.
    scales, axes = np.linalg.eigh(covariance)
    root = axes * np.sqrt(np.clip(scales, 0, None))
    normal = np.random.default_rng(seed).standard_normal
    draws = normal((positive_integer("simulations", simulations), degrees + 1, models)) @ root.T
    others = draws[:, 1:]
    luck = _gaps(draws[:, 0], others.transpose(0, 2, 1) @ others / degrees, same)

    names, highest = list(losses.columns), 0.0
    left = list(range(models))
    p_values = {}
    while len(left) > 1:
        pairs = np.ix_(left, left)
        worst = left[int(observed[pairs].max(axis=1).argmax())]
        largest = luck[:, pairs[0], pairs[1]].max(axis=(1, 2))
        highest = max(highest, float((largest >= observed[pairs].max()).mean()))
        p_values[str(names[worst])] = highest
        left.remove(worst)
    p_values[str(names[left[0]])] = 1.0
    return ModelConfidenceSet(
        loss=loss,
        level=level,
        p_values=MappingProxyType(dict(reversed(p_values.items()))),
        observations=count,
        degrees=degrees,
    )


def _cosines(losses: FloatArray, horizon: int) -> FloatArray:
    """Slow cosine components of the losses, whose mean square is their long-run variance."""
    count = len(losses)
    longest = 2 * positive_integer("horizon", horizon)
    degrees = min(int(0.4 * count ** (2 / 3)), count // longest)
    if degrees < MINIMUM_DEGREES:
        raise ModelError(f"{count} forecasts are too few to test a horizon of {horizon}")
    components: FloatArray = scipy.fft.dct(losses, axis=0, norm="ortho")
    return components[1 : degrees + 1]


def _gaps(means: FloatArray, covariance: FloatArray, same: BoolArray) -> FloatArray:
    """Gap between each pair of models, divided by its standard error, 0 for the ``same`` ones."""
    variances = np.diagonal(covariance, axis1=-2, axis2=-1)
    spread = variances[..., :, None] + variances[..., None, :] - 2 * covariance
    gaps: FloatArray = np.where(same, 0.0, means[..., :, None] - means[..., None, :])
    return gaps / np.sqrt(np.where(same, 1.0, spread))
