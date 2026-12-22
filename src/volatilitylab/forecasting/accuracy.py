"""Losses that rank variance forecasts, and a test of the gap between two models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import scipy.fft
import scipy.stats

from volatilitylab.core.errors import ModelError

Loss = Literal["qlike", "mse"]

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

    Forecasts with overlapping horizons have autocorrelated losses. The variance of the mean
    uses the equal-weighted cosine estimator of Lazarus, Lewis, Stock and Watson (2018), with
    fewer cosines when the horizon is long.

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
    if not difference.any():
        raise ModelError("the two models have the same losses")
    count = len(difference)
    degrees = min(int(0.4 * count ** (2 / 3)), count // (2 * horizon))
    if degrees < MINIMUM_DEGREES:
        raise ModelError(f"{count} forecasts are too few to test a horizon of {horizon}")

    cosines = scipy.fft.dct(difference, norm="ortho")[1 : degrees + 1]
    mean = float(difference.mean())
    statistic = mean / sqrt(float(np.mean(cosines**2)) / count)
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
