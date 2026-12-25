"""Losses that rank variance forecasts, and tests of the gaps between models."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import copysign, inf, sqrt
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.fft
import scipy.stats

from volatilitylab.core.errors import ModelError
from volatilitylab.core.mappings import read_only
from volatilitylab.core.returns import positive_integer

Loss = Literal["qlike", "mse"]
FloatArray = npt.NDArray[np.float64]

MINIMUM_DEGREES = 4
# Subsampling test: length of a block in square roots of the number of periods, and number of
# blocks that the sample must hold without overlap.
BLOCK_LENGTH, MINIMUM_BLOCKS = 3, 5
# Criteria of a comparison, chosen on invented markets: see docs/accuracy-tests.md.
SIGNIFICANCE, CAUTIOUS_DEGREES = 0.05, 8
FEWEST_FORECASTS = 1000
MEMORY_PART, MOST_MEMORY = 20, 0.2
DRAWS = 250  # simulated at the same time, to spare the memory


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
        return (
            f"{self.first} against {self.second}: {self.loss.upper()} difference "
            f"{self.mean_difference:+.4g}, t = {self.statistic:.2f}, {_shown(self.p_value)}, "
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
    degrees: int | None = None,
) -> DieboldMariano:
    """Test whether two series of losses, one per forecast date, have the same mean.

    Forecasts with overlapping horizons have autocorrelated losses. The long-run variance of the
    ``n`` gaps is the mean square of their ``B`` slowest cosine components. ``B`` is the smaller
    of ``0.4 * n ** (2 / 3)``, the rule of Lazarus, Lewis, Stock and Watson (2018), and
    ``n / (2 * horizon)``, which leaves out the waves that the overlap flattens. The p-value comes
    from a Student t distribution with ``B`` degrees of freedom, and is 1 for models with the same
    losses.

    The test needs gaps that do not last too long, and with a finite variance. When the gaps keep
    the same sign for months, try ``degrees=8``. When returns are very extreme, try
    :func:`subsampling_test`.

    Args:
        first_losses: Losses of the first model, in time order.
        second_losses: Losses of the second model, on the same dates.
        horizon: Number of periods covered by each forecast.
        first: Name of the first model.
        second: Name of the second model.
        loss: Name of the loss.
        degrees: Largest value of ``B``, at least 4. A smaller one allows gaps that last longer,
            and finds fewer real gaps.

    Raises:
        ModelError: The losses cannot be compared, or there are too few of them.
    """
    difference = _difference(first_losses, second_losses)
    cosines = _cosines(difference, horizon, degrees)
    count, used = len(difference), len(cosines)
    mean = float(difference.mean())
    error = sqrt(float(np.mean(cosines**2)) / count)
    constant = copysign(inf, mean) if mean else 0.0  # The gap never changes.
    statistic = mean / error if error > 0 else constant
    return DieboldMariano(
        first=first,
        second=second,
        loss=loss,
        mean_difference=mean,
        statistic=statistic,
        p_value=float(2 * scipy.stats.t.sf(abs(statistic), used)),
        observations=count,
        degrees=used,
    )


@dataclass(frozen=True, slots=True)
class SubsamplingTest:
    """Test that two models have the same expected loss, which allows extreme returns.

    A negative ``mean_difference`` favours the first model. ``block`` is the number of periods in
    each block that the whole sample is compared with.
    """

    first: str
    second: str
    loss: str
    mean_difference: float
    p_value: float
    observations: int
    block: int

    def __str__(self) -> str:
        return (
            f"{self.first} against {self.second}: {self.loss.upper()} difference "
            f"{self.mean_difference:+.4g}, {_shown(self.p_value)} from blocks of {self.block} "
            f"periods, {self.observations} forecasts"
        )


def subsampling_test(
    first_losses: npt.ArrayLike,
    second_losses: npt.ArrayLike,
    *,
    horizon: int = 1,
    first: str = "first",
    second: str = "second",
    loss: str = "loss",
) -> SubsamplingTest:
    """Test whether two series of losses, one per period, have the same mean.

    The sum of the gaps, divided by the root of the sum of their squares, is compared with the
    same ratio on every block of ``3 * n ** 0.5`` consecutive periods. No variance is estimated,
    so it can be infinite. This is the test of Frederiksen, Matsui and Pedersen (2026), with blocks
    twice as long.

    It is safer than :func:`diebold_mariano` when returns are extreme, and it misses more real
    gaps. With ``mse``, it finds almost none. When the variance is measured precisely and the gaps
    last for months, it finds false gaps as often as the usual test: ``degrees=8`` is safer there.

    Args:
        first_losses: Losses of the first model, in time order.
        second_losses: Losses of the second model, on the same periods.
        horizon: Number of periods covered by each forecast. The losses must then be the shares
            of each period, as in :meth:`Evaluation.losses`, and not overlap.
        first: Name of the first model.
        second: Name of the second model.
        loss: Name of the loss.

    Raises:
        ModelError: The losses cannot be compared, or there are too few of them.
    """
    difference = _difference(first_losses, second_losses)
    count, root = len(difference), sqrt(len(difference))
    if root < MINIMUM_BLOCKS * BLOCK_LENGTH or root < positive_integer("horizon", horizon):
        raise ModelError(f"{count} periods are too few to test a horizon of {horizon} with blocks")
    length = int(BLOCK_LENGTH * root)
    whole = _ratio(difference)
    blocks = _ratio(np.lib.stride_tricks.sliding_window_view(difference, length))
    rounding = 1e-9
    beyond = min((blocks <= whole + rounding).sum(), (blocks >= whole - rounding).sum())
    return SubsamplingTest(
        first=first,
        second=second,
        loss=loss,
        mean_difference=float(difference.mean()),
        p_value=min(1.0, float(2 * (1 + beyond) / (1 + len(blocks)))),
        observations=count,
        block=length,
    )


@dataclass(frozen=True, slots=True)
class Comparison:
    """Three tests of the gap between two models, and the reasons to doubt them.

    ``usual`` and ``cautious`` are Diebold-Mariano tests, the second one with ``degrees=8``, and
    ``blocks`` is the subsampling test. ``memory`` is the autocorrelation of the logarithm of the
    ratio between the two forecasts, after ``lag`` periods, one twentieth of their number.

    The criteria can show that an inference is not reliable. They never prove that it is: a gap
    describes the period studied, and only other periods and other assets can confirm it. An error
    that lasts and that both models share is not in this ratio, so no criterion sees it.
    """

    usual: DieboldMariano
    cautious: DieboldMariano
    blocks: SubsamplingTest
    memory: float
    lag: int

    @property
    def reasons(self) -> tuple[str, ...]:
        """Why statistical inference is not reliable here. Empty if no criterion says so."""
        count, clear = self.usual.observations, self._clear
        found = []
        if count < FEWEST_FORECASTS:
            found.append(f"{count} forecasts are fewer than {FEWEST_FORECASTS:,}")
        if self.memory > MOST_MEMORY:
            found.append(
                "the gap between the forecasts lasts: its autocorrelation after "
                f"{self.lag} periods is {self.memory:.2f}, above {MOST_MEMORY}"
            )
        if 0 < clear < 3:
            verb = "finds" if clear == 1 else "find"
            found.append(f"only {clear} of 3 tests {verb} a gap at {SIGNIFICANCE:.0%}")
        return tuple(found)

    @property
    def answer(self) -> Literal["gap", "no gap", "not reliable"]:
        """What can be said about this period."""
        if self.reasons:
            return "not reliable"
        return "gap" if self._clear else "no gap"

    @property
    def better(self) -> str | None:
        """Model with the lower loss, if the answer is a gap."""
        if self.answer != "gap":
            return None
        return self.usual.first if self.usual.mean_difference < 0 else self.usual.second

    @property
    def _clear(self) -> int:
        """Number of tests that find a gap."""
        tests = (self.usual, self.cautious, self.blocks)
        return sum(test.p_value < SIGNIFICANCE for test in tests)

    def __str__(self) -> str:
        conclusion = {
            "gap": f"{self.better} has the lower loss over this period.",
            "no gap": "No gap found.",
            "not reliable": f"Statistical inference is not reliable: {'; '.join(self.reasons)}.",
        }
        return "\n".join(
            [
                str(self.usual),
                f"With {self.cautious.degrees} degrees: {_shown(self.cautious.p_value)}. "
                f"From blocks of {self.blocks.block} periods: {_shown(self.blocks.p_value)}",
                conclusion[self.answer],
            ]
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
    degrees: int | None = None,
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
        degrees: Largest number of cosines, as in :func:`diebold_mariano`.

    Raises:
        ModelError: The losses cannot be compared, or there are too few of them.
    """
    if not 0 < level < 1:
        raise ModelError("level must be strictly between 0 and 1")
    values = losses.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ModelError("losses must be finite")
    if not losses.columns.is_unique:
        raise ModelError(f"two models are named {losses.columns[losses.columns.duplicated()][0]}")
    twins: dict[bytes, list[int]] = {}
    for place, column in enumerate(values.T):
        twins.setdefault(column.tobytes(), []).append(place)
    names = [[str(losses.columns[place]) for place in places] for places in twins.values()]
    values = values[:, [places[0] for places in twins.values()]]
    count, models = values.shape
    cosines = _cosines(values - values.mean(axis=1, keepdims=True), horizon, degrees)
    cosines, used = cosines / sqrt(count), len(cosines)
    observed = _gaps(values.mean(axis=0), cosines)

    # Without any real gap, the mean and the cosines are draws of the same normal distribution.
    _, scales, axes = np.linalg.svd(cosines / sqrt(used), full_matrices=False)
    generator, parts = np.random.default_rng(seed), []
    for first in range(0, positive_integer("simulations", simulations), DRAWS):
        size = (min(DRAWS, simulations - first), used + 1, len(scales))
        draws = generator.standard_normal(size) @ (scales[:, None] * axes)
        parts.append(_gaps(draws[:, 0], draws[:, 1:]))
    luck = np.concatenate(parts)

    highest = 0.0
    left = list(range(models))
    p_values: dict[str, float] = {}
    while len(left) > 1:
        pairs = np.ix_(left, left)
        worst = left[int(observed[pairs].max(axis=1).argmax())]
        largest = luck[:, pairs[0], pairs[1]].max(axis=(1, 2))
        highest = max(highest, float((largest >= observed[pairs].max()).mean()))
        p_values |= dict.fromkeys(reversed(names[worst]), highest)
        left.remove(worst)
    p_values |= dict.fromkeys(reversed(names[left[0]]), 1.0)
    return ModelConfidenceSet(
        loss=loss,
        level=level,
        p_values=read_only(dict(reversed(p_values.items()))),
        observations=count,
        degrees=used,
    )


def remembered(first: npt.ArrayLike, second: npt.ArrayLike) -> tuple[float, int]:
    """How much of the gap between two forecasts remains after one twentieth of the dates.

    It is the autocorrelation of the logarithm of their ratio, followed by the lag.
    """
    ratio = np.log(np.asarray(first, dtype=float) / np.asarray(second, dtype=float))
    lag, centred = max(1, len(ratio) // MEMORY_PART), ratio - ratio.mean()
    total = float(centred @ centred)
    if total <= 1e-20 * len(ratio):  # The ratio never changes.
        return 0.0, lag
    return float(centred[lag:] @ centred[:-lag]) / total, lag


def _shown(p_value: float) -> str:
    """A probability as text, and never as zero."""
    return "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"


def _difference(first_losses: npt.ArrayLike, second_losses: npt.ArrayLike) -> FloatArray:
    """Gap between two series of losses."""
    one, two = (np.asarray(values, dtype=float) for values in (first_losses, second_losses))
    if one.ndim != 1 or one.shape != two.shape:
        raise ModelError("both models need one loss per forecast, on the same dates")
    difference: FloatArray = one - two
    if not np.isfinite(difference).all():
        raise ModelError("losses must be finite")
    return difference


def _ratio(gaps: FloatArray) -> FloatArray:
    """Sum of the last axis, divided by the root of its sum of squares."""
    size = np.sqrt(np.einsum("...i,...i", gaps, gaps))
    ratio: FloatArray = np.divide(gaps.sum(axis=-1), size, np.zeros_like(size), where=size > 0)
    return ratio


def _cosines(losses: FloatArray, horizon: int, most: int | None) -> FloatArray:
    """Slow cosine components of the losses, whose mean square is their long-run variance."""
    count = len(losses)
    longest = 2 * positive_integer("horizon", horizon)
    degrees = min(int(0.4 * count ** (2 / 3)), count // longest)
    if degrees < MINIMUM_DEGREES:
        raise ModelError(f"{count} forecasts are too few to test a horizon of {horizon}")
    if most is not None:
        if positive_integer("degrees", most) < MINIMUM_DEGREES:
            raise ModelError(f"degrees must be at least {MINIMUM_DEGREES}")
        degrees = min(degrees, most)
    components: FloatArray = scipy.fft.dct(losses, axis=0, norm="ortho")
    return components[1 : degrees + 1]


def _gaps(means: FloatArray, cosines: FloatArray) -> FloatArray:
    """Gap between each pair of models, divided by its standard error.

    The gaps are taken before their squares. Otherwise, rounding would hide the gap between two
    models that are almost the same.
    """
    gaps: FloatArray = means[..., :, None] - means[..., None, :]
    errors = np.empty_like(gaps)
    for model in range(means.shape[-1]):
        others = cosines - cosines[..., [model]]
        errors[..., model] = np.sqrt(np.einsum("...ij,...ij->...j", others, others))
    errors /= sqrt(cosines.shape[-2])
    with np.errstate(divide="ignore"):  # The gap of two models never changes.
        return np.divide(gaps, errors, out=np.zeros_like(gaps), where=gaps != 0)
