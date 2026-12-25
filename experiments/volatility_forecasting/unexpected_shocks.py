"""What does a GARCH(1,1) with Student t shocks lose when the true shocks are different?

    uv run experiments/volatility_forecasting/unexpected_shocks.py

Every market is invented, so the best possible forecast is known. For each distribution of the
shocks, the script prints how much worse the forecasts of three models are, and their level: 1.10
means that they are 10% too high on average. docs/models.md explains the results. It takes about
seven minutes on four cores and downloads nothing.
"""

import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import numpy.typing as npt
import pandas as pd

from volatilitylab.core import ConvergenceError, ModelWarning
from volatilitylab.volatility import GARCHModel

FloatArray = npt.NDArray[np.float64]

SEEDS = range(200)
SIZES, LATER = (1000, 3000), 250  # returns of the estimation, and forecasts that come after it
HORIZONS = (1, 21)
USUAL, ALPHA, BETA = 1e-4, 0.08, 0.90  # long-run volatility: 1% a day
MODELS = {
    "Normal": GARCHModel(),
    "Student t": GARCHModel(distribution="t"),
    "Student t, matched": GARCHModel(distribution="t", match_variance=True),
}


def student(freedom: float) -> Callable[[np.random.Generator, int], FloatArray]:
    """Shocks that the Student t models expect."""
    return lambda rng, size: rng.standard_t(freedom, size) * (1 - 2 / freedom) ** 0.5


def jumps(share: float, times: float) -> Callable[[np.random.Generator, int], FloatArray]:
    """Normal shocks, a few times larger on a share of the days."""

    def shocks(rng: np.random.Generator, size: int) -> FloatArray:
        larger = np.where(rng.random(size) < share, times, 1)
        found: FloatArray = rng.standard_normal(size) * larger
        return found / (1 - share + share * times**2) ** 0.5

    return shocks


# Every shock has a mean of 0 and a variance of 1.
SHOCKS: dict[str, Callable[[np.random.Generator, int], FloatArray]] = {
    "Normal": lambda rng, size: rng.standard_normal(size),
    "Student t, 5 degrees": student(5),
    "Student t, 3 degrees": student(3),
    "Laplace": lambda rng, size: rng.laplace(scale=0.5**0.5, size=size),
    "Jumps": jumps(0.02, 5),
    "Rare jumps": jumps(0.001, 15),
    "Larger losses": lambda rng, size: 2 - rng.gamma(4, 0.5, size),
}


def draw(name: str, size: int, seed: int) -> tuple[pd.Series, FloatArray]:
    """Returns of a GARCH(1,1), and the variance of the day after each of them."""
    shocks, variance = SHOCKS[name](np.random.default_rng(seed), size), np.ones(size + 1)
    for day, shock in enumerate(shocks):
        variance[day + 1] = 1 - ALPHA - BETA + (ALPHA * shock**2 + BETA) * variance[day]
    dates = pd.bdate_range("2000-01-03", periods=size, name="date")
    returns = pd.Series((USUAL * variance[:-1]) ** 0.5 * shocks, dates, name="return")
    return returns, USUAL * variance[1:]


def score(name: str, size: int, seed: int) -> FloatArray | None:
    """QLIKE lost against the best possible forecast, and log of the level, by model and horizon.

    A market where a model has no usable estimate has no score.
    """
    returns, following = draw(name, size + LATER, seed)
    try:
        fits = [model.fit(returns.iloc[:size]) for model in MODELS.values()]
    except ConvergenceError:
        return None
    fading = (ALPHA + BETA) ** np.arange(max(HORIZONS))
    truth = USUAL + (following[size - 1 : -1, None] - USUAL) * fading
    results = np.empty((len(MODELS), len(HORIZONS), 2))
    for row, fit in enumerate(fits):
        forecasts = fit.apply(returns).rolling_forecast(max(HORIZONS), LATER + 1).to_numpy()[:-1]
        for column, horizon in enumerate(HORIZONS):
            ratio = truth[:, :horizon].sum(1) / forecasts[:, :horizon].sum(1)
            lost = ratio - np.log(ratio) - 1
            results[row, column] = lost.mean(), -np.log(ratio).mean()
    return results


def table(head: list[str], lines: list[list[str]]) -> str:
    """Write a Markdown table."""
    widths = [max(map(len, column)) for column in zip(head, *lines, strict=True)]
    lines = [head, ["-" * width for width in widths], *lines]
    return "\n".join(
        f"| {' | '.join(cell.ljust(width) for cell, width in zip(line, widths, strict=True))} |"
        for line in lines
    )


def main() -> None:
    """Simulate every market, and print one table per horizon."""
    settings = [(name, size) for name in SHOCKS for size in SIZES]
    with ProcessPoolExecutor(initializer=warnings.simplefilter, initargs=("ignore",)) as pool:
        jobs = {one: [pool.submit(score, *one, seed) for seed in SEEDS] for one in settings}
        scores = {one: [job.result() for job in found] for one, found in jobs.items()}
    results = {
        one: np.array([score for score in found if score is not None])
        for one, found in scores.items()
    }
    missing = sum(score is None for found in scores.values() for score in found)
    print(f"{missing} of the {len(settings) * len(SEEDS):,} markets have no score.")
    for column, horizon in enumerate(HORIZONS):
        losses, levels = [], []
        for (name, size), found in results.items():
            lost, level = found[:, :, column, 0], np.exp(found[:, :, column, 1].mean(0))
            mean, error = lost.mean(0), lost.std(0, ddof=1) / len(lost) ** 0.5
            cells = [f"{x:.4f} ± {y:.4f}" for x, y in zip(mean, error, strict=True)]
            losses.append([name, f"{size:,}", *cells])
            levels.append([name, f"{size:,}", *[f"{one:.2f}" for one in level]])
        days, head = f"{horizon} day{'s' * (horizon > 1)}", ["True shocks", "Returns", *MODELS]
        print(f"\nQLIKE lost against the best possible forecast, {days}\n\n{table(head, losses)}")
        print(f"\nLevel of the forecasts, {days}\n\n{table(head, levels)}")


if __name__ == "__main__":
    warnings.simplefilter("ignore", ModelWarning)
    main()
