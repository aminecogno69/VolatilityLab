"""How much of the error of a GARCH(1,1) do boosted trees remove, when losses raise volatility more?

    uv run experiments/volatility_forecasting/known_trees.py

Every market is invented by a GJR-GARCH(1,1), so the best possible forecast is known, and a
GARCH(1,1) cannot reach it. The script prints how much worse the forecasts of the next day are for
the GARCH, for the trees that correct it, and for a model with the right formula.
docs/machine-learning.md explains the results. It takes two or three minutes on four cores and
downloads nothing.
"""

import os
import warnings
from concurrent.futures import ProcessPoolExecutor

# Each process has its own core. NumPy reads this when it is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import numpy.typing as npt
import pandas as pd
from unexpected_shocks import table

from volatilitylab.forecasting import BoostedModel
from volatilitylab.volatility import GARCHModel, GJRGARCHModel

FloatArray = npt.NDArray[np.float64]

SEEDS = range(200)
SIZES, LATER = (1000, 4000), 1000  # returns of the estimation, and forecasts that come after it
MODELS = {
    "GARCH": GARCHModel(),
    "GARCH + trees": BoostedModel(GARCHModel()),
    "GJR-GARCH": GJRGARCHModel(),
}


def draw(size: int, seed: int) -> tuple[pd.Series, FloatArray]:
    """Returns of the market of the page, and the variance of the day after each of them."""
    rng, values, variance = np.random.default_rng(seed), np.empty(size), np.full(size + 1, 1e-4)
    for day, shock in enumerate(rng.standard_normal(size)):
        values[day] = shock * variance[day] ** 0.5
        effect = 0.03 + 0.10 * (shock < 0)
        variance[day + 1] = 2e-6 + effect * values[day] ** 2 + 0.90 * variance[day]
    return pd.Series(values, pd.bdate_range("2000-01-03", periods=size, name="date")), variance[1:]


def lost(size: int, seed: int) -> FloatArray:
    """QLIKE that each model loses against the best possible forecast of the next day."""
    returns, following = draw(size + LATER, seed)
    found = []
    for model in MODELS.values():
        fit = model.fit(returns.iloc[:size]).apply(returns)
        ratio = following[size - 1 :] / fit.rolling_forecast(1, LATER + 1).to_numpy()[:, 0]
        found.append((ratio - np.log(ratio) - 1).mean())
    return np.array(found)


def removed(losses: FloatArray) -> FloatArray:
    """Share of the loss of the first model that each of the others removes."""
    mean = losses.mean(axis=0)
    share: FloatArray = 1 - mean[1:] / mean[0]
    return share


def main() -> None:
    """Simulate every market, and print two tables."""
    with ProcessPoolExecutor(initializer=warnings.simplefilter, initargs=("ignore",)) as pool:
        jobs = {size: pool.map(lost, [size] * len(SEEDS), SEEDS) for size in SIZES}
        results = {size: np.array(list(found)) for size, found in jobs.items()}
    rng, lines, shares = np.random.default_rng(0), [], []
    for size, losses in results.items():
        error = losses.std(axis=0, ddof=1) / len(losses) ** 0.5
        cells = zip(losses.mean(axis=0), error, strict=True)
        lines.append([f"{size:,}", *(f"{mean:.4f} ± {one:.4f}" for mean, one in cells)])
        # The error of a ratio of means comes from other samples of the same markets.
        again = [removed(losses[rng.integers(len(losses), size=len(losses))]) for _ in range(2000)]
        cells = zip(removed(losses), np.std(again, axis=0), strict=True)
        shares.append([f"{size:,}", *(f"{100 * one:.0f}% ± {100 * two:.0f}" for one, two in cells)])
    print("\nQLIKE lost against the best possible forecast, 1 day\n")
    print(table(["Returns", *MODELS], lines))
    print("\nShare of the loss of the GARCH that is removed\n")
    print(table(["Returns", *list(MODELS)[1:]], shares))


if __name__ == "__main__":
    main()
