"""How often does a test find a gap between forecasters that are equally good?

    uv run experiments/volatility_forecasting/false_alarms.py

It simulates the QLIKE of the forecasters on many invented markets, and prints how often a test at
the 5% level finds a gap between two of them: first the Diebold-Mariano test of VolatilityLab, then
the same test when the errors of the forecasters last longer, then other tests. The last table shows
how often the confidence set loses one of six. docs/comparison.md explains the results. It takes
about a minute and downloads nothing.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.stats

from volatilitylab.forecasting import diebold_mariano, model_confidence_set
from volatilitylab.forecasting.accuracy import qlike

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int_]

MARKETS, MARKETS_FOR_THE_SET = 4000, 1000
SIZES, HORIZONS = (365, 2000), (1, 5, 21)
ARCH, GARCH, WARM_UP = 0.10, 0.88, 500
FREEDOM = 3.2  # of the extreme shocks: the estimate of GARCH(1,1) on bitcoin, with a Student t
SHOCKS = ("Normal", "Extreme")
# What multiplies the variance of a whole day, with a mean of 1. No forecast can know it, and both
# the return of the day and the precise measure of its variance contain it.
SURPRISES: dict[str, Callable[[np.random.Generator, int], FloatArray]] = {
    "Normal": lambda rng, markets: np.ones(markets),
    "Moderate": lambda rng, markets: np.exp(0.5 * rng.standard_normal(markets) - 0.125),
    "Extreme": lambda rng, markets: (FREEDOM - 2) / rng.chisquare(FREEDOM, markets),
}
# Each forecaster multiplies the true variance by the exponential of an error, with this mean and
# this standard deviation. Both have the same expected QLIKE: mean + exp(deviation**2 / 2 - mean),
# beyond the logarithm of the variance.
FORECASTERS = {
    "errors of the same size": ((0.045, 0.3), (0.045, 0.3)),
    "one noisy, one 27% too low": ((0.06125, 0.35), (-0.31266, 0.1)),
}
# Share of the errors that remains after a day, by the time that they need to halve.
REMAINS = {"7 days": 0.9, "23 days": 0.97, "69 days": 0.99, "139 days": 0.995, "231 days": 0.997}
LASTING = ("7 days", "23 days", "69 days")


def simulate(
    rng: np.random.Generator,
    forecasters: Sequence[tuple[float, float]],
    size: int,
    horizon: int,
    *,
    shocks: str = "Normal",
    halving: str = "7 days",
    markets: int = MARKETS,
    prices: int = 1,
) -> tuple[FloatArray, FloatArray]:
    """Measured variance of each day, and mean variance that each forecaster expects before it.

    The variance follows a GARCH(1,1). The measure is the squared return of the day, or the
    realized variance of several returns in the day, and an extreme day is extreme for both. The
    first axis of the forecasts has one row per forecaster. The last axis of both arrays has one
    column per market.
    """
    mean, deviation = np.array(forecasters).T[:, :, None]
    remains = REMAINS[halving]
    fall = ((ARCH + GARCH) ** np.arange(horizon)).mean()
    variance = np.ones(markets)
    error = deviation * rng.standard_normal((len(forecasters), markets))
    measured, forecasts = [], []
    for _ in range(WARM_UP + size + horizon):
        forecasts.append((1 + fall * (variance - 1)) * np.exp(mean + error))
        if prices > 1:
            surprise = SURPRISES[shocks](rng, markets)
            square = variance * surprise * rng.standard_normal(markets) ** 2
            others = variance * surprise * rng.chisquare(prices - 1, markets)
            measured.append((square + others) / prices)
        else:
            if shocks == "Extreme":
                shock = rng.standard_t(FREEDOM, markets) * np.sqrt(1 - 2 / FREEDOM)
            else:
                shock = np.sqrt(SURPRISES[shocks](rng, markets)) * rng.standard_normal(markets)
            square = variance * shock**2
            measured.append(square)
        variance = 1 - ARCH - GARCH + ARCH * square + GARCH * variance
        fresh = np.sqrt(1 - remains**2) * deviation * rng.standard_normal(error.shape)
        error = remains * error + fresh
    known = np.stack(forecasts[WARM_UP : WARM_UP + size], axis=1)
    return np.array(measured[WARM_UP:]), known


def ahead(measured: FloatArray, size: int, horizon: int) -> FloatArray:
    """Mean of the measure over the days that each forecast covers."""
    total = np.cumsum([np.zeros(measured.shape[1]), *measured], axis=0)
    mean: FloatArray = (total[horizon:] - total[:-horizon])[:size] / horizon
    return mean


def losses(
    size: int,
    horizon: int,
    shocks: str,
    pair: str,
    halving: str = "7 days",
    pairs: int = 1,
    markets: int = MARKETS,
) -> FloatArray:
    """QLIKE of each forecaster, at each date of each market."""
    case = SHOCKS.index(shocks), list(FORECASTERS).index(pair)
    rng = np.random.default_rng([size, horizon, *case])
    chosen = {"shocks": shocks, "halving": halving, "markets": markets}
    measured, known = simulate(rng, FORECASTERS[pair] * pairs, size, horizon, **chosen)
    found: FloatArray = qlike(ahead(measured, size, horizon), known)
    return found


def statistic(gaps: FloatArray, weights: npt.ArrayLike) -> FloatArray:
    """The t statistic of the mean of each column, with one weight per lag."""
    centred = gaps - gaps.mean(axis=0)
    variance = (centred**2).sum(axis=0)
    for lag, weight in enumerate(np.asarray(weights, dtype=float), start=1):
        variance += 2 * weight * (centred[lag:] * centred[:-lag]).sum(axis=0)
    # The weights of the original test can give a negative variance, which finds no gap here.
    found: FloatArray = gaps.sum(axis=0) / np.sqrt(np.where(variance > 0, variance, np.inf))
    return found


def bartlett(gaps: FloatArray) -> IntArray:
    """Sign of the mean of each column if it is clear at 5%, else 0, with the Bartlett kernel.

    The number of lags is the rule of Lazarus, Lewis, Stock and Watson (2018). The critical value of
    Kiefer and Vogelsang (2005) allows for the noise of the variance ("fixed-b").
    """
    width = int(1.3 * len(gaps) ** 0.5)
    share = width / len(gaps)
    critical = 1.96 + 2.9694 * share + 0.4160 * share**2 - 0.5324 * share**3
    found = statistic(gaps, 1 - np.arange(1, width) / width)
    return (found > critical).astype(int) - (found < -critical)


def subsampling(gaps: FloatArray) -> IntArray:
    """Sign of the mean of each column if it is clear at 5%, else 0, without any variance.

    Frederiksen, Matsui and Pedersen (2026) compare the sum divided by the root of the sum of
    squares with the same ratio on every block of 1.5 √n dates. The variance can be infinite.
    """

    def ratio(values: FloatArray) -> FloatArray:
        size = np.sqrt(np.einsum("...i,...i", values, values))
        found: FloatArray = np.divide(
            values.sum(axis=-1), size, np.zeros_like(size), where=size > 0
        )
        return found

    length = int(1.5 * len(gaps) ** 0.5)
    blocks = ratio(np.lib.stride_tricks.sliding_window_view(gaps, length, axis=0))
    low, high = np.quantile(blocks, [0.025, 0.975], axis=0, method="inverted_cdf")
    found, rounding = ratio(gaps.T), 1e-9
    return (found > high + rounding).astype(int) - (found < low - rounding)


def alarms(
    size: int, horizon: int, shocks: str, pair: str, halving: str = "7 days"
) -> dict[str, float]:
    """Share of the markets where each test finds a gap."""
    first, second = losses(size, horizon, shocks, pair, halving)
    p_values = np.array(
        [
            diebold_mariano(one, two, horizon=horizon).p_value
            for one, two in zip(first.T, second.T, strict=True)
        ]
    )
    gaps, lags = first - second, np.arange(1, horizon)
    # Harvey, Leybourne and Newbold (1997)
    small = np.sqrt((size + 1 - 2 * horizon + horizon * (horizon - 1) / size) / size)
    original = statistic(gaps, np.ones(horizon - 1)) * small
    tests = {
        "Cosines, as here": p_values < 0.05,
        "Cosines, as here, at the level of 5% / 30": p_values < 0.05 / 30,
        "Bartlett, 1.3 √n lags, fixed-b critical value": bartlett(gaps) != 0,
        "Bartlett, horizon - 1 lags, normal distribution": (
            abs(statistic(gaps, 1 - lags / horizon)) > scipy.stats.norm.ppf(0.975)
        ),
        "No weights, horizon - 1 lags, small sample correction": (
            abs(original) > scipy.stats.t.ppf(0.975, size - 1)
        ),
        "Subsampling": subsampling(gaps) != 0,
    }
    return {name: float(np.mean(found)) for name, found in tests.items()}


def lost(size: int, horizon: int, shocks: str, pair: str) -> float:
    """Share of the markets where the 90% confidence set loses one of six forecasters."""
    found = losses(size, horizon, shocks, pair, pairs=3, markets=MARKETS_FOR_THE_SET)
    kept = [
        len(model_confidence_set(pd.DataFrame(one.T), horizon=horizon, simulations=1000).models)
        for one in np.moveaxis(found, -1, 0)
    ]
    return float(np.mean(np.array(kept) < 6))


def table(first: str, rows: dict[str, list[float]]) -> str:
    """Write shares as a Markdown table, with one column per number of forecasts and horizon."""
    settings = product(SIZES, HORIZONS)
    head = [first, *(f"{size:,}, {days} day{'s' * (days > 1)}" for size, days in settings)]
    lines = [[name, *(f"{share:.1%}" for share in shares)] for name, shares in rows.items()]
    widths = [max(map(len, column)) for column in zip(head, *lines, strict=True)]
    lines = [head, ["-" * width for width in widths], *lines]
    return "\n".join(
        f"| {' | '.join(cell.ljust(width) for cell, width in zip(line, widths, strict=True))} |"
        for line in lines
    )


def main() -> None:
    """Simulate every setting, and print the tables."""
    cases, settings = list(product(SHOCKS, FORECASTERS)), list(product(SIZES, HORIZONS))
    jobs = [(*setting, *case) for case in cases for setting in settings]
    usual, *longer = LASTING
    slow = [(*setting, *cases[0], halving) for halving in longer for setting in settings]
    with ProcessPoolExecutor() as pool:
        gaps = dict(zip(jobs, pool.map(alarms, *zip(*jobs, strict=True)), strict=True))
        lasting = dict(zip(slow, pool.map(alarms, *zip(*slow, strict=True)), strict=True))
        sets = dict(zip(jobs, pool.map(lost, *zip(*jobs, strict=True)), strict=True))

    def shares(case: tuple[str, str], test: str) -> list[float]:
        return [gaps[*setting, *case][test] for setting in settings]

    ours, *_ = names = list(gaps[jobs[0]])
    print(table("Shocks, forecasters", {", ".join(case): shares(case, ours) for case in cases}))
    print(f"\nErrors that last: {', '.join(cases[0])}\n")
    lines = {usual: shares(cases[0], ours)}
    for halving in longer:
        lines[halving] = [lasting[*setting, *cases[0], halving][ours] for setting in settings]
    print(table("The errors halve in", lines))
    for case in (cases[0], cases[-1]):
        print(f"\nOther tests: {', '.join(case)}\n")
        print(table("Test", {name: shares(case, name) for name in names}))
    print("\nThe confidence set loses at least one forecaster:\n")
    lines = {", ".join(case): [sets[*setting, *case] for setting in settings] for case in cases}
    print(table("Shocks, forecasters", lines))


if __name__ == "__main__":
    main()
