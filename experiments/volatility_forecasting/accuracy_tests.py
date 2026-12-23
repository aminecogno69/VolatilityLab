"""Which test of equal accuracy can be trusted, and when?

    uv run experiments/volatility_forecasting/accuracy_tests.py

It invents markets where two forecasters are equally good, in an ordinary situation and in others
that break the usual assumptions: extreme returns, errors that last for months, a precise measure
of the variance, squared errors. It prints how often each test at the 5% level finds a gap, how
often it finds a real one, and how often the confidence set loses a good forecaster.
docs/accuracy-tests.md explains the results. It takes a few minutes and downloads nothing.
"""

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.fft
import scipy.stats
from false_alarms import FORECASTERS, ahead, simulate, statistic

from volatilitylab.forecasting import model_confidence_set
from volatilitylab.forecasting.accuracy import qlike

FloatArray = npt.NDArray[np.float64]
Test = Callable[[FloatArray, FloatArray, int], FloatArray]

MARKETS, MARKETS_FOR_THE_SET = 4000, 1000
SETTINGS = ((500, 1), (500, 21), (2000, 1), (2000, 21))
LONGER = tuple(product((1, 21), (500, 1000, 2000, 4000)))
FEW, GROUPS, DRAWS = 8, 8, 399
MANY = 20  # forecasters in the largest confidence set
LENGTHS = (1.5, 3, 4.5)  # of the blocks, in square roots of the number of days
GAP = 2  # size of the real gaps, in standard errors of the mean gap
GAPS = (1, 2, 3, 4, 5)
PRICES = 78  # returns of 5 minutes in a session of 6.5 hours
SAME, LOW = FORECASTERS.values()
# Both have the same expected squared error when the shocks are normal.
LOW_SQUARED = ((-0.18375, 0.35), (-0.40981, 0.1))


@dataclass(frozen=True)
class Situation:
    """A kind of market, and two forecasters that are equally good on it."""

    forecasters: tuple[tuple[float, float], ...] = SAME
    shocks: str = "Normal"
    halving: str = "7 days"
    prices: int = 1
    loss: str = "qlike"


SITUATIONS = {
    "Ordinary": Situation(),
    "One model too low": Situation(LOW),
    "Extreme returns": Situation(shocks="Extreme"),
    "Extreme returns, one model too low": Situation(LOW, shocks="Extreme"),
    "Errors halve in 69 days": Situation(halving="69 days"),
    "Errors halve in 23 days, precise measure": Situation(halving="23 days", prices=PRICES),
    "Errors halve in 69 days, precise measure": Situation(halving="69 days", prices=PRICES),
    "Squared error, one model too low": Situation(LOW_SQUARED, loss="mse"),
    # Several problems at once. These two were added after the choice of the tests to combine.
    "One model too low, 69 days, precise measure": Situation(LOW, halving="69 days", prices=PRICES),
    "Extreme returns, one model too low, precise measure": Situation(
        LOW, shocks="Extreme", prices=PRICES
    ),
}


def gaps(
    name: str, size: int, horizon: int, markets: int = MARKETS
) -> tuple[FloatArray, FloatArray]:
    """Gap between the losses of the forecasters, for each forecast and for each day.

    Each loss is linear in the measured variance, so the days of a forecast share its loss.
    """
    case = SITUATIONS[name]
    rng = np.random.default_rng([size, horizon, list(SITUATIONS).index(name)])
    measured, (first, second) = simulate(
        rng,
        case.forecasters,
        size,
        horizon,
        shocks=case.shocks,
        halving=case.halving,
        markets=markets,
        prices=case.prices,
    )
    if case.loss == "qlike":
        level: FloatArray = np.log(first / second)
        slope: FloatArray = 1 / first - 1 / second
    else:
        level, slope = first**2 - second**2, -2 * (first - second)
    days = spread(level, horizon) + measured[: size + horizon - 1] * spread(slope, horizon)
    return level + slope * ahead(measured, size, horizon), days


def spread(values: FloatArray, horizon: int) -> FloatArray:
    """Share the value of each forecast between the days that it covers."""
    empty = np.zeros((horizon - 1, values.shape[1]))
    return moving(np.vstack([empty, values, empty]), horizon) / horizon


def moving(values: FloatArray, length: int) -> FloatArray:
    """Sum of every block of consecutive rows."""
    total = np.cumsum(np.vstack([np.zeros((1, values.shape[1])), values]), axis=0)
    blocks: FloatArray = total[length:] - total[:-length]
    return blocks


def usual_cosines(count: int, horizon: int) -> int:
    """Number of cosines of the Diebold-Mariano test in VolatilityLab."""
    return min(int(0.4 * count ** (2 / 3)), count // (2 * horizon))


# Each test gives one score per market: above 1, it finds a gap at the 5% level.


def cosines(values: FloatArray, number: int) -> FloatArray:
    """Student t test with the variance of the slowest cosine waves (Lazarus and others, 2018)."""
    components = scipy.fft.dct(values, axis=0, norm="ortho")[: number + 1]
    error = np.sqrt((components[1:] ** 2).mean(axis=0))
    score: FloatArray = np.abs(components[0]) / error / scipy.stats.t.ppf(0.975, number)
    return score


def bartlett(values: FloatArray) -> FloatArray:
    """Bartlett kernel, with the critical value of Kiefer and Vogelsang (2005)."""
    width = int(1.3 * len(values) ** 0.5)
    share = width / len(values)
    critical = 1.96 + 2.9694 * share + 0.4160 * share**2 - 0.5324 * share**3
    score: FloatArray = np.abs(statistic(values, 1 - np.arange(1, width) / width)) / critical
    return score


def groups(values: FloatArray, number: int = GROUPS) -> FloatArray:
    """Student t test on the means of a few long groups (Ibragimov and Müller, 2010)."""
    means = np.stack([part.mean(axis=0) for part in np.array_split(values, number)])
    error = means.std(axis=0, ddof=1) / number**0.5
    score: FloatArray = np.abs(means.mean(axis=0)) / error / scipy.stats.t.ppf(0.975, number - 1)
    return score


def self_normalized(values: FloatArray) -> FloatArray:
    """The variance is the one of the partial sums, without any bandwidth (Lobato, 2001)."""
    count = len(values)
    partial = np.cumsum(values - values.mean(axis=0), axis=0)
    score: FloatArray = np.sqrt(
        count * values.mean(axis=0) ** 2 / ((partial**2).sum(axis=0) / count**2) / 45.40
    )
    return score


def bootstrap(values: FloatArray, length: int, draws: int = DRAWS) -> FloatArray:
    """Block bootstrap of the t statistic of the block means."""
    number, rng = len(values) // length, np.random.default_rng(0)
    means = moving(values, length) / length

    def ratio(chosen: FloatArray, centre: npt.ArrayLike) -> FloatArray:
        found: FloatArray = (chosen.mean(axis=0) - centre) / chosen.std(axis=0, ddof=1)
        return found

    parts = values[: number * length].reshape(number, length, -1).mean(axis=1)
    markets, centre = values.shape[1], means.mean(axis=0)
    luck = np.stack(
        [
            ratio(means[rng.integers(len(means), size=(number, markets)), range(markets)], centre)
            for _ in range(draws)
        ]
    )
    return beyond(ratio(parts, 0), luck)


def subsampling(days: FloatArray, length: float = 3) -> FloatArray:
    """The test of `Evaluation.subsampling_test`, on many markets at once."""
    length = int(length * len(days) ** 0.5)

    def ratio(total: FloatArray, squares: FloatArray) -> FloatArray:
        found: FloatArray = np.divide(
            total, np.sqrt(squares), np.zeros_like(total), where=squares > 0
        )
        return found

    blocks = ratio(moving(days, length), moving(days**2, length))
    return beyond(ratio(days.sum(axis=0), (days**2).sum(axis=0)), blocks)


def beyond(whole: FloatArray, luck: FloatArray) -> FloatArray:
    """Score of a statistic, from its rank among the values that luck gives."""
    under, over = (luck <= whole).sum(axis=0), (luck >= whole).sum(axis=0)
    p_value = 2 * (1 + np.minimum(under, over)) / (1 + len(luck))
    # Beyond all of them, a larger statistic still has a larger score, to compare the power.
    low, high = np.minimum(luck.min(axis=0), 0), np.maximum(luck.max(axis=0), 0)
    limit = np.where(whole > 0, high, low)
    excess = np.divide(whole, limit, np.ones_like(whole), where=limit != 0)
    score: FloatArray = 0.05 / p_value * np.maximum(excess, 1)
    return score


def usual(values: FloatArray, days: FloatArray, horizon: int) -> FloatArray:
    """The Diebold-Mariano test of VolatilityLab."""
    return cosines(values, usual_cosines(len(values), horizon))


def fewer(values: FloatArray, days: FloatArray, horizon: int) -> FloatArray:
    """The same test with `degrees=8`."""
    return cosines(values, min(FEW, usual_cosines(len(values), horizon)))


TESTS: dict[str, Test] = {
    "Cosines": usual,
    "8 cosines": fewer,
    "Subsampling": lambda values, days, horizon: subsampling(days),
    "Bartlett": lambda values, days, horizon: bartlett(values),
    "8 groups": lambda values, days, horizon: groups(values),
    "Self-normalized": lambda values, days, horizon: self_normalized(values),
    "Bootstrap": lambda values, days, horizon: bootstrap(
        values, len(values) // usual_cosines(len(values), horizon)
    ),
}
OURS = tuple(TESTS)[:3]
TOGETHER = "All three"


def scores(
    values: FloatArray, days: FloatArray, horizon: int, names: tuple[str, ...]
) -> dict[str, FloatArray]:
    """Score of each test on each market. Together, the tests of the library must all agree."""
    found = {name: TESTS[name](values, days, horizon) for name in names}
    return found | {TOGETHER: np.min([found[name] for name in OURS], axis=0)}


def standard_error(values: FloatArray) -> float:
    """Standard error of the mean gap, which a few extreme markets cannot change."""
    low, high = np.quantile(values.mean(axis=0), scipy.stats.norm.cdf([-1, 1]))
    return float(high - low) / 2


def study(
    name: str, size: int, horizon: int, names: tuple[str, ...] = tuple(TESTS), power: bool = True
) -> dict[str, tuple[float, ...]]:
    """False alarms of each test, then its power when the second or the first model is better.

    For the power, each test is first adjusted to find a false gap on 5% of the markets.
    """
    values, days = gaps(name, size, horizon)
    luck = scores(values, days, horizon, names)
    found = {test: [float(np.mean(score > 1))] for test, score in luck.items()}
    if power:
        shift = np.full_like(values, GAP * standard_error(values))
        for sign in (1, -1):
            moved = values + sign * shift, days + sign * spread(shift, horizon)
            for test, score in scores(*moved, horizon, names).items():
                found[test].append(float(np.mean(score > np.quantile(luck[test], 0.95))))
    return {test: tuple(shares) for test, shares in found.items()}


def power(name: str, size: int, horizon: int) -> dict[str, list[float]]:
    """How often the tests of the library find a real gap, by size of the gap."""
    values, days = gaps(name, size, horizon)
    found: dict[str, list[float]] = {test: [] for test in (*OURS, TOGETHER)}
    for errors in GAPS:
        shift = np.full_like(values, errors * standard_error(values))
        moved = values + shift, days + spread(shift, horizon)
        for test, score in scores(*moved, horizon, OURS).items():
            found[test].append(float(np.mean(score > 1)))
    return found


def by_length(name: str, size: int, horizon: int) -> dict[float, list[float]]:
    """False alarms of the subsampling test, and its power on a gap, by length of the blocks."""
    values, days = gaps(name, size, horizon)
    shift = spread(np.full_like(values, GAP * standard_error(values)), horizon)
    found = {}
    for length in LENGTHS:
        luck = subsampling(days, length)
        limit = np.quantile(luck, 0.95)
        real = [np.mean(subsampling(days + sign * shift, length) > limit) for sign in (1, -1)]
        found[length] = [float(np.mean(luck > 1)), float(np.mean(real))]
    return found


def lost(name: str, size: int, horizon: int, degrees: int | None, models: int = 6) -> float:
    """Share of the markets where the 90% confidence set loses one of the forecasters."""
    case = SITUATIONS[name]
    rng = np.random.default_rng([size, horizon, list(SITUATIONS).index(name), models])
    measured, known = simulate(
        rng,
        case.forecasters * (models // 2),
        size,
        horizon,
        shocks=case.shocks,
        halving=case.halving,
        markets=MARKETS_FOR_THE_SET,
        prices=case.prices,
    )
    losses = np.moveaxis(qlike(ahead(measured, size, horizon), known), -1, 0)
    kept = [
        len(
            model_confidence_set(
                pd.DataFrame(one.T), horizon=horizon, simulations=1000, degrees=degrees
            ).models
        )
        for one in losses
    ]
    return float(np.mean(np.array(kept) < models))


def table(head: list[str], rows: dict[str, list[float]]) -> str:
    """Write shares as a Markdown table, with a dash for those that are unknown."""
    lines = [
        [name, *("-" if np.isnan(share) else f"{share:.1%}" for share in shares)]
        for name, shares in rows.items()
    ]
    widths = [max(map(len, column)) for column in zip(head, *lines, strict=True)]
    lines = [head, ["-" * width for width in widths], *lines]
    return "\n".join(
        f"| {' | '.join(cell.ljust(width) for cell, width in zip(line, widths, strict=True))} |"
        for line in lines
    )


def ahead_of(horizon: int) -> str:
    """Name of a horizon."""
    return f"{horizon} day{'s' * (horizon > 1)}"


def main() -> None:
    """Simulate every situation, and print the tables."""
    jobs = [(name, *setting) for name in SITUATIONS for setting in SETTINGS]
    hard = ("Extreme returns, one model too low", "Errors halve in 69 days, precise measure")
    more = [(name, size, horizon, OURS, False) for name in SITUATIONS for horizon, size in LONGER]
    sets = [
        (name, *setting, most, models)
        for name, models in (("Ordinary", 6), ("Ordinary", MANY), *((name, 6) for name in hard))
        for most in (None, FEW)
        for setting in SETTINGS
    ]
    with ProcessPoolExecutor() as pool:
        found = dict(zip(jobs, pool.map(study, *zip(*jobs, strict=True)), strict=True))
        longer = dict(zip(more, pool.map(study, *zip(*more, strict=True)), strict=True))
        without = dict(zip(sets, pool.map(lost, *zip(*sets, strict=True)), strict=True))
        real = pool.submit(power, "Ordinary", 2000, 1).result()
        first = [name for name in SITUATIONS if "precise" not in name and "Squared" not in name]
        tried = [(name, *setting) for setting in ((500, 21), (2000, 1)) for name in first]
        blocks = dict(zip(tried, pool.map(by_length, *zip(*tried, strict=True)), strict=True))
    names = [*TESTS, TOGETHER]
    for size, horizon in SETTINGS:
        print(f"\nFalse alarms: {size:,} forecasts, {ahead_of(horizon)}\n")
        rows = {
            name: [found[name, size, horizon][test][0] for test in names] for name in SITUATIONS
        }
        print(table(["Situation", *names], rows))
    for size, horizon in SETTINGS:
        print(f"\nPower at equal false alarms: {size:,} forecasts, {ahead_of(horizon)}\n")
        rows = {}
        for name, case in SITUATIONS.items():
            shares = [found[name, size, horizon][test][1:] for test in names]
            if len(set(case.forecasters)) == 1:
                rows[name] = [float(np.mean(share)) for share in shares]
            else:
                rows[f"{name}, and worse"] = [share[1] for share in shares]
                rows[f"{name}, but better"] = [share[0] for share in shares]
        print(table(["Situation", *names], rows))
    print("\nFalse alarms when the three tests must agree, by number of forecasts and horizon\n")
    rows = {
        name: [longer[name, size, horizon, OURS, False][TOGETHER][0] for horizon, size in LONGER]
        for name in SITUATIONS
    }
    head = [f"{size:,}, {ahead_of(horizon)}" for horizon, size in LONGER]
    print(table(["Situation", *head], rows))
    print("\nLength of the blocks, in √n days: false alarms, then power at equal false alarms\n")
    rows = {
        f"{name}, {size:,}, {ahead_of(horizon)}": [
            shares[length][place] for place in (0, 1) for length in LENGTHS
        ]
        for (name, size, horizon), shares in blocks.items()
    }
    head = [f"{what}, {length}" for what in ("False", "Real") for length in LENGTHS]
    print(table(["Situation", *head], rows))
    print("\nReal gaps found in the ordinary situation, by size in standard errors: 2,000, 1 day\n")
    print(table(["Test", *map(str, GAPS)], real))
    print("\nThe confidence set loses at least one good forecaster\n")
    rows = {
        f"{name}, {models} models, {'8 cosines' if most else 'cosines'}": [
            without[name, *setting, most, models] for setting in SETTINGS
        ]
        for name, *_, most, models in sets
    }
    print(
        table(
            ["Situation, test", *(f"{size:,}, {ahead_of(horizon)}" for size, horizon in SETTINGS)],
            rows,
        )
    )


if __name__ == "__main__":
    main()
