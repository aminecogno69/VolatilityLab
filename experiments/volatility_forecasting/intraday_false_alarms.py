"""How often would the multi-asset study claim a gain that does not exist, and miss a real one?

    uv run experiments/volatility_forecasting/intraday_false_alarms.py

It invents classes of correlated assets, and three forecasters: one that stands for the intraday
model and two references. Each multiplies the best possible forecast by the exponential of an error.
The tests are those of intraday_study.py. intraday_protocol.md explains the results. It takes a few
minutes and downloads nothing.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import numpy.typing as npt
import pandas as pd
from false_alarms import ARCH, FREEDOM, GARCH
from intraday_study import CLASSES, HORIZONS, LEVEL, by_day, compare, holm, joint

from volatilitylab.forecasting import diebold_mariano, qlike

FloatArray = npt.NDArray[np.float64]

MARKETS, BATCH, WARM_UP = 1000, 50, 300
# Number of assets and of forecasts of each class, close to the public description of the archive.
SIZES = dict(zip(CLASSES, ((40, 1970), (5, 3430), (4, 3400)), strict=True))
SHARED = 0.5  # correlation between assets, for the shocks and for the errors
NOISE = 0.15  # of a daily realized variance, as a standard deviation of its logarithm
USUAL, EQUAL = (0.045, 0.3), ((0.045, 0.3),) * 3
KINDS = ("one test", "usual", "control", "claim", "confirmed")
# Mean and standard deviation of the errors: the intraday model, then both references. The first
# three cases are ties, because mean + exp(deviation**2 / 2 - mean) is the same.
CASES = {
    "Tie, errors halve in 7 days": (EQUAL, 0.9, "Normal"),
    "Tie, errors halve in 69 days": (EQUAL, 0.99, "Normal"),
    "Tie, extreme shocks, references 27% too low": (
        ((0.06125, 0.35), (-0.31266, 0.1), (-0.31266, 0.1)),
        0.97,
        "Extreme",
    ),
    "Real gain of 0.010": (((0.0325, 0.255), USUAL, USUAL), 0.97, "Normal"),
    "Real gain of 0.025": (((0.0195, 0.198), USUAL, USUAL), 0.97, "Normal"),
}


def draws(rng: np.random.Generator, shape: tuple[int, ...]) -> FloatArray:
    """Normal draws of the assets (last axis), with the correlation ``SHARED``."""
    common = rng.standard_normal((*shape[:-1], 1))
    return np.sqrt(SHARED) * common + np.sqrt(1 - SHARED) * rng.standard_normal(shape)


def class_gaps(name: str, case: str, seed: int) -> dict[int, tuple[FloatArray, FloatArray]]:
    """Gaps of the class by origin, then by target day: references, markets, dates."""
    assets, dates = SIZES[name]
    errors, remains, shocks = CASES[case]
    rng = np.random.default_rng([seed, CLASSES.index(name), list(CASES).index(case)])
    mean, deviation = np.array(errors).T[:, :, None, None]
    variance, error = np.ones((BATCH, assets)), deviation * draws(rng, (3, BATCH, assets))
    longest = max(HORIZONS)
    known, wrong, realized = [], [], []
    for _ in range(WARM_UP + dates + longest):
        known.append(variance)
        wrong.append(mean + error)
        shock = draws(rng, (BATCH, assets))
        if shocks == "Extreme":
            chi = rng.chisquare(FREEDOM, (BATCH, 1)) / FREEDOM
            shock = shock / np.sqrt(chi) * np.sqrt(1 - 2 / FREEDOM)
        noise = NOISE * rng.standard_normal((BATCH, assets)) - NOISE**2 / 2
        realized.append(variance * np.exp(noise))
        variance = 1 - ARCH - GARCH + ARCH * variance * shock**2 + GARCH * variance
        error = remains * error + np.sqrt(1 - remains**2) * deviation * draws(
            rng, (3, BATCH, assets)
        )
    total = np.cumsum([np.zeros((BATCH, assets)), *realized[WARM_UP:]], axis=0)
    now = np.array(known[WARM_UP : WARM_UP + dates])
    factor = np.array(wrong[WARM_UP : WARM_UP + dates])
    found = {}
    for horizon in HORIZONS:
        target = (total[horizon : horizon + dates] - total[:dates]) / horizon
        fall = ((ARCH + GARCH) ** np.arange(horizon)).mean()
        best = 1 + fall * (now - 1)
        forecast = best[:, None] * np.exp(factor)
        measure = np.array(realized[WARM_UP : WARM_UP + dates + horizon - 1])[:, None]
        # Dates, forecasters, markets, once the assets are averaged.
        tables = (
            qlike(target[:, None], forecast).mean(axis=-1),
            by_day(np.log(forecast), 1 / forecast, measure, horizon).mean(axis=-1),
        )
        one, two = ((t[:, :1] - t[:, 1:]).transpose(1, 2, 0) for t in tables)
        found[horizon] = one, two
    return found


def usual(gap: FloatArray, horizon: int) -> bool:
    """Answer of the library without the longer waves of the study."""
    return diebold_mariano(gap, np.zeros(len(gap)), horizon=horizon).p_value < LEVEL


def batch(case: str, seed: int) -> list[dict[str, float]]:
    """Answers of the study in each market of a batch."""
    cells = {name: class_gaps(name, case, seed) for name in CLASSES}
    rows = []
    for market in range(BATCH):
        row: dict[str, float] = {}
        p_values, signs, agreed = {}, {}, {}
        for name, horizon in product(CLASSES, HORIZONS):
            cell = f"{name}, {horizon}"
            tests = [
                compare(pd.Series(gap[market]), horizon, pd.Series(days[market]))
                for gap, days in zip(*cells[name][horizon], strict=True)
            ]
            signs[cell], p_values[cell] = joint(*tests)
            agreed[cell] = all(test.second == signs[cell] for test in tests)
            row[f"one test|{cell}"] = tests[0].p_value < LEVEL
            row[f"usual|{cell}"] = usual(cells[name][horizon][0][0][market], horizon)
            row[f"control|{cell}"] = tests[0].second != 0
        adjusted = holm(p_values)
        for cell, value in adjusted.items():
            row[f"claim|{cell}"] = value < LEVEL and signs[cell] < 0
            row[f"confirmed|{cell}"] = row[f"claim|{cell}"] and agreed[cell]
        row["any"] = any(value < LEVEL and signs[cell] < 0 for cell, value in adjusted.items())
        rows.append(row)
    return rows


def main() -> None:
    """Simulate every case, and print one table per case."""
    seeds = range(MARKETS // BATCH)
    jobs = list(product(CASES, seeds))
    with ProcessPoolExecutor() as pool:
        answers = list(pool.map(batch, *zip(*jobs, strict=True)))
    for case in CASES:
        rows = [
            row
            for (name, _), found in zip(jobs, answers, strict=True)
            if name == case
            for row in found
        ]
        shares = pd.DataFrame(rows).astype(float).mean()
        print(f"\n{case}: at least one claimed gain in {shares['any']:.1%}\n")
        print(
            "| Class, horizon | One test | Usual waves | Control test | Claimed gain | Confirmed |"
        )
        print("| --- | --- | --- | --- | --- | --- |")
        for name, horizon in product(CLASSES, HORIZONS):
            cell = f"{name}, {horizon}"
            values = [shares[f"{kind}|{cell}"] for kind in KINDS]
            print(f"| {cell} | {' | '.join(f'{value:.1%}' for value in values)} |")


if __name__ == "__main__":
    main()
