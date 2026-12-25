"""What a HAR model on squared returns costs when it expects a negative variance.

    uv run experiments/volatility_forecasting/intraday_negative_forecasts.py

Invents classes of 40 stocks with extreme days and prices in cents, and compares two HAR models one
session ahead: on realized variances, and on squared returns. A forecast below every value of its
window becomes the lowest value, as in HARModel, or the mean of the window, the rule proposed
first. The tests are those of the study. The regression is written here again, because it must be
fast. intraday_limits.py compares more rules, against the true variance.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import intraday_study as study
import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]
Guarded = tuple[FloatArray, FloatArray, FloatArray]  # raw forecasts, lowest value, mean

ASSETS, SESSIONS = 40, 2996
VOLATILITY, PRICE = 0.015, 60.0
GAIN, NOTHING = "intraday prices help", "they bring nothing"
LAGS = (1, 5, 22)


def har(measure: FloatArray) -> Guarded:
    """Forecast of each session from the one before, with the rolling windows of the study."""
    size, train = len(measure), study.TRAIN_SIZE
    raw, lowest, mean = (np.full(size, np.nan) for _ in range(3))
    for end in range(train, size, study.REFIT_EVERY):
        last = min(end + study.REFIT_EVERY - 1, size - 2)
        if last < end - 1:
            continue
        window = measure[end - train : end]
        sums = np.r_[0, (measure / window.mean()).cumsum()]

        def past(days: npt.NDArray[np.int_], sums: FloatArray = sums) -> FloatArray:
            means = [(sums[days + 1] - sums[days + 1 - lag]) / lag for lag in LAGS]
            return np.column_stack([np.ones(len(days)), *means])

        known = np.arange(end - train + max(LAGS) - 1, end - 1)
        target = measure[known + 1] / window.mean()
        weights = np.linalg.lstsq(past(known), target, rcond=None)[0]
        made = slice(end - 1, last + 1)
        raw[made] = past(np.arange(end - 1, last + 1)) @ weights * window.mean()
        lowest[made], mean[made] = window.min(), window.mean()
    return raw, lowest, mean


def asset(
    rng: np.random.Generator, degrees: int, world: str, common: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Squared returns and realized variances of one stock. An extreme day is seen by both."""
    extreme = (degrees - 2) / rng.chisquare(degrees, SESSIONS)
    own = rng.standard_normal(SESSIONS)
    shocks = np.sqrt(extreme) * (np.sqrt(0.5) * common + np.sqrt(0.5) * own)
    level = np.empty(SESSIONS)
    if world == GAIN:
        slow = fast = 0.0
        for day, (one, two) in enumerate(rng.standard_normal((SESSIONS, 2))):
            slow, fast = 0.99 * slow + 0.08 * one, 0.70 * fast + 0.35 * two
            level[day] = np.exp(slow + fast - 0.28)
    else:  # the variance only depends on the past returns
        now = 1.0
        for day in range(SESSIONS):
            level[day] = now
            now = 0.03 + 0.09 * now * shocks[day] ** 2 + 0.88 * now
    realized = VOLATILITY**2 * level * extreme * rng.chisquare(79, SESSIONS) / 79
    closes = np.round(PRICE * np.exp(VOLATILITY * np.sqrt(level) * shocks), 2)
    return np.maximum(np.log(closes / PRICE) ** 2, study.TINY), realized


def market(seed: int, degrees: int, world: str) -> dict[str, float]:
    """Answer of the tests on one class, with each rule for the negative forecasts."""
    rng = np.random.default_rng(seed)
    common = rng.standard_normal(SESSIONS)
    origins = np.arange(study.TRAIN_SIZE - 1, SESSIONS - 1)
    gaps: dict[str, list[FloatArray]] = {"lowest": [], "mean": []}
    negative = 0
    for _ in range(ASSETS):
        squares, realized = asset(rng, degrees, world, common)

        def level(values: FloatArray) -> FloatArray:
            sums = np.r_[0, values.cumsum()]
            return sums[origins + 1] - sums[origins + 1 - study.TRAIN_SIZE]

        target = level(squares) / level(realized) * realized[origins + 1]
        intraday, daily = har(realized), har(squares)
        scale = (daily[2] / intraday[2])[origins]
        negative += int((daily[0] < daily[1])[origins].sum())
        for place, rule in ((1, "lowest"), (2, "mean")):
            ours, theirs = (
                np.where(one[0] < one[1], one[place], one[0])[origins] for one in (intraday, daily)
            )
            losses = [np.log(f) + target / f for f in (ours * scale, theirs)]
            gaps[rule].append(losses[0] - losses[1])
    found: dict[str, float] = {"negative": negative}
    for rule, each in gaps.items():
        gap = pd.Series(np.mean(each, axis=0))
        test = study.compare(gap, 1, gap)
        sign = np.sign(test.difference)
        confirmed = test.p_value < study.LEVEL and test.second == sign
        found |= {f"{rule} gap": test.difference, f"{rule} answer": sign if confirmed else 0}
    return found


def main() -> None:
    """Print one line for each situation."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--markets", type=int, default=60)
    parser.add_argument("--jobs", type=int)
    options = parser.parse_args()
    seeds = range(9000, 9000 + options.markets)
    rows = []
    for world in (GAIN, NOTHING):
        for degrees in (6, 4):
            with ProcessPoolExecutor(options.jobs) as pool:
                table = pd.DataFrame(list(pool.map(market, seeds, repeat(degrees), repeat(world))))
            row = {
                "World": world,
                "Degrees of freedom": degrees,
                "Classes with a negative forecast": f"{(table['negative'] > 0).mean():.0%}",
            }
            for rule in ("lowest", "mean"):
                answers = table[f"{rule} answer"]
                row |= {
                    f"{rule}: median gap": f"{table[f'{rule} gap'].median():.4g}",
                    f"{rule}: better": f"{(answers < 0).mean():.0%}",
                    f"{rule}: worse": f"{(answers > 0).mean():.0%}",
                }
            rows.append(row)
    print(f"{options.markets} classes of {ASSETS} stocks, one session ahead\n")
    print(study.markdown(pd.DataFrame(rows)))


if __name__ == "__main__":
    main()
