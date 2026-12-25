"""When are three tests of equal accuracy wrong together, and can the data warn about it?

    uv run experiments/volatility_forecasting/lasting_gaps.py

It invents markets where two forecasters are equally good in the long run. The first part makes
their errors last for a week to a year. The second one gives both of them the same error, which the
ratio of the forecasts cannot show. The third one compares real kinds of models, on markets with
one level of volatility, with two speeds, or with a level that changes. It prints how often the
three tests of VolatilityLab agree on a gap that does not exist, before and after the criteria of
`Evaluation.compare`, and how often an answer of `compare` is such a gap. docs/accuracy-tests.md
explains the results. It takes a few minutes and downloads nothing.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import numpy.typing as npt
import scipy.optimize
import scipy.signal
from accuracy_tests import LOW, OURS, PRICES, SAME, TOGETHER, ahead_of, scores, spread, table
from false_alarms import REMAINS, SURPRISES, ahead, simulate

FloatArray = npt.NDArray[np.float64]
Shares = tuple[float, ...]

MARKETS, REAL_MARKETS = 2000, 1000
SIZES, HORIZONS = (500, 1000, 2000, 4000), (1, 21)
PAIRS = {"one model too low": LOW, "errors of the same size": SAME}
# Own errors of two forecasters that also share one, with this standard deviation. The first is too
# low and the second too high, and the expected QLIKE of both is the same.
SHARED, SHARING = 0.35, ((-0.08375, 0.1), (0.22414, 0.1))
MEASURES = {"precise": PRICES, "squared return": 1}
FEWEST, PART, MOST = 1000, 20, 0.2  # the criteria of Evaluation.compare
# Share of the markets with an answer, below which we do not say how often an answer is wrong.
ENOUGH = 0.02

ONE, TWO, CHANGES = "One level", "Two speeds", "A level that changes"
MEMORY, BEFORE = 1000, 1100  # days that give the long mean, and days before the first forecast
DAYS = BEFORE + max(SIZES) + max(HORIZONS)
CLOSE = 0.25  # A model is never scaled by more, because nobody would keep it.


def judged(
    ratio: FloatArray, inverse: FloatArray, measured: FloatArray, horizon: int
) -> FloatArray:
    """Whether the three tests agree on a gap, the criteria refuse, and no test finds a gap.

    ``ratio`` is the logarithm of the ratio between two forecasts, and ``inverse`` the gap between
    their inverses. The gap between the QLIKE of the two is linear in the measured variance.
    """
    size = len(ratio)
    days = spread(ratio, horizon)
    days += measured[: size + horizon - 1] * spread(inverse, horizon)
    values = ratio + inverse * ahead(measured, size, horizon)
    found = scores(values, days, horizon, OURS)
    nothing = np.max([found[name] for name in OURS], axis=0) <= 1
    refused = (size < FEWEST) | (remembered(ratio) > MOST)
    return np.stack([found[TOGETHER] > 1, refused, nothing])


def remembered(ratio: FloatArray) -> FloatArray:
    """Autocorrelation of each column, at a lag of one twentieth of the dates."""
    lag, centred = len(ratio) // PART, ratio - ratio.mean(axis=0)
    found: FloatArray = (centred[lag:] * centred[:-lag]).sum(axis=0) / (centred**2).sum(axis=0)
    return found


def shares(found: FloatArray) -> Shares:
    """False gaps, refusals, false gaps that the criteria let through, and answers of `compare`."""
    together, refused, nothing = found.astype(bool)
    let_through, answered = together & ~refused, (together | nothing) & ~refused
    return tuple(float(one.mean()) for one in (together, refused, let_through, answered))


def among(wrong: FloatArray, answered: FloatArray) -> FloatArray:
    """Share of the answers that are wrong, when there are enough answers."""
    return np.where(answered < ENOUGH, np.nan, wrong / np.maximum(answered, ENOUGH))


def lasting(pair: str, halving: str, shocks: str, size: int, horizon: int) -> Shares:
    """Results for two forecasters whose errors last, with a precise measure."""
    case = [list(one).index(name) for one, name in ((PAIRS, pair), (REMAINS, halving))]
    rng = np.random.default_rng([size, horizon, *case, list(SURPRISES).index(shocks), 20])
    chosen = {"shocks": shocks, "halving": halving, "markets": MARKETS, "prices": PRICES}
    measured, (first, second) = simulate(rng, PAIRS[pair], size, horizon, **chosen)
    return shares(judged(np.log(first / second), 1 / first - 1 / second, measured, horizon))


def sharing(measure: str, halving: str, size: int, horizon: int) -> Shares:
    """Results for two forecasters that share an error, whose own errors halve in a week."""
    case = list(MEASURES).index(measure), list(REMAINS).index(halving)
    rng = np.random.default_rng([size, horizon, *case, 22])
    chosen = {"markets": MARKETS, "prices": MEASURES[measure]}
    measured, known = simulate(rng, SHARING, size, horizon, **chosen)
    remains, fresh = REMAINS[halving], rng.standard_normal((size, MARKETS))
    fresh[1:] *= np.sqrt(1 - remains**2)
    first, second = known * np.exp(SHARED * scipy.signal.lfilter([1], [1, -remains], fresh, axis=0))
    return shares(judged(np.log(first / second), 1 / first - 1 / second, measured, horizon))


def invent(kind: str, rng: np.random.Generator, markets: int) -> tuple[FloatArray, FloatArray]:
    """Squared return and precise variance of each day. The variance is 1 on average."""
    state, level = np.ones(markets), np.ones(markets)
    quick, slow = 0.5 * rng.standard_normal((2, markets))
    squares, precise = np.empty((2, DAYS, markets))
    for day in range(DAYS):
        variance = np.exp(quick + slow - 0.25) if kind == TWO else level * state
        surprise = SURPRISES["Moderate"](rng, markets)
        square = surprise * rng.standard_normal(markets) ** 2
        others = surprise * rng.chisquare(PRICES - 1, markets)
        squares[day], precise[day] = variance * square, variance * (square + others) / PRICES
        state = 0.02 + state * (0.08 * square + 0.90)
        if kind == TWO:
            quick = 0.9 * quick + 0.5 * (1 - 0.9**2) ** 0.5 * rng.standard_normal(markets)
            slow = 0.995 * slow + 0.5 * (1 - 0.995**2) ** 0.5 * rng.standard_normal(markets)
        if kind == CHANGES:  # about every two years
            fresh = np.exp(0.6 * rng.standard_normal(markets) - 0.18)
            level = np.where(rng.random(markets) < 1 / 500, fresh, level)
    return squares, precise


def past_mean(values: FloatArray, days: int) -> FloatArray:
    """Mean of the days before each forecast."""
    total = np.cumsum(np.vstack([np.zeros((1, values.shape[1])), values]), axis=0)
    ends = np.arange(BEFORE, BEFORE + max(SIZES))
    found: FloatArray = (total[ends] - total[ends - days]) / days
    return found


def smoothed(values: FloatArray, remains: float) -> FloatArray:
    """What remains of the values before each forecast, when they fade a little every day."""
    found: FloatArray = scipy.signal.lfilter([1], [1, -remains], values, axis=0)
    return found[BEFORE - 1 : BEFORE - 1 + max(SIZES)]


def equally_good(
    good: FloatArray, bad: FloatArray, usual: FloatArray, realized: FloatArray
) -> list[FloatArray]:
    """Make the better forecasts as bad as the others on all the markets together, in three ways.

    They become too low, too high, or closer to the usual level of the market.
    """
    target = np.mean(np.log(bad) + realized / bad)
    level, ratio = np.log(good).mean(), (realized / good).mean()

    def scaled(scale: float) -> float:
        return float(level + np.log(scale) + ratio / scale - target)

    def blended(weight: float) -> FloatArray:
        found: FloatArray = good ** (1 - weight) * usual**weight
        return found

    def loss(weight: float) -> float:
        mixed = blended(weight)
        return float(np.mean(np.log(mixed) + realized / mixed) - target)

    limits = (1e-3 * ratio, ratio), (ratio, 1e3 * ratio)
    scales = [scipy.optimize.brentq(scaled, *limit) for limit in limits]
    found = [good * scale for scale in scales if abs(np.log(scale)) < -np.log(1 - CLOSE)]
    if loss(1) > 0:
        found.append(blended(scipy.optimize.brentq(loss, 0, 1, xtol=1e-3)))
    return found


def real_models(kind: str) -> dict[int, list[Shares]]:
    """Results of usual models against a GARCH(1,1), by number of forecasts."""
    rng = np.random.default_rng([(ONE, TWO, CHANGES).index(kind), 21])
    squares, precise = invent(kind, rng, REAL_MARKETS)
    usual, last = past_mean(squares, MEMORY), slice(BEFORE, BEFORE + max(SIZES))
    # The parameters of the GARCH are known, but its level is the mean of the last returns.
    total = np.cumsum(squares, axis=0)
    mean = np.ones_like(squares)
    mean[MEMORY:] = (total[MEMORY:] - total[:-MEMORY]) / MEMORY
    garch = smoothed(0.02 * mean + 0.08 * squares, 0.90)
    models = {
        "EWMA, 0.94": smoothed(0.06 * squares, 0.94),
        "EWMA, 0.97": smoothed(0.03 * squares, 0.97),
        "Mean of 63 days": past_mean(squares, 63),
        "Mean of 250 days": past_mean(squares, 250),
        "HAR": sum(
            weight * past_mean(precise, days) for weight, days in ((0.3, 1), (0.4, 5), (0.3, 22))
        ),
    }
    measured = precise[last.start :]
    found: dict[int, list[Shares]] = {size: [] for size in SIZES}
    for horizon, forecasts in product(HORIZONS, models.values()):
        realized = ahead(measured, max(SIZES), horizon)
        reference = usual + (0.98 ** np.arange(horizon)).mean() * (garch - usual)
        errors = [np.mean(np.log(one) + realized / one) for one in (forecasts, reference)]
        good, bad = (forecasts, reference) if errors[0] < errors[1] else (reference, forecasts)
        for worse in equally_good(good, bad, usual, realized):
            ratio, inverse = np.log(worse / bad), 1 / worse - 1 / bad
            for size in SIZES:
                found[size].append(shares(judged(ratio[:size], inverse[:size], measured, horizon)))
    return found


def main() -> None:
    """Simulate everything, and print the tables."""
    settings = [(size, horizon) for horizon in HORIZONS for size in SIZES]
    jobs = [
        (pair, halving, shocks, *setting)
        for pair in PAIRS
        for shocks in SURPRISES
        for halving in REMAINS
        for setting in settings
    ]
    shared = list(product(MEASURES, REMAINS, settings))
    with ProcessPoolExecutor() as pool:
        real = {kind: pool.submit(real_models, kind) for kind in (ONE, TWO, CHANGES)}
        found = dict(zip(jobs, pool.map(lasting, *zip(*jobs, strict=True)), strict=True))
        models = {kind: job.result() for kind, job in real.items()}
        both = [pool.submit(sharing, *names, *setting) for *names, setting in shared]
        common = dict(zip(shared, [job.result() for job in both], strict=True))
    head = [f"{size:,}, {ahead_of(horizon)}" for size, horizon in settings]
    for (place, title), pair in product(
        (
            (0, "Three tests agree"),
            (1, "The criteria refuse"),
            (2, "Three tests agree, and criteria"),
            (4, "A false gap, among the answers"),
        ),
        PAIRS,
    ):
        print(f"\n{title}: {pair}\n")
        rows = {}
        for shocks, halving in product(SURPRISES, REMAINS):
            shown = np.array([found[pair, halving, shocks, *one] for one in settings]).T
            values = shown[place] if place < len(shown) else among(shown[2], shown[3])
            rows[f"{shocks}, {halving}"] = values.tolist()
        print(table(["Surprises, errors halve in", *head], rows))
    for title, place in (("The criteria refuse", 1), ("A false gap, among the answers", 4)):
        print(f"\n{title}: errors that both models share\n")
        rows = {}
        for measure, halving in product(MEASURES, REMAINS):
            shown = np.array([common[measure, halving, one] for one in settings]).T
            values = shown[place] if place < len(shown) else among(shown[2], shown[3])
            rows[f"{measure.capitalize()}, {halving}"] = values.tolist()
        print(table(["Measure, shared error halves in", *head], rows))
    print("\nReal kinds of models\n")
    rows = {}
    for kind, by_size in models.items():
        for size, results in by_size.items():
            before, refused, after, answered = np.array(results).T
            each = among(after, answered)
            rows[f"{kind}, {size:,}"] = [
                *(before.mean(), before.max(), refused.mean()),
                *(after.mean(), after.max(), answered.mean()),
                float(among(after.mean(), answered.mean())),
                float(np.nan if np.isnan(each).all() else np.nanmax(each)),
            ]
    names = ["Mean", "Worst", "Refused", "Mean, with criteria", "Worst, with criteria"]
    names += ["Answered", "Mean, among answers", "Worst, among answers"]
    print(table(["Market, forecasts", *names], rows))
    print(f"\nPairs of models: { {kind: len(one[500]) for kind, one in models.items()} }")


if __name__ == "__main__":
    main()
