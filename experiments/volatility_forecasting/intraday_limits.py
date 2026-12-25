"""Two limits of the multi-asset study, on invented markets whose true variance is known.

    uv run experiments/volatility_forecasting/intraday_limits.py forecasts
    uv run experiments/volatility_forecasting/intraday_limits.py errors

``forecasts``: a HAR model on squared returns sometimes expects a variance that is negative or
almost zero. Which rule makes the most accurate reference? The answer comes from the true variance,
never from the gains that the study would find.

``errors``: the models can all be wrong in the same way for months. How large are these errors when
the models are estimated, how often does the study then find a false gain, and would a comparison at
the same level prevent it?

intraday_limits.md holds the results and what they mean. The two commands take about 5 and 50
minutes on four cores. They download nothing.
"""

import argparse
import functools
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import combinations, product, repeat

import intraday_common_errors as shared_errors
import intraday_false_alarms as simulation
import intraday_study as study
import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]

LAGS, HORIZONS, TRAIN = (1, 5, 22), study.HORIZONS, study.TRAIN_SIZE
NOISE = simulation.NOISES["rv5_ss"]
VOLATILITY, PRICE = 0.015, 60.0  # of a stock, whose prices are in cents
# Rules for a step of a HAR forecast. The library uses the first one, and version 3 of the protocol
# the positive weights.
LOWEST, MEAN, POSITIVE = "lowest value", "mean", "positive weights"
SMALL = 0.05
SHARES = {f"mean, below {share:.0%}": share for share in (SMALL, 0.2)}  # of the mean of the window
BOTH = f"{POSITIVE}, below {SMALL:.0%}"  # positive weights, then the mean for a small forecast
RULES = (LOWEST, MEAN, *SHARES, POSITIVE, BOTH)
VISIBLE = 0.01  # the smallest gain of the simulations of the protocol


def positive(squares: FloatArray, products: FloatArray) -> FloatArray:
    """Weights of a least squares regression, none of them negative.

    It tries every set of positive weights. The best one whose weights are all positive is the
    solution, because the problem is convex.
    """
    size = products.shape[-1]
    found, best = np.zeros(products.shape), np.full(products.shape[:-1], np.inf)
    for count in range(1, size + 1):
        for chosen in combinations(range(size), count):
            place = np.array(chosen)
            part = squares[..., place[:, None], place] + 1e-12 * np.eye(count)
            weights = np.linalg.solve(part, products[..., place, None])[..., 0]
            loss = -(weights * products[..., place]).sum(axis=-1)
            better = (weights >= 0).all(axis=-1) & (loss < best)
            best = np.where(better, loss, best)
            full = np.zeros(products.shape)
            full[..., place] = weights
            found = np.where(better[..., None], full, found)
    return found


def har(measure: FloatArray, rule: str) -> tuple[dict[int, FloatArray], FloatArray]:
    """HAR forecasts of every column, with the rolling windows of the study.

    Rows are the origins ``TRAIN - 1`` to the one before the last session. The second table holds
    the first step before any rule, as a share of the mean of its window.
    """
    size, columns = measure.shape
    unit = measure.mean(axis=0)
    values = measure / unit
    sums = np.vstack([np.zeros((1, columns)), values.cumsum(axis=0)])
    known = np.arange(max(LAGS) - 1, size)
    past = np.stack(
        [np.ones((len(known), columns))]
        + [(sums[known + 1] - sums[known + 1 - lag]) / lag for lag in LAGS],
        axis=2,
    )
    target = values[max(LAGS) :]

    def total(each: FloatArray) -> FloatArray:
        found: FloatArray = np.concatenate([np.zeros((1, *each.shape[1:])), each.cumsum(axis=0)])
        return found

    squares = total(np.einsum("dci,dcj->dcij", past[:-1], past[:-1]))
    products = total(np.einsum("dci,dc->dci", past[:-1], target))
    ends = np.arange(TRAIN, size, study.REFIT_EVERY)
    first, last = ends - TRAIN, ends - max(LAGS)
    normal = squares[last] - squares[first], products[last] - products[first]
    if rule in (POSITIVE, BOTH):
        weights = positive(*normal)
    else:
        weights = np.linalg.solve(normal[0], normal[1][..., None])[..., 0]
    origins = np.arange(TRAIN - 1, size - 1)
    window = (origins - (TRAIN - 1)) // study.REFIT_EVERY
    usual = np.stack([values[end - TRAIN : end].mean(axis=0) for end in ends])[window]
    least = np.stack([values[end - TRAIN : end].min(axis=0) for end in ends])[window]
    weights = weights[window]
    path = np.empty((max(LAGS) + max(HORIZONS), len(origins), columns))
    for day in range(max(LAGS)):
        path[day] = values[origins - max(LAGS) + 1 + day]
    raw = np.empty(0)
    for now in range(max(LAGS), len(path)):
        step = weights[..., 0].copy()
        for place, lag in enumerate(LAGS, 1):
            step += weights[..., place] * path[now - lag : now].mean(axis=0)
        if now == max(LAGS):
            raw = step / usual
        if rule == MEAN:
            step = np.where(step < least, usual, step)
        elif rule in SHARES or rule == BOTH:
            step = np.where(step < SHARES.get(rule, SMALL) * usual, usual, step)
        else:  # with positive weights, the lowest value is only a safety
            step = np.maximum(step, least)
        path[now] = step
    start = max(LAGS)
    return {one: path[start : start + one].mean(axis=0) * unit for one in HORIZONS}, raw


# Worlds. Each one gives the true variance of a day, then its surprise, whose mean is 1.
HELP, NOTHING = "Intraday prices help", "Only daily returns matter"
CHANGES, SLOW = "Level that changes every 500 days", "Level that moves slowly"
RARE, SLOWER = "Level that changes every 1,000 days", "Level that moves very slowly"
MOVES = {CHANGES: 500, RARE: 1000}
LATENT = {HELP: (69, 0.57, 0.49), SLOW: (277, 0.50, 0.40), SLOWER: (1000, 0.50, 0.40)}


def world(
    rng: np.random.Generator, kind: str, shape: tuple[int, int, int], degrees: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """True variance, its surprise and the squared return: sessions, markets, assets."""
    draws = functools.partial(simulation.draws, rng, shape)
    surprise = simulation.surprises(draws(0.5), degrees)
    shocks = surprise * draws(0.5) ** 2
    if kind in LATENT:  # no past return is needed to know it, so a precise measure helps
        halving, slow, fast = LATENT[kind]
        logs = slow * simulation.lasting(rng, shape, 0.5 ** (1 / halving), 0.8)
        logs += fast * simulation.lasting(rng, shape, 0.7, 0.5)
        variance = np.exp(logs - (slow**2 + fast**2) / 2)
        return variance, surprise, variance * shocks
    fresh = np.exp(0.6 * rng.standard_normal(shape[:2]) - 0.18)
    changes = rng.random(shape[:2]) * MOVES.get(kind, np.inf) < 1
    level = fresh[0] if kind in MOVES else np.ones(shape[1])
    state, variance = np.ones(shape[1:]), np.empty(shape)
    for day in range(shape[0]):
        level = np.where(changes[day], fresh[day], level)
        variance[day] = level[:, None] * state
        state = 0.02 + state * (0.08 * shocks[day] + 0.90)
    return variance, surprise, variance * shocks


def flat(values: FloatArray) -> FloatArray:
    """One column for each asset of each market."""
    return values.reshape(len(values), -1)


def noisy(rng: np.random.Generator, variance: FloatArray, noise: float) -> FloatArray:
    """A measure of the variance of a day."""
    found: FloatArray = variance * np.exp(
        noise * rng.standard_normal(variance.shape) - noise**2 / 2
    )
    return found


def in_cents(squares: FloatArray, rng: np.random.Generator) -> FloatArray:
    """The same squared returns from the open to the close, with prices in cents."""
    returns = VOLATILITY * np.sqrt(squares) * rng.choice([-1.0, 1.0], squares.shape)
    closes = np.round(PRICE * np.exp(returns), 2)
    found: FloatArray = np.maximum((np.log(closes / PRICE) / VOLATILITY) ** 2, study.TINY)
    return found


def later(values: FloatArray, horizon: int) -> FloatArray:
    """Mean of the next sessions, at each origin that has them all."""
    sums = np.vstack([np.zeros((1, values.shape[1])), values.cumsum(axis=0)])
    found: FloatArray = (sums[TRAIN + horizon :] - sums[TRAIN:-horizon]) / horizon
    return found


def loss(forecasts: FloatArray, target: FloatArray) -> FloatArray:
    """QLIKE of each forecast, 0 when it equals the target."""
    ratio = target / forecasts[: len(target)]
    found: FloatArray = ratio - np.log(ratio) - 1
    return found


STOCKS, SESSIONS = 40, TRAIN + 1996


def stocks(seed: int, kind: str, degrees: float) -> dict[str, float]:
    """One class of stocks: small forecasts, true losses, and the answer of the tests."""
    rng = np.random.default_rng([seed, WORLDS.index(kind), int(degrees)])
    shape = (SESSIONS, 1, STOCKS)
    variance, surprise, squares = world(rng, kind, shape, degrees)
    daily = in_cents(flat(squares), rng)
    realized = noisy(rng, flat(variance * surprise), NOISE)
    truth = flat(variance)
    sums = {
        name: np.vstack([np.zeros(STOCKS), one.cumsum(axis=0)])
        for name, one in (("daily", daily), ("realized", realized))
    }
    origins = np.arange(TRAIN - 1, SESSIONS - 1)
    level = {n: one[origins + 1] - one[origins + 1 - TRAIN] for n, one in sums.items()}
    factor = level["daily"] / level["realized"]
    row: dict[str, float] = {}
    for rule in RULES:
        (ours, _), (theirs, raw) = har(realized, rule), har(daily, rule)
        if rule == LOWEST:
            row |= {"forecasts": raw.size, "negative": (raw < 0).sum()}
            row["small"] = ((raw >= 0) & (raw < SMALL)).sum()
            row["stocks"] = (raw < SMALL).any(axis=0).sum()
        elif rule == POSITIVE:
            row["low"] = (theirs[1] < SMALL * later(truth, 1)).sum()
        effect = loss(theirs[1], later(truth, 1)) / theirs[1].size
        row[f"{rule}|one"] = effect.max() > VISIBLE
        for horizon in HORIZONS:
            for name, made in (("intraday", ours), ("daily", theirs)):
                row[f"{rule}|{name}|{horizon}"] = loss(made[horizon], later(truth, horizon)).mean()
        target = factor * later(realized, 1)
        gap = pd.Series((loss(ours[1] * factor, target) - loss(theirs[1], target)).mean(axis=1))
        test = study.compare(gap, 1, gap)
        sign = np.sign(test.difference)
        answer = sign * (test.p_value < study.LEVEL and test.second == sign)
        true = row[f"{rule}|intraday|1"] - row[f"{rule}|daily|1"]
        row |= {f"{rule}|answer": answer, f"{rule}|wrong": answer * true < 0}
    return row


WORLDS = (HELP, NOTHING, CHANGES, SLOW)


def forecasts(classes: int, jobs: int | None) -> list[str]:
    """Tables on the forecasts that are negative or almost zero."""
    counts, single, losses, answers = [], [], [], []
    for kind, degrees in product(WORLDS, (6.0, 4.0)):
        with ProcessPoolExecutor(jobs) as pool:
            rows = pd.DataFrame(
                list(pool.map(stocks, range(classes), repeat(kind), repeat(degrees)))
            )
        label = {"World": kind, "Degrees of freedom": f"{degrees:.0f}"}
        rate = 1e5 / rows["forecasts"].sum()
        counts.append(
            label
            | {
                "Negative, per 100,000": f"{rows['negative'].sum() * rate:.1f}",
                "From 0 to 5% of the mean": f"{rows['small'].sum() * rate:.1f}",
                "Stocks with one": f"{rows['stocks'].mean() / STOCKS:.1%}",
                "Classes with one": f"{(rows['stocks'] > 0).mean():.0%}",
                "Below 5% of the truth, positive weights": f"{rows['low'].sum()} in "
                f"{(rows['low'] > 0).sum()} classes",
            }
        )
        single.append(
            label | {rule: f"{rows[f'{rule}|one'].sum()} of {len(rows)}" for rule in RULES}
        )
        for name, horizon in product(("daily", "intraday"), (1, 21)):
            means = {rule: rows[f"{rule}|{name}|{horizon}"].mean() for rule in RULES}
            losses.append(
                label
                | {"Model": f"HAR, {name}", "Sessions ahead": f"{horizon}"}
                | {rule: f"{value:,.4f}" for rule, value in means.items()}
            )
        answers.append(
            label
            | {
                rule: f"{(rows[f'{rule}|answer'] < 0).mean():.0%}, "
                f"{(rows[f'{rule}|answer'] > 0).mean():.0%}, {rows[f'{rule}|wrong'].mean():.0%}"
                for rule in RULES
            }
        )
        print(answers[-1], flush=True)
    return [study.markdown(pd.DataFrame(table)) for table in (counts, single, losses, answers)]


# How the better model of a pair is made worse, until both have the same expected loss.
LOWER, HIGHER, USUAL, NOISY = "lower", "higher", "nearer the mean", "noisier"
WAYS = (LOWER, HIGHER, USUAL, NOISY)
STEPS = np.linspace(0, 0.6, 61)
DEGREES = simulation.PLAUSIBLE
DAILY, GARCH = study.REFERENCES[1], study.REFERENCES[0]
ERRONEOUS = (NOTHING, CHANGES, RARE, SLOW, SLOWER)


def moved(
    made: FloatArray, usual: FloatArray, noise: FloatArray, way: str, by: float
) -> FloatArray:
    """Forecasts that are made worse in one way."""
    if way == NOISY:
        return made * np.exp(by * noise[: len(made)] - by**2 / 2)
    if way == USUAL:
        return simulation.closer(made, usual[: len(made)], by)
    return made * np.exp(by if way == HIGHER else -by)


def mean_level(squares: FloatArray) -> FloatArray:
    """Mean of the window of each origin."""
    sums = np.vstack([np.zeros((1, squares.shape[1])), squares.cumsum(axis=0)])
    found: FloatArray = (sums[TRAIN:-1] - sums[: -TRAIN - 1]) / TRAIN
    return found


@functools.cache
def handicaps(kind: str) -> dict[tuple[str, int], tuple[bool, float]]:
    """Which model must move, and by how much, for each way and horizon: 2,400 other stocks."""
    rng = np.random.default_rng([ERRONEOUS.index(kind), 99])
    total: dict[tuple[str, int, bool], FloatArray] = {}
    for _ in range(12):
        variance, surprise, squares = world(rng, kind, (TRAIN + 1991, 25, 8), DEGREES)
        truth, usual = flat(variance), mean_level(flat(squares))
        realized = noisy(rng, flat(variance * surprise), NOISE)
        for ours, measure in ((True, realized), (False, np.maximum(flat(squares), study.TINY))):
            made, _ = har(measure, POSITIVE)
            for horizon, way in product(HORIZONS, WAYS):
                target = later(truth, horizon)
                one = made[horizon][: len(target)]
                ratio, log = target / one, np.log(one)
                if way == NOISY:
                    found = log.mean() - STEPS**2 / 2 + ratio.mean() * np.exp(STEPS**2)
                elif way == USUAL:
                    far = np.log(usual[: len(target)] / one)
                    found = np.array(
                        [
                            (log + step * far + ratio * np.exp(-step * far)).mean()
                            for step in STEPS[::6]
                        ]
                    )
                    found = np.interp(STEPS, STEPS[::6], found)
                else:
                    side = STEPS if way == HIGHER else -STEPS
                    found = log.mean() + side + ratio.mean() * np.exp(-side)
                key = (way, horizon, ours)
                total[key] = total.get(key, 0.0) + found
    answer = {}
    for way, horizon in product(WAYS, HORIZONS):
        ours = bool(total[way, horizon, True][0] < total[way, horizon, False][0])
        far = total[way, horizon, ours] - total[way, horizon, not ours][0]
        start = int(np.argmin(far))
        after = np.flatnonzero(far[start:] >= 0)
        by = np.nan  # this way cannot make it bad enough
        if len(after):
            place = slice(start + after[0] - 1, start + after[0] + 1)
            by = float(np.interp(0, far[place], STEPS[place]))
        answer[way, horizon] = ours, by
    return answer


@dataclass(frozen=True)
class Estimated(simulation.Case):
    """Models that are estimated on a world. The intraday one is as good as the daily HAR."""

    kind: str = NOTHING
    way: str = NOISY

    def build(self, rng: np.random.Generator, name: str, shared: float) -> simulation.World:
        """Measures and forecasts of a class, for a batch of markets."""
        return estimated(rng, name, self)


def estimated(rng: np.random.Generator, name: str, case: Estimated) -> simulation.World:
    """Measures and forecasts of a class. The reference in the place of GARCH(1,1) is worse."""
    assets, dates = simulation.SIZES[name]
    size = dates + max(HORIZONS)
    shape = (TRAIN + size, simulation.BATCH, assets)
    variance, surprise, squares = world(rng, case.kind, shape, DEGREES)
    measures = {
        target: noisy(rng, variance * surprise, noise)
        for target, noise in simulation.NOISES.items()
    }
    measures[study.SQUARED] = np.maximum(squares, study.TINY)
    usual = mean_level(flat(squares))
    noise, other = (
        flat(simulation.lasting(rng, (size, *shape[1:]), simulation.MEMORY["7 days"], 0.5))
        for _ in range(2)
    )
    inputs = zip((study.INTRADAY, *study.OTHER_INPUTS), simulation.NOISES, strict=True)
    made = {}
    for model, target in (*inputs, (DAILY, study.SQUARED)):
        columns = flat(measures[target])  # a few at a time, for the memory
        parts = [
            har(columns[:, at : at + 200], POSITIVE)[0] for at in range(0, columns.shape[1], 200)
        ]
        made[model] = {h: np.concatenate([part[h] for part in parts], axis=1) for h in HORIZONS}
    forecasts: dict[int, dict[str, FloatArray]] = {}
    for horizon in HORIZONS:
        ours, by = handicaps(case.kind)[case.way, horizon]
        table = {}
        for model, each in made.items():
            one = each[horizon][: size - horizon]
            if ours != (model == DAILY):
                one = moved(one, usual, noise, case.way, by)
            table[model] = one
        table[GARCH] = moved(table[DAILY], usual, other, NOISY, 0.45)
        forecasts[horizon] = {model: one.reshape(-1, *shape[1:]) for model, one in table.items()}
    # The first row is the first origin: its forecast covers the next sessions.
    return {target: one[TRAIN - 1 : -1] for target, one in measures.items()}, forecasts


def same_level(market: simulation.Market, horizon: int, reference: str) -> study.Comparison:
    """The main comparison, with both forecasts of each asset at the same mean level.

    The forecasts of the intraday model are multiplied by one number for each asset, so that the
    logarithm of their ratio to the reference is 0 on average.
    """
    known = market.forecasts[study.MAIN][horizon]
    ours = known[study.INTRADAY]
    level = np.exp(np.log(ours / known[reference]).mean(axis=0))
    table = market.forecasts[study.MAIN] | {horizon: known | {study.INTRADAY: ours / level}}
    other = replace(market, forecasts=market.forecasts | {study.MAIN: table})
    pair = (study.INTRADAY, reference)
    gap = study.class_mean(other.gaps(study.MAIN, "rv5_ss", horizon, "qlike", *pair))
    return study.compare(gap, horizon, other.by_day(study.MAIN, "rv5_ss", horizon, *pair))


def answers(setting: simulation.Setting, seed: int) -> list[dict[str, float]]:
    """What the three former criteria answer, cell by cell, and what the comparison above adds."""
    classes = {name: simulation.markets(name, setting, seed) for name in study.CLASSES}
    rows = []
    for market in range(simulation.BATCH):
        found = {name: classes[name][market] for name in study.CLASSES}
        common = max(one.days[0] for one in found.values())
        tables, checks = [], []
        for name, one in found.items():
            near = study.robustness(name, one, common, study.MAIN, diagnostics=False)
            other = near[near["check"] != study.WHOLE_DAYS].assign(scenario=study.FILTERED)
            checks += [near, other]
            table = study.results(name, one, primary=(study.MAIN,))
            tables += [table, table.assign(scenario=study.FILTERED)]
        table = pd.concat(tables)
        first = table[table["scenario"] == study.MAIN].set_index(["class", "horizon", "reference"])
        for answer in simulation.former(table, pd.concat(checks)).itertuples():
            name, horizon = answer._1, answer.horizon
            daily = first.loc[(name, horizon, DAILY)]
            gain = answer.conclusion in (study.FRAGILE, study.ROBUST)
            level = [same_level(found[name], horizon, one) for one in study.REFERENCES if gain]
            forecasts = found[name].forecasts[study.MAIN][horizon]
            ratio = np.log(forecasts[study.INTRADAY] / forecasts[DAILY])
            sign = np.sign(daily["difference"])
            clear = daily["p_value"] < study.LEVEL and daily["second"] == sign
            rows.append(
                {
                    "market": seed * simulation.BATCH + market,
                    "gap": daily["difference"],
                    "ratio": ratio.mean(),
                    "better": clear and sign < 0,
                    "worse": clear and sign > 0,
                    "lasting": max(
                        first.loc[(name, horizon, one), "memory"] for one in study.REFERENCES
                    )
                    > study.LASTING,
                    "gain": gain,
                    "level": gain
                    and all(one.difference < 0 and one.p_value < study.LEVEL for one in level),
                }
            )
    return rows


def slow_errors(kind: str) -> dict[str, str]:
    """Size of the errors that both models share, and of the gap between them."""
    rng = np.random.default_rng([ERRONEOUS.index(kind), 1])
    variance, surprise, squares = world(rng, kind, (TRAIN + 1991, 12, 20), DEGREES)
    truth = np.log(later(flat(variance), 1))
    ours, theirs = (
        np.log(har(measure, POSITIVE)[0][1][: len(truth)]) - truth
        for measure in (
            noisy(rng, flat(variance * surprise), NOISE),
            np.maximum(flat(squares), study.TINY),
        )
    )
    lag = len(truth) // study.MEMORY_LAG

    def remains(values: FloatArray) -> float:
        values = values - values.mean(axis=0)
        return float(np.sqrt(max((values[lag:] * values[:-lag]).mean(), 0.0)))

    both = (ours + theirs) / 2
    return {
        "World": kind,
        "Mean gap between the two forecasts": f"{np.expm1((ours - theirs).mean()):+.1%}",
        "Shared error, deviation": f"{both.std():.2f}",
        f"What remains of it after {lag} sessions": f"{remains(both):.2f}",
    }


KNOWN = [
    *shared_errors.SETTINGS,
    ("Beats GARCH, ties with the daily HAR", 0.5, False),
    ("Hard: ties with the daily HAR, 10% too low", 0.5, False),
    ("Real gain of 0.010", 0.5, False),
    ("Real gain of 0.025", 0.5, False),
    ("Real gain of 0.025, 7 and 277 days", 0.5, False),
]
TIES = [
    (NOTHING, NOISY),
    *product((CHANGES, RARE), WAYS),
    (SLOW, NOISY),
    (SLOWER, NOISY),
]
MODELS: list[simulation.Setting] = []
for kind, way in TIES:
    label = f"{kind}, {way}"
    simulation.CASES[label] = Estimated((), equal=(1,), kind=kind, way=way)
    MODELS.append((label, 0.5, False))
simulation.SETTINGS += MODELS


def summary(setting: simulation.Setting, rows: pd.DataFrame) -> dict[str, str]:
    """One line of the table of the false gains."""
    by_market = rows.groupby("market")[["gain", "level"]].any()
    return {
        "Situation": setting[0],
        "Correlation": f"{setting[1]}",
        "Mean gap": f"{rows['gap'].mean():+.4f}",
        "Tests alone: better, worse": f"{rows['better'].mean():.1%}, {rows['worse'].mean():.1%}",
        "Refused by `LASTING`": f"{rows['lasting'].mean():.0%}",
        "Gain in any cell": simulation.share(by_market["gain"]),
        "Also at the same level": simulation.share(by_market["level"]),
        "Cells with a gain": f"{rows['gain'].mean():.1%}, {rows['level'].mean():.1%}",
    }


def errors(markets: int, jobs: int | None) -> list[str]:
    """Tables on the errors that the models share."""
    with ProcessPoolExecutor(jobs) as pool:
        sizes = list(pool.map(slow_errors, ERRONEOUS))
        lines = []
        for setting in KNOWN + MODELS:
            seeds = range(markets // simulation.BATCH)
            found = pool.map(answers, repeat(setting, len(seeds)), seeds)
            lines.append(summary(setting, pd.DataFrame([row for one in found for row in one])))
            print(lines[-1], flush=True)
    return [study.markdown(pd.DataFrame(table)) for table in (sizes, lines)]


def main(arguments: Sequence[str] | None = None) -> None:
    """Print the tables of one of the two limits."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("limit", choices=("forecasts", "errors"))
    parser.add_argument("--markets", type=int, help="invented classes or markets for each line")
    parser.add_argument("--jobs", type=int)
    options = parser.parse_args(arguments)
    if options.limit == "forecasts":
        tables = forecasts(options.markets or 60, options.jobs)
    else:
        tables = errors(options.markets or 300, options.jobs)
    print("\n" + "\n\n".join(tables))


if __name__ == "__main__":
    main()
