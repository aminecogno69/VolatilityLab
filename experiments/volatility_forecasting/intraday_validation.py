"""Do the two changes of the third protocol hold on invented markets that did not choose them?

    uv run experiments/volatility_forecasting/intraday_validation.py estimated
    uv run experiments/volatility_forecasting/intraday_validation.py known

The two changes, positive weights and the comparison at the same level, were chosen with
intraday_limits.py and intraday_common_errors.py. This script uses other markets: another law for
the surprises, other ways for the variance to move, other shapes for the errors that the models
share, and other seeds. intraday_validation.md held this plan and its criteria before the first
result.

``estimated``: the three models of the main question are estimated as in the study, GARCH(1,1)
included, on five new worlds. ``known``: forecasters of a known quality share new kinds of errors.
The true variance is known in both, so each table keeps apart the true performance of the original
forecasts, what the study measures, and the control at the same level.

The commands take about 40 and 15 minutes on four cores. They download nothing.
"""

import argparse
import functools
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product, repeat

import intraday_false_alarms as simulation
import intraday_limits as limits
import intraday_study as study
import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.signal

FloatArray = npt.NDArray[np.float64]

SEED = 20261225  # first number of every seed, so that no draw is shared with the other scripts
HORIZONS, INTRADAY = study.HORIZONS, study.INTRADAY
GARCH, DAILY = study.REFERENCES
BATCH, MARKETS = 10, {"estimated": 200, "known": 300}  # markets at a time, and for each situation
FORMER, POSITIVE = limits.LOWEST, limits.POSITIVE  # rules for a HAR forecast
MARGINS = {"rv5_ss": 0.15, "rv5": 0.20, "bv5": 0.22}  # noise of each measure
SPREAD, SHOCK = 0.5, 0.4  # deviation of the logarithm of the surprises, correlation between assets

# --- worlds --------------------------------------------------------------------------------------

LONG, REGIMES = "Long memory", "Calm, agitated and crisis regimes"
JUMPS, FADING = "Falls that raise volatility, and jumps", "Measure whose bias fades"
EVENTS = "Slow cycles and announcements"
WORLDS = (LONG, REGIMES, JUMPS, FADING, EVENTS)
# Intraday input. A second squared return is exactly as good as the first one, by symmetry.
PRICES, SECOND, WEAK = "intraday prices", "a second squared return", "the same, and a weak GARCH"
FAIR = (LONG, REGIMES, EVENTS)  # worlds where no past return moves the variance
JUMPING, LEFT = 0.2, 0.97  # variance of the jumps, and what is left of a shock the next day


@dataclass(frozen=True)
class Days:
    """What happens in a class: sessions, markets, assets. The returns have a variance near 1."""

    variance: FloatArray  # expected the evening before, jumps included
    realized: dict[str, FloatArray]  # what each measure aims at, before its own noise
    squares: FloatArray
    second: FloatArray  # another squared return of the same day


def long_memory(rng: np.random.Generator, shape: tuple[int, ...], shared: float) -> FloatArray:
    """Fractional noise with a memory of 0.45 and a variance of 1."""
    before = 1500
    steps = np.arange(1, before)
    weights = np.concatenate([[1.0], np.cumprod((steps - 1 + 0.45) / steps)])
    weights /= np.sqrt((weights**2).sum())
    new = simulation.draws(rng, (before - 1 + shape[0], *shape[1:]), shared)
    kernel = weights.reshape(-1, *([1] * (len(shape) - 1)))
    found: FloatArray = scipy.signal.fftconvolve(new, kernel, mode="valid", axes=0)
    return found


def regimes(rng: np.random.Generator, days: int, markets: int) -> FloatArray:
    """Level of the variance of a class: calm, agitated or in crisis, 1 on average."""
    levels, leaves = np.array([0.5, 1.3, 6.0]), np.array([1 / 250, 1 / 80, 1 / 15])
    up = np.array([0.1, 0.3, 0.0])  # share of the changes that jump over, or rise to a crisis
    leave, rise = rng.random((days, markets)), rng.random((days, markets))
    state = rng.choice(3, markets, p=[0.7, 0.25, 0.05])
    found = np.empty((days, markets))
    for day in range(days):
        found[day] = levels[state]
        high = rise[day] < up[state]
        new = np.where(state == 0, np.where(high, 2, 1), np.where(high, 2, 0))
        new = np.where(state == 2, 1, new)
        state = np.where(leave[day] < leaves[state], new, state)
    # Share of the days in each state, from the balance of the changes.
    flow = np.array([[0, 0.9, 0.1], [0.7, 0, 0.3], [0, 1, 0]])
    values, vectors = np.linalg.eig(flow.T)
    visits = np.real(vectors[:, np.argmin(np.abs(values - 1))])
    time = visits / leaves
    return found / float((time * levels).sum() / time.sum())


def days(rng: np.random.Generator, kind: str, name: str, markets: int, sessions: int) -> Days:
    """The markets of a world, for the assets of a class."""
    shape = (sessions, markets, simulation.SIZES[name][0])
    draws = functools.partial(simulation.draws, rng, shape)
    surprise = np.exp(SPREAD * draws(SHOCK) - SPREAD**2 / 2)
    normal, other = draws(SHOCK), draws(SHOCK)
    if kind == JUMPS:
        jumps = np.sqrt(JUMPING / 0.01) * rng.standard_normal(shape)
        jumps *= rng.random(shape) < 0.01
        state, variance = np.ones(shape[1:]), np.empty(shape)
        for day in range(sessions):
            variance[day] = state
            shock = surprise[day] * normal[day] ** 2
            state = 1 - LEFT + state * (0.02 * shock + 0.12 * shock * (normal[day] < 0) + 0.89)
        smooth = variance * surprise
        whole = smooth + jumps**2
        return Days(
            variance + JUMPING,
            {"rv5_ss": whole, "rv5": whole, "bv5": smooth},
            (np.sqrt(smooth) * normal + jumps) ** 2,
            np.empty(0),
        )
    if kind == REGIMES:
        own = 0.3 * simulation.lasting(rng, shape, 0.9, 0.2)
        variance = regimes(rng, sessions, markets)[..., None] * np.exp(own - 0.045)
    elif kind == EVENTS:
        period, phase = rng.uniform(400, 1000, (1, markets, 1)), rng.random((1, markets, 1))
        time = np.arange(sessions)[:, None, None]
        logs = 0.5 * np.sin(2 * np.pi * (time / period + phase))
        logs = logs + 0.25 * simulation.lasting(rng, shape, 0.97, 0.3)
        if name == study.CLASSES[0]:  # each company publishes on its own day
            event = (time + rng.integers(0, 63, (1, *shape[1:]))) % 63 == 0
            variance = np.exp(logs) * np.where(event, 5.0, 1.0)
        else:
            event = (time + rng.integers(0, 21, (1, markets, 1))) % 21 == 0
            variance = np.exp(logs) * np.where(event, 2.0, 1.0)
    else:
        size = 0.75 if kind == LONG else 0.6
        variance = np.exp(size * long_memory(rng, shape, 0.6) - size**2 / 2)
    whole = variance * surprise
    seen = whole
    if kind == FADING:  # the noise of the prices makes the measure too high, less and less
        seen = whole * (1 + 0.9 * np.exp(-np.arange(sessions) / 1000))[:, None, None]
    return Days(
        variance, dict.fromkeys(MARGINS, seen), whole * normal**2, variance * surprise * other**2
    )


# --- models --------------------------------------------------------------------------------------

BETAS = (0.5, 0.65, 0.75, 0.82, 0.87, 0.90, 0.92, 0.94, 0.96, 0.98)


def garch(squares: FloatArray) -> dict[int, FloatArray]:
    """Forecasts of GARCH(1,1) at each origin, with the rolling windows of the study.

    For a given weight of the past variance, the variance is ``const + alpha * recent``, where
    ``recent`` is a known sum of past squares. So the likelihood is searched on a grid for this
    weight, and by Fisher scoring for the two other parameters. The library searches the three at
    once, which takes far too long here. A test compares both.
    """
    train = limits.TRAIN
    size, columns = squares.shape
    ends = np.arange(train, size, study.REFIT_EVERY)
    small, mean = squares.astype(np.float32), squares[:train].mean(axis=0)
    best = np.full((len(ends), columns), np.inf)
    chosen = np.zeros((3, len(ends), columns))  # const, alpha, beta
    known = {}
    for beta in BETAS:
        start = mean / (1 - beta)
        made, _ = scipy.signal.lfilter([1.0], [1.0, -beta], squares, axis=0, zi=beta * start[None])
        known[beta] = np.vstack([start[None], made])  # before each session, then after the last
        recent = known[beta].astype(np.float32)
        alpha = np.full(columns, min(0.05, (1 - beta) / 2), dtype=np.float32)
        const = (mean * (1 - alpha / (1 - beta))).astype(np.float32)
        for number, end in enumerate(ends):
            past, seen = recent[end - train : end], small[end - train : end]
            for _ in range(3 if number else 12):  # the parameters hardly move between windows
                inverse = 1 / (const + alpha * past)
                missed = (seen * inverse - 1) * inverse
                inverse *= inverse
                weighted = past * inverse
                a, b = inverse.sum(axis=0), weighted.sum(axis=0)
                c = np.einsum("dc,dc->c", weighted, past)
                one, two = missed.sum(axis=0), np.einsum("dc,dc->c", missed, past)
                determinant = np.maximum(a * c - b * b, 1e-12 * a * c)
                const = const + (c * one - b * two) / determinant
                alpha = np.clip(alpha + (a * two - b * one) / determinant, 0, 0.9995 - beta)
                const = np.clip(const, 0.01 * mean, 5 * mean).astype(np.float32)
                alpha = alpha.astype(np.float32)
            variance = const + alpha * past
            loss = (np.log(variance) + seen / variance).mean(axis=0)
            better = loss < best[number]
            best[number] = np.where(better, loss, best[number])
            chosen[:, number, better] = np.stack([const, alpha, np.full(columns, beta)])[:, better]
    window = (np.arange(train - 1, size - 1) - (train - 1)) // study.REFIT_EVERY
    const, alpha, beta = chosen[:, window]
    recent = np.select([beta == one for one in BETAS], [known[one][train:-1] for one in BETAS])
    step = const + alpha * recent
    total, found = np.zeros(step.shape), {}
    for ahead in range(1, max(HORIZONS) + 1):
        total += step
        step = const * (1 - beta) + (alpha + beta) * step
        if ahead in HORIZONS:
            found[ahead] = total / ahead
    return found


def level_of(values: FloatArray) -> FloatArray:
    """Mean of the last window at each origin."""
    return limits.mean_level(values)


@dataclass(frozen=True)
class Class:
    """Forecasts of a batch of markets, before any division: origins, then markets and assets."""

    made: dict[str, dict[int, dict[str, FloatArray]]]  # rule, horizon, model
    truth: dict[int, FloatArray]  # mean true variance of the sessions ahead
    measures: dict[str, FloatArray]  # by session, from the first origin
    factor: FloatArray  # of the target, known at each origin


def modelled(name: str, kind: str, source: str, seed: int) -> Class:
    """The three models of the main question and their variants, estimated on a world."""
    place = [WORLDS.index(kind), study.CLASSES.index(name)]
    rng = np.random.default_rng([SEED, 1, *place, seed])
    longest = max(HORIZONS)
    size = simulation.SIZES[name][1] + longest
    world = days(rng, kind, name, BATCH, limits.TRAIN + size)
    noise = {
        target: np.exp(margin * rng.standard_normal(world.variance.shape) - margin**2 / 2)
        for target, margin in MARGINS.items()
    }
    measures = {target: limits.flat(world.realized[target] * noise[target]) for target in MARGINS}
    stocks = name == study.CLASSES[0]

    def read(squares: FloatArray) -> FloatArray:
        squares = limits.flat(squares)
        return limits.in_cents(squares, rng) if stocks else np.maximum(squares, study.TINY)

    squares = read(world.squares)
    inputs = dict(measures)
    if source != PRICES:  # the variants read almost the same number
        second = read(world.second)
        inputs = {target: second * limits.flat(noise[target]) ** 0.1 for target in MARGINS}
        inputs["rv5_ss"] = second
    origins = np.arange(limits.TRAIN - 1, limits.TRAIN + size - 1)
    window = (origins - (limits.TRAIN - 1)) // study.REFIT_EVERY * study.REFIT_EVERY
    usual = level_of(squares)
    factor = usual / level_of(measures["rv5_ss"])
    models = dict(zip((INTRADAY, *study.OTHER_INPUTS), MARGINS, strict=True))
    known = garch(squares)
    if source == WEAK:
        shape = (size, *world.variance.shape[1:])
        error = 0.45 * limits.flat(simulation.lasting(rng, shape, 0.93, 0.5))
        known = {horizon: one * np.exp(error - 0.45**2 / 2) for horizon, one in known.items()}
    made: dict[str, dict[int, dict[str, FloatArray]]] = {}
    for rule in (FORMER, POSITIVE):
        table: dict[int, dict[str, FloatArray]] = {h: {GARCH: known[h]} for h in HORIZONS}
        for model, target in (*models.items(), (DAILY, None)):
            values = squares if target is None else inputs[target]
            # The level of the squared returns, as known at the last estimation.
            scale = 1.0 if target is None else (usual / level_of(values))[window]
            parts = [
                limits.har(values[:, at : at + 200], rule)[0]
                for at in range(0, values.shape[1], 200)
            ]
            for horizon in HORIZONS:
                table[horizon][model] = (
                    np.concatenate([part[horizon] for part in parts], axis=1) * scale
                )
        made[rule] = table
    # The first row is the first origin, as for the forecasts.
    after = {target: one[limits.TRAIN - 1 :] for target, one in measures.items()}
    after[study.SQUARED] = squares[limits.TRAIN - 1 :] / np.vstack([factor[:1], factor])
    variance = limits.flat(world.variance)
    truth = {horizon: limits.later(variance, horizon) for horizon in HORIZONS}
    return Class(made, truth, after, factor)


def markets_of(name: str, one: Class, rule: str, seed: int) -> list[simulation.Market]:
    """The class in each market, as the study reads it.

    A QLIKE gap does not change when the target and both forecasts are divided by the same number.
    So the forecasts are divided by the factor of the target, and the target keeps its own level.
    """
    assets = simulation.SIZES[name][0]
    size = len(one.measures["rv5_ss"])
    rng = np.random.default_rng([SEED, 9, study.CLASSES.index(name), seed])
    night = rng.chisquare(1, one.measures["rv5_ss"].shape) / 5
    index = pd.bdate_range("2012-01-02", periods=size)
    found = []
    for market in range(BATCH):
        place = slice(market * assets, (market + 1) * assets)
        table = {
            horizon: {
                model: values[: size - horizon, place] / one.factor[: size - horizon, place]
                for model, values in models.items()
            }
            for horizon, models in one.made[rule].items()
        }
        measure = {target: values[:, place] for target, values in one.measures.items()}
        kept = {horizon: np.ones((size - horizon, assets)) for horizon in HORIZONS}
        forecasts, measures = {study.MAIN: table}, {study.MAIN: measure}
        scored = {study.MAIN: kept}
        if name == study.CLASSES[0]:
            forecasts[study.WHOLE_DAYS] = {
                horizon: {model: values + 0.2 for model, values in models.items()}
                for horizon, models in table.items()
            }
            whole = measure["rv5_ss"] + night[:, place]
            measures[study.WHOLE_DAYS] = measure | {"rv5_ss": whole}
            scored[study.WHOLE_DAYS] = kept
        found.append(simulation.Market({}, index, forecasts, measures, scored))
    return found


# --- answers -------------------------------------------------------------------------------------


def procedure(found: dict[str, simulation.Market]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The whole procedure on a market, then the same without its fourth criterion.

    No day is suspect here, so both analyses are the same, except for the whole days.
    """
    common = max(one.days[0] for one in found.values())
    tables, checks = [], []
    for name, one in found.items():
        near = study.robustness(name, one, common, study.MAIN, diagnostics=False)
        other = near[near["check"] != study.WHOLE_DAYS].assign(scenario=study.FILTERED)
        checks += [near, other]
        table = study.results(name, one, primary=(study.MAIN,))
        tables += [table, table.assign(scenario=study.FILTERED)]
    table, near = pd.concat(tables), pd.concat(checks)
    now, old = study.verdicts(table, near), simulation.former(table, near)
    main = table[table["scenario"] == study.MAIN].set_index(["class", "horizon", "reference"])
    return now.assign(former=old["conclusion"]), main


def true_gaps(ours: FloatArray, theirs: FloatArray, truth: FloatArray) -> tuple[float, float]:
    """True QLIKE gap of the original forecasts, then once both have the same mean level.

    The first one is their performance. The second one is a control.
    """
    ratio = np.log(ours / theirs)
    original = ratio + truth * (1 / ours - 1 / theirs)
    level = np.exp(ratio.mean(axis=0))
    even = ratio - np.log(level) + truth * (level / ours - 1 / theirs)
    return float(original.mean()), float(even.mean())


GAINS = (study.FRAGILE, study.ROBUST)


def cells(
    now: pd.DataFrame, main: pd.DataFrame, truths: dict[tuple[str, int, str], tuple[float, float]]
) -> list[dict[str, object]]:
    """One line for each class and horizon of a market."""
    rows = []
    for answer in now.itertuples():
        name, horizon = answer._1, answer.horizon
        row: dict[str, object] = {"class": name, "horizon": horizon}
        for label, reference in (("garch", GARCH), ("daily", DAILY)):
            test = main.loc[(name, horizon, reference)]
            original, even = truths[name, horizon, reference]
            row |= {
                f"true {label}": original,
                f"true even {label}": even,
                f"seen {label}": test["difference"],
                f"seen even {label}": test["level_difference"],
            }
        row |= {
            "gain": answer.conclusion in GAINS,
            "former gain": answer.former in GAINS,
            "loss": answer.conclusion == study.WORSE,
            "former loss": answer.former == study.WORSE,
            "refused": study.UNRELIABLE == answer.conclusion != answer.former,
            "unreliable": answer.conclusion == study.UNRELIABLE,
        }
        rows.append(row)
    return rows


def answered(classes: dict[str, Class], rule: str, seed: int) -> list[dict[str, object]]:
    """Answers and true gaps for each market of a batch."""
    found = {name: markets_of(name, one, rule, seed) for name, one in classes.items()}
    rows: list[dict[str, object]] = []
    for market in range(BATCH):
        truths, others = {}, {}
        for name, one in classes.items():
            assets = simulation.SIZES[name][0]
            place = slice(market * assets, (market + 1) * assets)
            for horizon in HORIZONS:
                truth = one.truth[horizon][:, place]
                ours, *theirs = (
                    one.made[rule][horizon][model][: len(truth), place]
                    for model in (INTRADAY, *study.REFERENCES)
                )
                for reference, each in zip(study.REFERENCES, theirs, strict=True):
                    truths[name, horizon, reference] = true_gaps(ours, each, truth)
                losses = limits.loss(theirs[1], truth)
                others[name, horizon] = {
                    "market": seed * BATCH + market,
                    "rule": rule,
                    "loss daily": losses.mean(),
                    "loss intraday": limits.loss(ours, truth).mean(),
                    "single": losses.max() / losses.size > limits.VISIBLE,
                    "distance": float(np.log(ours / theirs[1]).mean()),
                }
        now, main = procedure({name: one[market] for name, one in found.items()})
        for row in cells(now, main, truths):
            rows.append(row | others[str(row["class"]), int(str(row["horizon"]))])
    return rows


def estimated(setting: tuple[str, str], seed: int) -> list[dict[str, object]]:
    """A batch of markets where the models are estimated, with each rule for the weights."""
    classes = {name: modelled(name, *setting, seed) for name in study.CLASSES}
    return [row for rule in (FORMER, POSITIVE) for row in answered(classes, rule, seed)]


# --- forecasters of a known quality ---------------------------------------------------------------

STEPS, CRISIS, CYCLE, NONE = "changes at random dates", "one crisis", "slow cycle", "none"
OWN, POOR = 0.12, 0.35  # deviations of the errors of a good model, and of GARCH(1,1)
WIDTH, HEIGHT = 0.6, 0.45  # of the changes and of the cycle


@dataclass(frozen=True)
class Known:
    """Forecasters that share an error. Without ``gain`` and ``bias``, a gain is false."""

    shared: str
    ratio: float = 1.0  # of the intraday forecasts to those of the daily HAR, equally good
    drift: bool = False  # this ratio moves to its inverse during the sample
    gain: float = 0.0  # true gain that does not come from the level
    bias: float = 0.0  # mean error of both references: a true gain that only comes from the level


KNOWN = {
    f"{shared}, {abs(1 - ratio):.0%} {'lower' if ratio < 1 else 'higher'}": Known(shared, ratio)
    for shared, ratio in [*product((STEPS, CRISIS, CYCLE), (0.85, 0.93, 1.15)), (NONE, 0.85)]
}
KNOWN |= {
    f"{shared}, from 15% lower to 18% higher": Known(shared, 0.85, drift=True)
    for shared in (STEPS, CYCLE, NONE)
}
KNOWN |= {
    f"{shared}, real gain of {gain:.3f}": Known(shared, gain=gain)
    for shared, gain in (
        (STEPS, 0.025),
        (CRISIS, 0.025),
        (CYCLE, 0.025),
        (NONE, 0.025),
        (STEPS, 0.010),
    )
}
KNOWN |= {f"{shared}, references 22% too high": Known(shared, bias=0.2) for shared in (STEPS, NONE)}


def crisis(since: npt.NDArray[np.int_]) -> FloatArray:
    """Forecasts are too low when a crisis comes, then too high for longer."""
    found: FloatArray = np.where(
        since >= 0, 0.6 * np.exp(-since / 250.0) - 1.2 * np.exp(-since / 60.0), 0.0
    )
    return found


def shared_error(rng: np.random.Generator, kind: str, size: int, markets: int) -> FloatArray:
    """Logarithm of the error that every model of a class makes, by session and market."""
    time = np.arange(size)[:, None]
    if kind == STEPS:
        change = rng.random((size, markets)) < 1 / 250
        change[0] = True
        last = np.maximum.accumulate(np.where(change, time, 0), axis=0)
        values = rng.uniform(-WIDTH, WIDTH, (size, markets))
        return np.take_along_axis(values, last, axis=0)
    if kind == CRISIS:
        return crisis(time - rng.integers(0, size, (1, markets)))
    if kind == CYCLE:
        period, phase = rng.uniform(500, 1200, (1, markets)), rng.random((1, markets))
        found: FloatArray = HEIGHT * np.sin(2 * np.pi * (time / period + phase))
        return found
    return np.zeros((size, markets))


def cost(kind: str, size: int) -> float:
    """Expected value of the exponential of minus the shared error."""
    if kind == STEPS:
        return float(np.sinh(WIDTH) / WIDTH)
    if kind == CRISIS:
        since = np.arange(size)
        return 1 + float(((size - since) / size**2 * np.expm1(-crisis(since))).sum())
    return float(np.i0(HEIGHT)) if kind == CYCLE else 1.0


def mean_errors(case: Known, size: int) -> dict[str, tuple[FloatArray, float]]:
    """Mean error of each model by session, and the deviation of its own error.

    With a mean error ``m`` and ``K`` the expected exponential of minus the other errors, the
    expected QLIKE is ``m + K exp(-m)``, up to a number that all models share. It is lowest at
    ``log K``, where two models differ by half of the difference of their squared deviations. Two
    models with the same ``K`` and means that differ by ``step`` are equally good when
    ``exp(-m) = step / (K (1 - exp(-step)))`` for the second one.
    """
    base, step = np.log(cost(case.shared, size)), np.log(case.ratio)
    best, flat = base + OWN**2 / 2, np.zeros(size)
    other = float(np.sqrt(OWN**2 + 2 * case.gain))
    ours, theirs = flat + best, flat + base + other**2 / 2 + case.bias
    if case.drift:  # each one does later what the other one did before, so both are equally good
        path = np.linspace(step / 2, -step / 2, size)
        ours, theirs = best + path, best - path
    elif step:
        theirs = flat + best - np.log(step / -np.expm1(-step))
        ours = theirs + step
    return {
        INTRADAY: (ours, OWN),
        DAILY: (theirs, other),
        GARCH: (flat + base + POOR**2 / 2 + case.bias, POOR),
    }


def forecasters(name: str, label: str, seed: int) -> Class:
    """Models that multiply the best forecast by an error, on falls that raise volatility."""
    case, place = KNOWN[label], [list(KNOWN).index(label), study.CLASSES.index(name)]
    rng = np.random.default_rng([SEED, 2, *place, seed])
    size = simulation.SIZES[name][1] + max(HORIZONS)
    before = 300
    world = days(rng, JUMPS, name, BATCH, before + size + 1)
    shape = (size, *world.variance.shape[1:])
    together = shared_error(rng, case.shared, size, BATCH)[..., None]
    made: dict[int, dict[str, FloatArray]] = {horizon: {} for horizon in HORIZONS}
    # The variance of a session is known the evening before: each origin reads the next one.
    state = world.variance[before + 1 :] - JUMPING
    best = {h: JUMPING + 1 + (state - 1) * (LEFT ** np.arange(h)).mean() for h in HORIZONS}
    errors = {
        model: mean[:, None, None] + deviation * simulation.lasting(rng, shape, 0.93, SHOCK)
        for model, (mean, deviation) in mean_errors(case, size).items()
    }
    alike = simulation.ALIKE
    for model in study.OTHER_INPUTS:
        own = OWN * simulation.lasting(rng, shape, 0.93, SHOCK)
        mean = errors[INTRADAY].mean(axis=(1, 2), keepdims=True)
        errors[model] = mean + alike * (errors[INTRADAY] - mean) + np.sqrt(1 - alike**2) * own
    for horizon, table in made.items():
        for model, error in errors.items():
            table[model] = limits.flat(best[horizon] * np.exp(error + together))
    measures = {
        target: limits.flat(
            world.realized[target][before:-1]
            * np.exp(margin * rng.standard_normal(shape) - margin**2 / 2)
        )
        for target, margin in MARGINS.items()
    }
    measures[study.SQUARED] = limits.flat(np.maximum(world.squares[before:-1], study.TINY))
    truth = {horizon: limits.flat(one)[: size - horizon] for horizon, one in best.items()}
    return Class({POSITIVE: made}, truth, measures, np.ones(measures[study.SQUARED].shape))


def known(label: str, seed: int) -> list[dict[str, object]]:
    """A batch of markets with forecasters of a known quality."""
    classes = {name: forecasters(name, label, seed) for name in study.CLASSES}
    return answered(classes, POSITIVE, seed)


# --- tables --------------------------------------------------------------------------------------

SETTINGS = [*product(WORLDS, (PRICES,)), *product(FAIR, (SECOND, WEAK))]
# The second version of the protocol, the first change alone, then both.
ANSWERS = {
    "version 2": (FORMER, "former "),
    "change 1": (POSITIVE, "former "),
    "both changes": (POSITIVE, ""),
}


def pair(one: float, two: float, form: str) -> str:
    """Two numbers in a cell."""
    return f"{one:{form}}, {two:{form}}"


def accuracy(label: dict[str, str], rows: pd.DataFrame) -> dict[str, str]:
    """Change 1: loss of both HAR models against the true variance, before and after."""
    line = dict(label)
    for model, horizon in product(("daily", "intraday"), HORIZONS):
        each = rows[rows["horizon"] == horizon].groupby("rule")[f"loss {model}"].mean()
        line[f"HAR, {model}, {horizon}"] = pair(each[FORMER], each[POSITIVE], ",.4f")
    count = rows[rows["horizon"] == 1].groupby("rule")["single"].agg(["sum", "size"])
    line["Classes decided by one forecast"] = (
        f"{pair(count['sum'][FORMER], count['sum'][POSITIVE], '.0f')} of {count['size'].iloc[0]}"
    )
    return line


def gaps(label: dict[str, str], rows: pd.DataFrame, even: str = "") -> list[dict[str, str]]:
    """Mean gaps by horizon, of the original forecasts or, with ``even``, at the same level."""
    lines = []
    for horizon, each in rows[rows["rule"] == POSITIVE].groupby("horizon"):
        line = label | {"Sessions ahead": str(horizon)}
        for name, title in (("garch", "GARCH(1,1)"), ("daily", "daily HAR")):
            for kind, word in (("true", "True"), ("seen", "Measured")):
                line[f"{word} gap, {title}"] = f"{each[f'{kind} {even}{name}'].mean():+.4f}"
        if even:
            line["Mean distance to the daily HAR"] = f"{np.expm1(each['distance'].mean()):+.1%}"
        lines.append(line)
    return lines


def signs(rows: pd.DataFrame) -> pd.Series:
    """Sign of the true gap of each class and horizon against both references, 0 if they differ.

    It is the mean over all markets, for the original forecasts with positive weights.
    """
    known = rows[rows["rule"] == POSITIVE].groupby(["class", "horizon"])
    means = np.sign(known[["true garch", "true daily"]].mean())
    return means["true garch"].where(means["true garch"] == means["true daily"], 0.0)


def replies(label: dict[str, str], rows: pd.DataFrame, tie: bool) -> dict[str, str]:
    """What the study answers: in version 2, with the first change, then with both.

    With ``tie``, the intraday model is as good as one reference, so every gain is false.
    """
    true = signs(rows) * (not tie)
    rows = rows.join(true.rename("sign"), on=["class", "horizon"])
    line = label | {"Cells with a true gain": f"{(true < 0).sum()} of 9"}
    found = []
    for title, (rule, before) in ANSWERS.items():
        each = rows[rows["rule"] == rule]
        found.append(f"{each.loc[each['sign'] < 0, f'{before}gain'].mean():.1%}")
        false = (each[f"{before}gain"] & (each["sign"] >= 0)).groupby(each["market"]).any()
        line[f"False gain in any cell, {title}"] = simulation.share(false)
    line["True gains found"] = ", ".join(found) if (true < 0).any() else "none to find"
    false = (each["loss"] & (each["sign"] <= 0)).groupby(each["market"]).any()
    line["False loss in any cell, both changes"] = simulation.share(false)
    line["Cells not reliable"] = f"{each['unreliable'].mean():.0%}"
    return line


def level_effect(label: dict[str, str], rows: pd.DataFrame) -> dict[str, str]:
    """The same markets with three criteria, then with the comparison at the same level."""
    line = label | {
        "True gap, original forecasts": f"{rows['true daily'].mean():+.4f}",
        "True gap, same level": f"{rows['true even daily'].mean():+.4f}",
    }
    for answer in ("gain", "loss"):
        any_cell = rows.groupby("market")[[f"former {answer}", answer]].any()
        line[f"{answer.capitalize()} in any cell, three criteria"] = simulation.share(
            any_cell[f"former {answer}"]
        )
        line[f"{answer.capitalize()} in any cell, four criteria"] = simulation.share(
            any_cell[answer]
        )
    line["Mean share of the cells with a gain"] = pair(
        rows["former gain"].mean(), rows["gain"].mean(), ".1%"
    )
    line["Cells not reliable, before the fourth criterion"] = (
        f"{(rows['unreliable'] & ~rows['refused']).mean():.0%}"
    )
    return line


def pages(kind: str, label: tuple[str, ...], rows: pd.DataFrame) -> dict[str, list[dict[str, str]]]:
    """The lines of a situation in each table."""
    if kind == "known":
        case = KNOWN[label[0]]
        title = "real gains" if case.gain or case.bias else "false gains"
        return {title: [level_effect({"Shared error, and forecasters": label[0]}, rows)]}
    names = {"World": label[0], "The intraday model reads": label[1]}
    return {
        "accuracy": [accuracy(names, rows)],
        "performance of the original forecasts": gaps(names, rows),
        "control at the same level": gaps(names, rows, "even "),
        "answers": [replies(names, rows, label[1] != PRICES)],
    }


def main(arguments: Sequence[str] | None = None) -> None:
    """Print the tables of one of the two parts."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("part", choices=("estimated", "known"))
    parser.add_argument("--markets", type=int, help="invented markets for each situation")
    parser.add_argument("--jobs", type=int)
    options = parser.parse_args(arguments)
    tables: dict[str, list[dict[str, str]]] = {}
    chosen = [(label,) for label in KNOWN] if options.part == "known" else SETTINGS
    with ProcessPoolExecutor(options.jobs) as pool:
        for label in chosen:
            seeds = range((options.markets or MARKETS[options.part]) // BATCH)
            work, first = (known, label[0]) if options.part == "known" else (estimated, label)
            found = pool.map(work, repeat(first, len(seeds)), seeds)
            rows = pd.DataFrame([row for one in found for row in one])
            for title, lines in pages(options.part, label, rows).items():
                tables.setdefault(title, []).extend(lines)
                print(title, lines, file=sys.stderr, flush=True)
    for title, table in tables.items():
        print(f"\n### {title.capitalize()}\n\n{study.markdown(pd.DataFrame(table))}")


if __name__ == "__main__":
    main()
