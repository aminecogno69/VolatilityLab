"""How often would the multi-asset study claim a gain that does not exist, and miss a real one?

    uv run experiments/volatility_forecasting/intraday_false_alarms.py [--markets 1000] [--jobs 4]

It invents classes of correlated assets, their measures, and forecasters of a known quality. The
whole procedure of intraday_study.py then runs on them: both analyses, both references, both tests,
the correction of Holm, every check that decides, and the conclusions. Only the estimation of the
models is skipped: each forecaster multiplies the best forecast by the exponential of an error.
intraday_protocol.md explains the results. It takes about half an hour and downloads nothing.
"""

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.signal
import scipy.stats
from false_alarms import ARCH, FREEDOM, GARCH
from intraday_study import (
    CLASSES,
    CONCLUSIONS,
    DEPENDS,
    FILTERED,
    FRAGILE,
    HORIZONS,
    INTRADAY,
    LEVEL,
    MAIN,
    OTHER_INPUTS,
    REFERENCES,
    ROBUST,
    SQUARED,
    WHOLE_DAYS,
    WORSE,
    Panel,
    by_day,
    class_mean,
    results,
    robustness,
    verdicts,
)

from volatilitylab.forecasting import diebold_mariano

FloatArray = npt.NDArray[np.float64]

BATCH, WARM_UP = 25, 300
# Number of assets and of forecasts of each class, close to the public description of the archive.
SIZES = dict(zip(CLASSES, ((40, 1970), (5, 3430), (4, 3400)), strict=True))
# Noise of each daily measure, as a standard deviation of its logarithm.
NOISES = {"rv5_ss": 0.15, "rv5": 0.20, "bv5": 0.22}
ALIKE = 0.95  # correlation between the errors of the intraday model and those of its variants
# Suspect days of an asset, and their variance in units of the usual one: half the price for a
# minute adds 2 * log(2)**2 / 5 to rv5_ss, for a volatility of 1% a day.
SUSPECTS = dict(zip(CLASSES, (1, 5, 5), strict=True))
WRONG = 2 * np.log(2) ** 2 / 5 / 0.01**2
BETAS = {1: 0.35, 5: 0.35, 22: 0.20}  # of the HAR that reads the wrong day
USUAL, BETTER = (0.045, 0.3), (0.0195, 0.198)
MODELS = (INTRADAY, *REFERENCES, *OTHER_INPUTS)


@dataclass(frozen=True)
class Case:
    """Mean and deviation of the errors of the intraday model, GARCH and the daily HAR."""

    errors: tuple[tuple[float, float], ...]
    lasting: float = 0.97
    extreme: bool = False
    gain: bool = False  # does the intraday model beat both references?


# Two forecasters are equally good when mean + exp(deviation**2 / 2 - mean) is the same.
CASES = {
    "Tie, errors halve in 7 days": Case((USUAL,) * 3, 0.9),
    "Tie, errors halve in 69 days": Case((USUAL,) * 3, 0.99),
    "Tie, extreme shocks, references 27% too low": Case(
        ((0.06125, 0.35), (-0.31266, 0.1), (-0.31266, 0.1)), extreme=True
    ),
    "Beats GARCH by 0.025, ties with the daily HAR": Case((BETTER, USUAL, BETTER)),
    "Beats the daily HAR by 0.025, ties with GARCH": Case((BETTER, BETTER, USUAL)),
    "Real gain of 0.010": Case(((0.0325, 0.255), USUAL, USUAL), gain=True),
    "Real gain of 0.025": Case((BETTER, USUAL, USUAL), gain=True),
}
Setting = tuple[str, float, bool]  # case, correlation between assets, suspect days
# The suspect days only make a claim rarer, so they are tried at one correlation.
SETTINGS: list[Setting] = [
    *product(CASES, (0.0, 0.5, 0.9), (False,)),
    *product(CASES, (0.5,), (True,)),
]


def draws(rng: np.random.Generator, shape: tuple[int, ...], shared: float) -> FloatArray:
    """Normal draws of the assets (last axis), with the correlation ``shared``."""
    own = rng.standard_normal(shape)
    if shared == 0:
        return own
    common = rng.standard_normal((*shape[:-1], 1))
    found: FloatArray = np.sqrt(shared) * common + np.sqrt(1 - shared) * own
    return found


def lasting(
    rng: np.random.Generator, shape: tuple[int, ...], remains: float, shared: float
) -> FloatArray:
    """Errors with a variance of 1 and a memory: dates, markets, assets."""
    new = draws(rng, shape, shared)
    new[1:] *= np.sqrt(1 - remains**2)
    found: FloatArray = scipy.signal.lfilter([1.0], [1.0, -remains], new, axis=0)
    return found


@dataclass(frozen=True)
class Market(Panel):
    """An invented class. The gaps come from arrays with one row per session, one column per asset.

    It computes what :class:`intraday_study.Panel` reads from the archives, for all assets at once.
    A test compares both.
    """

    days: pd.DatetimeIndex
    forecasts: dict[str, dict[int, dict[str, FloatArray]]]  # scenario, horizon, model
    measures: dict[str, dict[str, FloatArray]]  # scenario, target
    kept: dict[str, dict[int, FloatArray]]  # scenario, horizon: 1 for the scored origins

    def models(self, scenario: str, target: str) -> set[str]:
        """Every model is there in every scenario."""
        return set(MODELS) if scenario in self.measures else set()

    def gaps(
        self, scenario: str, target: str, horizon: int, loss: str, first: str, second: str
    ) -> pd.DataFrame:
        """Loss of the first model minus loss of the second one: origins, then assets."""
        measure = self.measures[scenario][target]
        total = np.concatenate([np.zeros((1, measure.shape[1])), measure.cumsum(axis=0)])
        size = len(measure) - horizon
        realized = (total[1 + horizon :] - total[1 : size + 1]) / horizon
        known = self.forecasts[scenario][horizon]
        one, two = known[first], known[second]
        if loss == "qlike":
            found = np.log(one / two) + realized * (1 / one - 1 / two)
        else:
            found = (realized - one) ** 2 - (realized - two) ** 2
        kept = self.kept[scenario][horizon] > 0
        return pd.DataFrame(np.where(kept, found, np.nan), self.days[:size])

    def by_day(
        self, scenario: str, target: str, horizon: int, first: str, second: str
    ) -> pd.Series:
        """The same gaps by target day, with the weights of the class mean."""
        kept = self.kept[scenario][horizon]
        count = kept.sum(axis=1, keepdims=True)
        weight = np.where(count >= kept.shape[1] / 2, kept / np.maximum(count, 1), 0.0)
        known = self.forecasts[scenario][horizon]
        one, two = known[first], known[second]
        values = by_day(
            np.arange(len(kept)),
            (weight * np.log(one / two)).T,
            (weight * (1 / one - 1 / two)).T,
            self.measures[scenario][target].T,
            horizon,
        )
        return pd.Series(values.sum(axis=0), self.days).dropna()


def markets(name: str, setting: Setting, seed: int) -> list[Market]:
    """The class in each market of a batch."""
    case, shared, suspect = CASES[setting[0]], setting[1], setting[2]
    assets, dates = SIZES[name]
    rng = np.random.default_rng([seed, CLASSES.index(name), SETTINGS.index(setting)])
    longest = max(HORIZONS)
    size = dates + longest
    shape = (WARM_UP + size, BATCH, assets)
    shocks = draws(rng, shape, shared)
    if case.extreme:
        chi = rng.chisquare(FREEDOM, (*shape[:2], 1)) / FREEDOM
        shocks *= np.sqrt((1 - 2 / FREEDOM) / chi)
    variance = np.ones(shape)
    for day in range(1, len(variance)):
        before = variance[day - 1]
        variance[day] = 1 - ARCH - GARCH + before * (ARCH * shocks[day - 1] ** 2 + GARCH)
    raw = {name: lasting(rng, shape, case.lasting, shared)[WARM_UP:] for name in MODELS}
    for other in OTHER_INPUTS:
        raw[other] = ALIKE * raw[INTRADAY] + np.sqrt(1 - ALIKE**2) * raw[other]
    settings = dict(zip((INTRADAY, *REFERENCES), case.errors, strict=True))
    factor = {
        model: np.exp(mean + deviation * raw[model])
        for model, (mean, deviation) in (
            (model, settings.get(model, settings[INTRADAY])) for model in MODELS
        )
    }
    variance, shocks = variance[WARM_UP:], shocks[WARM_UP:]
    measures = {
        target: variance * np.exp(noise * rng.standard_normal(variance.shape) - noise**2 / 2)
        for target, noise in NOISES.items()
    }
    measures[SQUARED] = variance * shocks**2
    whole = measures["rv5_ss"] + rng.chisquare(1, variance.shape) / 5  # a night of its own
    days = pd.bdate_range("2012-01-02", periods=size)
    found = []
    for market in range(BATCH):
        # The variance of a session is known the evening before, so origins sit one session earlier.
        ahead = variance[1:, market]
        table = {}
        for horizon in HORIZONS:
            fall = ((ARCH + GARCH) ** np.arange(horizon)).mean()
            best = (1 + fall * (ahead - 1))[: size - horizon]
            table[horizon] = {
                model: best * factor[model][: size - horizon, market] for model in MODELS
            }
        measure = {target: one[:, market] for target, one in measures.items()}
        kept = {horizon: np.ones((size - horizon, assets)) for horizon in HORIZONS}
        clean = Market(
            {},
            days,
            {MAIN: table, FILTERED: table},
            {MAIN: measure, FILTERED: measure},
            {MAIN: kept, FILTERED: kept},
        )
        if suspect:
            wrong = np.zeros((size, assets))
            for asset in range(assets):
                wrong[rng.choice(size, SUSPECTS[name], replace=False), asset] = WRONG
            spoil(clean, wrong)
        if name == CLASSES[0]:
            clean.forecasts[WHOLE_DAYS] = {
                horizon: {model: values + 0.2 for model, values in one.items()}
                for horizon, one in clean.forecasts[MAIN].items()
            }
            night = clean.measures[MAIN] | {"rv5_ss": whole[:, market]}
            clean.measures[WHOLE_DAYS] = night
            clean.kept[WHOLE_DAYS] = kept
        found.append(clean)
    return found


def response(horizon: int) -> FloatArray:
    """Effect of a variance of 1 on the HAR forecasts made on its evening and the 21 next ones."""
    longest = max(BETAS)
    effects = []
    for age in range(longest):
        path = np.zeros(longest + horizon)
        path[longest - 1 - age] = 1.0
        for now in range(longest, len(path)):
            path[now] = sum(beta * path[now - lag : now].mean() for lag, beta in BETAS.items())
        effects.append(path[longest:].mean())
    return np.array(effects)


def spoil(clean: Market, wrong: FloatArray) -> None:
    """Add wrong prices to a market. The second analysis leaves them out.

    In the main one, the wrong days are targets and inputs of the intraday models. Their effect on
    the estimations is not simulated.
    """
    main, usual = clean.forecasts[MAIN], clean.measures[MAIN]
    clean.measures[MAIN] = usual | {target: usual[target] + wrong for target in NOISES}
    clean.forecasts[MAIN], clean.kept[FILTERED] = {}, {}
    for horizon, table in main.items():
        size = len(wrong) - horizon
        read = scipy.signal.lfilter(response(horizon), [1.0], wrong, axis=0)[:size]
        clean.forecasts[MAIN][horizon] = table | {
            model: table[model] + read for model in (INTRADAY, *OTHER_INPUTS)
        }
        count = np.concatenate([np.zeros((1, wrong.shape[1])), (wrong > 0).cumsum(axis=0)])
        # An origin needs a clean evening and clean targets.
        clean.kept[FILTERED][horizon] = (count[horizon + 1 :] == count[:size]).astype(float)


def usual(found: Market, horizon: int) -> bool:
    """Answer of the library without the longer waves of the study, against GARCH."""
    gap = class_mean(found.gaps(MAIN, "rv5_ss", horizon, "qlike", INTRADAY, REFERENCES[0]))
    return diebold_mariano(gap, np.zeros(len(gap)), horizon=horizon).p_value < LEVEL


def batch(setting: Setting, seed: int) -> list[dict[str, float]]:
    """What the study answers in each market of a batch."""
    classes = {name: markets(name, setting, seed) for name in CLASSES}
    rows = []
    for market in range(BATCH):
        found = {name: classes[name][market] for name in CLASSES}
        common = max(one.days[0] for one in found.values())
        tables, checks = [], []
        for name, one in found.items():
            near = robustness(name, one, common, MAIN, diagnostics=False)
            checks.append(near)
            if setting[2]:
                tables.append(results(name, one, primary=(MAIN, FILTERED)))
                checks.append(robustness(name, one, common, FILTERED, diagnostics=False))
            else:  # both analyses are the same, except for the whole days
                checks.append(near[near["check"] != WHOLE_DAYS].assign(scenario=FILTERED))
                table = results(name, one, primary=(MAIN,))
                tables += [table, table.assign(scenario=FILTERED)]
        table = pd.concat(tables)
        answers = verdicts(table, pd.concat(checks))
        first = table[(table["scenario"] == MAIN) & (table["reference"] == REFERENCES[0])]
        first = first.set_index(["class", "horizon"])
        row: dict[str, float] = {}
        for answer in answers.itertuples():
            cell = f"{answer._1}, {answer.horizon}"
            test = first.loc[(answer._1, answer.horizon)]
            row[f"one test|{cell}"] = test["p_value"] < LEVEL
            row[f"control|{cell}"] = test["second"] != 0
            row[f"usual|{cell}"] = usual(found[answer._1], answer.horizon)
            row[f"one analysis|{cell}"] = answer.without_answer in (FRAGILE, ROBUST)
            for name in CONCLUSIONS:
                row[f"{name}|{cell}"] = answer.conclusion == name
            row[f"gain|{cell}"] = answer.conclusion in (FRAGILE, ROBUST)
        rows.append(row)
    return rows


def interval(successes: int, trials: int) -> tuple[float, float]:
    """Exact 95% interval of a share (Clopper and Pearson, 1934)."""
    found = scipy.stats.binomtest(successes, trials).proportion_ci(0.95, method="exact")
    return float(found.low), float(found.high)


def share(values: pd.Series) -> str:
    """A share and its interval."""
    low, high = interval(int(values.sum()), len(values))
    return f"{values.mean():.1%} ({low:.1%} to {high:.1%})"


def summary(rows: pd.DataFrame) -> dict[str, str]:
    """Rates of a setting: the range over the nine cells, then at least one in the family."""

    def cells(kind: str) -> pd.DataFrame:
        return rows[[column for column in rows if column.split("|")[0] == kind]].astype(bool)

    def between(kind: str) -> str:
        found = cells(kind)
        means = found.mean()
        return f"{share(found[means.idxmin()])} / {share(found[means.idxmax()])}"

    return {
        "main test, lowest / highest cell": between("one test"),
        "usual test": between("usual"),
        "control test": between("control"),
        "gain concluded, lowest / highest cell": between("gain"),
        "robust, lowest / highest cell": between(ROBUST),
        "a gain somewhere, second analysis alone": share(cells("one analysis").any(axis=1)),
        "a gain somewhere": share(cells("gain").any(axis=1)),
        "a robust gain somewhere": share(cells(ROBUST).any(axis=1)),
        "a loss somewhere": share(cells(WORSE).any(axis=1)),
        "a dependence on the suspect days somewhere": share(cells(DEPENDS).any(axis=1)),
    }


def main(arguments: Sequence[str] | None = None) -> None:
    """Simulate every setting, and print its rates."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--markets", type=int, default=1000)
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--settings", type=int, nargs="*", help="positions, all by default")
    options = parser.parse_args(arguments)
    chosen = SETTINGS if options.settings is None else [SETTINGS[n] for n in options.settings]
    with ProcessPoolExecutor(options.jobs) as pool:
        for setting in chosen:
            seeds = range(options.markets // BATCH)
            found = pool.map(batch, [setting] * len(seeds), seeds)
            rows = pd.DataFrame([row for one in found for row in one])
            case, shared, suspect = setting
            days = ", with suspect days" if suspect else ""
            print(f"\n{case}, correlation {shared}{days}, {len(rows)} markets")
            for name, value in summary(rows).items():
                print(f"  {name}: {value}", flush=True)


if __name__ == "__main__":
    main()
