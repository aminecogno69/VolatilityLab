"""What does the regime model find on invented markets, whose regimes are known?

    uv run experiments/regimes/known_regimes.py

It prints how often the model names the right regime, how fast it notices a volatile one, how many
regimes the BIC chooses, how good the forecasts of the variance are, and how often the search misses
the most likely parameters. docs/regimes.md explains the results. It takes about 25 minutes on
four cores and downloads nothing.
"""

import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from volatilitylab.core import ModelWarning
from volatilitylab.forecasting import walk_forward
from volatilitylab.regimes import RegimeModel, markov, simulate_regimes
from volatilitylab.regimes.chain import Parameters, run_filter
from volatilitylab.regimes.markov import Distribution
from volatilitylab.volatility import EWMA, GARCHModel, HistoricalVolatility

FloatArray = npt.NDArray[np.float64]

SEEDS = range(40)
UNIT = 1e-4  # variance of the calm regime: 1% a day
# The calm regime lasts 100 days on average, and the volatile one 25.
MOVES = [[0.99, 0.01], [0.04, 0.96]]
RATIO, RATIOS = 2.5, (1.5, 2.0, 3.0)  # volatility of the volatile regime, over the calm one
SIZES, LATER = (1000, 4000), 1000  # returns of the estimation, and returns that come after it
DISTRIBUTIONS: tuple[Distribution, ...] = ("normal", "t")
# Volatility doubles from one regime to the next, and only moves by one regime a day.
THREE = [1, 4, 16], [[0.99, 0.01, 0.0], [0.01, 0.98, 0.01], [0.0, 0.05, 0.95]]
ALPHA, BETA = 0.08, 0.90
# Extreme shocks follow a Student t distribution with 5 degrees of freedom. Laplace shocks are
# also more extreme than normal ones, and no model expects them. Every shock has a variance of 1.
FREEDOM = 5
# Here the shocks of the calm regime are extreme, and those of the volatile one are normal.
MIXED = "2 regimes, extreme when calm"
MARKETS = (
    "Constant",
    "Constant, extreme shocks",
    "Constant, Laplace shocks",
    "2 regimes",
    "2 regimes, extreme shocks",
    "2 regimes, Laplace shocks",
    "3 regimes",
    "GARCH(1,1)",
)
SIZE = 2000  # to choose the number of regimes
TRAIN_SIZE, FORECASTS, REFIT_EVERY, HORIZONS = 1000, 500, 125, (1, 5, 21)
FORECAST_MARKETS = (
    "2 regimes",
    "2 regimes, extreme shocks",
    "2 regimes, Laplace shocks",
    MIXED,
    "3 regimes",
    "GARCH(1,1)",
)
MODELS = [
    HistoricalVolatility(TRAIN_SIZE),
    EWMA(),
    GARCHModel(),
    GARCHModel(distribution="t"),
    RegimeModel(2),
    RegimeModel(3),
    RegimeModel(2, distribution="t"),
    RegimeModel(3, distribution="t"),
    RegimeModel(2, distribution="t", match_variance=True),
    RegimeModel(3, distribution="t", match_variance=True),
]
SEARCHES: tuple[tuple[str, Distribution], ...] = (
    ("2 regimes", "normal"),
    ("3 regimes", "normal"),
    ("2 regimes, extreme shocks", "t"),
)
SEARCH_SIZE, OTHER_STARTS, CLIMBS = 1000, 40, 15


def freedom(name: str) -> float | None:
    """Degrees of freedom of the shocks of a market, if they are all extreme."""
    return FREEDOM if "extreme shocks" in name else None


def hidden(name: str) -> Parameters:
    """True parameters of a market with regimes."""
    levels, moves = THREE if name == "3 regimes" else ([1, RATIO**2], MOVES)
    nu = freedom(name)
    return Parameters(
        np.zeros(1),
        np.array([levels]) * UNIT,
        np.array([moves]),
        None if nu is None else np.array([nu]),
    )


def garch(size: int, seed: int) -> tuple[pd.Series, FloatArray]:
    """Returns of a GARCH(1,1), and the variance of the day after each of them."""
    shocks = np.random.default_rng(seed).standard_normal(size)
    variance = np.ones(size + 1)
    for day, shock in enumerate(shocks):
        variance[day + 1] = 1 - ALPHA - BETA + (ALPHA * shock**2 + BETA) * variance[day]
    dates = pd.bdate_range("2000-01-03", periods=size, name="date")
    returns = pd.Series(np.sqrt(UNIT * variance[:-1]) * shocks, dates, name="return")
    return returns, UNIT * variance[1:]


def draw(name: str, size: int, seed: int) -> pd.Series:
    """Returns of an invented market."""
    if name == "GARCH(1,1)":
        return garch(size, seed)[0]
    nu, rng = freedom(name), np.random.default_rng(seed)
    if name.startswith("Constant"):
        if "Laplace" in name:
            shocks = rng.laplace(scale=0.5**0.5, size=size)
        elif nu is None:
            shocks = rng.standard_normal(size)
        else:
            shocks = rng.standard_t(nu, size) * (1 - 2 / nu) ** 0.5
        return pd.Series(UNIT**0.5 * shocks, pd.bdate_range("2000-01-03", periods=size))
    known = hidden(name)
    market = simulate_regimes(size, known.variances[0], known.moves[0], nu=nu, seed=seed)
    if "Laplace" not in name and name != MIXED:
        return market["return"]
    rng, high = rng.spawn(1)[0], market["regime"] == "high"
    if name == MIXED:
        extreme = rng.standard_t(FREEDOM, size) * (1 - 2 / FREEDOM) ** 0.5
        shocks = np.where(high, rng.standard_normal(size), extreme)
    else:
        shocks = rng.laplace(scale=0.5**0.5, size=size)
    deviation = np.where(high, RATIO, 1) * UNIT**0.5
    return pd.Series(deviation * shocks, market.index)


def follow(name: str, returns: FloatArray) -> FloatArray:
    """Probabilities of the regimes on each day, for someone who knows the true parameters."""
    known = hidden(name)
    if "Laplace" not in name and name != MIXED:
        return run_filter(returns, known).now[:, 0]
    deviation = known.variances[0] ** 0.5
    scaled = returns[:, None] / deviation
    if name == MIXED:
        extreme = stats.t(FREEDOM, scale=(1 - 2 / FREEDOM) ** 0.5).pdf(scaled[:, 0])
        density = np.column_stack([extreme, stats.norm.pdf(scaled[:, 1])]) / deviation
    else:
        density = stats.laplace(scale=0.5**0.5).pdf(scaled) / deviation
    chances, found = np.full(len(deviation), 1 / len(deviation)), []
    for likely in density:
        now = chances * likely
        found.append(now / now.sum())
        chances = found[-1] @ known.moves[0]
    return np.array(found)


def find(
    ratio: float, size: int, nu: float | None, distribution: Distribution, seed: int
) -> dict[str, float]:
    """Compare the true regimes with those the model finds, after the returns of the estimation."""
    variances = np.array([1, ratio**2]) * UNIT
    market = simulate_regimes(size + LATER, variances, MOVES, nu=nu, seed=seed)
    returns, high = market["return"], market["regime"].to_numpy()[size:] == "high"
    fit = RegimeModel(distribution=distribution).fit(returns.iloc[:size]).apply(returns)
    known = Parameters(
        np.zeros(1),
        variances[None],
        np.array(MOVES)[None],
        None if nu is None else np.array([nu]),
    )
    probabilities = {
        "filtered": fit.probabilities["high"].to_numpy(),
        "smoothed": fit.smoothed()["high"].to_numpy(),
        "true parameters": run_filter(returns.to_numpy(), known).now[:, 0, 1],
        "always low": np.zeros(len(returns)),
    }
    named = {name: found[size:] > 0.5 for name, found in probabilities.items()}
    # A spell that began before these returns is left out.
    spell = np.cumsum(np.diff(high, prepend=high[0]) & high) * high
    late = [np.flatnonzero(named["filtered"][spell == one]) for one in range(1, spell.max() + 1)]
    waits = [int(days[0]) for days in late if len(days)]
    return {
        **{name: float((found == high).mean()) for name, found in named.items()},
        "noticed": len(waits) / max(len(late), 1),
        "wait": float(np.median(waits)) if waits else np.nan,
        "lasts": float(fit.regimes["duration"]["high"]),
    }


def choose(name: str, seed: int) -> list[tuple[int, float, float]]:
    """Number of regimes with the lowest BIC, from 1 to 4, for each distribution.

    This BIC comes next, then how long the regime that ends first lasts.
    """
    returns, answers = draw(name, SIZE, seed), []
    for distribution in DISTRIBUTIONS:
        fits = [RegimeModel(number, distribution=distribution).fit(returns) for number in (2, 3, 4)]
        values = [fits[0].diagnostics.constant_bic, *(fit.diagnostics.bic for fit in fits)]
        best = int(np.argmin(values))
        shortest = fits[best - 1].regimes["duration"].min() if best else np.nan
        answers.append((1 + best, values[best], shortest))
    return answers


def score(name: str, seed: int) -> pd.DataFrame:
    """QLIKE that each model loses against the best possible forecast, at each horizon.

    ``level`` is the mean of its forecasts one day ahead, over the mean of the best ones.
    """
    size = TRAIN_SIZE + FORECASTS
    if name == "GARCH(1,1)":
        returns, variance = garch(size, seed)

        def ahead(step: int) -> FloatArray:
            return UNIT + (ALPHA + BETA) ** (step - 1) * (variance - UNIT)
    else:
        returns, known = draw(name, size, seed), hidden(name)
        now = follow(name, returns.to_numpy())

        def ahead(step: int) -> FloatArray:
            moves = np.linalg.matrix_power(known.moves[0], step)
            found: FloatArray = now @ moves @ known.variances[0]
            return found

    made = walk_forward(
        MODELS,
        returns,
        horizon=max(HORIZONS),
        train_size=TRAIN_SIZE,
        refit_every=REFIT_EVERY,
        expanding=False,
    )
    losses: dict[int, dict[str, float]] = {}
    for horizon in HORIZONS:
        best = np.mean([ahead(step) for step in range(1, horizon + 1)], axis=0)[TRAIN_SIZE - 1 :]
        losses[horizon] = {}
        for model in MODELS:
            forecast = made.variance[model.name].iloc[:, :horizon].mean(axis=1).to_numpy()
            ratio = best[: len(forecast)] / forecast
            losses[horizon][model.name] = float((ratio - np.log(ratio) - 1).mean())
    next_day = made.variance.xs(1, axis=1, level=1)
    best = ahead(1)[TRAIN_SIZE - 1 :][: len(next_day)]
    return pd.DataFrame(losses).assign(level=next_day.mean() / best.mean())


def missed(name: str, distribution: Distribution, number: int, seed: int) -> float:
    """Log-likelihood that the search loses against many other starts."""
    values = draw(name, SEARCH_SIZE, seed).to_numpy()
    values = (values - values.mean()) / values.std()
    rng, shape = np.random.default_rng(seed), (OTHER_STARTS, number)
    moves = rng.dirichlet(np.ones(number), shape) + rng.choice([1, 10, 50], shape)[
        ..., None
    ] * np.eye(number)
    student = distribution == "t"
    others = Parameters(
        np.zeros(OTHER_STARTS),
        np.sort(np.exp(rng.normal(0, 1.5, shape))),
        moves / moves.sum(-1, keepdims=True),
        2 + np.exp(rng.normal(1.5, 1, OTHER_STARTS)) if student else None,
    )
    nu = markov.START_NU if student else None
    parts = zip(markov._starts(number, nu=nu), others, strict=True)
    given = Parameters(
        *(None if own is None else np.concatenate([own, other]) for own, other in parts)
    )
    for _ in range(2 * markov.FIRST_STEPS):
        given = markov._better(values, given, free=True)
    order = np.argsort(-run_filter(values, given).log_likelihood)[:CLIMBS]
    peaks = [markov._climb(values, given.take([start]), free=True) for start in order]
    best = max(peak.log_likelihood for peak in peaks if markov._flaw(peak) is None)
    found = markov._search(values, number, free=True, nu=nu)
    return best - float(run_filter(values, found).log_likelihood[0])


def table(head: list[str], lines: list[list[str]]) -> str:
    """Write a Markdown table."""
    widths = [max(map(len, column)) for column in zip(head, *lines, strict=True)]
    lines = [head, ["-" * width for width in widths], *lines]
    return "\n".join(
        f"| {' | '.join(cell.ljust(width) for cell, width in zip(line, widths, strict=True))} |"
        for line in lines
    )


def main() -> None:
    """Simulate every setting, and print the tables."""
    warnings.simplefilter("ignore", ModelWarning)
    settings = [(ratio, size, None, "normal") for ratio, size in product(RATIOS, SIZES)]
    settings += [(2.0, size, FREEDOM, shocks) for size, shocks in product(SIZES, DISTRIBUTIONS)]
    with ProcessPoolExecutor(initializer=warnings.simplefilter, initargs=("ignore",)) as pool:

        def run(work: Callable[..., Any], *setting: object) -> list[Any]:
            return [pool.submit(work, *setting, seed) for seed in SEEDS]

        found = {setting: run(find, *setting) for setting in settings}
        chosen = {name: run(choose, name) for name in MARKETS}
        scores = {name: run(score, name) for name in FORECAST_MARKETS}
        gaps = {
            (*search, number): run(missed, *search, number)
            for search in SEARCHES
            for number in (2, 3, 4)
        }

        columns = ["Filtered", "Smoothed", "True parameters", "Always low"]
        after = ["Noticed", "After"]
        for extreme in (False, True):
            lines = []
            for (ratio, size, nu, shocks), jobs in found.items():
                if (nu is not None) != extreme:
                    continue
                every = pd.DataFrame([job.result() for job in jobs])
                mean = every.mean()
                first = f"HMM(2){'-t' * (shocks == 't')}" if extreme else f"{ratio:g} times"
                shares = [f"{mean[name.lower()]:.0%}" for name in columns]
                late = [f"{mean['noticed']:.0%}", f"{mean['wait']:.1f} days"]
                lasts = [f"{every['lasts'].median():.0f} days"] * extreme
                lines.append([first, f"{size:,}", *shares, *late, *lasts])
            start = ["Model", "Returns"] if extreme else ["Volatility", "Returns"]
            print(
                "\nShare of the days with the right regime, and volatile spells that are noticed."
            )
            print("Extreme shocks, volatility 2 times higher\n" if extreme else "Normal shocks\n")
            print(table([*start, *columns, *after, *["Lasts"] * extreme], lines))

        print(f"\nNumber of regimes with the lowest BIC, on {SIZE:,} returns\n")
        lines = []
        for name, jobs in chosen.items():
            results = np.array([job.result() for job in jobs])  # market, distribution, answer
            best = results[..., 1].argmin(1)
            for row, model in enumerate(("HMM", "HMM-t")):
                shares = [(results[:, row, 0] == number).mean() for number in range(1, 5)]
                cells = [f"{share:.0%}" for share in (*shares, (best == row).mean())]
                lasts = pd.Series(results[:, row, 2]).median()
                cells.append("" if np.isnan(lasts) else f"{lasts:.1f} days")
                lines.append([name, model, *cells])
        print(table(["Market", "Model", "1", "2", "3", "4", "Lower BIC", "Shortest"], lines))

        garch_row = MODELS.index(GARCHModel())
        horizons = [f"{days} day{'s' * (days > 1)}" for days in HORIZONS]
        for name, jobs in scores.items():
            results = np.array([job.result().to_numpy() for job in jobs])
            lost, level = results[..., :-1], results[..., -1].mean(0)
            mean, error = lost.mean(0), lost.std(0, ddof=1) / len(lost) ** 0.5
            lines = []
            for row, model in enumerate(MODELS):
                wins = (lost[:, row, 0] < lost[:, garch_row, 0]).sum()
                cells = [f"{x:.4f} ± {y:.4f}" for x, y in zip(mean[row], error[row], strict=True)]
                cells += [f"{level[row]:.2f}", "" if row == garch_row else str(wins)]
                lines.append([model.name, *cells])
            print(f"\nQLIKE lost against the best possible forecast. Market: {name}\n")
            print(table(["Model", *horizons, "Level", "Beats GARCH(1,1)"], lines))

        print(f"\nSearch of the most likely parameters, on {SEARCH_SIZE:,} returns\n")
        lines = []
        for (name, shocks, number), jobs in gaps.items():
            lost = np.array([job.result() for job in jobs])
            misses, model = f"{(lost > 0.1).mean():.0%}", RegimeModel(number, distribution=shocks)
            lines.append([name, model.name, misses, f"{lost.max():.1f}"])
        print(table(["Market", "Model", "Misses the highest peak", "Largest loss"], lines))


if __name__ == "__main__":
    main()
