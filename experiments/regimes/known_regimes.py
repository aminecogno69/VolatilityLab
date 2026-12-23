"""What does the regime model find on invented markets, whose regimes are known?

    uv run experiments/regimes/known_regimes.py

It prints how often the model names the right regime, how fast it notices a volatile one, how many
regimes the BIC chooses, how good the forecasts of the variance are, and how often the search misses
the most likely parameters. docs/regimes.md explains the results. It takes about five minutes on
four cores and downloads nothing.
"""

import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import numpy.typing as npt
import pandas as pd

from volatilitylab.core import ModelWarning
from volatilitylab.forecasting import walk_forward
from volatilitylab.regimes import RegimeModel, markov, simulate_regimes
from volatilitylab.regimes.chain import Parameters, run_filter
from volatilitylab.volatility import EWMA, GARCHModel, HistoricalVolatility

FloatArray = npt.NDArray[np.float64]

SEEDS = range(40)
UNIT = 1e-4  # variance of the calm regime: 1% a day
# The calm regime lasts 100 days on average, and the volatile one 25.
MOVES = [[0.99, 0.01], [0.04, 0.96]]
RATIO, RATIOS = 2.5, (1.5, 2.0, 3.0)  # volatility of the volatile regime, over the calm one
SIZES, LATER = (1000, 4000), 1000  # returns of the estimation, and returns that come after it
# Volatility doubles from one regime to the next, and only moves by one regime a day.
THREE = [1, 4, 16], [[0.99, 0.01, 0.0], [0.01, 0.98, 0.01], [0.0, 0.05, 0.95]]
ALPHA, BETA = 0.08, 0.90
FREEDOM = 5  # of the extreme shocks, which follow a Student t distribution
MARKETS = ("Constant", "2 regimes", "2 regimes, extreme shocks", "3 regimes", "GARCH(1,1)")
SIZE = 2000  # to choose the number of regimes
TRAIN_SIZE, FORECASTS, REFIT_EVERY, HORIZONS = 1000, 500, 125, (1, 5, 21)
FORECAST_MARKETS = ("2 regimes", "3 regimes", "GARCH(1,1)")
MODELS = [
    HistoricalVolatility(TRAIN_SIZE),
    EWMA(),
    GARCHModel(),
    RegimeModel(2),
    RegimeModel(3),
]
SEARCH_MARKETS = ("2 regimes", "3 regimes")
SEARCH_SIZE, OTHER_STARTS, CLIMBS = 1000, 40, 15


def hidden(name: str) -> tuple[FloatArray, FloatArray]:
    """Variances and transitions of a market with regimes."""
    levels, moves = THREE if name == "3 regimes" else ([1, RATIO**2], MOVES)
    return np.array(levels) * UNIT, np.array(moves)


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
    if name == "Constant":
        shocks = np.random.default_rng(seed).standard_normal(size)
        return pd.Series(UNIT**0.5 * shocks, pd.bdate_range("2000-01-03", periods=size))
    variances, moves = hidden(name)
    market = simulate_regimes(size, variances, moves, seed=seed)
    if name != "2 regimes, extreme shocks":
        return market["return"]
    shocks = np.random.default_rng([seed, FREEDOM]).standard_t(FREEDOM, size)
    level = np.where(market["regime"] == "high", variances[1], variances[0])
    return pd.Series(np.sqrt(level * (1 - 2 / FREEDOM)) * shocks, market.index)


def find(ratio: float, size: int, seed: int) -> dict[str, float]:
    """Compare the true regimes with those the model finds, after the returns of the estimation."""
    variances = np.array([1, ratio**2]) * UNIT
    market = simulate_regimes(size + LATER, variances, MOVES, seed=seed)
    returns, high = market["return"], market["regime"].to_numpy()[size:] == "high"
    fit = RegimeModel().fit(returns.iloc[:size]).apply(returns)
    known = Parameters(np.zeros(1), variances[None], np.array(MOVES)[None])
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
    }


def choose(name: str, seed: int) -> int:
    """Number of regimes with the lowest BIC, from 1 to 4."""
    returns = draw(name, SIZE, seed)
    results = [RegimeModel(number).fit(returns).diagnostics for number in (2, 3, 4)]
    return 1 + int(np.argmin([results[0].constant_bic, *(result.bic for result in results)]))


def score(name: str, seed: int) -> pd.DataFrame:
    """QLIKE that each model loses against the best possible forecast, at each horizon."""
    size = TRAIN_SIZE + FORECASTS
    if name == "GARCH(1,1)":
        returns, variance = garch(size, seed)

        def ahead(step: int) -> FloatArray:
            return UNIT + (ALPHA + BETA) ** (step - 1) * (variance - UNIT)
    else:
        returns, (variances, moves) = draw(name, size, seed), hidden(name)
        known = Parameters(np.zeros(1), variances[None], moves[None])
        now = run_filter(returns.to_numpy(), known).now[:, 0]

        def ahead(step: int) -> FloatArray:
            found: FloatArray = now @ np.linalg.matrix_power(moves, step) @ variances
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
    return pd.DataFrame(losses)


def missed(name: str, number: int, seed: int) -> float:
    """Log-likelihood that the search loses against many other starts."""
    values = draw(name, SEARCH_SIZE, seed).to_numpy()
    values = (values - values.mean()) / values.std()
    rng, shape = np.random.default_rng(seed), (OTHER_STARTS, number)
    moves = rng.dirichlet(np.ones(number), shape) + rng.choice([1, 10, 50], shape)[
        ..., None
    ] * np.eye(number)
    others = Parameters(
        np.zeros(OTHER_STARTS),
        np.sort(np.exp(rng.normal(0, 1.5, shape))),
        moves / moves.sum(-1, keepdims=True),
    )
    given = Parameters(*map(np.concatenate, zip(markov._starts(number), others, strict=True)))
    for _ in range(2 * markov.FIRST_STEPS):
        given = markov._better(values, given, free=True)
    order = np.argsort(-run_filter(values, given).log_likelihood)[:CLIMBS]
    peaks = [
        markov._climb(values, Parameters(*(part[[start]] for part in given)), free=True)
        for start in order
    ]
    best = max(peak.log_likelihood for peak in peaks if markov._flaw(peak) is None)
    found = markov._search(values, number, free=True)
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
    settings = list(product(RATIOS, SIZES))
    with ProcessPoolExecutor(initializer=warnings.simplefilter, initargs=("ignore",)) as pool:
        found = {
            setting: pool.map(find, *zip(*((*setting, seed) for seed in SEEDS), strict=True))
            for setting in settings
        }
        chosen = {name: pool.map(choose, [name] * len(SEEDS), SEEDS) for name in MARKETS}
        scores = {name: pool.map(score, [name] * len(SEEDS), SEEDS) for name in FORECAST_MARKETS}
        gaps = {
            (name, number): pool.map(missed, [name] * len(SEEDS), [number] * len(SEEDS), SEEDS)
            for name in SEARCH_MARKETS
            for number in (2, 3, 4)
        }

        head = ["Volatility", "Returns", "Filtered", "Smoothed", "True parameters", "Always low"]
        lines = []
        for (ratio, size), results in found.items():
            mean = pd.DataFrame(list(results)).mean()
            shares = [f"{mean[name.lower()]:.0%}" for name in head[2:]]
            wait = [f"{mean['noticed']:.0%}", f"{mean['wait']:.1f} days"]
            lines.append([f"{ratio:g} times", f"{size:,}", *shares, *wait])
        print("Share of the days with the right regime, and volatile spells that are noticed\n")
        print(table([*head, "Noticed", "After"], lines))

        print(f"\nNumber of regimes with the lowest BIC, on {SIZE:,} returns\n")
        lines = []
        for name, numbers in chosen.items():
            share = pd.Series(list(numbers)).value_counts(normalize=True)
            lines.append([name, *(f"{share.get(number, 0):.0%}" for number in range(1, 5))])
        print(table(["Market", "1", "2", "3", "4"], lines))

        garch_row = MODELS.index(GARCHModel())
        head = [*(f"{days} day{'s' * (days > 1)}" for days in HORIZONS), "Beats GARCH(1,1)"]
        for name, results in scores.items():
            lost = np.array([result.to_numpy() for result in results])
            mean, error = lost.mean(0), lost.std(0, ddof=1) / len(lost) ** 0.5
            lines = []
            for row, model in enumerate(MODELS):
                wins = (lost[:, row, 0] < lost[:, garch_row, 0]).sum()
                cells = [f"{x:.4f} ± {y:.4f}" for x, y in zip(mean[row], error[row], strict=True)]
                lines.append([model.name, *cells, "" if row == garch_row else str(wins)])
            print(f"\nQLIKE lost against the best possible forecast. Market: {name}\n")
            print(table(["Model", *head], lines))

        print(f"\nSearch of the most likely parameters, on {SEARCH_SIZE:,} returns\n")
        lines = []
        for (name, number), results in gaps.items():
            lost = np.array(list(results))
            misses = f"{(lost > 0.1).mean():.0%}"
            lines.append([name, f"HMM({number})", misses, f"{lost.max():.1f}"])
        print(table(["Market", "Model", "Misses the highest peak", "Largest loss"], lines))


if __name__ == "__main__":
    main()
