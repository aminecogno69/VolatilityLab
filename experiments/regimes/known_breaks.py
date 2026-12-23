"""What does the break model find on invented markets, whose breaks are known?

    uv run experiments/regimes/known_breaks.py

It prints how often four methods see a break in markets that have none, how many of the true breaks
the model finds and how precise their dates are, and how good its forecasts of the variance are.
docs/breaks.md explains the results. It takes about twenty minutes on four cores and downloads
nothing.
"""

import os
import warnings
from collections.abc import Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from itertools import product

# Each process has its own core. NumPy reads this when it is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.signal import lfilter

from volatilitylab.forecasting import walk_forward
from volatilitylab.regimes import BreakFit, BreakModel, simulate_breaks, simulate_regimes
from volatilitylab.volatility import GARCHModel

FloatArray = npt.NDArray[np.float64]

UNIT = 1e-4  # variance of the first period: 1% a day
FREEDOM = 5  # of the extreme shocks, which follow a Student t distribution
SIZES = (1000, 2500)
# Weights of the last shock and of the last variance, then degrees of freedom of the shocks.
GARCHS: dict[str, tuple[float, float, float | None]] = {
    "Constant": (0.0, 0.0, None),
    "Constant, extreme shocks": (0.0, 0.0, FREEDOM),
    "GARCH(1,1)": (0.08, 0.90, None),
    "GARCH(1,1), extreme shocks": (0.08, 0.90, FREEDOM),
    "GARCH(1,1), slower": (0.05, 0.945, None),
}
# The logarithm of the variance is the sum of three parts. Each one has this standard deviation, and
# loses half of its value in this number of days.
SPREAD, HALF_LIVES = 0.5, (5, 25, 250)
SLOW = "Slow moves"
MARKETS = (*GARCHS, "2 regimes", SLOW)
SEEDS = range(200)
# Volatility of each period, over the one of the first, and where the breaks are in the sample.
BREAKS: dict[str, tuple[Sequence[float], Sequence[float]]] = {
    "1.5 times, halfway": ([1, 1.5], [0.5]),
    "2 times, halfway": ([1, 2], [0.5]),
    "3 times, halfway": ([1, 3], [0.5]),
    "2 times, since the last fifth": ([1, 2], [0.8]),
    "2 times, for one fifth": ([1, 2, 1], [0.4, 0.6]),
    "3 times, for one fifth": ([1, 3, 1], [0.4, 0.6]),
}
BREAK_SIZE = 2500
TRAIN_SIZE, FORECASTS, REFIT_EVERY, HORIZONS = 1000, 500, 42, (1, 21, 63)
# Volatility of each period, and the day of the break. The forecasts start on day 1,000.
FORECAST_MARKETS: dict[str, tuple[Sequence[float], Sequence[int]]] = {
    "No break": ([1], []),
    "Doubled before": ([1, 2], [750]),
    "Halved before": ([1, 0.5], [750]),
    "Doubles after": ([1, 2], [1100]),
}
FORECAST_SEEDS = range(100)
EVERY, LAST = "every return", "last 1,000"
ENOUGH, SURE = 5, "Gain above 5"  # of the BIC
ALPHA, BETA = 0.08, 0.90  # of the markets with breaks


def sums(squares: FloatArray) -> float:
    """Largest gap between the cumulative sum of the squares and a straight line."""
    size = len(squares)
    return float(np.abs(np.cumsum(squares - squares.mean())).max() / size**0.5)


def inclan_tiao(squares: FloatArray) -> bool:
    """Test of Inclán and Tiao (1994), made for independent normal returns."""
    return sums(squares) / (2**0.5 * squares.mean()) > 1.358


def sanso(squares: FloatArray) -> bool:
    """Test of Sansó, Aragó and Carrion (2004), adjusted for the clusters of volatility.

    The long-run variance has a Bartlett kernel, with the lags of Newey and West (1994).
    """
    size, gaps = len(squares), squares - squares.mean()

    def covariance(lag: int) -> float:
        return float((gaps[lag:] * gaps[: size - lag]).sum() / size)

    first = [covariance(lag) for lag in range(int(4 * (size / 100) ** (2 / 9)) + 1)]
    slope = 2 * sum(lag * one for lag, one in enumerate(first))
    ratio = slope / (2 * sum(first) - first[0])
    lags = min(int(1.1447 * (ratio**2 * size) ** (1 / 3)), size // 4)
    others = sum((1 - lag / (lags + 1)) * covariance(lag) for lag in range(1, lags + 1))
    return sums(squares) / (first[0] + 2 * others) ** 0.5 > 1.358


def shao_zhang(squares: FloatArray) -> bool:
    """Test of Shao and Zhang (2010), which needs no long-run variance."""
    size, day = len(squares), np.arange(1, len(squares))
    gaps = squares - squares.mean()

    def spread(values: FloatArray) -> FloatArray:
        """Sum of the squared gaps between the cumulative sum up to each day and its own line."""
        walk, one = np.cumsum(values), np.arange(1.0, size + 1)
        end = walk / one
        spreads = np.cumsum(walk**2) - 2 * end * np.cumsum(one * walk)
        spreads += end**2 * np.cumsum(one**2)
        return spreads[:-1]

    bridge = np.cumsum(gaps)[:-1]
    noise = (spread(gaps) + spread(gaps[::-1])[::-1]) / size
    edge = size // 50
    return bool((bridge**2 / noise)[edge - 1 : len(day) - edge + 1].max() > 40.1)


TESTS = {
    "Inclán and Tiao": inclan_tiao,
    "Sansó and others": sanso,
    "Shao and Zhang": shao_zhang,
}


def draw(name: str, size: int, seed: int) -> pd.Series:
    """Returns of a market without any break."""
    if name == "2 regimes":
        moves = [[0.99, 0.01], [0.04, 0.96]]
        return simulate_regimes(size, [UNIT, 4 * UNIT], moves, seed=seed)["return"]
    if name in GARCHS:
        alpha, beta, nu = GARCHS[name]
        return simulate_breaks(size, [UNIT], alpha=alpha, beta=beta, nu=nu, seed=seed)["return"]
    return slow(size, seed)[0]


def slow(size: int, seed: int) -> tuple[pd.Series, FloatArray]:
    """Returns whose variance only moves slowly, and the three parts of its logarithm."""
    generator, parts = np.random.default_rng(seed), []
    for days in HALF_LIVES:
        keep = 0.5 ** (1 / days)
        news = SPREAD * generator.standard_normal(size)
        news[1:] *= (1 - keep**2) ** 0.5
        parts.append(lfilter([1.0], [1.0, -keep], news))
    returns = (UNIT * np.exp(sum(parts))) ** 0.5 * generator.standard_normal(size)
    return pd.Series(returns, pd.bdate_range("2000-01-03", periods=size)), np.array(parts)


def alarms(name: str, size: int, seed: int) -> dict[str, bool]:
    """Methods that see a break in a market without any break."""
    returns = draw(name, size, seed)
    squares = ((returns - returns.mean()) ** 2).to_numpy()
    seen = {test: bool(sees(squares)) for test, sees in TESTS.items()}
    fit = BreakModel().fit(returns)
    return {**seen, "BreakModel": not fit.breaks.empty, SURE: gain(fit) > ENOUGH}


def gain(fit: BreakFit) -> float:
    """How much the breaks improve the BIC, all together."""
    return fit.diagnostics.bic_without_breaks - fit.diagnostics.bic


def find(name: str, seed: int) -> dict[str, float]:
    """Compare the true breaks with those the model finds."""
    ratios, shares = BREAKS[name]
    true = [round(share * BREAK_SIZE) for share in shares]
    variances = [UNIT * ratio**2 for ratio in ratios]
    returns = simulate_breaks(
        BREAK_SIZE, variances, true, alpha=ALPHA, beta=BETA, nu=FREEDOM, seed=seed
    )["return"]
    fit = BreakModel().fit(returns)
    extra = len(fit.breaks) - len(true)
    result = {
        "none": float(fit.breaks.empty),
        "right": float(extra == 0),
        "extra": float(extra > 0),
        "sure": float(gain(fit) > ENOUGH),
    }
    if extra == 0:
        dates, earliest, latest = (
            returns.index.get_indexer(fit.breaks[column])
            for column in ("date", "earliest", "latest")
        )
        result["error"] = float(np.abs(dates - true).mean())
        result["inside"] = float(((earliest <= true) & (true <= latest)).mean())
        result["width"] = float((latest - earliest).mean())
    return result


def known(name: str, seed: int) -> tuple[pd.Series, dict[int, FloatArray]]:
    """Returns of a market, and the best possible forecast on each date but the last."""
    size = TRAIN_SIZE + FORECASTS
    if name == SLOW:
        returns, parts = slow(size, seed)
        keep = 0.5 ** (np.arange(1, max(HORIZONS) + 1) / np.array(HALF_LIVES)[:, None])
        # The logarithm of each later variance is normal, with this mean and this variance.
        mean, spread = parts.T[:-1] @ keep, SPREAD**2 * (1 - keep**2).sum(axis=0)
        days = UNIT * np.exp(mean + spread / 2)
        return returns, {horizon: days[:, :horizon].mean(axis=1) for horizon in HORIZONS}
    ratios, true = FORECAST_MARKETS[name]
    variances = [UNIT * ratio**2 for ratio in ratios]
    market = simulate_breaks(size, variances, true, alpha=ALPHA, beta=BETA, nu=FREEDOM, seed=seed)
    # Nobody knows a break before it comes: the level is the one of the last return.
    level = market["level"].to_numpy()[:-1]
    ahead = (market["variance"] / market["level"]).to_numpy()[1:]
    best = {}
    for horizon in HORIZONS:
        remains = np.mean([(ALPHA + BETA) ** step for step in range(horizon)])
        best[horizon] = level * (1 + remains * (ahead - 1))
    return market["return"], best


def score(name: str, seed: int) -> pd.Series:
    """QLIKE lost against the best possible forecast, by model, window and horizon."""
    returns, best = known(name, seed)
    garch = [GARCHModel(), GARCHModel(distribution="t")]
    made = {}
    for window, models in ((LAST, garch), (EVERY, [*garch, BreakModel()])):
        variance = walk_forward(
            models,
            returns,
            horizon=max(HORIZONS),
            train_size=TRAIN_SIZE,
            refit_every=REFIT_EVERY,
            expanding=window == EVERY,
        ).variance
        made |= {(model.name, window): variance[model.name] for model in models}
    lost = {}
    for key, forecasts in made.items():
        for horizon, truth in best.items():
            forecast = forecasts.iloc[:FORECASTS, :horizon].mean(axis=1).to_numpy()
            ratio = truth[TRAIN_SIZE - 1 :][: len(forecast)] / forecast
            lost[(*key, horizon)] = float((ratio - np.log(ratio) - 1).mean())
    return pd.Series(lost)


def table(head: list[str], lines: list[list[str]]) -> str:
    """Write a Markdown table."""
    widths = [max(map(len, column)) for column in zip(head, *lines, strict=True)]
    lines = [head, ["-" * width for width in widths], *lines]
    return "\n".join(
        f"| {' | '.join(cell.ljust(width) for cell, width in zip(line, widths, strict=True))} |"
        for line in lines
    )


def print_alarms(pool: Executor) -> None:
    """How often each method sees a break that does not exist."""
    print("Markets without any break where each method sees one\n")
    seen = {
        (name, size): pool.map(alarms, [name] * len(SEEDS), [size] * len(SEEDS), SEEDS)
        for name, size in product(MARKETS, SIZES)
    }
    lines = []
    for (name, size), results in seen.items():
        share = pd.DataFrame(list(results)).mean()
        lines.append([name, f"{size:,}", *(f"{x:.0%}" for x in share)])
    print(table(["Market", "Returns", *TESTS, "BreakModel", SURE], lines))


def print_found(pool: Executor) -> None:
    """How many of the true breaks are found, and how precise their dates are."""
    print(f"\nBreaks found in {BREAK_SIZE:,} returns\n")
    found = {name: pool.map(find, [name] * len(SEEDS), SEEDS) for name in BREAKS}
    lines = []
    for name, results in found.items():
        each = pd.DataFrame(list(results))
        lines.append(
            [
                name,
                *(f"{each[kind].mean():.0%}" for kind in ("none", "right", "extra", "sure")),
                f"{each['error'].median():.0f} days",
                f"{each['inside'].mean():.0%}",
                f"{each['width'].median():.0f} days",
            ]
        )
    head = ["Volatility", "No break", "Right number", "Too many", SURE]
    print(table([*head, "Date off by", "Inside", "Width"], lines))


def print_scores(pool: Executor) -> None:
    """How good the forecasts are, with breaks and then without any."""
    results = {
        name: pool.map(score, [name] * len(FORECAST_SEEDS), FORECAST_SEEDS)
        for name in (*FORECAST_MARKETS, SLOW)
    }
    lost = pd.concat(
        {name: pd.concat(list(each), axis=1) for name, each in results.items()}, axis=1
    )
    head, rows = ["Model", "Estimated on"], list(dict.fromkeys(key[:2] for key in lost.index))
    days = {horizon: f"{horizon} day{'s' * (horizon > 1)}" for horizon in HORIZONS}

    def cell(row: tuple[str, str], horizon: int, name: str) -> str:
        each = lost.loc[(*row, horizon), name]
        return f"{each.mean():.4f} ± {each.sem():.4f}"

    for horizon, ahead in days.items():
        print(f"\nQLIKE lost against the best possible forecast, {ahead} ahead\n")
        lines = [[*row, *(cell(row, horizon, name) for name in FORECAST_MARKETS)] for row in rows]
        print(table([*head, *FORECAST_MARKETS], lines))
    print(f"\nQLIKE lost against the best possible forecast, {SLOW.lower()}\n")
    lines = [[*row, *(cell(row, horizon, SLOW) for horizon in HORIZONS)] for row in rows]
    print(table([*head, *days.values()], lines))

    last = HORIZONS[-1]
    print(f"\nMarkets where BreakModel loses less, {days[last]} ahead\n")
    wins = [
        (lost.loc[(*rows[-1], last)] < lost.loc[(*row, last)]).groupby(level=0, sort=False).sum()
        for row in rows[:-1]
    ]
    lines = [[*row, *map(str, won)] for row, won in zip(rows[:-1], wins, strict=True)]
    print(table([*head, *results], lines))


def main() -> None:
    """Simulate every setting, and print the tables."""
    with ProcessPoolExecutor(initializer=warnings.simplefilter, initargs=("ignore",)) as pool:
        print_alarms(pool)
        print_found(pool)
        print_scores(pool)


if __name__ == "__main__":
    main()
