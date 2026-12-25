"""How often does the search for the most likely parameters end on a low peak of the likelihood?

    OPENBLAS_NUM_THREADS=1 uv run experiments/volatility_forecasting/likelihood_peaks.py

Each model is estimated on invented markets in three ways: with one search, as ``fit`` does, and
from many more starts. The first tables compare the log-likelihoods, which are the only thing that
chooses an estimate. The next one compares the forecasts of the next days, whose true variance is
known. Another one compares an APARCH whose power is 1 or more with one whose power is free. The
best estimate of the three is the best one found: nothing proves that it is the best one.

The last table adds one extreme loss to each market. A GARCH(1,1) is a GJR-GARCH whose gamma is 0,
so a GJR-GARCH that is less likely than the GARCH(1,1) was not estimated well.

docs/models.md explains the results. It takes four to eight minutes on four cores and downloads
nothing.
"""

import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import pandas as pd
from unexpected_shocks import table

from volatilitylab.core import ConvergenceError, VolatilityModel
from volatilitylab.volatility import APARCHModel, EGARCHModel, GARCHModel, GJRGARCHModel, garch

FloatArray = npt.NDArray[np.float64]

SEEDS = range(40)
SIZE, LATER, BEFORE = 1000, 250, 500  # returns of the estimation, days forecast, days left out
LOSSES = (10, 15, 20, 30, 50)  # an extreme loss, divided by the standard deviation of the returns
LOW = 1.0  # an estimate is too low when its log-likelihood is further from the best one found
MODELS = (
    GARCHModel(),
    GARCHModel(distribution="t"),
    GJRGARCHModel(),
    EGARCHModel(),
    APARCHModel(),
    APARCHModel(free_power=True),
)
# Alpha, gamma and beta of a GJR-GARCH, and degrees of freedom of its Student t shocks
MARKETS = {
    "Stocks": (0.02, 0.12, 0.90, 6),
    "Losses only": (0.0, 0.22, 0.87, 5),
    "Crisis": (0.05, 0.15, 0.85, 4),
    "Currency": (0.04, 0.0, 0.95, 5),
    "Calm currency": (0.01, 0.0, 0.985, 5),
    "Slow": (0.03, 0.0, 0.965, None),
    "Constant": (0.0, 0.0, 0.0, 5),
}
_VARIANCE = [
    (0.03, 0.0, 0.96, 2.0),
    (0.03, 0.10, 0.90, 2.0),
    (0.10, 0.0, 0.50, 2.0),
    (0.01, 0.0, 0.985, 2.0),
    (0.20, 0.10, 0.60, 2.0),
    (0.005, 0.05, 0.96, 2.0),
    (0.15, 0.0, 0.84, 2.0),
    (0.02, 0.30, 0.30, 2.0),
    (0.10, 0.0, 0.10, 2.0),
]
MANY = {
    "garch": _VARIANCE,
    "egarch": [
        (0.05, 0.0, 0.98, 2.0),
        (0.15, -0.08, 0.96, 2.0),
        (0.30, 0.0, 0.80, 2.0),
        (0.10, 0.10, 0.90, 2.0),
        (0.02, -0.02, 0.995, 2.0),
        (0.40, -0.20, 0.50, 2.0),
        (0.20, 0.0, 0.30, 2.0),
        (0.10, -0.15, 0.98, 2.0),
    ],
    "aparch": [
        (0.10, 0.0, 0.50, 2.0),
        (0.05, -0.6, 0.93, 1.2),
        (0.05, 0.9, 0.94, 1.2),
        (0.05, 0.9, 0.90, 2.0),
        (0.05, 0.3, 0.94, 1.1),
        (0.02, 0.0, 0.97, 2.0),
        (0.10, 0.5, 0.85, 3.0),
        (0.03, -0.9, 0.95, 1.5),
        (0.15, 0.0, 0.70, 1.1),
        (0.05, 0.6, 0.80, 1.1),
        # Refused, and so not searched, when the power has to be 1 or more
        (0.05, 0.9, 0.94, 0.5),
        (0.05, 0.3, 0.94, 0.3),
        (0.08, 0.0, 0.90, 0.7),
    ],
}
# The points where the searches start, and how many times the best estimate is checked
WAYS = {
    "one search": (dict.fromkeys(MANY, ()), 0),
    "fit": (garch._STARTS, garch.CONFIRMATIONS),
    "many starts": (MANY, 20),
}


def draw(name: str, seed: int) -> tuple[pd.Series, FloatArray]:
    """Returns rounded to 0.01%, and the true variance of each day."""
    alpha, gamma, beta, freedom = MARKETS[name]
    rng = np.random.default_rng([seed, list(MARKETS).index(name)])
    days = BEFORE + SIZE + LATER
    if freedom is None:
        shocks = rng.standard_normal(days)
    else:
        shocks = rng.standard_t(freedom, days) * (1 - 2 / freedom) ** 0.5
    variance = np.ones(days + 1)
    for day, shock in enumerate(shocks):
        reaction = (alpha + gamma * (shock < 0)) * shock**2 + beta
        variance[day + 1] = 1 - alpha - gamma / 2 - beta + reaction * variance[day]
    values = 0.01 * variance[:-1] ** 0.5 * shocks
    dates = pd.bdate_range("2000-01-03", periods=SIZE + LATER, name="date")
    returns = pd.Series(values[BEFORE:].round(4), dates, name="return")
    return returns, 1e-4 * variance[BEFORE:-1]


def score(model: VolatilityModel, name: str, seed: int) -> FloatArray:
    """Log-likelihood, QLIKE lost against the true variance, seconds and power, for each way."""
    returns, truth = draw(name, seed)
    results = np.empty((len(WAYS), 4))
    for row, (starts, confirmations) in enumerate(WAYS.values()):
        with patch.multiple(garch, _STARTS=starts, CONFIRMATIONS=confirmations):
            begin = time.perf_counter()
            fit = model.fit(returns.iloc[:SIZE])
            seconds = time.perf_counter() - begin
        forecasts = fit.apply(returns).rolling_forecast(1, LATER + 1).iloc[:-1, 0].to_numpy()
        ratio = truth[SIZE:] / forecasts
        lost = (ratio - np.log(ratio) - 1).mean()
        power = fit.parameters.get("delta", np.nan)
        results[row] = fit.diagnostics.log_likelihood, lost, seconds, power
    return results


def after_a_crash(loss: int, name: str, seed: int) -> tuple[float, bool]:
    """How far a GJR-GARCH ends below the GARCH(1,1), and its ``local_maximum``."""
    returns = draw(name, seed)[0].iloc[:SIZE]
    day = np.random.default_rng(seed).integers(SIZE // 10, SIZE - SIZE // 10)
    returns.iloc[day] = -loss * returns.std()
    try:
        simple, richer = (model.fit(returns).diagnostics for model in (MODELS[0], MODELS[2]))
    except ConvergenceError:
        return np.nan, False
    return simple.log_likelihood - richer.log_likelihood, richer.local_maximum


def main() -> None:
    """Estimate every model on every market, and print the tables."""
    with ProcessPoolExecutor(initializer=warnings.simplefilter, initargs=("ignore",)) as pool:
        jobs = {
            model.name: [
                pool.submit(score, model, name, seed) for name in MARKETS for seed in SEEDS
            ]
            for model in MODELS
        }
        scores = {name: np.array([job.result() for job in found]) for name, found in jobs.items()}
        crashes = {
            loss: [
                pool.submit(after_a_crash, loss, name, seed) for name in MARKETS for seed in SEEDS
            ]
            for loss in LOSSES
        }
        crashed = {
            loss: np.array([job.result() for job in found]) for loss, found in crashes.items()
        }
    found, forecasts, low = [], [], np.zeros((len(MARKETS), 2), dtype=int)
    for name, values in scores.items():
        likelihoods, lost, seconds = (values[:, :, column] for column in range(3))
        below = likelihoods.max(1, keepdims=True) - likelihoods
        low += (below[:, :2] > LOW).reshape(len(MARKETS), len(SEEDS), 2).sum(1)
        cells = [f"{(below[:, way] > LOW).mean():.1%}, {below[:, way].max():.1f}" for way in (0, 1)]
        found.append([name, *cells, *[f"{one:.3f}" for one in seconds.mean(0)[:2]]])
        change = lost[:, 1] - lost[:, 0]
        error = change.std(ddof=1) / len(change) ** 0.5
        means = [f"{one:.4f}" for one in lost.mean(0)]
        forecasts.append([name, *means, f"{change.mean():+.4f} ± {error:.4f}"])
    print(f"{len(MARKETS) * len(SEEDS)} samples of {SIZE:,} returns")
    print(
        f"\nShare of the estimates more than {LOW:g} below the best one found, largest distance\n"
    )
    print(table(["Model", "One search", "`fit`", "Seconds, one search", "Seconds, `fit`"], found))
    print(f"\nNumber of these estimates by market, out of {len(MODELS) * len(SEEDS)}\n")
    lines = [[name, *map(str, row)] for name, row in zip(MARKETS, low, strict=True)]
    print(table(["Market", "One search", "`fit`"], lines))
    print("\nQLIKE lost against the true variance, one day ahead\n")
    print(table(["Model", "One search", "`fit`", "Many starts", "Change with `fit`"], forecasts))
    limited, free = (scores[APARCHModel(free_power=one).name][:, 1] for one in (False, True))
    print("\nThe power of an APARCH, with `fit`: 1 or more, compared with free\n")
    lines = []
    for market, one in [("All", slice(None))] + [
        (name, slice(first * len(SEEDS), (first + 1) * len(SEEDS)))
        for first, name in enumerate(MARKETS)
    ]:
        change = (limited - free)[one]
        error = change[:, 1].std(ddof=1) / len(change) ** 0.5
        below = f"{(free[one][:, 3] < 1).sum()} of {len(change)}"
        gap = f"{change[:, 0].mean():+.2f}, {change[:, 0].min():.1f}"
        lines.append([market, below, gap, f"{change[:, 1].mean():+.4f} ± {error:.4f}"])
    head = ["Market", "Free power below 1", "Log-likelihood, mean and lowest", "QLIKE lost"]
    print(table(head, lines))
    print("\nGJR-GARCH less likely than the GARCH(1,1), after one extreme loss\n")
    lines = []
    for loss, values in crashed.items():
        below, peak = values[:, 0], values[:, 1]
        low = below > LOW
        cells = [low.sum(), f"{np.nanmax(below):.1f}", (low & (peak > 0)).sum()]
        lines.append([str(loss), *map(str, cells), str(np.isnan(below).sum())])
    head = ["Loss, in standard deviations", "Too low", "Largest distance"]
    print(table([*head, "Too low, and `local_maximum`", "No estimate"], lines))


if __name__ == "__main__":
    main()
