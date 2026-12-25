"""How long do the gaps between two forecasts of bitcoin last? A calculation without VolatilityLab.

    uv run python experiments/volatility_forecasting/bitcoin_memory.py bitcoin-benchmark/downloads

It checks the figures on bitcoin of ``intraday_protocol.md``. It starts from the minutes that
``bitcoin_benchmark.py`` downloads, and has its own variance, models and autocorrelation. It reads
no loss. The first window is the one of the study, the last 1,000 days. The second one, every past
day, gave the wrong figures of the version of 2026-12-24.
"""

import sys
from functools import cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

Array = npt.NDArray[np.float64]
FILES = ("btcusd_bitstamp_1min_2012-2025.csv.gz", "btcusd_bitstamp_1min_latest.csv")
FIRST, AFTER = "2018-01-01", "2026-12-01"
WINDOW, REFIT_EVERY, HORIZONS = 1000, 21, (1, 5, 21)
# Alpha and beta where the searches of a GARCH(1,1) start. Its likelihood can have several peaks.
STARTS = tuple(
    (a, b) for a in (0.01, 0.03, 0.10, 0.20) for b in (0.50, 0.70, 0.80, 0.90, 0.96, 0.985)
)


def days(folder: Path) -> tuple[Array, Array]:
    """Return of each day, and sum of its squared 5-minute returns."""
    minutes = pd.concat([pd.read_csv(folder / name) for name in FILES])
    minutes = minutes.drop_duplicates("timestamp").sort_values("timestamp")
    start, end = (int(pd.Timestamp(day, tz="UTC").timestamp()) for day in (FIRST, AFTER))
    minutes = minutes[(minutes["timestamp"] >= start - 60) & (minutes["timestamp"] < end)]
    if (np.diff(minutes["timestamp"]) != 60).any():
        raise ValueError("a minute is missing")
    first, last = (np.log(minutes[name].to_numpy(dtype=float)) for name in ("open", "close"))
    opens, closes = first[1:].reshape(-1, 1440), last[1:].reshape(-1, 1440)
    steps = np.diff(np.hstack([opens[:, :1], closes[:, 4::5]]), axis=1)
    return np.diff(np.r_[last[0], closes[:, -1]]), (steps**2).sum(axis=1)


def har(returns: Array, measure: Array, start: int, end: int, now: int) -> Array:
    """Forecasts made after the day ``now``, by a regression on the days from start to end."""
    level, mean = (returns[start:end] ** 2).mean(), measure[start:end].mean()
    known = measure[start:end] / mean
    sums = np.r_[0.0, known.cumsum()]
    places = np.arange(22, len(known))
    rows = [np.ones(len(places)), *((sums[places] - sums[places - k]) / k for k in (1, 5, 22))]
    design = np.column_stack(rows)
    weights: Array = np.linalg.solve(design.T @ design, design.T @ known[22:])
    past = list(measure[now - 21 : now + 1] / mean)
    for _ in range(max(HORIZONS)):
        value = weights @ [1.0, past[-1], np.mean(past[-5:]), np.mean(past[-22:])]
        past.append(max(value, known.min()))
    forecasts: Array = level * np.array(past[22:], dtype=float)
    return forecasts


def variances(weights: Array, shocks: Array) -> Array:
    """Variance of each day of a GARCH(1,1), for returns with a variance of 1."""
    omega, alpha, beta = weights[:3]
    news = np.r_[1.0, omega + alpha * shocks[:-1] ** 2]
    return np.asarray(lfilter([1.0], [1.0, -beta], news), dtype=float)


def most_likely(values: Array) -> Array:
    """Weights and mean of a GARCH(1,1), the best of several searches."""

    def cost(weights: Array) -> float:
        shocks = values - weights[3]
        variance = variances(weights, shocks)
        if not variance.min() > 0:
            return 1e10
        return float((np.log(variance) + shocks**2 / variance).sum() / 2)

    found = [
        minimize(
            cost,
            [max(1 - alpha - beta, 0.01), alpha, beta, 0.0],
            method="SLSQP",
            bounds=[(1e-8, 10), (0, 1), (0, 1), (-1, 1)],
            constraints={"type": "ineq", "fun": lambda weights: 1 - weights[1] - weights[2]},
            options={"maxiter": 500, "ftol": 1e-9},
        )
        for alpha, beta in STARTS
        if alpha + beta < 1
    ]
    return np.asarray(min(found, key=lambda one: float(one.fun)).x, dtype=float)


def autocorrelation(values: Array, lag: int) -> float:
    """Autocorrelation around the mean of the whole sample."""
    centred = values - values.mean()
    return float((centred[lag:] * centred[:-lag]).sum() / (centred**2).sum())


def main() -> None:
    """Print the figures of both windows."""
    returns, realized = days(Path(sys.argv[1]))
    squares = np.maximum(returns**2, 1e-12)

    @cache
    def weights(start: int, end: int) -> tuple[Array, float, float]:
        mean, size = float(returns[start:end].mean()), float(returns[start:end].std())
        return most_likely((returns[start:end] - mean) / size), mean, size

    def garch(start: int, end: int, now: int) -> Array:
        chosen, mean, size = weights(start, end)
        shocks = (returns[start : now + 1] - mean) / size - chosen[3]
        omega, alpha, beta = chosen[:3]
        path = [float(omega + alpha * shocks[-1] ** 2 + beta * variances(chosen, shocks)[-1])]
        while len(path) < max(HORIZONS):
            path.append(omega + (alpha + beta) * path[-1])
        forecasts: Array = size**2 * np.array(path, dtype=float)
        return forecasts

    for name, rolling in ((f"the last {WINDOW:,} days", True), ("every past day", False)):
        intraday, daily, usual = [], [], []
        for now in range(WINDOW - 1, len(returns)):
            end = now + 1 - (now + 1 - WINDOW) % REFIT_EVERY
            start = end - WINDOW if rolling else 0
            intraday.append(har(returns, realized, start, end, now))
            daily.append(har(returns, squares, start, end, now))
            usual.append(garch(start, end, now))
        lag = len(intraday) // 20
        print(f"\nEstimated on {name}, {len(intraday):,} forecasts")
        for horizon in HORIZONS:
            logs = [np.log(np.array(one)[:, :horizon].mean(axis=1)) for one in (daily, usual)]
            ours = np.log(np.array(intraday)[:, :horizon].mean(axis=1))
            against_har, against_garch = (ours - one for one in logs)
            print(
                f"{horizon:2} days ahead, lag {lag}: {autocorrelation(against_har, lag):.3f} "
                f"against the daily HAR, {autocorrelation(against_garch, lag):.3f} against "
                f"GARCH(1,1). Lag 126, daily HAR: {autocorrelation(against_har, 126):.3f}"
            )


if __name__ == "__main__":
    main()
