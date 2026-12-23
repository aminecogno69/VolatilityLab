"""Write a demonstration page on invented markets.

python -m volatilitylab.dashboard demo.html
"""

import argparse
import warnings

import numpy as np
import pandas as pd

from volatilitylab.core import ModelWarning, VolatilityModel
from volatilitylab.dashboard.page import score_table, write_dashboard
from volatilitylab.forecasting import squared_returns, walk_forward
from volatilitylab.regimes import RegimeModel, simulate_regimes
from volatilitylab.volatility import EWMA, GARCHModel, HistoricalVolatility

HORIZONS = (1, 5, 21)
REFIT_EVERY = 250
MODELS: list[VolatilityModel] = [GARCHModel(), HistoricalVolatility(), EWMA(), RegimeModel()]
# Two regimes: calm most of the time, and volatile for about 25 days in a row.
VARIANCES = {"low": 0.5e-4, "high": 4e-4}
TRANSITIONS = [[0.99, 0.01], [0.04, 0.96]]
STEPS, NIGHT = 78, 0.3  # 5-minute returns in a session, and share of the variance at night


def two_regimes(size: int, seed: int) -> tuple[pd.Series, pd.Series]:
    """Invent a market with two regimes, and the variance that its 5-minute prices show."""
    regime = simulate_regimes(size, list(VARIANCES.values()), TRANSITIONS, seed=seed)["regime"]
    deviation = regime.map(VARIANCES).astype(float) ** 0.5
    shocks = np.random.default_rng(seed).standard_normal((size, STEPS + 1))
    session = ((1 - NIGHT) / STEPS) ** 0.5 * shocks[:, 1:]
    returns = deviation * (session.sum(axis=1) + NIGHT**0.5 * shocks[:, 0])
    measured = deviation**2 * (session**2).sum(axis=1)
    return returns.rename("return"), measured.rename("5-minute variance")


def garch(size: int, seed: int) -> pd.Series:
    """Invent a market that follows a GARCH(1,1), without any regime."""
    values, variance = [], 1e-4
    for shock in np.random.default_rng(seed).standard_normal(size):
        values.append(shock * variance**0.5)
        variance = 2e-6 + 0.08 * values[-1] ** 2 + 0.90 * variance
    return pd.Series(values, pd.bdate_range("2000-01-03", periods=size), name="return")


def calm(size: int, seed: int) -> pd.Series:
    """Invent a market whose variance never changes."""
    values = np.random.default_rng(seed).normal(0, 0.01, size)
    return pd.Series(values, pd.bdate_range("2000-01-03", periods=size), name="return")


def main() -> None:
    """Compare four models on invented markets, and write the page."""
    parser = argparse.ArgumentParser(prog="python -m volatilitylab.dashboard", description=__doc__)
    parser.add_argument("path", nargs="?", default="dashboard.html", help="file to write")
    path = parser.parse_args().path
    warnings.simplefilter("ignore", ModelWarning)

    markets = {
        "Two regimes": two_regimes(2000, seed=2)[0],
        "GARCH(1,1)": garch(2000, seed=2),
        "Constant variance": calm(2000, seed=2),
    }
    tables = []
    for name, values in markets.items():
        made = walk_forward(MODELS, values, horizon=max(HORIZONS), refit_every=REFIT_EVERY)
        table = score_table(made, horizons=HORIZONS)
        table.insert(0, "market", name)
        tables.append(table)

    returns, measured = two_regimes(3000, seed=1)
    write_dashboard(
        path,
        title="Four volatility models on an invented market",
        source="Two regimes made by simulate_regimes with seed 1. This is not market data.",
        limits=[
            "Nothing here is a result on a real market.",
            "This market has two regimes, so it favours HMM(2), which assumes them. "
            "The benchmark below also has markets without regimes.",
            "Each invented market is drawn once. Another seed gives other scores.",
        ],
        forecasts=walk_forward(MODELS, returns, horizon=max(HORIZONS), refit_every=REFIT_EVERY),
        horizons=HORIZONS,
        measures=[squared_returns(returns), measured],
        rescale=True,
        regimes=RegimeModel(),
        results=pd.concat(tables),
    )
    print(f"Page: {path}")


if __name__ == "__main__":
    main()
