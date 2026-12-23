"""Write a demonstration page on invented markets.

python -m volatilitylab.dashboard demo.html
"""

import argparse
import warnings

import numpy as np
import pandas as pd

from volatilitylab.core import ModelWarning, VolatilityModel
from volatilitylab.dashboard.page import score_table, write_dashboard
from volatilitylab.forecasting import walk_forward
from volatilitylab.regimes import RegimeModel, simulate_regimes
from volatilitylab.volatility import EWMA, GARCHModel, HistoricalVolatility

HORIZONS = (1, 5, 21)
REFIT_EVERY = 250
MODELS: list[VolatilityModel] = [GARCHModel(), HistoricalVolatility(), EWMA(), RegimeModel()]


def two_regimes(size: int, seed: int) -> pd.Series:
    """Invent a market that is calm most of the time, and volatile for about 25 days in a row."""
    variances, transitions = [0.5e-4, 4e-4], [[0.99, 0.01], [0.04, 0.96]]
    return simulate_regimes(size, variances, transitions, seed=seed)["return"]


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
        "Two regimes": two_regimes(2000, seed=2),
        "GARCH(1,1)": garch(2000, seed=2),
        "Constant variance": calm(2000, seed=2),
    }
    tables = []
    for name, values in markets.items():
        made = walk_forward(MODELS, values, horizon=max(HORIZONS), refit_every=REFIT_EVERY)
        table = score_table(made, horizons=HORIZONS)
        table.insert(0, "market", name)
        tables.append(table)

    write_dashboard(
        path,
        title="Four volatility models on an invented market",
        source="Returns made by simulate_regimes with seed 1. They are not market data.",
        limits=[
            "Nothing here is a result on a real market.",
            "This market has two regimes, so it favours HMM(2), which assumes them. "
            "The benchmark below also has markets without regimes.",
            "Each invented market is drawn once. Another seed gives other scores.",
        ],
        forecasts=walk_forward(
            MODELS, two_regimes(3000, seed=1), horizon=max(HORIZONS), refit_every=REFIT_EVERY
        ),
        horizons=HORIZONS,
        regimes=RegimeModel(),
        results=pd.concat(tables),
    )
    print(f"Page: {path}")


if __name__ == "__main__":
    main()
