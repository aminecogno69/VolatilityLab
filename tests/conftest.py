from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volatilitylab import MarketData

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="session")
def sample_path() -> Path:
    return ROOT / "datasets" / "sample" / "synthetic_daily.csv"


@pytest.fixture(scope="session")
def sample(sample_path: Path) -> MarketData:
    return MarketData.from_csv(sample_path, calendar="XNYS")


@pytest.fixture(scope="session")
def simulated() -> pd.Series:
    """Long GARCH(1,1) path with omega=2e-6, alpha=0.08, beta=0.90."""
    rng = np.random.default_rng(0)
    omega, alpha, beta = 2e-6, 0.08, 0.90
    values = np.empty(10_000)
    variance = omega / (1 - alpha - beta)
    for step in range(len(values)):
        values[step] = rng.standard_normal() * np.sqrt(variance)
        variance = omega + alpha * values[step] ** 2 + beta * variance
    return pd.Series(values, index=pd.date_range("1980-01-01", periods=len(values), freq="B"))
