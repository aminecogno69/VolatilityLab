import numpy as np
import pandas as pd
import pytest

from volatilitylab import MarketData
from volatilitylab.market_data import load_sample


@pytest.fixture(scope="session")
def sample() -> MarketData:
    return load_sample()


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


@pytest.fixture(scope="session")
def asymmetric() -> pd.Series:
    """Long GJR-GARCH path with omega=2e-6, alpha=0.03, gamma=0.10, beta=0.90."""
    rng = np.random.default_rng(1)
    omega, alpha, gamma, beta = 2e-6, 0.03, 0.10, 0.90
    values = np.empty(10_000)
    variance = omega / (1 - alpha - gamma / 2 - beta)
    for step in range(len(values)):
        values[step] = rng.standard_normal() * np.sqrt(variance)
        reaction = alpha + gamma * (values[step] < 0)
        variance = omega + reaction * values[step] ** 2 + beta * variance
    return pd.Series(values, index=pd.date_range("1980-01-01", periods=len(values), freq="B"))
