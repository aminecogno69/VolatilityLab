"""Variance measured after the fact, without a model."""

from __future__ import annotations

import numpy as np
import pandas as pd

from volatilitylab.market_data.data import MarketData


def squared_returns(returns: pd.Series) -> pd.Series:
    """Square of each return. Unbiased when the mean return is negligible, but very noisy."""
    return (returns**2).rename("squared return")


def range_variance(data: MarketData) -> pd.Series:
    """Squared overnight return plus the Parkinson variance of the session.

    It is much less noisy than a squared return, and unbiased for a price that moves
    continuously without drift. Rare trades hide the true high and low, which makes it
    too low.
    """
    returns = data.returns
    bars = data.bars.loc[returns.index]
    overnight = returns - np.log(bars["close"] / bars["open"])
    session = np.log(bars["high"] / bars["low"]) ** 2 / (4 * np.log(2))
    variance: pd.Series = overnight**2 + session
    return variance.rename("squared overnight return plus Parkinson range")
