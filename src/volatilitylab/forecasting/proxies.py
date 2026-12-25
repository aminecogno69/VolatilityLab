"""Variance measured after the fact, without a model."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from volatilitylab.core.errors import ModelError
from volatilitylab.core.measures import check_dates
from volatilitylab.core.timestamps import duration_text, ensure_duration
from volatilitylab.market_data.data import MarketData
from volatilitylab.market_data.intraday import IntradayData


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


def realized_variance(
    data: IntradayData, step: str | timedelta | pd.Timedelta = "5min"
) -> pd.Series:
    """Sum of the squared returns over each ``step`` of a session.

    It is far less noisy than a squared daily return, and unbiased for the session when the
    price moves continuously. A short step also adds the noise of each trade, which makes it too
    high when trades are rare. The night is left out.
    """
    squares = data.returns(step) ** 2
    variance: pd.Series = squares.groupby(level="session").sum(skipna=False)
    return variance.rename(f"realized variance ({duration_text(ensure_duration(step))})")


def rescaled(proxy: pd.Series, returns: pd.Series) -> pd.Series:
    """Multiply a proxy so that its mean equals the mean squared return.

    It removes a constant bias, as Hansen and Lunde (2005) do for intraday data. The factor
    uses every date that has both, and is part of the new name. To compare forecasts,
    ``rescale=True`` in :meth:`RollingForecasts.evaluate` only uses the dates before each forecast.
    """
    check_dates(proxy, returns.index)
    both = pd.concat([returns**2, proxy], axis=1, join="inner").dropna()
    if both.empty:
        raise ModelError(f"{proxy.name} and the returns have no date in common")
    squares, values = both.mean()
    factor = float(squares / values)
    return (proxy * factor).rename(f"{proxy.name}, multiplied by {factor:.3f}")
