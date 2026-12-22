"""VolatilityLab: reproducible volatility research in Python."""

from importlib.metadata import version

from volatilitylab.market_data import IntradayData, MarketData

__version__ = version("volatilitylab")

__all__ = ["IntradayData", "MarketData", "__version__"]
