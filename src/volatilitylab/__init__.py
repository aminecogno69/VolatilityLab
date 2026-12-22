"""VolatilityLab: reproducible volatility research in Python."""

from importlib.metadata import version

from volatilitylab.market_data import MarketData

__version__ = version("volatilitylab")

__all__ = ["MarketData", "__version__"]
