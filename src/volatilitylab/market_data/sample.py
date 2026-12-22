"""Synthetic sample distributed with the package."""

from __future__ import annotations

from pathlib import Path

from volatilitylab.market_data.data import MarketData

SAMPLE_PATH = Path(__file__).with_name("synthetic_daily.csv")


def load_sample() -> MarketData:
    """Load ten years of daily bars simulated from a GARCH(1,1), not from a real asset."""
    return MarketData.from_csv(SAMPLE_PATH, calendar="XNYS", license_note="Apache-2.0")
