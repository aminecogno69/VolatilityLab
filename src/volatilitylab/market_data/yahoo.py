"""Yahoo Finance connector, for personal research only."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from volatilitylab.core.errors import DataError

LICENSE_NOTE = "Yahoo Finance terms: personal use only, no redistribution"
SPLIT_ASSUMPTION = (
    "Yahoo prices, dividends and volumes assumed split-adjusted, "
    "traded values rebuilt from the splits"
)

Fetch = Callable[[str, str], pd.DataFrame]


@dataclass(frozen=True, slots=True)
class Download:
    """Traded prices rebuilt from a Yahoo response."""

    frame: pd.DataFrame
    assumptions: tuple[str, ...]


def download(
    symbol: str, *, start: str, end: str | None = None, fetch: Fetch | None = None
) -> Download:
    """Download daily bars from ``start`` to ``end``, both included.

    The request always runs to the latest session: a split after ``end`` changes the
    prices Yahoo returns before it, and must be known to be undone.
    """
    history = (fetch or _fetch)(symbol, start)
    if history.empty:
        raise DataError(f"Yahoo returned no data for {symbol!r} from {start}")
    frame = undo_splits(history)
    days = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    if end is not None:
        frame = frame[days <= pd.Timestamp(end)]
        if frame.empty:
            raise DataError(f"Yahoo returned no data for {symbol!r} from {start} to {end}")
    return Download(frame.rename_axis("Date").reset_index(), (SPLIT_ASSUMPTION,))


def undo_splits(history: pd.DataFrame) -> pd.DataFrame:
    """Rebuild traded prices, dividends and volumes from split-adjusted ones."""
    frame = history.sort_index().copy()
    splits = frame["Stock Splits"].replace(0.0, 1.0).fillna(1.0)
    later_splits = splits[::-1].cumprod()[::-1] / splits
    for name in ("Open", "High", "Low", "Close", "Dividends"):
        frame[name] = frame[name] * later_splits
    frame["Volume"] = frame["Volume"] / later_splits
    return frame


def _fetch(symbol: str, start: str) -> pd.DataFrame:
    try:
        import yfinance
    except ImportError as error:
        raise ImportError("install the Yahoo extra: pip install 'volatilitylab[yahoo]'") from error
    history: pd.DataFrame = yfinance.Ticker(symbol).history(
        start=start, interval="1d", auto_adjust=False, actions=True
    )
    return history
