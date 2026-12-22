import pandas as pd


def bars(closes: dict[str, float], **extra: list[float]) -> pd.DataFrame:
    """Flat bars: open, high, low and close are equal."""
    close = list(closes.values())
    columns = dict.fromkeys(("open", "high", "low", "close"), close)
    return pd.DataFrame({"date": list(closes), **columns, "volume": 1000.0, **extra})


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")
