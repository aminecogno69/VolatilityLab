"""The Yahoo connector, on fabricated responses: no network."""

import numpy as np
import pandas as pd
import pytest

from volatilitylab import MarketData
from volatilitylab.core import DataError
from volatilitylab.market_data import yahoo

DAYS = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]


def response(symbol: str = "X", start: str = DAYS[0]) -> pd.DataFrame:
    """Traded closes 100, 51, 52, 26: two 2-for-1 splits, seen split-adjusted."""
    close = [25.0, 25.5, 26.0, 26.0]
    return pd.DataFrame(
        {
            **dict.fromkeys(("Open", "High", "Low", "Close", "Adj Close"), close),
            "Volume": [400, 200, 200, 100],
            "Dividends": [0.0, 0.0, 0.25, 0.0],
            "Stock Splits": [0.0, 2.0, 0.0, 2.0],
        },
        index=pd.DatetimeIndex(DAYS, name="Date").tz_localize("America/New_York"),
    )


def test_traded_prices_are_rebuilt() -> None:
    frame = yahoo.undo_splits(response())
    assert list(frame["Close"]) == [100.0, 51.0, 52.0, 26.0]
    assert list(frame["Volume"]) == [100, 100, 100, 100]
    assert frame["Dividends"].iloc[2] == 0.5


def test_split_after_the_end_is_still_undone() -> None:
    result = yahoo.download("X", start=DAYS[0], end=DAYS[1], fetch=response)
    assert list(result.frame["Close"]) == [100.0, 51.0]


def test_from_yahoo_matches_the_adjusted_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(yahoo, "_fetch", response)
    data = MarketData.from_yahoo("X", start=DAYS[0], calendar="XNYS")
    expected = np.log([25.5 / 25, 26.25 / 25.5, 26 / 26])
    np.testing.assert_allclose(data.returns, expected, atol=1e-12)
    assert data.provenance.source == "yahoo"
    assert "personal use" in data.provenance.license_note
    assert yahoo.SPLIT_ASSUMPTION in data.provenance.assumptions
    assert data.quality.ok


def test_csv_and_yahoo_give_the_same_bars(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(yahoo, "_fetch", response)
    remote = MarketData.from_yahoo("X", start=DAYS[0], calendar="XNYS")
    yahoo.undo_splits(response()).reset_index().to_csv(tmp_path / "x.csv", index=False)
    local = MarketData.from_csv(tmp_path / "x.csv", calendar="XNYS")
    pd.testing.assert_frame_equal(
        remote.bars.drop(columns="ingested_at"), local.bars.drop(columns="ingested_at")
    )
    pd.testing.assert_frame_equal(remote.actions, local.actions)


def test_empty_response() -> None:
    with pytest.raises(DataError, match="no data"):
        yahoo.download("X", start=DAYS[0], fetch=lambda symbol, start: pd.DataFrame())
    with pytest.raises(DataError, match="no data"):
        yahoo.download("X", start=DAYS[0], end="2023-01-01", fetch=response)


def test_fetch_asks_for_unadjusted_prices(monkeypatch: pytest.MonkeyPatch) -> None:
    yfinance = pytest.importorskip("yfinance")
    seen = {}

    class Ticker:
        def __init__(self, symbol: str) -> None:
            seen["symbol"] = symbol

        def history(self, **options: object) -> pd.DataFrame:
            seen.update(options)
            return response()

    monkeypatch.setattr(yfinance, "Ticker", Ticker)
    yahoo.download("SPY", start=DAYS[0])
    assert seen["symbol"] == "SPY"
    assert seen["auto_adjust"] is False
    assert seen["actions"] is True
