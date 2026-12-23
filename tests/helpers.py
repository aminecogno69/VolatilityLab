from dataclasses import dataclass, field

import pandas as pd

from volatilitylab.core import VarianceForecast


def bars(closes: dict[str, float], **extra: list[float]) -> pd.DataFrame:
    """Flat bars: open, high, low and close are equal."""
    close = list(closes.values())
    columns = dict.fromkeys(("open", "high", "low", "close"), close)
    return pd.DataFrame({"date": list(closes), **columns, "volume": 1000.0, **extra})


def tables(page: str) -> list[pd.DataFrame]:
    """Tables of a Markdown page, as text, indexed by their first column."""
    parsed = []
    for block in page.split("\n\n"):
        if block.startswith("| "):
            lines = [
                [cell.strip() for cell in line.split("|")[1:-1]] for line in block.splitlines()
            ]
            parsed.append(pd.DataFrame(lines[2:], columns=lines[0]).set_index(lines[0][0]))
    return parsed


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


@dataclass(frozen=True)
class Fitted:
    """Fitted stub: step k is k times (mean square seen by ``fit`` + latest square)."""

    level: float
    seen: pd.Series
    calls: list

    def rolling_forecast(self, horizon: int = 1, dates: int = 1) -> pd.DataFrame:
        latest = self.level + self.seen.iloc[-dates:] ** 2
        return pd.DataFrame({step: step * latest for step in range(1, horizon + 1)})

    def forecast(self, horizon: int = 1) -> VarianceForecast:
        values = self.rolling_forecast(horizon).iloc[-1]
        return VarianceForecast("Stub", self.seen.index[-1], values)

    def apply(self, returns: pd.Series) -> "Fitted":
        self.calls.append(("apply", returns))
        return type(self)(self.level, returns, self.calls)


@dataclass(frozen=True)
class Stub:
    name: str = "Stub"
    result: type = Fitted
    calls: list = field(default_factory=list)

    def fit(self, returns: pd.Series) -> Fitted:
        self.calls.append(("fit", returns))
        return self.result(float((returns**2).mean()), returns, self.calls)

    def seen(self, kind: str) -> list[pd.Series]:
        return [returns for name, returns in self.calls if name == kind]
