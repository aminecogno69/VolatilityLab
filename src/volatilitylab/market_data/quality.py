"""Data quality checks. They report problems and never change the data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from volatilitylab.core.calendars import TradingCalendar

PRICES = ["open", "high", "low", "close"]
SAMPLE_SIZE = 5
EXTREME_RETURN = 0.10
EXTREME_SCORE = 12.0


@dataclass(frozen=True, slots=True)
class QualityIssue:
    """One kind of problem, with the first sessions concerned."""

    code: str
    message: str
    count: int
    sessions: tuple[str, ...]

    def __str__(self) -> str:
        more = ", ..." if self.count > len(self.sessions) else ""
        return f"{self.code}: {self.message} ({self.count}: {', '.join(self.sessions)}{more})"


@dataclass(frozen=True, slots=True)
class QualityReport:
    """Every issue found in a dataset."""

    rows: int
    issues: tuple[QualityIssue, ...] = ()

    @property
    def ok(self) -> bool:
        """True when nothing was found."""
        return not self.issues

    @property
    def codes(self) -> tuple[str, ...]:
        """Codes of the issues found."""
        return tuple(issue.code for issue in self.issues)

    def __str__(self) -> str:
        if self.ok:
            return f"{self.rows} rows, no issue found"
        return "\n".join([f"{self.rows} rows", *(f"- {issue}" for issue in self.issues)])


def issue(code: str, message: str, sessions: pd.Index) -> QualityIssue:
    """Build an issue from the sessions concerned."""
    days = pd.DatetimeIndex(sessions)
    sample = tuple(day.strftime("%Y-%m-%d") for day in days[:SAMPLE_SIZE])
    return QualityIssue(code, message, len(days), sample)


def check_bars(
    bars: pd.DataFrame, returns: pd.Series, calendar: TradingCalendar
) -> tuple[QualityIssue, ...]:
    """Check daily bars indexed by session.

    ``returns`` are the total returns of the same sessions, so a recorded split is not
    mistaken for a crash.
    """
    sessions = pd.DatetimeIndex(bars.index)
    expected = calendar.sessions(sessions.min(), sessions.max())
    prices = bars[PRICES]
    top = prices[["open", "close", "low"]].max(axis=1)
    bottom = prices[["open", "close", "high"]].min(axis=1)

    found = {
        ("missing_session", "the market was open but there is no bar"): expected.difference(
            sessions
        ),
        ("unexpected_session", "there is a bar but the market was closed"): sessions.difference(
            expected
        ),
        ("missing_value", "a price is missing"): sessions[prices.isna().any(axis=1)],
        ("nonpositive_price", "a price is zero or negative"): sessions[(prices <= 0).any(axis=1)],
        ("inconsistent_bar", "high or low does not contain the other prices"): sessions[
            (prices["high"] < top) | (prices["low"] > bottom)
        ],
        ("negative_volume", "volume is negative"): sessions[bars["volume"] < 0],
        ("extreme_return", "return far outside the usual range, check for a split"): _extremes(
            returns
        ),
    }
    return tuple(issue(code, text, days) for (code, text), days in found.items() if len(days))


def _extremes(returns: pd.Series) -> pd.Index:
    finite = returns[np.isfinite(returns)]
    if len(finite) < 20:
        return pd.DatetimeIndex([])
    deviation = (finite - finite.median()).abs()
    scale = 1.4826 * deviation.median()
    unusual = (deviation > EXTREME_SCORE * scale) & (deviation > EXTREME_RETURN)
    return pd.DatetimeIndex(finite.index[unusual])
