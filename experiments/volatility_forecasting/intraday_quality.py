"""Checks of daily measures that separate errors, doubtful days and real market moves.

Nothing is changed or deleted here. Each flag has a verdict:

- ``error``: the row contradicts itself, so it cannot be used.
- ``suspect``: it looks like a wrong price, but a flash crash can look the same.
- ``event``: a large move that every measure confirms. The day is kept.
- ``split``: the night looks like a split. The measures of the session are not affected.

The size of a move alone never makes it an error or a suspect. A flag only reads the sessions up to
its own, so it could have been raised that evening. The thresholds were set on invented prices.
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from volatilitylab.core import DataError, TradingCalendar

PRICES = ["open_price", "high_price", "low_price", "close_price"]
TARGETS = ["rv5_ss", "rv5", "bv5"]
VERDICTS = ("error", "event")
UNREAD = ("kernel_spike",)  # it only concerns rk, which no model of the study reads

FEW_RETURNS = 3.0  # a wrong price makes two huge returns, a jump makes one
BALANCE = (0.4, 0.6)  # share of the positive returns in rv5, after a price that comes back
RETURNED = 0.1  # squared return of the session divided by rv5, after a price that comes back
GRIDS = 2.5  # rv5 / rv5_ss, or its inverse. One wrong minute gives about 5 or 0
RANGE = 20.0  # pr / rv5. A Brownian motion needs a range of 7.4 standard deviations
KERNEL = 5.0  # rk / rv5
VOLATILE = 10.0  # rv5_ss / its median over the past year
PAST, FEWEST = 250, 60  # sessions of that median
NIGHT = 0.15  # logarithm of open / previous close
SPLITS = np.array([1.5, *range(2, 51)])
SPLIT_ERROR = 0.05
ROUNDING = 1e-4  # of a price in the file. Only a contradiction beyond it is an error


def check(table: pd.DataFrame, intervals: int) -> pd.DataFrame:
    """Flags of one asset, with the columns ``session``, ``code``, ``verdict`` and ``value``.

    Args:
        table: Measures indexed by session, with their VOLARE names.
        intervals: Number of 5-minute returns in a full session.
    """
    found: list[pd.DataFrame] = []

    def add(code: str, verdict: str, where: pd.Series, value: pd.Series) -> None:
        days = table.index[where.to_numpy(dtype=bool)]
        found.append(
            pd.DataFrame(
                {"session": days, "code": code, "verdict": verdict, "value": value.loc[days]}
            )
        )

    needed = [*PRICES, *TARGETS, "pr", "rq5", "rsp5", "rsn5"]
    values = table[needed]
    absent = values.isna().sum(axis=1)
    add("missing_value", "error", absent > 0, absent)
    lowest = values[PRICES].min(axis=1)
    add("nonpositive_price", "error", lowest <= 0, lowest)
    smallest = values[TARGETS].min(axis=1)
    add("nonpositive_variance", "error", smallest <= 0, smallest)
    ends = table[["open_price", "close_price"]]
    outside = pd.concat(
        [ends.max(axis=1) / table["high_price"], table["low_price"] / ends.min(axis=1)], axis=1
    ).max(axis=1)
    add("inconsistent_prices", "error", (outside > 1 + ROUNDING) & (lowest > 0), outside)
    known = (absent == 0) & (lowest > 0) & (smallest > 0) & (outside <= 1 + ROUNDING)

    rv, ss = table["rv5"].where(known), table["rv5_ss"].where(known)
    prices = table[PRICES].where(known)
    parkinson = np.log(prices["high_price"] / prices["low_price"]) ** 2 / (4 * np.log(2))
    halves = (table["rsp5"] + table["rsn5"]) / rv
    # Prices are rounded, so a quiet day only gives a rough range.
    scale = table["pr"] / parkinson.where(parkinson > (20 * ROUNDING) ** 2)
    wrong = ((halves - 1).abs() > 1e-3) | (scale > 2) | (scale < 0.5)
    add("inconsistent_measures", "error", wrong, halves.where((halves - 1).abs() > 1e-3, scale))
    known &= ~wrong
    rv, ss, prices = rv.where(known), ss.where(known), prices.where(known)

    largest = pd.concat([rv, ss], axis=1).max(axis=1)
    # Number of equal returns that would give the same variance and the same quarticity.
    returns = intervals * rv**2 / (3 * table["rq5"].where(table["rq5"] > 0))
    share = table["rsp5"] / rv
    session = np.log(prices["close_price"] / prices["open_price"])
    back = share.between(*BALANCE) & (session**2 <= RETURNED * rv)
    few = returns <= FEW_RETURNS
    ratio = rv / ss
    suspects = {
        "reversed_spike": (few & back, returns),
        "grid_disagreement": ((ratio > GRIDS) | (ratio < 1 / GRIDS), ratio),
        "hidden_spike": (table["pr"] > RANGE * largest, table["pr"] / largest),
        "copied_prices": ((prices.diff() == 0).all(axis=1), prices["close_price"]),
    }
    if "rk" in table:
        suspects["kernel_spike"] = (table["rk"] > KERNEL * largest, table["rk"] / largest)
    for code, (where, value) in suspects.items():
        add(code, "suspect", where, value)
    doubtful = pd.concat([where for where, _ in suspects.values()], axis=1).any(axis=1)

    add("jump", "event", few & ~back & ~doubtful, returns)
    usual = ss.shift(1).rolling(PAST, min_periods=FEWEST).median()
    add("volatile_day", "event", (ss > VOLATILE * usual) & ~doubtful, ss / usual)

    shares = prices["close_price"].shift(1) / prices["open_price"]
    size = np.maximum(shares, 1 / shares)
    distance = np.abs(np.log(size.to_numpy()[:, None] / SPLITS))
    nearest = SPLITS[distance.argmin(axis=1)]
    split = pd.Series(distance.min(axis=1) <= SPLIT_ERROR, table.index)
    number = pd.Series(np.where(shares > 1, nearest, 1 / nearest), table.index)
    add("probable_split", "split", split, number)
    night = np.log(1 / shares)
    add("large_night", "event", (night.abs() > NIGHT) & ~split, night)

    flags = pd.concat(found, ignore_index=True)
    flags["value"] = flags["value"].astype(float)
    return flags.sort_values(["session", "code"], ignore_index=True)


def missing_sessions(
    tables: Mapping[str, pd.DataFrame], calendar: str | None = None
) -> dict[str, list[pd.Timestamp]]:
    """Sessions that each asset lacks between its first and its last one.

    A session is expected when at least half of the assets of the class have it, or when the
    exchange ``calendar`` was open. Missing sessions are reported and never filled.
    """
    counts = pd.concat([pd.Series(1, table.index) for table in tables.values()], axis=1).sum(axis=1)
    expected = pd.DatetimeIndex(counts.index[counts >= len(tables) / 2])
    if calendar is not None:
        first, last = counts.index.min(), counts.index.max()
        expected = expected.union(TradingCalendar(calendar).sessions(first, last))
    return {
        name: list(
            expected[(expected >= table.index[0]) & (expected <= table.index[-1])].difference(
                table.index
            )
        )
        for name, table in tables.items()
    }


def reviews(path: Path) -> dict[str, dict[pd.Timestamp, str]]:
    """Decisions of a person on doubtful days, by asset and session.

    The CSV has the columns ``symbol``, ``session``, ``verdict`` (``error`` or ``event``) and
    ``source``, which names the independent evidence.
    """
    table = pd.read_csv(path, dtype="string", keep_default_na=False)
    if list(table.columns) != ["symbol", "session", "verdict", "source"]:
        raise DataError(f"{path.name} needs the columns symbol, session, verdict and source")
    found: dict[str, dict[pd.Timestamp, str]] = {}
    for symbol, session, verdict, source in table.itertuples(index=False):
        if verdict not in VERDICTS:
            raise DataError(f"{symbol} {session}: the verdict must be one of {VERDICTS}")
        if not source.strip():
            raise DataError(f"{symbol} {session}: name the source of the decision")
        days = found.setdefault(symbol, {})
        if pd.Timestamp(session) in days:
            raise DataError(f"{symbol} {session} is listed twice")
        days[pd.Timestamp(session)] = verdict
    return found


def unusable(
    flags: pd.DataFrame,
    reviewed: Mapping[pd.Timestamp, str] | None = None,
    *,
    suspects: bool = False,
) -> set[pd.Timestamp]:
    """Sessions to leave out: errors, and also the suspects if asked. Reviews have the last word."""
    reviewed = reviewed or {}
    found = set(flags.loc[flags["verdict"] == "error", "session"])
    if suspects:
        read = (flags["verdict"] == "suspect") & ~flags["code"].isin(UNREAD)
        doubtful = set(flags.loc[read, "session"])
        found |= doubtful - {day for day, verdict in reviewed.items() if verdict == "event"}
    return found | {day for day, verdict in reviewed.items() if verdict == "error"}
