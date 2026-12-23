"""Checks of daily measures that separate errors, doubtful days and real market moves.

Nothing is changed or deleted here. Each flag has a verdict:

- ``error``: the row contradicts itself, so it is impossible.
- ``suspect``: it looks like a wrong price, but nothing proves it.
- ``event``: a large move that every measure confirms.
- ``split``: the night looks like a split. The measures of the session are not affected.

:func:`natures` then says whether a suspect day looks like an anomaly of the quotes or stays
uncertain. The size of a move alone never makes it an error or a suspect. A flag only reads the
sessions up to its own, so it could have been raised that evening. The thresholds were set on
invented prices.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from volatilitylab.core import DataError, TradingCalendar

PRICES = ["open_price", "high_price", "low_price", "close_price"]
TARGETS = ["rv5_ss", "rv5", "bv5"]
VERDICTS = ("error", "event")
IMPOSSIBLE, QUOTES, UNCERTAIN = "impossible", "probable quote anomaly", "uncertain"
PROVED, REAL = "proved error", "confirmed event"
MARKET = "market event"
NATURES = (IMPOSSIBLE, PROVED, QUOTES, UNCERTAIN, MARKET, REAL)
RULES = {
    "missing_value": "a value that the study needs is missing",
    "nonpositive_price": "a price is zero or negative",
    "nonpositive_variance": "a variance is zero or negative",
    "inconsistent_prices": "the open or the close is outside the low and the high",
    "inconsistent_measures": "rsp5 + rsn5 is not rv5, or pr does not fit the high and the low",
    "half_price": "the low is half the price, and the price came back",
    "reversed_spike": "a few returns that cancel out make rv5",
    "grid_disagreement": "rv5 / rv5_ss is too far from 1",
    "hidden_spike": "pr / rv5: the range saw a price that no grid saw",
    "copied_prices": "the four prices are those of the session before",
    "kernel_spike": "rk / rv5: only the kernel saw a price",
}
HALF_PRICE = 0.1  # logarithm. A mid-quote with an empty side is half the price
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


def check(table: pd.DataFrame, intervals: int, *, quotes: bool = True) -> pd.DataFrame:
    """Flags of one asset, with the columns ``session``, ``code``, ``verdict`` and ``value``.

    Args:
        table: Measures indexed by session, with their VOLARE names.
        intervals: Number of 5-minute returns in a full session.
        quotes: True for mid-quotes, which halve when a side is empty, false for trades.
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
    drop = np.log(prices[["open_price", "close_price"]].min(axis=1) / prices["low_price"])
    few = returns <= FEW_RETURNS
    ratio = rv / ss
    suspects = {
        "half_price": (
            quotes & ((drop - np.log(2)).abs() <= HALF_PRICE) & (session.abs() < NIGHT),
            np.exp(-drop),
        ),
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


@dataclass(frozen=True)
class Review:
    """Decision of a person on a day, with its evidence.

    ``at_once`` is true when the evidence was public before the next session. Otherwise a forecast
    of that time could not use the decision.
    """

    verdict: str
    source: str
    at_once: bool


Reviews = Mapping[pd.Timestamp, Review]


def reviews(path: Path) -> dict[str, dict[pd.Timestamp, Review]]:
    """Decisions of a person on doubtful days, by asset and session.

    The CSV has the columns ``symbol``, ``session``, ``verdict`` (``error`` or ``event``),
    ``source``, which names the independent evidence, and ``known_on``, the day when this evidence
    became public.
    """
    table = pd.read_csv(path, dtype="string", keep_default_na=False)
    if list(table.columns) != ["symbol", "session", "verdict", "source", "known_on"]:
        raise DataError(
            f"{path.name} needs the columns symbol, session, verdict, source and known_on"
        )
    found: dict[str, dict[pd.Timestamp, Review]] = {}
    for symbol, session, verdict, source, known_on in table.itertuples(index=False):
        if verdict not in VERDICTS:
            raise DataError(f"{symbol} {session}: the verdict must be one of {VERDICTS}")
        if not source.strip():
            raise DataError(f"{symbol} {session}: name the source of the decision")
        try:
            day, known = pd.Timestamp(session), pd.Timestamp(known_on)
        except ValueError as error:
            raise DataError(f"{symbol} {session}: a date is not readable") from error
        if pd.isna(day) or pd.isna(known) or known < day:
            raise DataError(f"{symbol} {session}: known_on must be a date, not before the session")
        days = found.setdefault(symbol, {})
        if day in days:
            raise DataError(f"{symbol} {session} is listed twice")
        days[day] = Review(verdict, source.strip(), known == day)
    return found


def impossible(flags: pd.DataFrame) -> set[pd.Timestamp]:
    """Sessions whose row contradicts itself."""
    return set(flags.loc[flags["verdict"] == "error", "session"])


def suspects(flags: pd.DataFrame) -> set[pd.Timestamp]:
    """Sessions that look wrong in a measure that a model reads. No later knowledge is used."""
    read = (flags["verdict"] == "suspect") & ~flags["code"].isin(UNREAD)
    return set(flags.loc[read, "session"]) - impossible(flags)


def natures(flags: pd.DataFrame, reviewed: Reviews | None = None) -> pd.Series:
    """What each flagged session is, from the strongest evidence to the weakest.

    Only the low at half the price points to the quotes, because a mid-quote does that when one of
    its sides is empty. The other suspect days stay uncertain until a person proves something.
    """
    reviewed = reviewed or {}
    found: dict[pd.Timestamp, str] = {}
    for day, rows in flags[flags["verdict"] != "split"].groupby("session"):
        verdicts = set(rows["verdict"])
        if "error" in verdicts:
            found[day] = IMPOSSIBLE
        elif "suspect" in verdicts:
            found[day] = QUOTES if "half_price" in set(rows["code"]) else UNCERTAIN
        else:
            found[day] = MARKET
    for day, review in reviewed.items():
        if found.get(day) != IMPOSSIBLE:
            found[day] = PROVED if review.verdict == "error" else REAL
    return pd.Series(found, dtype="object").sort_index()
