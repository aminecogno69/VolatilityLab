"""Checks of the Oxford-Man layout: units, calendars, filled days, and copies that disagree.

Nothing is changed, filled or deleted here. The thresholds were set on invented prices.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from oxford_man_archives import VARIANCES, Archive

from volatilitylab.core import DataError, TradingCalendar

# Unit of a measure, as the factor that gives a daily variance in squared decimal returns. A
# volatility is squared first.
UNITS = {
    ("variance", "decimal", "daily"): 1.0,
    ("variance", "percent", "daily"): 1e-4,
    ("variance", "decimal", "annual"): 1 / 252,
    ("variance", "percent", "annual"): 1e-4 / 252,
    ("volatility", "decimal", "daily"): 1.0,
    ("volatility", "percent", "daily"): 1e-4,
    ("volatility", "decimal", "annual"): 1 / 252,
    ("volatility", "percent", "annual"): 1e-4 / 252,
}
EXPECTED = ("variance", "decimal", "daily")
BAND = 3.0  # mean variance / mean squared return of the session, or its inverse
FEWEST = 60  # sessions of a year that are enough to check its unit
SAME = 1e-9  # relative gap between two equal numbers that were written differently
CLEAR = 0.01  # relative gap that rounding cannot explain
HOLE = 10  # calendar days without a session
REPEATED = 0.99  # share of the sessions where two measures are one

# Exchange that gives the calendar of each index. False: the calendar is only close to the right
# one, because exchange_calendars has no calendar for the National Stock Exchange of India, and the
# Euro Stoxx 50 has stocks of several exchanges.
EXCHANGES = {
    ".AEX": ("XAMS", True),
    ".AORD": ("XASX", True),
    ".BFX": ("XBRU", True),
    ".BSESN": ("XBOM", True),
    ".BVLG": ("XLIS", True),
    ".BVSP": ("BVMF", True),
    ".DJI": ("XNYS", True),
    ".FCHI": ("XPAR", True),
    ".FTMIB": ("XMIL", True),
    ".FTSE": ("XLON", True),
    ".GDAXI": ("XETR", True),
    ".GSPTSE": ("XTSE", True),
    ".HSI": ("XHKG", True),
    ".IBEX": ("XMAD", True),
    ".IXIC": ("XNYS", True),
    ".KS11": ("XKRX", True),
    ".KSE": ("XKAR", True),
    ".MXX": ("XMEX", True),
    ".N225": ("XTKS", True),
    ".NSEI": ("XBOM", False),
    ".OMXC20": ("XCSE", True),
    ".OMXHPI": ("XHEL", True),
    ".OMXSPI": ("XSTO", True),
    ".OSEAX": ("XOSL", True),
    ".RUT": ("XNYS", True),
    ".SMSI": ("XMAD", True),
    ".SPX": ("XNYS", True),
    ".SSEC": ("XSHG", True),
    ".SSMI": ("XSWX", True),
    ".STI": ("XSES", True),
    ".STOXX50E": ("XETR", False),
}


def measures(table: pd.DataFrame) -> list[str]:
    """Measures of variance that a table holds."""
    return [name for name in VARIANCES if name in table]


def session_returns(table: pd.DataFrame) -> pd.Series:
    """Decimal log return from the open to the close, from the prices only."""
    if not {"open_price", "close_price"} <= set(table):
        raise DataError("the unit cannot be checked without the open and the close")
    prices = table[["open_price", "close_price"]]
    prices = prices.where(prices > 0)
    returns: pd.Series = np.log(prices["close_price"] / prices["open_price"])
    return returns


def units(table: pd.DataFrame, measure: str = "rv5") -> list[tuple[str, str, str]]:
    """Units that agree with the prices, the most likely first.

    Over many sessions, a variance of the session is close to the mean squared return from the open
    to the close. This tells the unit, not the quality of the measure. An empty list means that no
    unit agrees. Several units mean that the prices cannot tell which one is right: near 1% a day,
    a volatility in percent and its square are the same size.
    """
    both = pd.concat([table[measure], session_returns(table) ** 2], axis=1).dropna()
    level = both.iloc[:, 1].mean()
    if not level > 0:
        return []
    gaps = {}
    for unit, factor in UNITS.items():
        values = both.iloc[:, 0] ** 2 if unit[0] == "volatility" else both.iloc[:, 0]
        mean = factor * values.mean()
        gap = abs(np.log(mean / level)) if mean > 0 else np.inf
        if gap <= np.log(BAND):
            gaps[unit] = gap
    return sorted(gaps, key=lambda unit: gaps[unit])


def unit_issues(table: pd.DataFrame, measure: str = "rv5") -> list[str]:
    """What prevents ``measure`` from being read as a daily variance in decimal, if anything.

    Each year is also read alone, because a file joined from two sources can change its unit.
    """
    found = units(table, measure)
    if EXPECTED not in found:
        read = " or ".join(" ".join(unit) for unit in found) or "none of the known units"
        return [f"{measure} is not a daily variance in decimal, it looks like: {read}"]
    issues = []
    if len(found) > 1:
        others = ", ".join(" ".join(unit) for unit in found if unit != EXPECTED)
        issues.append(f"{measure} could also be: {others}")
    for year, rows in table.groupby(pd.DatetimeIndex(table.index).year):
        if len(rows) >= FEWEST and EXPECTED not in units(rows, measure):
            issues.append(f"{measure} has another level than the prices in {year}")
    if "open_to_close" in table:
        gap = (table["open_to_close"] - session_returns(table)).abs()
        wrong = int((gap > 1e-6).sum())
        if wrong:
            issues.append(f"open_to_close is not log(close / open) on {wrong} sessions")
    return issues


def calendar_gaps(symbol: str, table: pd.DataFrame) -> dict[str, pd.DatetimeIndex]:
    """Sessions that the calendar of the exchange and the table do not share.

    ``missing``: the exchange was open and there is no row. ``unexpected``: there is a row and the
    calendar says closed. ``weekend``: the unexpected rows of a Saturday or a Sunday. ``holes``:
    first session after more than ``HOLE`` calendar days. A calendar can be wrong for old years, so
    these days are reported, never dropped.
    """
    if symbol not in EXCHANGES:
        raise DataError(f"no calendar is known for {symbol}")
    days = pd.DatetimeIndex(table.index)
    expected = TradingCalendar(EXCHANGES[symbol][0]).sessions(days.min(), days.max())
    unexpected = days.difference(expected)
    waits = days.to_series().diff() > pd.Timedelta(days=HOLE)
    return {
        "missing": expected.difference(days),
        "unexpected": unexpected,
        "weekend": unexpected[unexpected.day_of_week >= 5],
        "holes": days[waits.to_numpy()],
    }


def closes(symbol: str, sessions: pd.DatetimeIndex) -> pd.Series:
    """UTC close of each session, before which nothing of the session is known.

    Sydney closes before New York opens on the same date. A model that reads another market must
    compare these hours, not the dates.
    """
    if symbol not in EXCHANGES:
        raise DataError(f"no calendar is known for {symbol}")
    return TradingCalendar(EXCHANGES[symbol][0]).closes(sessions)


def filled(table: pd.DataFrame) -> pd.DataFrame:
    """Sessions whose measures look computed from their neighbours instead of from prices.

    Each session has the answers ``copied``, equal to the session before, and ``interpolated``, on a
    straight line between the sessions around it, in level or in logarithm. All the distinct
    measures must agree, because one of them can do it by chance. Other methods, such as splines or
    a Kalman filter, leave no such trace: a silence is not a proof.

    ``interpolated`` reads the next session. It judges a file and must not enter a forecast.
    """
    kept: list[pd.Series] = []
    for name in measures(table):
        series = table[name]
        if not any(_one(series, other) for other in kept):
            kept.append(series)
    if not kept:
        raise DataError("the table has no measure of variance")
    values = pd.concat(kept, axis=1)
    before, after = values.shift(1), values.shift(-1)
    copied = _equal(values, before) & (values > 0)

    # Inside a line, the three points are aligned. The two ends of a line are not, so they are
    # real sessions, and equal neighbours are a copy rather than a line.
    moving = ~_equal(before, after)
    level = _equal(values, (before + after) / 2) & moving
    positive = values.where(values > 0)
    logs = _equal(values, np.sqrt(positive.shift(1) * positive.shift(-1))) & moving
    return pd.DataFrame(
        {
            "copied": copied.all(axis=1),
            "interpolated": level.all(axis=1) | logs.all(axis=1),
        }
    )


def repeated_measures(table: pd.DataFrame) -> list[tuple[str, str]]:
    """Pairs of measures with the same values, so that one is no check of the other."""
    names = measures(table)
    return [
        (first, second)
        for place, first in enumerate(names)
        for second in names[place + 1 :]
        if _one(table[first], table[second])
    ]


def values_to_know(table: pd.DataFrame) -> dict[str, int]:
    """Number of values that a loss or a logarithm cannot read, or that contradict each other."""
    names = measures(table)
    counts = {
        "missing": int(table[names].isna().sum().sum()),
        "negative": int((table[names] < 0).sum().sum()),
        "zero": int((table[names] == 0).sum().sum()),
        "rv5_zero": int((table["rv5"] == 0).sum()),
    }
    if "rsv" in table:
        counts["rsv_above_rv5"] = int((table["rsv"] > table["rv5"] * (1 + SAME)).sum())
    return counts


@dataclass(frozen=True)
class Comparison:
    """How two copies of the library differ, over the indices and the dates they share.

    ``verdict`` is ``identical``, ``rounded``, ``revised``, or ``other version`` when the files do
    not have the same version. ``table`` has one row per index and measure. ``one_day_apart``
    counts, for each index, the sessions of the first copy that the second one has on the day
    before or after.
    """

    verdict: str
    table: pd.DataFrame
    one_day_apart: dict[str, int]


def compare(first: Archive, second: Archive) -> Comparison:
    """Compare two copies. Only the period that both cover is read, index by index."""
    rows = []
    apart = {}
    for symbol in sorted(first.indices.keys() & second.indices.keys()):
        a, b = first.indices[symbol].table, second.indices[symbol].table
        start, end = max(a.index[0], b.index[0]), min(a.index[-1], b.index[-1])
        a, b = a.loc[start:end], b.loc[start:end]
        shared = a.index.intersection(b.index)
        shifted = _one_day_apart(a, b)
        if shifted:
            apart[symbol] = shifted
        for name in [name for name in a if name in b]:
            x, y = a[name].reindex(shared), b[name].reindex(shared)
            gap = _gap(x, y)
            holes = x.isna() != y.isna()
            different = (gap > SAME) | holes
            days = shared[different.to_numpy()]
            rows.append(
                {
                    "symbol": symbol,
                    "measure": name,
                    "shared": len(shared),
                    "only_first": len(a.index.difference(b.index)),
                    "only_second": len(b.index.difference(a.index)),
                    "different": len(days),
                    "clearly_different": int(((gap > CLEAR) | holes).sum()),
                    "only_rounded": not holes.any() and _rounded(x, y),
                    "first_day": days[0] if len(days) else pd.NaT,
                    "last_day": days[-1] if len(days) else pd.NaT,
                }
            )
    if not rows:
        raise DataError(f"{first.name} and {second.name} share no index")
    table = pd.DataFrame(rows)
    if first.version != second.version:
        verdict = "other version"
    elif table[["only_first", "only_second"]].to_numpy().any():
        verdict = "revised"
    elif not table["different"].any():
        verdict = "identical"
    else:
        verdict = "rounded" if table["only_rounded"].all() else "revised"
    return Comparison(verdict, table, apart)


def _gap[T: (pd.Series, pd.DataFrame)](x: T, y: T) -> T:
    """Relative gap, zero between two zeros and missing when a value is."""
    largest = np.maximum(x.abs(), y.abs())
    gap: T = (x - y).abs() / largest.where(largest > 0, 1.0)
    return gap


def _equal(x: pd.DataFrame, y: pd.DataFrame) -> pd.DataFrame:
    return _gap(x, y) <= SAME


def _one(x: pd.Series, y: pd.Series) -> bool:
    """Tell whether two measures are the same one, but for a few sessions."""
    return bool((_gap(x, y) <= SAME).mean() >= REPEATED)


def _rounded(x: pd.Series, y: pd.Series) -> bool:
    """Tell whether one series is the other one, written with fewer decimals."""
    known = x.notna() & y.notna()
    a, b = x[known].to_numpy(dtype=float), y[known].to_numpy(dtype=float)
    if np.array_equal(a, b):
        return True
    for short, long in ((a, b), (b, a)):
        for decimals in range(16):
            unit = 10.0**-decimals
            if np.allclose(short, np.round(short, decimals), rtol=1e-12, atol=0):
                # Half a unit, with some room for a number that ends on a 5.
                if (np.abs(short - long) <= 0.5 * unit * (1 + 1e-6)).all():
                    return True
                break
    return False


def _one_day_apart(a: pd.DataFrame, b: pd.DataFrame) -> int:
    """Sessions of ``a`` that ``b`` holds one calendar day away and not on the same day."""
    x, y = a["rv5"].dropna(), b["rv5"].dropna()
    x = x[x > 0]
    here = _gap(x, y.reindex(x.index)) <= SAME
    near = pd.Series(False, x.index)
    for days in (-1, 1):
        moved = y.reindex(x.index + pd.Timedelta(days=days)).set_axis(x.index)
        near |= _gap(x, moved) <= SAME
    return int((near & ~here).sum())
