"""Invented archives with the public layouts of the Oxford-Man realized library.

Prices are simulated minute by minute and the measures are computed from them. Nothing here comes
from a file of the library: the symbols are real, so that the calendars can be tested, and every
number is invented.
"""

import hashlib
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
from oxford_man_archives import RENAMED, WIDE_01, WIDE_02
from oxford_man_quality import EXCHANGES

from volatilitylab.core import TradingCalendar

FloatArray = npt.NDArray[np.float64]
MINUTES = 390


def simulate(
    symbol: str, seed: int, start: str = "2015-01-01", end: str = "2018-12-31"
) -> pd.DataFrame:
    """Measures of one index on the sessions of its exchange, with the names of version 0.3."""
    calendar = TradingCalendar(EXCHANGES[symbol][0])
    days = calendar.sessions(pd.Timestamp(start), pd.Timestamp(end))
    rng = np.random.default_rng(seed)
    level = np.empty(len(days))
    now = 0.0
    for day, shock in enumerate(rng.standard_normal(len(days))):
        now = 0.97 * now + 0.2 * shock
        level[day] = now
    variance = 1e-4 * np.exp(level - 0.3)
    minutes = rng.standard_normal((len(days), MINUTES)) * np.sqrt(variance / MINUTES)[:, None]
    nights = rng.standard_normal(len(days)) * np.sqrt(0.3 * variance)
    paths = np.cumsum(np.column_stack([np.zeros(len(days)), minutes]), axis=1)
    closes = np.cumsum(nights + paths[:, -1]) + np.log(1000)
    opens = closes - paths[:, -1]

    found: dict[str, FloatArray] = {}
    for step in (5, 10):
        grids = [np.diff(paths[:, shift::step], axis=1) for shift in range(step)]
        found[f"rv{step}"] = (grids[0] ** 2).sum(axis=1)
        found[f"rv{step}_ss"] = np.mean([(grid**2).sum(axis=1) for grid in grids], axis=0)
        if step == 5:
            size = [np.abs(grid) for grid in grids]
            bipower = [np.pi / 2 * (one[:, 1:] * one[:, :-1]).sum(axis=1) for one in size]
            down = [(grid**2 * (grid < 0)).sum(axis=1) for grid in grids]
            found |= {"bv": bipower[0], "bv_ss": np.mean(bipower, axis=0)}
            found |= {"rsv": down[0], "rsv_ss": np.mean(down, axis=0)}
            triples = np.median([size[0][:, :-2], size[0][:, 1:-1], size[0][:, 2:]], axis=0)
            count = size[0].shape[1]
            scale = np.pi / (6 - 4 * np.sqrt(3) + np.pi) * count / (count - 2)
            found["medrv"] = scale * (triples**2).sum(axis=1)
    found |= _kernels(minutes)
    return pd.DataFrame(
        found
        | {
            "open_price": np.exp(opens),
            "close_price": np.exp(closes),
            "open_to_close": closes - opens,
            "nobs": np.full(len(days), MINUTES),
        },
        index=pd.DatetimeIndex(days, name="session"),
    )


def _kernels(returns: FloatArray, lags: int = 10) -> dict[str, FloatArray]:
    """Kernel estimates with a fixed number of lags. The library chooses it for each day."""
    products = [
        (returns[:, lag:] * returns[:, : returns.shape[1] - lag]).sum(axis=1)
        for lag in range(lags + 1)
    ]
    place = np.arange(1, lags + 1) / (lags + 1)
    weights = {
        "rk_parzen": np.where(place <= 0.5, 1 - 6 * place**2 + 6 * place**3, 2 * (1 - place) ** 3),
        "rk_th2": np.sin(np.pi / 2 * (1 - place) ** 2) ** 2,
        "rk_twoscale": 1 - place,
    }
    return {
        name: products[0]
        + 2 * sum(weight * one for weight, one in zip(kernel, products[1:], strict=True))
        for name, kernel in weights.items()
    }


def layout_03(tables: Mapping[str, pd.DataFrame]) -> str:
    """One row per index and session. Midnight has the offset of London, as in the library."""
    parts = []
    for symbol, table in sorted(tables.items()):
        london = pd.DatetimeIndex(table.index).tz_localize("Europe/London")
        parts.append(table.assign(Symbol=symbol).set_axis([str(day) for day in london]))
    frame = pd.concat(parts)
    return frame[["Symbol", *frame.columns.drop("Symbol")]].to_csv()


def layout_02(tables: Mapping[str, pd.DataFrame]) -> str:
    """One row per date, under two rows of titles."""
    codes = {new: old for old, new in RENAMED.items()}
    parts = []
    for symbol, table in tables.items():
        name = symbol.removeprefix(".")
        short = codes.get(name, name + "2")
        parts.append(pd.DataFrame({f"{short}.{old}": table[new] for old, new in WIDE_02.items()}))
    return _wide(parts, "DateID", titles=2)


def layout_01(tables: Mapping[str, pd.DataFrame]) -> str:
    """One row per date, with a return, a realized variance and a kernel for each index."""
    names = WIDE_01 | {"r": "open_to_close"}
    return _wide(
        [
            pd.DataFrame(
                {f"{symbol.removeprefix('.')}_{old}": table[new] for old, new in names.items()}
            )
            for symbol, table in tables.items()
        ],
        "Dates",
    )


def _wide(parts: list[pd.DataFrame], dates: str, titles: int = 0) -> str:
    frame = pd.concat(parts, axis=1, sort=True)
    frame.index = pd.Index(pd.DatetimeIndex(frame.index).strftime("%Y%m%d"), name=dates)
    title = "," + ",".join(["Invented"] * frame.shape[1]) + "\n"
    return title * titles + frame.to_csv(na_rep="" if titles else "NaN")


def write(path: Path, text: str) -> str:
    """Write a CSV, or a ZIP that holds it, and give its SHA-256."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("oxfordmanrealizedvolatilityindices.csv", text)
    else:
        path.write_text(text, encoding="utf-8", newline="")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def demonstration(folder: Path) -> None:
    """Write several invented copies, with known faults, and their ``SHA256SUMS``."""
    symbols = (".SPX", ".FTSE", ".N225", ".BVSP")
    tables = {symbol: simulate(symbol, seed) for seed, symbol in enumerate(symbols)}
    earlier = {symbol: table.loc[:"2017-06-30"] for symbol, table in tables.items()}
    revised = {symbol: table.copy() for symbol, table in earlier.items()}
    revised[".FTSE"].loc["2016-02-01":"2016-02-29", "rv5"] *= 1.3
    gaps = {symbol: table.copy() for symbol, table in earlier.items()}
    names = [name for name in gaps[".N225"] if name.startswith(("rv", "bv", "med", "rk", "rs"))]
    gaps[".N225"].iloc[100:103, gaps[".N225"].columns.get_indexer(names)] = np.nan
    gaps[".N225"][names] = gaps[".N225"][names].interpolate()
    files = {
        "latest.zip": layout_03(tables),
        "earlier.csv": layout_03(earlier),
        "rounded.csv": layout_03({name: table.round(9) for name, table in earlier.items()}),
        "revised.csv": layout_03(revised),
        "interpolated.csv": layout_03(gaps),
        "version-0.2.csv": layout_02(earlier),
        "version-0.1.csv": layout_01(earlier),
    }
    lines = [f"{write(folder / name, text)}  {name}\n" for name, text in files.items()]
    (folder / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
