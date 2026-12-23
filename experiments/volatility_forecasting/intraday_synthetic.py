"""Invented archives with the public layout of VOLARE, and faults whose place is known.

    uv run experiments/volatility_forecasting/intraday_study.py synthetic FOLDER

Prices are simulated minute by minute, and every measure is computed from them with its published
definition (Cipollini et al., 2026, table 12). Nothing here comes from a VOLARE file: the names of
the assets are invented, and so are the levels of volatility.
"""

import hashlib
import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]

GRID = 5  # minutes
PARKINSON = 4 * np.log(2)


@dataclass(frozen=True)
class Asset:
    """An invented asset. ``minutes`` is the length of its session."""

    symbol: str
    minutes: int
    volatility: float
    start: str
    sessions: int


@dataclass
class Faults:
    """What to add to the simulated prices, by position of the session."""

    # A price at half its value, for one minute that rv5 samples, for one minute that only rv5_ss
    # samples, or for less than a minute, which only the high and the low see.
    sampled_ticks: list[int] = field(default_factory=list)
    off_grid_ticks: list[int] = field(default_factory=list)
    brief_ticks: list[int] = field(default_factory=list)
    flash_crashes: list[int] = field(default_factory=list)  # 8% down and back up in 30 minutes
    jumps: list[int] = field(default_factory=list)  # real move that stays
    crises: list[int] = field(default_factory=list)  # 40 times the usual variance, all day long
    splits: dict[int, float] = field(default_factory=dict)  # new shares for one old share
    missing: list[int] = field(default_factory=list)


def variances(
    rng: np.random.Generator, sessions: int, world: str, shocks: FloatArray
) -> FloatArray:
    """Daily variances around 1.

    In the ``latent`` world, the variance moves by itself and the intraday prices reveal it. In the
    ``garch`` world, it only depends on the past returns of the sessions, so GARCH(1,1) already
    knows everything and intraday prices cannot help.
    """
    path = np.empty(sessions)
    if world == "latent":
        slow, fast = 0.0, 0.0
        for day, (one, two) in enumerate(rng.standard_normal((sessions, 2))):
            slow = 0.99 * slow + 0.08 * one
            fast = 0.70 * fast + 0.35 * two
            path[day] = np.exp(slow + fast - 0.28)
    elif world == "garch":
        now = 1.0
        for day in range(sessions):
            path[day] = now
            now = 0.03 + 0.09 * now * shocks[day] ** 2 + 0.88 * now
    else:
        raise ValueError(f"unknown world {world!r}")
    return path


def measures(prices: FloatArray) -> dict[str, FloatArray]:
    """Measures of each session, from log prices with one row per session, open included."""
    high, low = prices.max(axis=1), prices.min(axis=1)
    first, last = prices[:, 0], prices[:, -1]
    span = (high - low) ** 2
    found = {"pr": span / PARKINSON}
    found["gkr"] = 0.5 * span - (2 * np.log(2) - 1) * (last - first) ** 2
    minutes = prices.shape[1] - 1
    blocks = prices[:, 1 : 1 + minutes // GRID * GRID].reshape(len(prices), -1, GRID)
    found["rr5"] = ((blocks.max(axis=2) - blocks.min(axis=2)) ** 2).sum(axis=1) / PARKINSON
    found |= {f"{name}1": value for name, value in _sums(np.diff(prices, axis=1)).items()}
    grids = [_sums(np.diff(prices[:, shift::GRID], axis=1)) for shift in range(GRID)]
    for name in grids[0]:
        found[f"{name}5"] = grids[0][name]
        found[f"{name}5_ss"] = np.mean([grid[name] for grid in grids], axis=0)
    found["rk"] = found["rv1"]  # the real one needs prices at each second
    for name, value in (("open", first), ("high", high), ("low", low), ("close", last)):
        found[f"{name}_price"] = np.exp(value)
    return found


def _sums(returns: FloatArray) -> dict[str, FloatArray]:
    count, size = returns.shape[1], np.abs(returns)
    squares = returns**2
    pairs = np.minimum(size[:, 1:], size[:, :-1])
    triples = np.median(np.stack([size[:, :-2], size[:, 1:-1], size[:, 2:]]), axis=0)
    median = np.pi / (6 - 4 * np.sqrt(3) + np.pi) * count / (count - 2)
    return {
        "rv": squares.sum(axis=1),
        "rq": count / 3 * (squares**2).sum(axis=1),
        "bv": np.pi / 2 * (size[:, 1:] * size[:, :-1]).sum(axis=1),
        "rsp": (squares * (returns > 0)).sum(axis=1),
        "rsn": (squares * (returns < 0)).sum(axis=1),
        "medrv": median * (triples**2).sum(axis=1),
        "minrv": np.pi / (np.pi - 2) * count / (count - 1) * (pairs**2).sum(axis=1),
    }


def simulate(
    asset: Asset, seed: int, *, world: str = "latent", faults: Faults | None = None
) -> pd.DataFrame:
    """Table of one asset, with the columns of a VOLARE file."""
    faults = faults or Faults()
    rng = np.random.default_rng(seed)
    moves = rng.standard_normal((asset.sessions, asset.minutes)) / np.sqrt(asset.minutes)
    level = variances(rng, asset.sessions, world, moves.sum(axis=1))
    level[faults.crises] = 40 * np.median(level)
    moves *= asset.volatility * np.sqrt(level)[:, None]
    half = asset.minutes // GRID // 2 * GRID  # a minute that the first grid samples
    moves[faults.jumps, half] += 15 * asset.volatility
    paths = np.hstack([np.zeros((asset.sessions, 1)), moves.cumsum(axis=1)])
    paths[faults.sampled_ticks, half] -= np.log(2)
    paths[faults.off_grid_ticks, half + 2] -= np.log(2)
    fall = np.r_[np.linspace(0, 0.08, 16), np.linspace(0.08, 0, 16)[1:]]
    paths[faults.flash_crashes, half : half + len(fall)] -= fall
    nights = 0.3 * asset.volatility * rng.standard_normal(asset.sessions)
    for day, ratio in faults.splits.items():
        nights[day] -= np.log(ratio)
    opens = np.log(100) + nights.cumsum() + np.r_[0, moves.sum(axis=1)[:-1].cumsum()]
    table = pd.DataFrame(measures(paths + opens[:, None]))
    table.loc[faults.brief_ticks, "low_price"] /= 2
    table["pr"] = np.log(table["high_price"] / table["low_price"]) ** 2 / PARKINSON
    days = pd.bdate_range(asset.start, periods=asset.sessions).strftime("%Y-%m-%d")
    table.insert(0, "date", days)
    table.insert(1, "symbol", asset.symbol)
    return table.drop(index=faults.missing).reset_index(drop=True)


# Fewer assets than the real files, but about as many sessions, and at least one asset of each class
# and session length.
STOCKS = [Asset(f"STK{n}", 395, 0.012 + 0.002 * n, "2015-01-02", 2970) for n in range(4)]
FOREX = [Asset(f"FX{n}", 1440, 0.005 + 0.001 * n, "2009-10-01", 4430) for n in range(3)]
FUTURES = [
    Asset(symbol, 1380, volatility, "2009-10-01", 4430)
    for symbol, volatility in (
        ("ES", 0.010),
        ("CL", 0.02),
        ("NG", 0.03),
        ("GC", 0.009),
        ("C", 0.015),
    )
]
FAULTS = {
    "STK0": Faults(splits={1200: 4.0}, crises=[1500], jumps=[1300]),
    "STK1": Faults(splits={700: 1 / 8}),
    "FX0": Faults(off_grid_ticks=[1450], brief_ticks=[400], missing=[1000, 1001]),
    "CL": Faults(sampled_ticks=[1400], crises=[1600]),
    "GC": Faults(missing=list(range(100, 110))),
}


def write(folder: Path, *, world: str = "latent", seed: int = 0) -> Path:
    """Write three invented archives and their checksums, and return the file of checksums."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for number, (kind, assets) in enumerate(
        (("stocks", STOCKS), ("forex", FOREX), ("futures", FUTURES))
    ):
        tables = [
            simulate(
                asset, 1000 * seed + 100 * number + n, world=world, faults=FAULTS.get(asset.symbol)
            )
            for n, asset in enumerate(assets)
        ]
        path = folder / f"realized_variance_{kind}_synthetic.zip"
        pack(path, pd.concat(tables).assign(asset_type=kind))
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    checksums = folder / "SHA256SUMS"
    checksums.write_text("".join(lines), encoding="utf-8")
    return checksums


def pack(path: Path, table: pd.DataFrame) -> None:
    """Write a table as VOLARE does: a zip with one CSV and a README."""
    text = io.StringIO()
    table.to_csv(text, index=False)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{path.stem}.csv", text.getvalue())
        archive.writestr("README.txt", "Invented prices, made by VolatilityLab. Not VOLARE data.\n")
