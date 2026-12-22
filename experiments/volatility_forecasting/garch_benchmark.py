"""Does a more complex model forecast volatility better than GARCH(1,1)?

    python experiments/volatility_forecasting/garch_benchmark.py

It downloads daily prices from Yahoo Finance, for personal use only, and compares six models on
several assets, horizons and periods. The results go to the folder ``garch-benchmark``:

- ``report.md``: the protocol, the main results and their limits.
- ``results.csv``: every score and every test.
- ``snapshots``: the exact data. Pass a snapshot id instead of a symbol to use it again.

Pass ``sample`` to try the script offline, on synthetic prices.
"""

import argparse
import json
import os
import platform
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from importlib.metadata import distribution, version
from itertools import product
from pathlib import Path

import pandas as pd

from volatilitylab import MarketData
from volatilitylab.core import DataQualityWarning, ModelWarning, VolatilityLabError
from volatilitylab.forecasting import (
    RollingForecasts,
    range_variance,
    rescaled,
    squared_returns,
    walk_forward,
)
from volatilitylab.market_data import SnapshotStore, load_sample
from volatilitylab.volatility import (
    EWMA,
    APARCHModel,
    EGARCHModel,
    GARCHModel,
    GJRGARCHModel,
    HistoricalVolatility,
)

ASSETS = {
    "SPY": "US stocks",
    "EEM": "emerging market stocks",
    "TLT": "long US Treasuries",
    "GLD": "gold",
    "BTC-USD": "bitcoin",
}
START, END = "2005-01-01", "2025-12-31"
REFERENCE = GARCHModel()
MODELS = (
    REFERENCE,
    GJRGARCHModel(),
    EGARCHModel(),
    APARCHModel(),
    EWMA(),
    HistoricalVolatility(),
)
HORIZONS = (1, 5, 21)
TRAIN_SIZE, REFIT_EVERY = 1000, 21
PERIODS = {
    "all": (None, None),
    "to 2014": (None, "2014-12-31"),
    "2015 to 2019": ("2015-01-01", "2019-12-31"),
    "from 2020": ("2020-01-01", None),
}
SHORTEST_PERIOD = 250
LEVEL, SIGNIFICANCE = 0.90, 0.05

TEXT = """# GARCH benchmark

Does a more complex model forecast volatility better than GARCH(1,1)?

## Protocol

- **Data:** daily prices. The returns include splits and dividends. The source, the dates and the
  quality of the prices are given for each asset.
- **Forecasts:** mean variance of the next 1, 5 and 21 sessions, made every session with only the
  returns known that day.
- **Models:** {models}. The GARCH family has a constant mean and normal shocks.
- **Estimation:** every {refit} sessions, on the last {train} returns. The tests need a constant
  size, because some models contain others. A second run uses every past return. When an estimation
  fails, the model keeps its previous parameters, and the notes of the asset say how often.
- **What happened** is measured in two ways: squared returns, and the range, which is the squared
  overnight return plus the Parkinson variance of the session. The range is multiplied by a
  constant, so that both have the same mean.
- **Score:** QLIKE, the lower the better. `results.csv` also has the MSE.
- **Tests:** Diebold-Mariano against {reference}, and a {level:.0%} model confidence set. This set
  contains the best model nine times out of ten.
- **Costs:** none, because nothing is traded. This is not a trading performance.
- **Software:** {software}.

The settings were not tuned on these assets.

## Summary

Each cell sums up {count} comparisons: 3 horizons and 2 measures. `+4 -1 (5)` means significantly
better than {reference} 4 times, significantly worse once, and 5 times in the confidence set. The
threshold is {significance:.0%}. The comparisons of a cell share the same prices, so they are not
separate proofs. A model can be significantly worse and still be in the set, because only the set
allows for the number of models.

{summaries}

## Results by asset

The first line is the QLIKE of {reference}. The others are the gap with it, negative when the
model is better, and the p-value of the test. Bold values are in the confidence set.

{assets}

## Limits

- Volatility is never observed. Both measures are noisy, and the constant applied to the range uses
  every date.
- Forecasts of 21 sessions overlap: 1,000 of them hold fewer than 50 independent ones.
- Each p-value covers one comparison. Without any real gap, one in twenty would still be below 5%.
- The models see the latest version of each price, even if it was corrected later.
- Assets that disappeared are not represented.
- Another computer can give slightly different numbers, because a search can end at another point.
- Other settings, such as Student t shocks or another window, can change the ranking.
"""


def read(name: str, store: SnapshotStore) -> MarketData:
    """Load the synthetic sample or a snapshot, or download a symbol."""
    if name == "sample":
        return load_sample()
    if (store.root / name).is_dir():
        return store.load(name)
    calendar = "24/7" if name.endswith("-USD") else "XNYS"
    return MarketData.from_yahoo(name, start=START, end=END, calendar=calendar)


def forecast(data: MarketData, expanding: bool) -> tuple[RollingForecasts, list[str]]:
    """Make the forecasts of every model, and list the failures and the warnings."""
    results, messages = [], []
    for model in MODELS:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ModelWarning)
            try:
                result = walk_forward(
                    [model],
                    data.returns,
                    horizon=max(HORIZONS),
                    train_size=TRAIN_SIZE,
                    expanding=expanding,
                    refit_every=REFIT_EVERY,
                )
                results.append(result)
            except VolatilityLabError as error:
                if model == REFERENCE:
                    raise
                messages.append(f"{model.name} is left out: {explain(error)}")
        messages += [str(item.message) for item in caught]
    variance = pd.concat([result.variance for result in results], axis=1)
    return replace(results[0], variance=variance), messages


def explain(error: Exception) -> str:
    """Show an error with its notes, which say when it happened."""
    return "; ".join([str(error), *getattr(error, "__notes__", [])])


def compare(data: MarketData, expanding: bool) -> tuple[pd.DataFrame, list[str]]:
    """Return one row per comparison and model, and the messages of :func:`forecast`."""
    forecasts, messages = forecast(data, expanding)
    measures = {
        "range": rescaled(range_variance(data), data.returns),
        "squared return": squared_returns(data.returns),
    }
    rows = []
    for (measure, proxy), horizon in product(measures.items(), HORIZONS):
        whole = forecasts.evaluate(proxy, horizon=horizon)
        for (period, (start, end)), loss in product(PERIODS.items(), ("qlike", "mse")):
            if len(whole.forecasts.loc[start:end]) < SHORTEST_PERIOD:
                continue
            part = whole.between(start, end)
            scores = part.losses(loss).mean()
            confidence = part.confidence_set(loss).p_values
            for model in part.forecasts:
                row = {
                    "asset": data.symbol,
                    "estimation": "expanding" if expanding else "rolling",
                    "measure": measure,
                    "horizon": horizon,
                    "period": period,
                    "loss": loss,
                    "model": model,
                    "first": part.forecasts.index[0].date(),
                    "last": part.forecasts.index[-1].date(),
                    "forecasts": len(part.forecasts),
                    "score": scores[model],
                    "confidence": confidence[model],
                }
                if model != REFERENCE.name:
                    test = part.diebold_mariano(model, REFERENCE.name, loss)
                    row["difference"] = test.mean_difference
                    row["statistic"] = test.statistic
                    row["p_value"] = test.p_value
                rows.append(row)
    return pd.DataFrame(rows), messages


def markdown(cells: pd.Series, columns: str) -> str:
    """Turn cells indexed by model into a table with one column per value of ``columns``."""
    table = cells.rename("cell").reset_index()
    table = table.pivot_table("cell", "model", columns, aggfunc="first", sort=False, fill_value="")
    rows = [["Model", *table.columns], *([name, *row] for name, *row in table.itertuples())]
    widths = [max(len(str(cell)) for cell in column) for column in zip(*rows, strict=True)]
    rows.insert(1, ["-" * width for width in widths])
    return "\n".join(
        f"| {' | '.join(str(cell).ljust(width) for cell, width in zip(row, widths, strict=True))} |"
        for row in rows
    )


def summary(results: pd.DataFrame) -> str:
    """Count the significant gaps and the presences in the confidence set."""

    def cell(rows: pd.DataFrame) -> str:
        significant = rows["difference"][rows["p_value"] < SIGNIFICANCE]
        kept = f"({(rows['confidence'] >= 1 - LEVEL).sum()})"
        if rows["difference"].isna().all():
            return kept
        return f"+{(significant < 0).sum()} -{(significant > 0).sum()} {kept}"

    groups = results.groupby(["model", "asset"], sort=False)
    return markdown(groups[["difference", "p_value", "confidence"]].apply(cell), "asset")


def summaries(results: pd.DataFrame) -> list[str]:
    """Sum up the whole period, for each loss and each way to estimate the models."""
    whole = results[results["period"] == "all"]
    qlike, rolling = whole["loss"] == "qlike", whole["estimation"] == "rolling"
    tables = {
        f"QLIKE, models estimated on {sample(False)}": whole[qlike & rolling],
        f"QLIKE, models estimated on {sample(True)}": whole[qlike & ~rolling],
        f"MSE, models estimated on {sample(False)}": whole[~qlike & rolling],
    }
    return [f"{title}:\n\n{summary(rows)}" for title, rows in tables.items() if len(rows)]


def details(results: pd.DataFrame, columns: str) -> str:
    """Show the gap of each model with the reference."""

    def cell(row: pd.Series) -> str:
        if pd.isna(row["p_value"]):
            text = f"{row['score']:.4f}"
        else:
            p = "p < 0.001" if row["p_value"] < 0.001 else f"p = {row['p_value']:.3f}"
            text = f"{row['difference']:+.4f} ({p})"
        return f"**{text}**" if row["confidence"] >= 1 - LEVEL else text

    return markdown(results.set_index(["model", columns]).apply(cell, axis=1), columns)


def report(results: pd.DataFrame, notes: dict[str, list[str]]) -> str:
    """Write the main results, with the protocol and the limits."""
    qlike, rolling = results["loss"] == "qlike", results["estimation"] == "rolling"
    sections = []
    for asset, lines in notes.items():
        title = f"### {asset}, {ASSETS[asset]}" if asset in ASSETS else f"### {asset}"
        sections += [title, "\n".join(f"- {line}" for line in lines)]
        rows = results[qlike & rolling & (results["asset"] == asset)]
        if rows.empty:
            continue
        rows = rows.assign(sessions=rows["horizon"].map("{} ahead".format))
        whole, spread = rows["period"] == "all", rows["measure"] == "range"
        sections += [
            f"By horizon, measured with the range:\n\n{details(rows[whole & spread], 'sessions')}",
            f"By horizon, measured with squared returns:\n\n"
            f"{details(rows[whole & ~spread], 'sessions')}",
            f"By period, 1 session ahead, measured with the range:\n\n"
            f"{details(rows[(rows['horizon'] == 1) & spread], 'period')}",
        ]
    return TEXT.format(
        models=", ".join(results["model"].unique()),
        refit=REFIT_EVERY,
        train=TRAIN_SIZE,
        reference=REFERENCE.name,
        level=LEVEL,
        significance=SIGNIFICANCE,
        software=software(),
        count=2 * len(HORIZONS),
        summaries="\n\n".join(summaries(results)),
        assets="\n\n".join(sections),
    )


def software() -> str:
    """List the versions behind the numbers."""
    names = ("volatilitylab", "arch", "numpy", "pandas", "scipy")
    versions = [f"{name} {version(name)}" for name in names]
    origin = json.loads(distribution("volatilitylab").read_text("direct_url.json") or "{}")
    commit = origin.get("vcs_info", {}).get("commit_id")
    if commit:
        versions[0] += f" at commit {commit[:7]}"
    return ", ".join([f"Python {platform.python_version()}", *versions])


def compare_all(runs: list[tuple[MarketData, bool]]) -> list[tuple[pd.DataFrame, list[str]]]:
    """Run :func:`compare` in parallel. A run that fails has an empty table."""
    print(f"Comparing {len(MODELS)} models in {len(runs)} runs, in a few minutes", flush=True)
    began, outcomes = time.perf_counter(), {}
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool:
        tasks = {pool.submit(compare, *run): place for place, run in enumerate(runs)}
        for task in as_completed(tasks):
            data, expanding = runs[tasks[task]]
            try:
                outcomes[tasks[task]] = task.result()
            except VolatilityLabError as error:
                outcomes[tasks[task]] = pd.DataFrame(), [f"no result: {explain(error)}"]
            seconds = time.perf_counter() - began
            print(
                f"{len(outcomes)}/{len(runs)} {data.symbol}, {sample(expanding)}, {seconds:.0f} s",
                flush=True,
            )
    return [outcomes[place] for place in range(len(runs))]


def sample(expanding: bool) -> str:
    """Name the returns used to estimate the models."""
    return "every past return" if expanding else f"the last {TRAIN_SIZE} returns"


def main() -> None:
    """Read the data, compare the models and write the results."""
    parser = argparse.ArgumentParser(description="Compare volatility models with GARCH(1,1).")
    parser.add_argument("assets", nargs="*", help="Yahoo symbols, snapshot ids or 'sample'")
    parser.add_argument("--output", type=Path, default=Path("garch-benchmark"))
    options = parser.parse_args()
    store = SnapshotStore(options.output / "snapshots")

    datasets, notes = [], {}
    for name in options.assets or ASSETS:
        print(f"Reading {name}", flush=True)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DataQualityWarning)
                data = read(name, store)
        except Exception as error:
            print(f"{name} is left out: {error}", flush=True)
            continue
        first, last = (data.bars.index[place].date() for place in (0, -1))
        quality = "; ".join(line.removeprefix("- ") for line in str(data.quality).splitlines())
        print(f"{data.symbol}: {quality}", flush=True)
        factor = rescaled(range_variance(data), data.returns).name.rpartition(" ")[2]
        notes[data.symbol] = [
            f"Prices from {first} to {last}, source `{data.provenance.source}` "
            f"({data.provenance.license_note}).",
            f"Snapshot `{store.save(data)}`.",
            f"Quality: {quality}.",
            f"Range multiplied by {factor}.",
        ]
        datasets.append(data)

    runs = [(data, expanding) for expanding in (False, True) for data in datasets]
    tables = []
    for (data, expanding), (table, messages) in zip(runs, compare_all(runs), strict=True):
        tables.append(table)
        if len(table):
            dates = "{forecasts} forecasts from {first} to {last}".format(**table.iloc[0])
            messages = [dates, *messages]
        notes[data.symbol] += [
            f"Estimated on {sample(expanding)}: {message}." for message in messages
        ]
    if not any(map(len, tables)):
        raise SystemExit("nothing to compare")

    results = pd.concat(tables, ignore_index=True)
    results.to_csv(options.output / "results.csv", index=False, float_format="%.10g")
    # A model can be missing for the first asset, and the tables follow the order of the rows.
    order = {model.name: place for place, model in enumerate(MODELS)}
    results = results.sort_values("model", key=lambda names: names.map(order), kind="stable")
    path = options.output / "report.md"
    path.write_text(report(results, notes), encoding="utf-8")
    print(f"\n{summaries(results)[0]}\n\nReport: {path.resolve()}")


if __name__ == "__main__":
    main()
