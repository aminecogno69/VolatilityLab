"""Does a more complex model forecast volatility better than GARCH(1,1)?

    python experiments/volatility_forecasting/garch_benchmark.py

It downloads daily returns from sources that allow anyone to publish statistics about them, and
compares six models on several assets, horizons and periods. The results go to the folder
``garch-benchmark``:

- ``report.md``: the protocol, the main results and their limits.
- ``results.csv``: every score and every test.
- ``downloads``: the exact files, which the next run in this folder uses again.

Pass Yahoo symbols instead, such as ``SPY GLD``, to use prices with a high and a low. They need the
``yahoo`` extra and are for personal use only. The exact prices go to ``snapshots``, and a snapshot
id can replace a symbol. Pass ``sample`` to try the script offline, on synthetic prices.

``benchmark_changes.py``, in the same folder, compares the results with the published ones.
"""

import argparse
import hashlib
import io
import json
import os
import platform
import re
import ssl
import time
import urllib.request
import warnings
import zipfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from functools import partial
from importlib.metadata import distribution, version
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import truststore

from volatilitylab import MarketData
from volatilitylab.core import (
    DataError,
    DataQualityWarning,
    ModelError,
    ModelWarning,
    TradingCalendar,
    VolatilityLabError,
)
from volatilitylab.forecasting import (
    Evaluation,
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

START, END = "1990-07-01", "2025-12-31"
YAHOO_START = "2005-01-01"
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
    "to 2004": (None, "2004-12-31"),
    "2005 to 2014": ("2005-01-01", "2014-12-31"),
    "2015 to 2019": ("2015-01-01", "2019-12-31"),
    "from 2020": ("2020-01-01", None),
}
SHORTEST_PERIOD = 250
LEVEL, SIGNIFICANCE = 0.90, 0.05
MEASURES = {
    "squared return": "squared returns",
    "range": "the range, which is the squared overnight return plus the Parkinson variance of the "
    "session, multiplied by a constant so that both have the same mean",
}


@dataclass(frozen=True)
class Asset:
    """Returns to forecast, measures of what happened, and what the reader must know."""

    name: str
    returns: pd.Series
    measures: dict[str, pd.Series]
    notes: list[str]


def stock_market(content: bytes) -> pd.Series:
    """Log returns of a whole market, dividends included, in the layout of Kenneth French."""
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        lines = archive.read(archive.namelist()[0]).decode("latin-1").splitlines()
    (header,) = (line for line in lines if "Mkt-RF" in line)
    rows = [line.split(",") for line in lines if re.match(r"\s*\d{8}\s*,", line)]
    table = pd.DataFrame(rows, columns=[name.strip() for name in header.split(",")])
    percent = table[["Mkt-RF", "RF"]].astype(float)
    if (percent <= -99).any(axis=None):
        raise DataError("some returns are missing")
    dates = pd.to_datetime(table.iloc[:, 0].str.strip(), format="%Y%m%d")
    return pd.Series(np.log1p(percent.sum(axis=1).to_numpy() / 100), pd.DatetimeIndex(dates))


def exchange_rate(content: bytes, currency: str) -> pd.Series:
    """Log returns of a currency in US dollars, from the reference rates of the ECB."""
    table = pd.read_csv(io.BytesIO(content), compression="zip", index_col="Date", parse_dates=True)
    rates = table.sort_index()
    dollars = rates["USD"] if currency == "EUR" else rates["USD"] / rates[currency]
    return np.log(dollars.dropna()).diff().iloc[1:]


def between_sessions(returns: pd.Series, exchanges: dict[str, str]) -> pd.Series:
    """Add the return of the days without any open exchange to the next session."""
    first, last = returns.index[[0, -1]]
    sessions = [TradingCalendar(code).sessions(first, last) for code in exchanges]
    is_open = np.any([returns.index.isin(dates) for dates in sessions], axis=0)
    return returns.groupby(returns.index.to_series().where(is_open).bfill()).sum()


@dataclass(frozen=True)
class Source:
    """File whose terms allow anyone to publish statistics about it.

    ``exchanges`` gives the codes and the cities of the main exchanges, when the file also has a
    return for the days when they are closed.
    """

    title: str
    url: str
    read: Callable[[bytes], pd.Series]
    note: str
    exchanges: dict[str, str] = field(default_factory=dict)
    start: str = START


def french(title: str, name: str, exchanges: dict[str, str], start: str = START) -> Source:
    """Stock market of the library of Kenneth French."""
    return Source(
        title,
        f"https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip",
        stock_market,
        "Source: data library of Kenneth R. French. Return of the stocks that it covers, weighted "
        "by value, in US dollars and rounded to 0.01%. The library allows statistics, but no copy "
        "of its data",
        exchanges,
        start,
    )


def ecb(title: str, currency: str) -> Source:
    """Exchange rate published by the European Central Bank."""
    return Source(
        title,
        "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip",
        partial(exchange_rate, currency=currency),
        "Source: ECB statistics, euro reference rates at 14:15 CET",
    )


OPEN = {
    "US": french("US stocks", "F-F_Research_Data_Factors_daily", {}),
    "Europe": french(
        "European stocks",
        "Europe_3_Factors_Daily",
        {"XLON": "London", "XFRA": "Frankfurt", "XPAR": "Paris", "XSWX": "Zurich"},
    ),
    # The calendar of Tokyo starts in 1997.
    "Japan": french("Japanese stocks", "Japan_3_Factors_Daily", {"XTKS": "Tokyo"}, "1997-01-01"),
    "Pacific": french(
        "Asia-Pacific stocks without Japan",
        "Asia_Pacific_ex_Japan_3_Factors_Daily",
        {"XASX": "Sydney", "XHKG": "Hong Kong", "XSES": "Singapore"},
    ),
    "Euro": ecb("Euro in US dollars", "EUR"),
    "Yen": ecb("Yen in US dollars", "JPY"),
}

TEXT = """# GARCH benchmark

Does a more complex model forecast volatility better than GARCH(1,1)?

## Protocol

- **Data:** daily returns, with the dividends of stocks and funds. The source and the dates are
  given for each asset.
- **Forecasts:** mean variance of the next 1, 5 and 21 sessions, made every session with only the
  returns known that day.
- **Models:** {models}. The GARCH family has a constant mean and normal shocks.
- **Estimation:** every {refit} sessions, on the last {train} returns. The tests need a constant
  size, because some models contain others. A second run uses every past return. When an estimation
  fails, the model keeps its previous parameters, and the notes of the asset say how often.
- **What happened** is measured with {measures}.
- **Score:** QLIKE, the lower the better. `results.csv` also has the MSE.
- **Tests:** Diebold-Mariano against {reference}, and a {level:.0%} model confidence set. It is
  made to contain the best model nine times out of ten, and does so less often with extreme returns.
- **Costs:** none, because nothing is traded. This is not a trading performance.
- **Software:** {software}.

The estimation changed after earlier runs on the open data. The limits of the EGARCH search were
chosen because it had no usable estimate for US stocks from 1990 to 1994. The returns are now
divided by their standard deviation, because the estimates depended on their unit. The estimation
now searches from several points, because one search could end on a poor estimate. The power of an
APARCH is now 1 or more, because rounding could choose a lower one. The points were chosen by the
likelihood on invented markets and on bitcoin, never by a score of this benchmark. The other
settings were not tuned.

## Summary

Each cell sums up {horizons} comparisons{each}, one for each horizon. `+2 -1 (3)` means
significantly better than {reference} twice, significantly worse once, and 3 times in the confidence
set. The threshold is {significance:.0%}. The comparisons of a cell share the same returns, so they
are not separate proofs. A model can be significantly worse and still be in the set, because only
the set allows for the number of models.

{summaries}

## Which gaps are not reliable

The tables above come from the usual test. Here, a gap counts only when three tests agree on it,
with QLIKE. `+2 -1 ?1` means better than {reference} twice, worse once, and one answer that is not
reliable. Statistical inference is not reliable when there are fewer than 1,000 forecasts, when the
gap between two forecasts lasts too long for their number, or when one test finds a gap at 5% and
another does not. These criteria never prove that an inference is reliable: a gap describes the
period studied. `results.csv` has the p-value of each test.

{reliable}

## Results by asset

The first line is the QLIKE of {reference}. The others are the gap with it, negative when the
model is better, and the p-value of the test. Bold values are in the confidence set.

{assets}

## Limits

- Volatility is never observed, and its measures are noisy: a real gap can go unnoticed.{constant}
- Forecasts of 21 sessions overlap: 1,000 of them hold fewer than 50 independent ones.
- Each p-value covers one comparison. Without any real gap, one in twenty would still be below 5%.
- The models see the latest version of each return, even if it was corrected later. A later download
  can therefore give slightly different numbers.
- The assets were chosen today. Markets that disappeared are not represented.
- Another computer can give slightly different numbers, because a search can end at another point.
- Other settings, such as Student t shocks or another window, can change the ranking.
"""


def read(name: str, folder: Path) -> Asset:
    """Read an open source, the synthetic sample, a snapshot or a Yahoo symbol."""
    if name in OPEN:
        return published(name, folder / "downloads")
    store = SnapshotStore(folder / "snapshots")
    if name == "sample":
        data = load_sample()
    elif (store.root / name).is_dir():
        data = store.load(name)
    else:
        calendar = "24/7" if name.endswith("-USD") else "XNYS"
        data = MarketData.from_yahoo(name, start=YAHOO_START, end=END, calendar=calendar)
    return priced(data, [f"Snapshot `{store.save(data)}`"])


def published(name: str, folder: Path) -> Asset:
    """Read an open source, and keep its file for the next run."""
    source = OPEN[name]
    path = folder / source.url.rpartition("/")[2]
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        try:
            content = download(source.url)
        except OSError as error:
            raise DataError(f"{error}. You can also save {source.url} in {folder}") from error
        source.read(content)  # an error page must not be kept
        path.write_bytes(content)
    content = path.read_bytes()
    returns = source.read(content).loc[source.start : END]
    notes = [source.note, f"File {source.url}, SHA-256 `{hashlib.sha256(content).hexdigest()}`"]
    if source.exchanges:
        weekdays = len(returns)
        returns = between_sessions(returns, source.exchanges)
        notes.append(
            f"The file also has {weekdays - len(returns)} weekdays without an open exchange "
            f"({', '.join(source.exchanges.values())}). Their return is added to the next session"
        )
        if len(source.exchanges) > 1:
            notes.append("When only some exchanges are open, the return mixes new and old prices")
    first, last = (returns.index[place].date() for place in (0, -1))
    return Asset(
        name,
        returns,
        {"squared return": squared_returns(returns)},
        [
            f"{len(returns)} returns from {first} to {last}",
            f"Quality: {quality(returns)}",
            *notes,
        ],
    )


def quality(returns: pd.Series) -> str:
    """Give the numbers that reveal missing days, or days when the market was closed."""
    days = returns.index.to_series().diff().dt.days.iloc[1:]
    a_year = round(len(returns) / days.sum() * 365.25)
    flat = (returns.abs() < 0.00005).sum()
    return f"{a_year} returns a year, {flat} below 0.005%, longest gap in days: {days.max():.0f}"


def download(url: str) -> bytes:
    """Download a file, and trust the same certificates as the computer.

    On macOS, the Python that uv installs has a shorter list, where the ECB is missing.
    """
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with urllib.request.urlopen(url, timeout=60, context=context) as response:
        content: bytes = response.read()
    return content


def priced(data: MarketData, notes: list[str]) -> Asset:
    """Use prices with a high and a low, which give a second measure."""
    span = range_variance(data)
    scaled = rescaled(span, data.returns)
    first, last = (data.bars.index[place].date() for place in (0, -1))
    quality = "; ".join(line.removeprefix("- ") for line in str(data.quality).splitlines())
    return Asset(
        data.symbol,
        data.returns,
        {"range": scaled, "squared return": squared_returns(data.returns)},
        [
            f"Prices from {first} to {last}, source `{data.provenance.source}` "
            f"({data.provenance.license_note})",
            f"Quality: {quality}",
            f"Range multiplied by {scaled.name.rpartition(' ')[2]}",
            *notes,
        ],
    )


def forecast(asset: Asset, expanding: bool) -> tuple[RollingForecasts, list[str]]:
    """Make the forecasts of every model, and list the failures and the warnings."""
    results, messages = [], []
    for model in MODELS:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ModelWarning)
            try:
                result = walk_forward(
                    [model],
                    asset.returns,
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


def compare(asset: Asset, expanding: bool) -> tuple[pd.DataFrame, list[str]]:
    """Return one row per comparison and model, and the messages of :func:`forecast`."""
    forecasts, messages = forecast(asset, expanding)
    rows = []
    for (measure, proxy), horizon in product(asset.measures.items(), HORIZONS):
        whole = forecasts.evaluate(proxy, horizon=horizon)
        for (period, (start, end)), loss in product(PERIODS.items(), ("qlike", "mse")):
            if len(whole.forecasts.loc[start:end]) < SHORTEST_PERIOD:
                continue
            part = whole.between(start, end)
            scores = part.losses(loss).mean()
            confidence = part.confidence_set(loss).p_values
            for model in part.forecasts:
                row = {
                    "asset": asset.name,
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
                    if loss == "qlike":
                        row |= judge(part, model)
                rows.append(row)
    return pd.DataFrame(rows), messages


def judge(part: Evaluation, model: str) -> dict[str, float | str]:
    """Ask the three tests of the library whether the gap with the reference can be trusted."""
    try:
        found = part.compare(model, REFERENCE.name)
    except ModelError:  # A short period does not hold enough blocks for a long horizon.
        return {"answer": "not reliable"}
    return {
        "cautious_p_value": found.cautious.p_value,
        "blocks_p_value": found.blocks.p_value,
        "memory": found.memory,
        "answer": found.answer,
    }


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


def answers(results: pd.DataFrame) -> str:
    """Count the answers of the three tests."""

    def cell(rows: pd.DataFrame) -> str:
        better = rows["difference"] < 0
        gap, refused = rows["answer"] == "gap", rows["answer"] == "not reliable"
        return f"+{(gap & better).sum()} -{(gap & ~better).sum()} ?{refused.sum()}"

    others = results[results["difference"].notna()]
    groups = others.groupby(["model", "asset"], sort=False)
    return markdown(groups[["difference", "answer"]].apply(cell), "asset")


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


def reliable(results: pd.DataFrame) -> list[str]:
    """Sum up the answers of the three tests on the whole period, with QLIKE."""
    whole = results[(results["period"] == "all") & (results["loss"] == "qlike")]
    tables = {
        f"Models estimated on {sample(expanding)}": whole[whole["estimation"] == name]
        for expanding, name in ((False, "rolling"), (True, "expanding"))
    }
    return [f"{title}:\n\n{answers(rows)}" for title, rows in tables.items() if len(rows)]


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
        title = OPEN[asset].title if asset in OPEN else asset
        sections += [f"### {title}", "\n".join(f"- {line}." for line in lines)]
        rows = results[qlike & rolling & (results["asset"] == asset)]
        if rows.empty:
            continue
        rows = rows.assign(sessions=rows["horizon"].map("{} ahead".format))
        measures = list(rows["measure"].unique())
        for measure in measures:
            whole = rows[(rows["period"] == "all") & (rows["measure"] == measure)]
            sections.append(
                f"By horizon, measured with the {measure}:\n\n{details(whole, 'sessions')}"
            )
        nearest = rows[(rows["horizon"] == 1) & (rows["measure"] == measures[0])]
        sections.append(
            f"By period, 1 session ahead, measured with the {measures[0]}:\n\n"
            f"{details(nearest, 'period')}"
        )
    measures = [measure for measure in MEASURES if measure in set(results["measure"])]
    several = len(measures) > 1
    return TEXT.format(
        models=", ".join(results["model"].unique()),
        refit=REFIT_EVERY,
        train=TRAIN_SIZE,
        reference=REFERENCE.name,
        level=LEVEL,
        significance=SIGNIFICANCE,
        software=software(),
        measures=", and with ".join(MEASURES[measure] for measure in measures),
        horizons=len(HORIZONS),
        each=" per measure" if several else "",
        constant=" The constant applied to the range uses every date." if several else "",
        summaries="\n\n".join(summaries(results)),
        reliable="\n\n".join(reliable(results)),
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


def compare_all(runs: list[tuple[Asset, bool]]) -> list[tuple[pd.DataFrame, list[str]]]:
    """Run :func:`compare` in parallel. A run that fails has an empty table."""
    print(f"Comparing {len(MODELS)} models in {len(runs)} runs, in about 15 minutes", flush=True)
    began, outcomes = time.perf_counter(), {}
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool:
        tasks = {pool.submit(compare, *run): place for place, run in enumerate(runs)}
        for task in as_completed(tasks):
            asset, expanding = runs[tasks[task]]
            try:
                outcomes[tasks[task]] = task.result()
            except VolatilityLabError as error:
                outcomes[tasks[task]] = pd.DataFrame(), [f"no result: {explain(error)}"]
            seconds = time.perf_counter() - began
            print(
                f"{len(outcomes)}/{len(runs)} {asset.name}, {sample(expanding)}, {seconds:.0f} s",
                flush=True,
            )
    return [outcomes[place] for place in range(len(runs))]


def sample(expanding: bool) -> str:
    """Name the returns used to estimate the models."""
    return "every past return" if expanding else f"the last {TRAIN_SIZE} returns"


def main() -> None:
    """Read the data, compare the models and write the results."""
    parser = argparse.ArgumentParser(description="Compare volatility models with GARCH(1,1).")
    parser.add_argument(
        "assets", nargs="*", help=f"{', '.join(OPEN)}, Yahoo symbols, snapshot ids or 'sample'"
    )
    parser.add_argument("--output", type=Path, default=Path("garch-benchmark"))
    options = parser.parse_args()

    assets = []
    for name in options.assets or OPEN:
        print(f"Reading {name}", flush=True)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DataQualityWarning)
                asset = read(name, options.output)
        except Exception as error:
            print(f"{name} is left out: {error}", flush=True)
            continue
        print(f"{asset.name}: {asset.notes[0]}", flush=True)
        assets.append(asset)

    runs = [(asset, expanding) for expanding in (False, True) for asset in assets]
    tables, notes = [], {asset.name: list(asset.notes) for asset in assets}
    for (asset, expanding), (table, messages) in zip(runs, compare_all(runs), strict=True):
        tables.append(table)
        if len(table):
            dates = "{forecasts} forecasts from {first} to {last}".format(**table.iloc[0])
            messages = [dates, *messages]
        notes[asset.name] += [
            f"Estimated on {sample(expanding)}: {message}" for message in messages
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
