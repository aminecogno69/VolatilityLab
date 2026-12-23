"""Do intraday prices or machine learning forecast the volatility of bitcoin better than GARCH(1,1)?

    uv run --extra ml experiments/volatility_forecasting/bitcoin_benchmark.py

It downloads a fixed version of the minute prices of Bitstamp (150 MB) and compares six models at
three horizons, in about twelve minutes on four cores. Anyone may publish the results, with the
credits and the licence that the report gives. They go to the folder ``bitcoin-benchmark``:

- ``report.md``: the protocol, every table and the limits.
- ``results.csv``: every score and every test.
- ``downloads``: the exact files, which the next run in this folder uses again.
"""

import argparse
import hashlib
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from importlib.metadata import version
from itertools import product
from pathlib import Path

import pandas as pd
from garch_benchmark import download, markdown, software

from volatilitylab import IntradayData
from volatilitylab.core import DataError, DataQualityWarning, ModelWarning, VolatilityModel
from volatilitylab.forecasting import (
    BoostedModel,
    Evaluation,
    RollingForecasts,
    range_variance,
    realized_variance,
    rescaled,
    squared_returns,
    walk_forward,
)
from volatilitylab.volatility import GARCHModel, HARModel

DATASET = "https://github.com/ff137/bitstamp-btcusd-minute-data"
RELEASE = "bitstamp-btcusd-1m-2026-11"
FILES = {
    "historical/btcusd_bitstamp_1min_2012-2025.csv.gz": (
        "1be152060b39327b669cbed236eeb283191fadaf3862f76c1e974be54ceb1a20"
    ),
    "updates/btcusd_bitstamp_1min_latest.csv": (
        "f4a24a34123fcbb206551b73ad13842f9398c3d0628049488b620d6011dee494"
    ),
}
CREDITS = (
    '"Zielak (mczielinski), Bitcoin Historical Data, Kaggle" until 7 January 2025 (CC BY-SA 4.0), '
    'then "Bitstamp BTC/USD minute data, github.com/ff137/bitstamp-btcusd-minute-data" (CC BY 4.0)'
)

# Dates of the returns. The first forecast comes after 1,000 of them, so no forecast is in both.
PERIODS = {"recent": ("2018-01-01", "2026-11-30"), "early": ("2013-03-01", "2020-09-26")}
SEEN = "21 December 2026"  # the last price that was used to develop the library
HORIZONS = (1, 5, 21)
TRAIN_SIZE, REFIT_EVERY = 1000, 21
SHORTEST_YEAR = 250
ONE_DAY = pd.Timedelta(days=1)
LEVEL = 0.90
GARCH, HAR = "GARCH(1,1)", "HAR(1,5,22) on 5-minute variance"


@dataclass(frozen=True)
class Period:
    """Returns to forecast, the two measures that the models read, and what the reader must know."""

    name: str
    returns: pd.Series
    variance: pd.Series
    span: pd.Series
    notes: tuple[str, ...]


def models(period: Period) -> list[VolatilityModel]:
    """Models to compare. The first one is the reference."""
    garch, har = GARCHModel(), HARModel(period.variance)
    longest = max(HORIZONS)
    return [
        garch,
        BoostedModel(garch, horizon=longest),
        HARModel(period.span),
        har,
        BoostedModel(garch, horizon=longest, measure=period.variance),
        BoostedModel(har, horizon=longest),
    ]


def fetch(name: str, folder: Path) -> Path:
    """Download a file of the dataset once, and check that it is the expected version."""
    path = folder / name.rpartition("/")[2]
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        url = f"{DATASET.replace('github.com', 'raw.githubusercontent.com')}/{RELEASE}/data/{name}"
        print(f"Downloading {url}", flush=True)
        path.write_bytes(download(url))
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != FILES[name]:
        raise DataError(f"{path} is not the expected version, delete it to download it again")
    return path


def read(name: str, minutes: pd.DataFrame) -> Period:
    """Measure the variance of each day of a period."""
    start, end = (pd.Timestamp(day, tz="UTC") for day in PERIODS[name])
    first = start - ONE_DAY  # the first return needs the last price of the day before
    seconds = minutes["timestamp"]
    chosen = minutes[(seconds >= first.timestamp()) & (seconds < (end + ONE_DAY).timestamp())]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DataQualityWarning)  # the notes give what matters
        data = IntradayData.from_frame(
            chosen,
            symbol="BTC-USD",
            calendar="24/7",
            stamped="start",
            timestamp_unit="s",
            license_note=CREDITS,
        )
        daily = data.daily()
    span = range_variance(daily).rename("range")
    variance = realized_variance(data, "5min").rename("5-minute variance").loc[span.index]
    moved = (variance > 0) & (span > 0)
    returns = daily.returns[moved]
    gaps = sum(issue.count for issue in data.quality.issues if issue.code == "long_gap")
    excess = variance[moved].mean() / squared_returns(returns).mean()
    notes = [
        f"{len(returns):,} daily returns, from {start.date()} to {end.date()}",
        f"The 5-minute variance is {excess:.2f} times the squared return on average",
        f"{(chosen['volume'] == 0).mean():.0%} of the minutes have no trade, and {gaps} days have "
        "more than an hour in a row without one",
    ]
    if not moved.all():
        days = ", ".join(str(day.date()) for day in moved.index[~moved])
        notes.append(f"Days left out, because the price never moved: {days}")
    return Period(name, returns, variance[moved], span[moved], tuple(notes))


def forecast(period: Period, expanding: bool, place: int) -> tuple[RollingForecasts, list[str]]:
    """Make the forecasts of one model, and list its warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ModelWarning)
        result = walk_forward(
            [models(period)[place]],
            period.returns,
            horizon=max(HORIZONS),
            train_size=TRAIN_SIZE,
            expanding=expanding,
            refit_every=REFIT_EVERY,
        )
    return result, [str(item.message) for item in caught]


def forecast_all(
    periods: list[Period],
) -> dict[tuple[str, bool], tuple[RollingForecasts, list[str]]]:
    """Make every forecast in parallel, and join the models of each run."""
    runs = list(product(periods, (False, True)))
    places = range(len(models(periods[0])))
    print(f"Comparing {len(places)} models in {len(runs)} runs", flush=True)
    began, done = time.perf_counter(), {}
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool:
        tasks = {
            pool.submit(forecast, period, expanding, place): (period.name, expanding, place)
            for place in reversed(places)  # the slowest models first
            for period, expanding in runs
        }
        for task in as_completed(tasks):
            done[tasks[task]] = task.result()
            print(f"{len(done)}/{len(tasks)}, {time.perf_counter() - began:.0f} s", flush=True)
    joined = {}
    for period, expanding in runs:
        results = [done[period.name, expanding, place] for place in places]
        variance = pd.concat([result.variance for result, _ in results], axis=1)
        messages = [message for _, texts in results for message in texts]
        joined[period.name, expanding] = replace(results[0][0], variance=variance), messages
    return joined


def scores(result: Evaluation, loss: str) -> list[dict[str, object]]:
    """Score of each model, and its tests against the two references."""
    losses = result.losses(loss).mean()
    confidence = result.confidence_set(loss).p_values
    rows = []
    for model in result.forecasts:
        row = {
            "loss": loss,
            "model": model,
            "first": result.forecasts.index[0].date(),
            "last": result.forecasts.index[-1].date(),
            "forecasts": len(result.forecasts),
            "score": losses[model],
            "confidence": confidence[model],
        }
        for label, reference in (("garch", GARCH), ("har", HAR)):
            if model != reference:
                test = result.diebold_mariano(model, reference, loss)
                row[f"{label}_difference"] = test.mean_difference
                row[f"{label}_statistic"] = test.statistic
                row[f"{label}_p_value"] = test.p_value
        rows.append(row)
    return rows


def compare(period: Period, expanding: bool, forecasts: RollingForecasts) -> pd.DataFrame:
    """Return one row per comparison and model, for the whole period and for each year."""
    measures = {
        "squared return": squared_returns(period.returns),
        "5-minute variance": rescaled(period.variance, period.returns),
    }
    rows = []
    for (measure, proxy), horizon in product(measures.items(), HORIZONS):
        whole = forecasts.evaluate(proxy, horizon=horizon)
        years = whole.forecasts.index.year
        parts = {"all": whole}
        for year in sorted(set(years)):
            if (years == year).sum() >= SHORTEST_YEAR:
                parts[str(year)] = whole.between(f"{year}-01-01", f"{year}-12-31")
        for (dates, part), loss in product(parts.items(), ("qlike", "mse")):
            settings = {
                "period": period.name,
                "estimation": "expanding" if expanding else "rolling",
                "measure": measure,
                "horizon": horizon,
                "dates": dates,
            }
            rows += [settings | row for row in scores(part, loss)]
    return pd.DataFrame(rows)


TEXT = """# Bitcoin benchmark

Do intraday prices or machine learning forecast the volatility of bitcoin better than GARCH(1,1)?

## Protocol

- **Data:** price of bitcoin in US dollars on Bitstamp, every minute, from version `{release}` of
  {dataset}.
- **Licence of the data and of these results:** CC BY-SA 4.0. Credits: {credits}.
- **Returns:** from midnight to midnight, UTC.
- **Forecasts:** mean variance of the next 1, 5 and 21 days, made every day with only the prices
  known that day.
- **Models that read daily returns:** `{names[0]}`, the reference, and `{names[1]}`.
- **Model that reads the open, high, low and close of each day:** `{names[2]}`.
- **Models that read the sum of the squared 5-minute returns of each day:** `{names[3]}`, known as
  HAR-RV, `{names[4]}` and `{names[5]}`.
- **Trees:** boosted decision trees correct the forecasts of a model. When they find nothing to
  correct, the forecasts stay the same and the gap is zero.
- **Estimation:** every {refit} days, on the last {train:,} returns. A second run uses every past
  return.
- **What happened** is measured with squared returns, and with the 5-minute variance multiplied by a
  constant so that both have the same mean.
- **Scores:** QLIKE and MSE, the lower the better.
- **Tests:** Diebold-Mariano, and a {level:.0%} model confidence set, which contains the best model
  nine times out of ten.
- **Costs:** none, because nothing is traded. This is not a trading performance.
- **Software:** {software}.

Each table gives the score of the reference, then the gap of the other models with it, and the
p-value of the test. A negative gap is better. QLIKE gaps are differences, and MSE gaps are
percentages. Bold values are in the confidence set.

{periods}

## Limits

- The library was developed with the prices of this exchange at hand, until {seen}. HAR works on the
  variance and not on its logarithm, and the trees end with a line that corrects their level, partly
  because of what they gave here. Only later prices can give a fully independent test.
- This is one asset on one exchange. It says nothing about the others.
- HAR keeps its usual lags of 1, 5 and 22 days, made for markets that close on weekends.
- Volatility is never observed, and its measures are noisy: a real gap can go unnoticed. The
  constant applied to the 5-minute variance uses every date of the period.
- Forecasts of 21 days overlap: 1,000 of them hold fewer than 50 independent ones.
- Each p-value covers one comparison. Without any real gap, one in twenty would still be below 5%.
- When trades are rare, the 5-minute variance is too high. A minute without a trade can also be an
  outage of the exchange.
- The estimation of GARCH can stop at parameters that are not the most likely ones. Another computer
  can stop at other ones, and give slightly different numbers.
- Nobody outside the project has validated these results.
"""
TITLES = {
    "recent": "Prices since 2018",
    "early": "Prices from March 2013 to September 2020",
}


def table(rows: pd.DataFrame, against: str, columns: str = "ahead") -> str:
    """Show the gap of each model with a reference."""
    reference = {"garch": GARCH, "har": HAR}[against]
    ahead = rows["horizon"].map(lambda days: f"{days} day{'s' if days > 1 else ''}")
    rows = rows.assign(ahead=ahead)
    base = rows[rows["model"] == reference].set_index(columns)["score"]

    def cell(row: pd.Series) -> str:
        gap, relative = row[f"{against}_difference"], row["loss"] == "mse"
        if row["model"] == reference:
            text = f"{row['score']:.3e}" if relative else f"{row['score']:.4f}"
        else:
            chance = row[f"{against}_p_value"]
            p = "p < 0.001" if chance < 0.001 else f"p = {chance:.3f}"
            text = f"{gap / base[row[columns]]:+.1%}" if relative else f"{gap:+.4f}"
            text += f" ({p})"
        return f"**{text}**" if row["confidence"] >= 1 - LEVEL else text

    return markdown(
        rows.assign(cell=rows.apply(cell, axis=1)).set_index(["model", columns])["cell"], columns
    )


def section(period: Period, results: pd.DataFrame, messages: list[str]) -> str:
    """Tables of one period, from the most to the least important."""
    rows = results[results["period"] == period.name]
    whole = rows[rows["dates"] == "all"]

    def pick(estimation: str, measure: str, loss: str, table: pd.DataFrame = whole) -> pd.DataFrame:
        return table[
            (table["estimation"] == estimation)
            & (table["measure"] == measure)
            & (table["loss"] == loss)
        ]

    main = pick("rolling", "squared return", "qlike")
    near = rows[(rows["horizon"] == 1) & (rows["dates"] != "all")]
    intraday = pick("rolling", "5-minute variance", "qlike")
    tables = [
        ("QLIKE with squared returns, against GARCH(1,1)", table(main, "garch")),
        ("QLIKE with squared returns, against HAR-RV", table(main, "har")),
        ("QLIKE with the 5-minute variance, against GARCH(1,1)", table(intraday, "garch")),
        ("QLIKE with the 5-minute variance, against HAR-RV", table(intraday, "har")),
        (
            "MSE with squared returns, against GARCH(1,1)",
            table(pick("rolling", "squared return", "mse"), "garch"),
        ),
        (
            "QLIKE with squared returns, against GARCH(1,1), one day ahead, by year",
            table(pick("rolling", "squared return", "qlike", near), "garch", "dates"),
        ),
        (
            "QLIKE with squared returns, against GARCH(1,1), when the models use every past return",
            table(pick("expanding", "squared return", "qlike"), "garch"),
        ),
    ]
    first = main.iloc[0]
    made = f"{first['forecasts']:,} forecasts one day ahead"
    notes = [*period.notes, f"{made}, made from {first['first']} to {first['last']}", *messages]
    lines = "\n".join(f"- {note}." for note in notes)
    shown = "\n\n".join(f"{title}:\n\n{text}" for title, text in tables)
    return f"## {TITLES[period.name]}\n\n{lines}\n\n{shown}"


def report(periods: list[Period], results: pd.DataFrame, messages: dict[str, list[str]]) -> str:
    """Write the protocol, every table and the limits."""
    return TEXT.format(
        release=RELEASE,
        dataset=DATASET,
        credits=CREDITS,
        names=[model.name for model in models(periods[0])],
        refit=REFIT_EVERY,
        train=TRAIN_SIZE,
        level=LEVEL,
        software=f"{software()}, scikit-learn {version('scikit-learn')}",
        seen=SEEN,
        periods="\n\n".join(section(period, results, messages[period.name]) for period in periods),
    )


def main() -> None:
    """Read the prices, compare the models and write the results."""
    parser = argparse.ArgumentParser(description="Compare volatility models on bitcoin.")
    parser.add_argument("--output", type=Path, default=Path("bitcoin-benchmark"))
    folder = parser.parse_args().output

    files = [pd.read_csv(fetch(name, folder / "downloads")) for name in FILES]
    minutes = pd.concat(files, ignore_index=True)
    print(f"Reading {len(minutes):,} minutes", flush=True)
    periods = [read(name, minutes) for name in PERIODS]
    for period in periods:
        print(f"{TITLES[period.name]}: {'; '.join(period.notes)}", flush=True)

    tables, messages = [], {period.name: [] for period in periods}
    forecasts = forecast_all(periods)
    for period, expanding in product(periods, (False, True)):
        run, warned = forecasts[period.name, expanding]
        tables.append(compare(period, expanding, run))
        returns = "every past return" if expanding else f"the last {TRAIN_SIZE:,} returns"
        messages[period.name] += [f"Estimated on {returns}: {text}" for text in warned]

    results = pd.concat(tables, ignore_index=True)
    results.to_csv(folder / "results.csv", index=False, float_format="%.10g")
    path = folder / "report.md"
    path.write_text(report(periods, results, messages), encoding="utf-8")
    print(f"Report: {path.resolve()}")


if __name__ == "__main__":
    main()
