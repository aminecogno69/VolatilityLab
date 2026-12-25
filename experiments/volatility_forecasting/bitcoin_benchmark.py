"""Do intraday prices or machine learning forecast the volatility of bitcoin better than GARCH(1,1)?

    uv run --extra ml experiments/volatility_forecasting/bitcoin_benchmark.py

It downloads a fixed version of the minute prices of Bitstamp (150 MB) and compares six models at
three horizons, then again after a change in each of its choices. This takes about twenty minutes on
four cores. Anyone may publish the results, with the credits and the licence that the report gives.
They go to the folder ``bitcoin-benchmark``:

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
from false_alarms import bartlett, subsampling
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
    # Outages and maintenances of the exchange
    "provenance/btcusd_bitstamp_1min.csv": (
        "e36eaaea1bcb395143db493e8673200f2185ca629deab8c9dabbb85a16826223"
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
SHORTEST_BLOCK = 10  # horizons in a block of the subsampling test, which finds false gaps with less
LONG_HALT = 12 * 60  # minutes
ONE_DAY = pd.Timedelta(days=1)
LEVEL, SIGNIFICANCE = 0.90, 0.05
GARCH, SPAN, HAR = "GARCH(1,1)", "HAR(1,5,22) on range", "HAR(1,5,22) on 5-minute variance"
NEAR = "5-minute variance"
# HAR with the lags of a market that never closes, and the same model with the usual lags.
NEVER_CLOSED = (1, 7, 30)
USUAL = {"HAR(1,7,30) on range": SPAN, "HAR(1,7,30) on 5-minute variance": HAR}
SIGNS = {-1: "better", 0: "unclear", 1: "worse"}
BOTH = "both"


@dataclass(frozen=True)
class Period:
    """Returns to forecast, the two measures that the models read, and what the reader must know.

    ``closed`` lists the days that a long halt of the exchange touches.
    """

    name: str
    returns: pd.Series
    variance: pd.Series
    span: pd.Series
    closed: pd.DatetimeIndex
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
        HARModel(period.span, lags=NEVER_CLOSED),
        HARModel(period.variance, lags=NEVER_CLOSED),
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


def long_halts(listed: pd.DataFrame, minutes: pd.DataFrame) -> list[tuple[pd.Timestamp, ...]]:
    """Return the start and the end of the long periods without trades that the dataset lists.

    It also lists long incidents and maintenances during which trades went on.
    """
    seconds, found = minutes["timestamp"], []
    for row in listed[listed["duration_minutes"] >= LONG_HALT].itertuples():
        start, end = row.start_timestamp, row.end_timestamp
        if not minutes["volume"][(seconds >= start) & (seconds < end)].any():
            found.append(tuple(pd.to_datetime([start, end], unit="s")))
    return found


def freedom(returns: pd.Series) -> float:
    """Degrees of freedom of the shocks of GARCH(1,1), if they follow a Student t distribution."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ModelWarning)  # only the shape of the shocks matters here
        return GARCHModel(distribution="t").fit(returns).parameters["nu"]


def read(name: str, minutes: pd.DataFrame, halts: list[tuple[pd.Timestamp, ...]]) -> Period:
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
    variance = realized_variance(data, "5min").rename(NEAR).loc[span.index]
    moved = (variance > 0) & (span > 0)
    returns = daily.returns[moved]
    squares = squared_returns(returns)
    gaps = sum(issue.count for issue in data.quality.issues if issue.code == "long_gap")
    level = squares.rolling(TRAIN_SIZE).mean() / variance[moved].rolling(TRAIN_SIZE).mean()
    notes = [
        f"{len(returns):,} daily returns, from {start.date()} to {end.date()}",
        f"The 5-minute variance is {variance[moved].mean() / squares.mean():.2f} times the squared "
        f"return on average. Over {TRAIN_SIZE:,} returns, the factor that corrects it goes from "
        f"{level.min():.2f} to {level.max():.2f}",
        f"With Student t shocks, GARCH(1,1) estimates {freedom(returns):.1f} degrees of freedom. "
        "Below 4, squared returns have no finite variance",
        f"{(chosen['volume'] == 0).mean():.0%} of the minutes have no trade, and {gaps} days have "
        "more than an hour in a row without one",
    ]
    closed = pd.DatetimeIndex([])
    for halt in halts:
        days = pd.date_range(halt[0].normalize(), halt[1], freq="D", inclusive="left")
        if days.isin(moved.index).any():
            closed = closed.union(days)
            notes.append(f"The dataset lists a halt from {halt[0]:%F %H:%M} to {halt[1]:%F %H:%M}")
    still = moved.index[~moved]
    if not still.isin(closed).all():
        raise DataError("the price never moved on a day without a known halt of the exchange")
    if len(still):
        days = ", ".join(str(day.date()) for day in still)
        notes.append(f"Days left out, because the price never moved: {days}")
    return Period(name, returns, variance[moved], span[moved], closed, tuple(notes))


def without_outage(period: Period) -> Period:
    """Leave out every day that a long halt touches, even if trades took place on a part of it."""
    kept = ~period.returns.index.isin(period.closed)
    returns = period.returns[kept]
    notes = [
        f"{len(returns):,} daily returns: {period.closed[0].date()} to "
        f"{period.closed[-1].date()} are left out"
    ]
    return Period(
        f"{period.name} without outage",
        returns,
        period.variance[kept],
        period.span[kept],
        pd.DatetimeIndex([]),
        tuple(notes),
    )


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
    print(f"Estimating {len(places)} models in {len(runs)} runs", flush=True)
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
    """Score of each model, and its tests against each reference."""
    losses = result.losses(loss)
    confidence = result.confidence_set(loss)
    long_blocks = int(1.5 * len(losses) ** 0.5) >= SHORTEST_BLOCK * result.horizon
    rows = []
    for model in losses:
        row = {
            "loss": loss,
            "model": model,
            "first": losses.index[0].date(),
            "last": losses.index[-1].date(),
            "forecasts": len(losses),
            "score": losses[model].mean(),
            "confidence": confidence.p_values[model],
            "cosines": confidence.degrees,
        }
        references = {"garch": GARCH, "har": HAR, "usual_lags": USUAL.get(model, model)}
        for label, reference in references.items():
            answers: list[object] = [None] * 5
            if model != reference:
                test = result.diebold_mariano(model, reference, loss)
                gaps = (losses[model] - losses[reference]).to_numpy()[:, None]
                answers = [test.mean_difference, test.statistic, test.p_value]
                answers.append(SIGNS[bartlett(gaps).item()])
                answers.append(SIGNS[subsampling(gaps).item()] if long_blocks else None)
            names = ("difference", "statistic", "p_value", "bartlett", "subsampling")
            row |= {f"{label}_{name}": answer for name, answer in zip(names, answers, strict=True)}
        rows.append(row)
    return rows


def evaluate(
    period: Period, forecasts: RollingForecasts, names: list[str]
) -> dict[tuple[str, int], Evaluation]:
    """Compare some models with the two measures of what happened, at each horizon."""
    chosen = replace(forecasts, variance=forecasts.variance[names])
    measures = {"squared return": {}, NEAR: {"proxy": period.variance, "rescale": True}}
    return {
        (measure, horizon): chosen.evaluate(horizon=horizon, **settings)
        for (measure, settings), horizon in product(measures.items(), HORIZONS)
    }


def compare(period: Period, expanding: bool, forecasts: RollingForecasts) -> pd.DataFrame:
    """Return one row per comparison and model.

    The main variant covers the whole period and each year. Each other variant changes one choice:
    the lags of HAR, the factor of the 5-minute variance, or the dates.
    """
    names, found = main_models(forecasts), []
    for (measure, _), whole in evaluate(period, forecasts, names).items():
        found.append(("main", measure, "all", whole))
        years = whole.forecasts.index.year
        for year in sorted(set(years)):
            if (years == year).sum() >= SHORTEST_YEAR:
                part = whole.between(f"{year}-01-01", f"{year}-12-31")
                found.append(("main", measure, str(year), part))
        if len(period.closed) and not expanding:
            # Between two estimations, the parameters still come from the window of the first one.
            later = period.returns.index[period.returns.index > period.closed[-1]]
            estimations = whole.forecasts.index[::REFIT_EVERY]
            first = estimations[estimations >= later[TRAIN_SIZE - 1]][0]
            found.append(("after outage", measure, "all", whole.between(str(first.date()))))
    lags = [GARCH, *USUAL.values(), *USUAL]
    for (measure, _), whole in evaluate(period, forecasts, lags).items():
        found.append(("lags", measure, "all", whole))
    factors = {
        "one factor": rescaled(period.variance, period.returns),
        "no factor": period.variance,
    }
    main = replace(forecasts, variance=forecasts.variance[names])
    for (variant, proxy), horizon in product(factors.items(), HORIZONS):
        found.append((variant, NEAR, "all", main.evaluate(proxy, horizon=horizon)))
    return scored(period.name, expanding, found)


def compare_together(runs: list[tuple[Period, RollingForecasts]], expanding: bool) -> pd.DataFrame:
    """Compare the models on the forecasts of several periods, one after the other."""
    parts = [evaluate(period, forecasts, main_models(forecasts)) for period, forecasts in runs]
    found = []
    for measure, horizon in parts[0]:
        chosen = [part[measure, horizon] for part in parts]
        whole = replace(
            chosen[0],
            forecasts=pd.concat([part.forecasts for part in chosen]),
            realized=pd.concat([part.realized for part in chosen]),
        )
        found.append(("main", measure, "all", whole))
    return scored(BOTH, expanding, found)


def main_models(forecasts: RollingForecasts) -> list[str]:
    """Names of the models of the main comparison, which have the usual lags."""
    return [name for name in forecasts.variance.columns.unique("model") if name not in USUAL]


def scored(
    period: str, expanding: bool, found: list[tuple[str, str, str, Evaluation]]
) -> pd.DataFrame:
    """Score every model of each comparison, given with its variant, its measure and its dates."""
    rows = []
    for (variant, measure, dates, part), loss in product(found, ("qlike", "mse")):
        settings = {
            "period": period,
            "variant": variant,
            "estimation": "expanding" if expanding else "rolling",
            "measure": measure,
            "horizon": part.horizon,
            "dates": dates,
        }
        rows += [settings | row for row in scores(part, loss)]
    return pd.DataFrame(rows)


TEXT = """# Bitcoin benchmark

Do intraday prices or machine learning forecast the volatility of bitcoin better than GARCH(1,1)?

## Protocol

- **Data:** price of bitcoin in US dollars on Bitstamp, every minute, from version `{release}` of
  {dataset}, with its list of outages.
- **Licence of the data and of these results:** CC BY-SA 4.0. Credits: {credits}.
- **Returns:** from midnight to midnight, UTC.
- **Forecasts:** mean variance of the next 1, 5 and 21 days, made every day with only the prices
  known that day.
- **Models that read daily returns:** `{garch}`, the reference, and `{garch} + trees`.
- **Model that reads the open, high, low and close of each day:** `{span}`.
- **Models that read the sum of the squared 5-minute returns of each day:** `{har}`,
  known as HAR-RV, `{garch} + trees on 5-minute variance` and `{har} + trees`.
- **Trees:** boosted decision trees correct the forecasts of a model. When they find nothing to
  correct, the forecasts stay the same and the gap is zero.
- **Estimation:** every {refit} days, on the last {train:,} returns. A second run uses every past
  return.
- **What happened** is measured with squared returns, and with the 5-minute variance multiplied by a
  factor that gives it the same level. Each forecast has its own factor: the ratio of the two means
  over the returns that its models could use. Later prices never change it.
- **Scores:** QLIKE and MSE, the lower the better.
- **Tests:** Diebold-Mariano, and a {level:.0%} model confidence set, made to contain the best model
  nine times out of ten. It does so less often with returns as extreme as these. Both measure the
  noise of a gap with cosines, fewer for a long horizon because its forecasts overlap. The p-values
  come from a Student t distribution with one degree of freedom per cosine.
- **Costs:** none, because nothing is traded. This is not a trading performance.
- **Software:** {software}.

Each table gives the score of the reference, then the gap of the other models with it, and the
p-value of the test. A negative gap is better. QLIKE gaps are differences, and MSE gaps are
percentages. Bold values are in the confidence set of the models of the table.

{periods}

## Limits

- The library was developed with the prices of this exchange at hand, until {seen}. HAR works on the
  variance and not on its logarithm, and the trees end with a line that corrects their level, partly
  because of what they gave here. Only later prices can give a fully independent test.
- The lags of 1, 7 and 30 days, the factor of each forecast, the checks on the outage and the tables
  of both periods together were added after a first version of this benchmark, when its results were
  known.
- HAR multiplies its own forecasts by almost the same factor as the 5-minute variance. So this
  measure hides a part of its error on the level, and favours it a little.
- This is one asset on one exchange. It says nothing about the others.
- Volatility is never observed, and its measures are noisy: a real gap can go unnoticed.
- The tests need losses with a finite variance, and the returns of bitcoin are too extreme for that.
  In simulations with such returns, the Diebold-Mariano test finds a gap that does not exist in up
  to 27% of cases instead of 5%. So a p-value just below 5% is weak evidence.
- Forecasts of 21 days overlap: 1,000 of them hold fewer than 50 independent ones.
- Each p-value covers one comparison. Without any real gap, one in twenty would still be below 5%.
- When trades are rare, the 5-minute variance is too high. The dataset does not list every outage,
  so a minute without a trade can still be one.
- The estimation of GARCH can stop at parameters that are not the most likely ones. Another computer
  can stop at other ones, and give slightly different numbers.
- Nobody outside the project has validated these results.
"""
TITLES = {
    "recent": "Prices since 2018",
    "early": "Prices from March 2013 to September 2020",
    BOTH: "Both periods together",
}


def ahead(days: int) -> str:
    """Name a horizon."""
    return f"{days} day{'s' if days > 1 else ''}"


def table(rows: pd.DataFrame, against: str, columns: str = "horizon") -> str:
    """Show the gap of each model with a reference."""

    def cell(row: pd.Series) -> str:
        gap, relative = row[f"{against}_difference"], row["loss"] == "mse"
        if pd.isna(gap):
            text = f"{row['score']:.3e}" if relative else f"{row['score']:.4f}"
        else:
            chance = row[f"{against}_p_value"]
            p = "p < 0.001" if chance < 0.001 else f"p = {chance:.3f}"
            text = f"{gap / (row['score'] - gap):+.1%}" if relative else f"{gap:+.4f}"
            text += f" ({p})"
        return f"**{text}**" if row["confidence"] >= 1 - LEVEL else text

    cells = rows.assign(cell=rows.apply(cell, axis=1), horizon=rows["horizon"].map(ahead))
    return markdown(cells.set_index(["model", columns])["cell"], columns)


def other_tests(rows: pd.DataFrame) -> str:
    """Show the comparisons with GARCH(1,1) where at least one test finds a gap."""
    cells = {}
    for row in rows[rows["model"] != GARCH].itertuples():
        clear = row.garch_p_value < SIGNIFICANCE
        answers = {
            "Cosines": SIGNS[(-1 if row.garch_difference < 0 else 1) if clear else 0],
            "Bartlett": row.garch_bartlett,
            "Subsampling": "not used" if pd.isna(row.garch_subsampling) else row.garch_subsampling,
        }
        if not {"better", "worse"}.isdisjoint(answers.values()):
            name = f"{row.loss.upper()}, {ahead(row.horizon)}: {row.model}"
            cells |= {(name, test): answer for test, answer in answers.items()}
    if not cells:
        return "No test finds a gap with GARCH(1,1) on squared returns."
    title = "Comparisons with GARCH(1,1) on squared returns where at least one test finds a gap"
    return f"{title}:\n\n{markdown(pd.Series(cells).rename_axis(['model', 'test']), 'test')}"


def pick(results: pd.DataFrame, name: str, **choices: object) -> pd.DataFrame:
    """Rows of the main comparison of a period, or of another one."""
    main = {"variant": "main", "estimation": "rolling", "measure": "squared return", "dates": "all"}
    rows = results[results["period"] == name]
    for column, value in (main | choices).items():
        rows = rows[rows[column] == value]
    return rows


def made(rows: pd.DataFrame) -> list[str]:
    """Notes on the forecasts of a table."""
    first = rows.iloc[0]
    cosines = rows.groupby("horizon")["cosines"].first()
    return [
        f"{first['forecasts']:,} forecasts one day ahead, made from {first['first']} to "
        f"{first['last']}",
        f"The tests use {', '.join(map(str, cosines[:-1]))} and {cosines.iloc[-1]} cosines at "
        f"{', '.join(map(str, cosines.index[:-1]))} and {ahead(cosines.index[-1])}",
    ]


def bullets(notes: list[str]) -> str:
    """List of notes."""
    return "\n".join(f"- {note}." for note in notes)


def show(title: str, rows: pd.DataFrame, against: str = "garch", by: str = "horizon") -> str:
    """Table with its title."""
    return f"{title}:\n\n{table(rows, against, by)}"


def section(period: Period, results: pd.DataFrame, messages: dict[str, list[str]]) -> str:
    """Tables of one period, from the most to the least important."""
    near = {"measure": NEAR, "loss": "qlike"}
    usual = pick(results, period.name, loss="qlike")
    lags = pick(results, period.name, loss="qlike", variant="lags")
    every = results[(results["period"] == period.name) & (results["dates"] != "all")]
    years = every[
        (every["estimation"] == "rolling")
        & (every["measure"] == "squared return")
        & (every["loss"] == "qlike")
        & (every["horizon"] == min(HORIZONS))
    ]
    parts = [
        f"## {TITLES[period.name]}",
        bullets([*period.notes, *made(usual), *messages[period.name]]),
        show("QLIKE with squared returns, against GARCH(1,1)", usual),
        show("QLIKE with squared returns, against HAR-RV", usual, "har"),
        show(
            "QLIKE with the 5-minute variance, against GARCH(1,1)",
            pick(results, period.name, **near),
        ),
        show(
            "QLIKE with the 5-minute variance, against HAR-RV",
            pick(results, period.name, **near),
            "har",
        ),
        show(
            "MSE with squared returns, against GARCH(1,1)", pick(results, period.name, loss="mse")
        ),
        show(
            "QLIKE with squared returns, against GARCH(1,1), one day ahead, by year",
            years,
            by="dates",
        ),
        show(
            "QLIKE with squared returns, against GARCH(1,1), when the models use every past return",
            pick(results, period.name, loss="qlike", estimation="expanding"),
        ),
        "### Lags of 1, 7 and 30 days",
        "The usual lags of HAR are made for markets that close on weekends. Bitcoin never closes, "
        "so a week has 7 returns and a month about 30.",
        show("QLIKE with squared returns, against GARCH(1,1)", lags),
        show(
            "QLIKE with squared returns, against the same model with the usual lags",
            lags[lags["usual_lags_difference"].notna()],
            "usual_lags",
        ),
        "### Other factors for the 5-minute variance",
        "One factor for every date also knows the prices that come after a forecast. Without any "
        "factor, the models that are too high win when the 5-minute variance is too high.",
        show(
            "QLIKE with the 5-minute variance, against GARCH(1,1), with one factor for every date",
            pick(results, period.name, **near, variant="one factor"),
        ),
        show(
            "QLIKE with the 5-minute variance, against GARCH(1,1), without any factor",
            pick(results, period.name, **near, variant="no factor"),
        ),
        "### Other tests",
        "Three tests give their answer at the 5% level. The first one is the test of every table, "
        "with cosines. The second one uses the Bartlett kernel instead, also known as Newey-West, "
        "with 1.3 √n lags for n forecasts and the critical value of Kiefer and Vogelsang (2005). "
        "The third one, subsampling (Frederiksen, Matsui and Pedersen, 2026), accepts losses "
        "without a finite variance, but its blocks of 1.5 √n dates must be much longer than the "
        "horizon.",
        other_tests(pd.concat([usual, pick(results, period.name, loss="mse")])),
    ]
    name = f"{period.name} without outage"
    if name in messages:
        reduced = {loss: pick(results, name, loss=loss) for loss in ("qlike", "mse")}
        after = {
            loss: pick(results, period.name, loss=loss, variant="after outage")
            for loss in ("qlike", "mse")
        }
        days = f"{period.closed[0].date()} to {period.closed[-1].date()}"
        parts += [
            "### The outage",
            f"First, the days from {days} are left out, and every model is estimated again.",
            bullets([*made(reduced["qlike"]), *messages[name]]),
            show(
                "QLIKE with squared returns, against GARCH(1,1), without these days",
                reduced["qlike"],
            ),
            show(
                "MSE with squared returns, against GARCH(1,1), without these days", reduced["mse"]
            ),
            "Then, only the forecasts of models that were estimated on returns after the outage.",
            bullets(made(after["qlike"])),
            show(
                "QLIKE with squared returns, against GARCH(1,1), after the outage", after["qlike"]
            ),
            show("MSE with squared returns, against GARCH(1,1), after the outage", after["mse"]),
        ]
    return "\n\n".join(parts)


def together(results: pd.DataFrame) -> str:
    """Tables of all the forecasts."""
    usual = pick(results, BOTH, loss="qlike")
    return "\n\n".join(
        [
            f"## {TITLES[BOTH]}",
            "We chose the cut between the two periods. Trades are rare on this exchange before "
            f"2018, and the first forecast needs {TRAIN_SIZE:,} returns. But we had seen results "
            "on both sides of the cut when we chose it. These tables have the forecasts of both "
            "periods, one after the other.",
            bullets(made(usual)),
            show("QLIKE with squared returns, against GARCH(1,1)", usual),
            show(
                "QLIKE with the 5-minute variance, against GARCH(1,1)",
                pick(results, BOTH, loss="qlike", measure=NEAR),
            ),
            show("MSE with squared returns, against GARCH(1,1)", pick(results, BOTH, loss="mse")),
            show(
                "QLIKE with squared returns, against GARCH(1,1), when the models use every past "
                "return",
                pick(results, BOTH, loss="qlike", estimation="expanding"),
            ),
        ]
    )


def report(periods: list[Period], results: pd.DataFrame, messages: dict[str, list[str]]) -> str:
    """Write the protocol, every table and the limits."""
    return TEXT.format(
        release=RELEASE,
        dataset=DATASET,
        credits=CREDITS,
        garch=GARCH,
        span=SPAN,
        har=HAR,
        refit=REFIT_EVERY,
        train=TRAIN_SIZE,
        level=LEVEL,
        software=f"{software()}, scikit-learn {version('scikit-learn')}",
        seen=SEEN,
        periods="\n\n".join(
            [
                *(
                    section(period, results, messages)
                    for period in periods
                    if period.name in TITLES
                ),
                together(results),
            ]
        ),
    )


def start_of(period: Period) -> pd.Timestamp:
    """First date of a period."""
    return period.returns.index[0]


def main() -> None:
    """Read the prices, compare the models and write the results."""
    parser = argparse.ArgumentParser(description="Compare volatility models on bitcoin.")
    parser.add_argument("--output", type=Path, default=Path("bitcoin-benchmark"))
    folder = parser.parse_args().output

    *prices, listed = [pd.read_csv(fetch(name, folder / "downloads")) for name in FILES]
    minutes = pd.concat(prices, ignore_index=True)
    print(f"Reading {len(minutes):,} minutes", flush=True)
    halts = long_halts(listed, minutes)
    periods = [read(name, minutes, halts) for name in PERIODS]
    periods += [without_outage(period) for period in periods if len(period.closed)]
    for period in periods:
        print(f"Period {period.name}: {'; '.join(period.notes)}", flush=True)

    tables, messages = [], {period.name: [] for period in periods}
    forecasts = forecast_all(periods)
    for period, expanding in product(periods, (False, True)):
        run, warned = forecasts[period.name, expanding]
        tables.append(compare(period, expanding, run))
        returns = "every past return" if expanding else f"the last {TRAIN_SIZE:,} returns"
        messages[period.name] += [f"Estimated on {returns}: {text}" for text in warned]
    ordered = sorted((period for period in periods if period.name in PERIODS), key=start_of)
    for expanding in (False, True):
        runs = [(period, forecasts[period.name, expanding][0]) for period in ordered]
        tables.append(compare_together(runs, expanding))

    results = pd.concat(tables, ignore_index=True)
    results.to_csv(folder / "results.csv", index=False, float_format="%.10g")
    path = folder / "report.md"
    path.write_text(report(periods, results, messages), encoding="utf-8")
    print(f"Report: {path.resolve()}")


if __name__ == "__main__":
    main()
