"""Does intraday information improve volatility forecasting across asset classes?

    uv run experiments/volatility_forecasting/intraday_study.py synthetic FOLDER
    uv run experiments/volatility_forecasting/intraday_study.py check FOLDER --output PRIVATE
    uv run experiments/volatility_forecasting/intraday_study.py run FOLDER --output PRIVATE \
        --protocol SHA256

``synthetic`` invents archives with the layout of VOLARE. ``check`` verifies the checksums and the
quality of the archives, without any model. ``run`` compares the models as intraday_protocol.md
says, and asks for the SHA-256 of that file, so the protocol cannot change unnoticed. FOLDER holds
the archives and their SHA256SUMS. PRIVATE must be outside every Git repository: its quality files
describe single days of the data.
"""

import argparse
import hashlib
import warnings
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path

import intraday_archives as archives
import intraday_quality as quality
import intraday_synthetic as synthetic
import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.stats
from garch_benchmark import software

from volatilitylab.core import DataError, ModelError, ModelWarning, VolatilityModel
from volatilitylab.forecasting import RollingForecasts, diebold_mariano, walk_forward
from volatilitylab.volatility import EWMA, GARCHModel, GJRGARCHModel, HARModel

PROTOCOL = Path(__file__).with_name("intraday_protocol.md")

# The settings below are written in the protocol. A test compares both.
HORIZONS = (1, 5, 21)
TRAIN_SIZE, REFIT_EVERY = 1000, 21
SMALLEST_SAMPLE = 600  # forecasts of an asset, at the longest horizon
LEVEL = 0.05
SLOWEST = 63  # the test only reads waves of at least four times this number of sessions
BLOCK = 3.0  # a block of the control test, divided by the root of the number of days

SQUARED = "squared return"
TARGETS = ("rv5_ss", "rv5", "bv5", SQUARED)
GARCH, DAILY_HAR = "GARCH(1,1)", f"HAR(1,5,22) on {SQUARED}"
REFERENCES = (GARCH, DAILY_HAR)
INTRADAY, OTHER_INPUTS = "HAR(1,5,22) on rv5_ss", ("HAR(1,5,22) on rv5", "HAR(1,5,22) on bv5")
BY_DAY = "qlike by day"  # the same losses in another order, for the control test
PRIMARY = {"target": "rv5_ss", "loss": "qlike"}
MAIN, ALL_DAYS, WHOLE_DAYS = "main", "with the suspect days", "whole days"
SCENARIOS = {MAIN: True, ALL_DAYS: False, WHOLE_DAYS: True}  # are the suspect days left out?

FloatArray = npt.NDArray[np.float64]

INTERVALS = {"stocks": 79, "forex": 288, "futures": 276}  # 5-minute returns in a full session
CALENDARS = {"stocks": "XNYS", "forex": None, "futures": None}
FUTURES = {"ES": "Equity index future"} | dict.fromkeys(
    ("CL", "NG", "GC", "C"), "Commodity futures"
)
CLASSES = ("Equities", "Exchange rates", "Commodity futures")
TINY = 1e-12  # in place of a zero squared return, which HARModel refuses


def asset_class(kind: str, symbol: str) -> str:
    """Class of an asset. The index future is not a commodity, and one asset is not a class."""
    if kind != "futures":
        return {"stocks": "Equities", "forex": "Exchange rates"}[kind]
    if symbol not in FUTURES:
        raise DataError(f"the protocol has no class for the future {symbol!r}")
    return FUTURES[symbol]


def session_returns(table: pd.DataFrame) -> pd.Series:
    """Log return from the open to the close, the period that the realized variance covers."""
    returns: pd.Series = np.log(table["close_price"] / table["open_price"])
    return returns.rename("return")


def models(table: pd.DataFrame) -> list[VolatilityModel]:
    """Models of the protocol. Only the last three read intraday prices."""
    squares = (session_returns(table) ** 2).clip(lower=TINY).rename(SQUARED)
    daily_range = table["pr"].clip(lower=TINY).rename("daily range")
    return [
        GARCHModel(),
        HARModel(squares),
        EWMA(),
        GJRGARCHModel(),
        HARModel(daily_range),
        *(HARModel(table[name]) for name in ("rv5_ss", "rv5", "bv5")),
    ]


def forecast(table: pd.DataFrame, problems: list[str] | None = None) -> RollingForecasts:
    """Forecasts of every model for one asset. Only the models of the main question must work."""
    problems = [] if problems is None else problems
    returns = session_returns(table)
    done: list[RollingForecasts] = []
    for model in models(table):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ModelWarning)
            try:
                done.append(
                    walk_forward(
                        [model],
                        returns,
                        horizon=max(HORIZONS),
                        train_size=TRAIN_SIZE,
                        expanding=False,
                        refit_every=REFIT_EVERY,
                    )
                )
            except ModelError as error:
                if model.name in (*REFERENCES, INTRADAY):
                    raise
                problems.append(f"{model.name}: {error}")
        problems += [str(item.message) for item in caught]
    return replace(done[0], variance=pd.concat([one.variance for one in done], axis=1))


def scored(days: pd.Index, origins: pd.Index, horizon: int) -> FloatArray:
    """1 for each origin whose window has no long hole, else 0."""
    first = days.get_indexer(origins)
    length = (days[first + horizon] - days[first]).days
    return np.asarray(length <= np.ceil(7 * horizon / 5) + 6, dtype=float)


def losses(
    forecasts: RollingForecasts, table: pd.DataFrame, target: str, horizon: int, loss: str
) -> pd.DataFrame:
    """Losses of every model on the same dates, comparable between assets.

    A realized measure takes the level of the squared returns with the factor known at each date.
    Squared errors are divided by the squared mean variance of the first estimation window.
    """
    proxy = None if target == SQUARED else table[target]
    result = forecasts.evaluate(proxy, horizon=horizon, rescale=proxy is not None)
    found = result.losses(loss)
    if loss == "mse":
        found = found / float((forecasts.returns.iloc[:TRAIN_SIZE] ** 2).mean()) ** 2
    return found[scored(forecasts.returns.index, found.index, horizon) > 0]


def by_day(logs: FloatArray, inverses: FloatArray, measure: FloatArray, horizon: int) -> FloatArray:
    """QLIKE by target day: the sum over the forecasts that cover it, divided by ``horizon``.

    QLIKE is linear in the measured variance, so both orders have the same sum. By day, two
    losses no longer share a measure, as in Hodrick (1992). The first axis of ``logs`` and
    ``inverses`` is the origin, and ``measure`` has ``horizon - 1`` more days.
    """

    def covering(values: FloatArray) -> FloatArray:
        zero = np.zeros((1, *values.shape[1:]))
        total = np.concatenate([zero, values.cumsum(axis=0)])
        day = np.arange(len(values) + horizon - 1)
        found: FloatArray = (
            total[np.minimum(day + 1, len(values))] - total[np.maximum(day + 1 - horizon, 0)]
        )
        return found

    result: FloatArray = (covering(logs) + measure * covering(inverses)) / horizon
    return result


def losses_by_day(
    forecasts: RollingForecasts, table: pd.DataFrame, target: str, horizon: int
) -> pd.DataFrame:
    """The QLIKE of :func:`losses`, by target day instead of by origin."""
    returns = forecasts.returns
    proxy = returns**2 if target == SQUARED else table[target]
    measure = proxy.reindex(returns.index).to_numpy()[TRAIN_SIZE:]
    result = forecasts.evaluate(proxy.rename(target), horizon=horizon, rescale=target != SQUARED)
    raw = np.lib.stride_tricks.sliding_window_view(measure, horizon).mean(axis=1)
    known = result.forecasts.to_numpy()
    level = (result.realized.to_numpy() / np.where(raw > 0, raw, 1.0))[:, None]
    kept = scored(returns.index, result.forecasts.index, horizon)[:, None]
    values = by_day(kept * np.log(known), kept * level / known, measure[:, None], horizon)
    covered = np.convolve(kept[:, 0], np.ones(horizon)) > 0.5
    return pd.DataFrame(values, returns.index[TRAIN_SIZE:], result.forecasts.columns)[covered]


def whole_days(table: pd.DataFrame, splits: Mapping[pd.Timestamp, float]) -> pd.DataFrame:
    """The same table from close to close: the squared night is added to each measure.

    Every probable split needs a confirmed ratio, 1 when it was not a split.
    """
    flags = quality.check(table, INTERVALS["stocks"])
    unknown = set(flags.loc[flags["verdict"] == "split", "session"]) - set(splits)
    if unknown:
        raise DataError(f"confirm {len(unknown)} probable splits, the first on {min(unknown):%F}")
    ratios = pd.Series(1.0, table.index)
    for day, ratio in splits.items():
        if day in ratios.index:
            ratios[day] = ratio
    before = table["close_price"].shift(1) / ratios
    night = np.log(table["open_price"] / before) ** 2
    whole = table.assign(open_price=before)
    for name in ("rv5_ss", "rv5", "bv5", "pr"):
        whole[name] += night
    return whole.iloc[1:]


# --- one asset -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Asset:
    """Everything that a worker needs to know about an asset."""

    symbol: str
    kind: str
    table: pd.DataFrame
    flags: pd.DataFrame
    reviewed: Mapping[pd.Timestamp, str] = field(default_factory=dict)
    splits: Mapping[pd.Timestamp, float] = field(default_factory=dict)

    def left_out(self, scenario: str) -> set[pd.Timestamp]:
        """Sessions that a scenario does not use."""
        return quality.unusable(self.flags, self.reviewed, suspects=SCENARIOS[scenario])


Key = tuple[str, str, int, str]  # scenario, target, horizon, loss


def analyse(asset: Asset) -> tuple[dict[Key, pd.DataFrame], list[str]]:
    """Losses of every scenario of an asset, and what went wrong."""
    found: dict[Key, pd.DataFrame] = {}
    problems: list[str] = []
    for scenario in SCENARIOS:
        if scenario == WHOLE_DAYS and asset.kind != "stocks":
            continue  # the night of a future can hold a change of contract
        messages: list[str] = []
        if scenario == ALL_DAYS and asset.left_out(scenario) == asset.left_out(MAIN):
            found |= {(scenario, *key[1:]): value for key, value in found.items()}
            continue
        try:
            table = asset.table
            if scenario == WHOLE_DAYS:
                # Unusable prices would also spoil the night after them.
                table = whole_days(table.drop(index=asset.left_out(scenario)), asset.splits)
            else:
                table = table.drop(index=asset.left_out(scenario))
            needed = TRAIN_SIZE + SMALLEST_SAMPLE + max(HORIZONS)
            if len(table) < needed:
                raise DataError(f"{len(table)} usable sessions, the protocol asks for {needed}")
            forecasts = forecast(table, messages)
            for target, horizon, loss in product(TARGETS, HORIZONS, ("qlike", "mse")):
                found[scenario, target, horizon, loss] = losses(
                    forecasts, table, target, horizon, loss
                )
            for target, horizon in product(TARGETS, HORIZONS):
                found[scenario, target, horizon, BY_DAY] = losses_by_day(
                    forecasts, table, target, horizon
                )
        except (DataError, ModelError) as error:
            messages.append(f"left out of this scenario, {error}")
        problems += [f"{asset.symbol}, {scenario}: {message}" for message in messages]
    return found, problems


# --- one class -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Comparison:
    """Mean gap between two models in a class, its 95% interval and its tests.

    A negative ``difference`` favours the first model. ``second`` is the answer of the control
    test, :func:`subsampling`: -1, 0 or 1, or None without it.
    """

    difference: float
    low: float
    high: float
    p_value: float
    second: int | None
    dates: int


def class_mean(gaps: Mapping[str, pd.Series]) -> pd.Series:
    """Mean gap of the assets on each date that at least half of them have.

    One series per class allows for the correlation between assets, whatever its form.
    """
    table = pd.concat(gaps, axis=1, sort=True)
    kept = table[table.notna().sum(axis=1) >= table.shape[1] / 2]
    mean: pd.Series = kept.mean(axis=1)
    return mean


def subsampling(gap: FloatArray) -> int:
    """Sign of the mean of the gaps if it is clear at 5%, else 0, even with an infinite variance.

    The sum divided by the root of the sum of squares is compared with the same ratio on every block
    of ``BLOCK * sqrt(n)`` days (Frederiksen, Matsui and Pedersen, 2026).
    """

    def ratio(values: FloatArray) -> FloatArray:
        size = np.sqrt((values**2).sum(axis=-1))
        found: FloatArray = values.sum(axis=-1) / np.where(size > 0, size, 1.0)
        return found

    length = int(BLOCK * len(gap) ** 0.5)
    blocks = ratio(np.lib.stride_tricks.sliding_window_view(gap, length))
    low, high = np.quantile(blocks, [0.025, 0.975])
    found = float(ratio(gap))
    return int(found > high) - int(found < low)


def compare(gap: pd.Series, horizon: int, days: pd.Series | None = None) -> Comparison:
    """Test whether the mean gap of a class is zero, with two methods.

    The mean over many assets hides their own noise, so what is left lasts longer. The test treats
    every horizon as at least ``SLOWEST`` sessions, which leaves it fewer and slower waves.
    The control test reads the same gaps by target ``days``.
    """
    values = gap.to_numpy(dtype=float)
    test = diebold_mariano(values, np.zeros(len(values)), horizon=max(horizon, SLOWEST))
    error = abs(test.mean_difference / test.statistic) if test.statistic else 0.0
    margin = float(scipy.stats.t.ppf(0.975, test.degrees)) * error
    return Comparison(
        difference=test.mean_difference,
        low=test.mean_difference - margin,
        high=test.mean_difference + margin,
        p_value=test.p_value,
        second=None if days is None else subsampling(days.to_numpy(dtype=float)),
        dates=len(values),
    )


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Adjusted p-values of Holm (1979), valid for any dependence between the tests."""
    adjusted, highest = {}, 0.0
    for rank, (name, value) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        highest = max(highest, min(1.0, value * (len(p_values) - rank)))
        adjusted[name] = highest
    return adjusted


def joint(one: Comparison, two: Comparison) -> tuple[int, float]:
    """Direction shared by both references and its p-value, the larger one of the two tests."""
    signs = {int(np.sign(one.difference)), int(np.sign(two.difference))}
    if len(signs) > 1 or signs == {0}:
        return 0, 1.0
    return signs.pop(), max(one.p_value, two.p_value)


Losses = dict[str, dict[Key, pd.DataFrame]]  # by asset


def gaps(
    found: Losses, key: Key, first: str, second: str, since: pd.Timestamp | None = None
) -> dict[str, pd.Series]:
    """Loss of the first model minus loss of the second one, for each asset that has both."""
    return {
        symbol: (tables[key][first] - tables[key][second]).loc[since:]
        for symbol, tables in found.items()
        if key in tables and {first, second} <= set(tables[key].columns)
    }


def results(name: str, found: Losses) -> pd.DataFrame:
    """Every comparison of a class, one per row."""
    keys = {key for tables in found.values() for key in tables if key[3] != BY_DAY}
    rows = []
    for key in sorted(keys):
        scenario, target, horizon, loss = key
        others = {
            model
            for tables in found.values()
            for model in (tables[key].columns if key in tables else ())
        }
        pairs = [(INTRADAY, other) for other in sorted(others - {INTRADAY})]
        pairs += list(product([model for model in OTHER_INPUTS if model in others], REFERENCES))
        for first, second in pairs:
            each = gaps(found, key, first, second)
            days = None
            if loss == "qlike":
                days = class_mean(gaps(found, (scenario, target, horizon, BY_DAY), first, second))
            test = compare(class_mean(each), horizon, days)
            rows.append(
                {
                    "class": name,
                    "scenario": scenario,
                    "target": target,
                    "horizon": horizon,
                    "loss": loss,
                    "model": first,
                    "reference": second,
                    **vars(test),
                    "assets": len(each),
                    "assets_better": sum(float(gap.mean()) < 0 for gap in each.values()),
                }
            )
    return pd.DataFrame(rows)


def robustness(name: str, found: Losses, common: pd.Timestamp | None) -> pd.DataFrame:
    """Sign of the main comparison when one choice changes, at each horizon.

    ``first`` and ``second`` are the mean gaps with the two references of the main question.
    """
    rows = []
    for horizon in HORIZONS:

        def add(check: str, pair: Sequence[pd.Series], at: int = horizon) -> None:
            if any(gap.empty for gap in pair):
                return  # the classes may share no date
            sizes = [float(gap.mean()) for gap in pair]
            # Only the squared error needs a test: the other checks read the sign.
            tests = [compare(gap, at) for gap in pair] if check == "squared error" else []
            rows.append(
                {
                    "class": name,
                    "horizon": at,
                    "check": check,
                    "first": sizes[0],
                    "second": sizes[1],
                    "clearly_worse": any(t.difference > 0 and t.p_value < LEVEL for t in tests),
                }
            )

        def pair(
            scenario: str = MAIN,
            target: str = "rv5_ss",
            loss: str = "qlike",
            model: str = INTRADAY,
            since: pd.Timestamp | None = None,
            at: int = horizon,
        ) -> list[dict[str, pd.Series]]:
            key = (scenario, target, at, loss)
            return [gaps(found, key, model, other, since) for other in REFERENCES]

        def means(each: list[dict[str, pd.Series]]) -> list[pd.Series]:
            return [class_mean(one) for one in each]

        for target in TARGETS[1:]:
            add(f"target {target}", means(pair(target=target)))
        for model in OTHER_INPUTS:
            if all(pair(model=model)):
                add(f"model {model}", means(pair(model=model)))
        for scenario in (ALL_DAYS, WHOLE_DAYS):
            if all(pair(scenario)):
                add(scenario, means(pair(scenario)))
        add("squared error", means(pair(loss="mse")))
        main = pair()
        middle = [len(gap) // 2 for gap in means(main)]
        add("first half", [gap[:cut] for gap, cut in zip(means(main), middle, strict=True)])
        add("second half", [gap[cut:] for gap, cut in zip(means(main), middle, strict=True)])
        if common is not None:
            add("dates shared by the classes", means(pair(since=common)))
        if len(main[0]) > 1:
            for symbol in main[0]:
                add(
                    f"without {symbol}",
                    means([{k: v for k, v in each.items() if k != symbol} for each in main]),
                )
    return pd.DataFrame(rows)


def verdicts(table: pd.DataFrame, checks: pd.DataFrame) -> pd.DataFrame:
    """Answer of each class at each horizon, as section 7 of the protocol says."""
    main = table[
        (table["scenario"] == MAIN)
        & (table["target"] == PRIMARY["target"])
        & (table["loss"] == PRIMARY["loss"])
        & (table["model"] == INTRADAY)
    ]
    cells = {}
    for name, horizon in product(CLASSES, HORIZONS):
        rows = main[(main["class"] == name) & (main["horizon"] == horizon)].set_index("reference")
        if set(REFERENCES) <= set(rows.index):
            cells[name, horizon] = [
                Comparison(**rows.loc[other, list(Comparison.__annotations__)].to_dict())
                for other in REFERENCES
            ]
    answers = {cell: joint(*tests) for cell, tests in cells.items()}
    # A class without data still counts in the family, so that the correction does not get weaker.
    p_values = {
        f"{name}|{horizon}": answers.get((name, horizon), (0, 1.0))[1]
        for name, horizon in product(CLASSES, HORIZONS)
    }
    adjusted = holm(p_values)
    rows = []
    for (name, horizon), (sign, _) in answers.items():
        p_value = adjusted[f"{name}|{horizon}"]
        near = checks[(checks["class"] == name) & (checks["horizon"] == horizon)]
        ranked = near[near["check"] != "squared error"]
        same = (ranked[["first", "second"]] < 0).all(axis=1)
        control = all(test.second == sign for test in cells[name, horizon])
        if p_value >= LEVEL:
            answer = "not established"
        elif sign > 0:
            answer = "worse"
        elif same.all() and control and not near["clearly_worse"].any():
            answer = "improves, robust"
        else:
            answer = "improves, fragile"
        rows.append(
            {
                "class": name,
                "horizon": horizon,
                "answer": answer,
                "adjusted_p": p_value,
                "control_agrees": control,
                "checks": len(ranked),
                "checks_opposed": ", ".join(ranked.loc[~same, "check"]),
            }
        )
    return pd.DataFrame(rows)


def markdown(table: pd.DataFrame) -> str:
    """Write a table in Markdown, without its index."""
    rows = [[str(name) for name in table.columns], *table.astype(str).to_numpy().tolist()]
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    rows.insert(1, ["-" * width for width in widths])
    return "\n".join(
        f"| {' | '.join(cell.ljust(width) for cell, width in zip(row, widths, strict=True))} |"
        for row in rows
    )


# --- files ---------------------------------------------------------------------------------------


def load(folder: Path, checksums: Path) -> tuple[dict[str, list[Asset]], dict[str, str]]:
    """Assets of each class, from archives that all match their checksum."""
    expected = archives.checksums(checksums)
    status = archives.verify(folder, expected)
    wrong = {name: state for name, state in status.items() if state != "ok"}
    if wrong:
        raise DataError("; ".join(f"{name} is {state}" for name, state in wrong.items()))
    found: dict[str, list[Asset]] = {}
    for kind in INTERVALS:
        names = [name for name in expected if name.startswith(f"realized_variance_{kind}")]
        if len(names) != 1:
            raise DataError(f"expected one archive realized_variance_{kind}, found {len(names)}")
        for symbol, measures in archives.read(folder / names[0], expected[names[0]]).items():
            table = measures.table
            asset = Asset(symbol, kind, table, quality.check(table, INTERVALS[kind]))
            found.setdefault(asset_class(kind, symbol), []).append(asset)
    return found, expected


def confirmed(assets: dict[str, list[Asset]], reviews: Path | None, splits: Path | None) -> None:
    """Add the decisions of a person to the assets."""
    decisions = quality.reviews(reviews) if reviews else {}
    ratios: dict[str, dict[pd.Timestamp, float]] = {}
    if splits:
        table = pd.read_csv(splits, dtype={"symbol": "string", "source": "string"})
        if table["source"].isna().any() or not (table["ratio"] > 0).all():
            raise DataError(f"{splits.name}: each split needs a positive ratio and a source")
        for row in table.itertuples():
            ratios.setdefault(str(row.symbol), {})[pd.Timestamp(row.session)] = float(row.ratio)
    known = {asset.symbol for group in assets.values() for asset in group}
    unknown = (set(decisions) | set(ratios)) - known
    if unknown:
        raise DataError(f"no asset named {sorted(unknown)}")
    for name, group in assets.items():
        assets[name] = [
            replace(
                asset,
                reviewed=decisions.get(asset.symbol, {}),
                splits=ratios.get(asset.symbol, {}),
            )
            for asset in group
        ]


def write_quality(assets: dict[str, list[Asset]], output: Path) -> None:
    """Write every flag, every missing session and every session that a scenario leaves out."""
    everyone = [asset for group in assets.values() for asset in group]
    flags = pd.concat([asset.flags.assign(symbol=asset.symbol) for asset in everyone])
    flags.to_csv(output / "flags.csv", index=False)
    missing = []
    for kind, calendar in CALENDARS.items():
        tables = {asset.symbol: asset.table for asset in everyone if asset.kind == kind}
        for symbol, days in quality.missing_sessions(tables, calendar).items():
            missing += [{"symbol": symbol, "session": day} for day in days]
    holes = pd.DataFrame(missing, columns=["symbol", "session"])
    holes.to_csv(output / "missing.csv", index=False)
    out = [
        {"scenario": scenario, "symbol": asset.symbol, "session": day}
        for scenario, asset in product((MAIN, ALL_DAYS), everyone)
        for day in sorted(asset.left_out(scenario))
    ]
    pd.DataFrame(out, columns=["scenario", "symbol", "session"]).to_csv(
        output / "left_out.csv", index=False
    )
    counts = pd.crosstab(flags["symbol"], flags["verdict"])
    counts = counts.reindex(columns=["error", "suspect", "split", "event"], fill_value=0)
    rows = [
        {
            "Class": name,
            "Asset": asset.symbol,
            "Sessions": len(asset.table),
            "First": f"{asset.table.index[0]:%F}",
            "Last": f"{asset.table.index[-1]:%F}",
            "Missing": int((holes["symbol"] == asset.symbol).sum()),
            **{
                column.capitalize(): int(counts[column].get(asset.symbol, 0))
                for column in counts.columns
            },
        }
        for name, group in assets.items()
        for asset in group
    ]
    text = (
        "# Quality of the archives\n\nPrivate. Flags per asset: one day can have several. Nothing "
        f"was changed.\n\n{markdown(pd.DataFrame(rows))}\n"
    )
    (output / "quality.md").write_text(text, encoding="utf-8")


def report(
    table: pd.DataFrame, checks: pd.DataFrame, answers: pd.DataFrame, origin: Mapping[str, str]
) -> str:
    """Write the report. It only holds numbers that cover a whole class or a whole asset."""

    def number(value: float) -> str:
        return f"{value:+.4f}"

    parts = [
        "# Does intraday information improve volatility forecasting across asset classes?",
        "Written by intraday_study.py. A negative gap favours the model that reads intraday "
        "prices. The answers follow section 7 of the protocol.",
        "\n".join(f"- {name}: {value}" for name, value in origin.items()),
        "## Answers",
        markdown(answers.assign(adjusted_p=answers["adjusted_p"].map("{:.3f}".format))),
    ]
    main = table[(table["scenario"] == MAIN) & (table["target"] == PRIMARY["target"])]
    for name in [*CLASSES, *sorted(set(table["class"]) - set(CLASSES))]:
        rows = main[(main["class"] == name) & (main["model"] == INTRADAY)]
        if rows.empty:
            continue
        shown = pd.DataFrame(
            {
                "Horizon": rows["horizon"],
                "Loss": rows["loss"].str.upper(),
                "Reference": rows["reference"],
                "Gap": rows["difference"].map(number),
                "95% interval": rows["low"].map(number) + " to " + rows["high"].map(number),
                "p": rows["p_value"].map("{:.3f}".format),
                "Control": rows["second"]
                .map({-1: "better", 0: "unclear", 1: "worse"})
                .fillna("not used"),
                "Assets better": rows["assets_better"].astype(str)
                + " of "
                + rows["assets"].astype(str),
                "Dates": rows["dates"],
            }
        )
        note = "" if name in CLASSES else "\n\nOne asset, not a class: described, no answer above."
        parts += [f"## {name}{note}", f"{INTRADAY} against each model.", markdown(shown)]
        near = checks[checks["class"] == name].assign(
            first=lambda t: t["first"].map(number), second=lambda t: t["second"].map(number)
        )
        near = near[~near["check"].str.fullmatch(r"without .*")]
        names = {"first": f"Gap with {GARCH}", "second": f"Gap with {DAILY_HAR}"}
        parts += ["Robustness:", markdown(near.drop(columns="class").rename(columns=names))]
    return "\n\n".join(parts) + "\n"


def run(assets: dict[str, list[Asset]], output: Path, origin: dict[str, str], jobs: int) -> None:
    """Forecast, compare and write the results."""
    found: dict[str, Losses] = {}
    problems: list[str] = []
    everyone = [(name, asset) for name, group in assets.items() for asset in group]
    work = [asset for _, asset in everyone]
    if jobs == 1:
        answers = [analyse(asset) for asset in work]
    else:
        with ProcessPoolExecutor(jobs) as pool:
            answers = list(pool.map(analyse, work))
    for (name, asset), (tables, messages) in zip(everyone, answers, strict=True):
        problems += messages
        if any(key[0] == MAIN for key in tables):
            found.setdefault(name, {})[asset.symbol] = tables
    if not found:
        raise DataError("no asset has enough sessions")
    key = (MAIN, PRIMARY["target"], max(HORIZONS), PRIMARY["loss"])
    starts = [
        class_mean(gaps(found[name], key, INTRADAY, GARCH)).index[0]
        for name in CLASSES
        if name in found
    ]
    common = max(starts) if len(starts) > 1 else None
    table = pd.concat([results(name, one) for name, one in found.items()], ignore_index=True)
    checks = pd.concat(
        [robustness(name, one, common) for name, one in found.items()], ignore_index=True
    )
    answer = verdicts(table, checks)
    table.to_csv(output / "results.csv", index=False)
    checks.to_csv(output / "robustness.csv", index=False)
    answer.to_csv(output / "verdicts.csv", index=False)
    (output / "problems.txt").write_text("\n".join([*problems, ""]), encoding="utf-8")
    out = sum(len(asset.left_out(MAIN)) for asset in work)
    kept = sum(len(asset.left_out(ALL_DAYS)) for asset in work)
    total = sum(len(asset.table) for asset in work)
    origin["Days left out"] = (
        f"{kept} errors and {out - kept} suspect days, of {total:,}, listed in left_out.csv"
    )
    origin["Problems"] = f"{len(problems)}, listed in problems.txt"
    (output / "report.md").write_text(report(table, checks, answer, origin), encoding="utf-8")


def main(arguments: Sequence[str] | None = None) -> None:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("synthetic", help="invent archives")
    make.add_argument("folder", type=Path)
    make.add_argument("--world", choices=["latent", "garch"], default="latent")
    make.add_argument("--seed", type=int, default=0)
    for name in ("check", "run"):
        command = commands.add_parser(name)
        command.add_argument("folder", type=Path)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--checksums", type=Path, help="default: FOLDER/SHA256SUMS")
        command.add_argument("--reviews", type=Path, help="decisions on doubtful days")
        command.add_argument("--splits", type=Path, help="confirmed splits")
    command.add_argument("--protocol", required=True, help="SHA-256 of intraday_protocol.md")
    command.add_argument("--jobs", type=int)
    options = parser.parse_args(arguments)

    try:
        archives.outside_git(options.folder)
        if options.command == "synthetic":
            synthetic.write(options.folder, world=options.world, seed=options.seed)
            return
        archives.outside_git(options.output)
        protocol = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
        if options.command == "run" and options.protocol != protocol:
            raise DataError(f"the protocol has the SHA-256 {protocol}, not the one you gave")
        checksums = options.checksums or options.folder / "SHA256SUMS"
        assets, expected = load(options.folder, checksums)
        confirmed(assets, options.reviews, options.splits)
        options.output.mkdir(parents=True, exist_ok=True)
        # The days that are left out are on disk before any model runs.
        write_quality(assets, options.output)
        if options.command == "run":
            decisions = [path for path in (options.reviews, options.splits) if path]
            origin = {
                "Protocol": protocol,
                "Archives": ", ".join(f"{name} ({one[:12]})" for name, one in expected.items()),
                "Decisions": ", ".join(
                    f"{path.name} ({hashlib.sha256(path.read_bytes()).hexdigest()[:12]})"
                    for path in decisions
                )
                or "none",
                "Software": software(),
            }
            run(assets, options.output, origin, options.jobs)
    except DataError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
