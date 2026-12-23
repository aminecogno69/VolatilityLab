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
import re
import warnings
from collections.abc import Collection, Mapping, Sequence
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
from volatilitylab.volatility.har import HARFit

PROTOCOL = Path(__file__).with_name("intraday_protocol.md")

# The settings below are written in the protocol. The script stops if one of them differs.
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
MAIN, FILTERED, WHOLE_DAYS = "main", "without the suspect days", "whole days"
SCENARIOS = {MAIN: False, FILTERED: True, WHOLE_DAYS: False}  # are the suspect days left out?
ANALYSES = (MAIN, FILTERED)  # shown side by side, each with its own checks
NEUTRAL = 22  # usable sessions before a suspect day, whose median replaces it in the impact table
PLACES = ("estimation", "inputs", "scale of the target", "targets", "everywhere")
QUALITY_SETTINGS = (
    "FEW_RETURNS",
    "BALANCE",
    "RETURNED",
    "HALF_PRICE",
    "GRIDS",
    "RANGE",
    "KERNEL",
    "VOLATILE",
    "PAST",
    "FEWEST",
    "NIGHT",
    "SPLIT_ERROR",
    "ROUNDING",
)
DEPENDS = "fragile, depends on the suspect days"

FloatArray = npt.NDArray[np.float64]

INTERVALS = {"stocks": 79, "forex": 288, "futures": 276}  # 5-minute returns in a full session
CALENDARS = {"stocks": "XNYS", "forex": None, "futures": None}
FUTURES = {"ES": "Equity index future"} | dict.fromkeys(
    ("CL", "NG", "GC", "C"), "Commodity futures"
)
CLASSES = ("Equities", "Exchange rates", "Commodity futures")
TINY = 1e-12  # in place of a zero squared return, which HARModel refuses


def settings() -> dict[str, str]:
    """Every number that the protocol fixes, as the protocol writes it."""
    own = {
        "TRAIN_SIZE": TRAIN_SIZE,
        "REFIT_EVERY": REFIT_EVERY,
        "HORIZONS": HORIZONS,
        "SMALLEST_SAMPLE": SMALLEST_SAMPLE,
        "LEVEL": LEVEL,
        "SLOWEST": SLOWEST,
        "BLOCK": BLOCK,
        "NEUTRAL": NEUTRAL,
    }
    values = own | {name: getattr(quality, name) for name in QUALITY_SETTINGS}
    return {
        name: ", ".join(map(str, value)) if isinstance(value, tuple) else str(value)
        for name, value in values.items()
    }


def check_settings(protocol: str) -> None:
    """Refuse to run with a setting that is not the one of the protocol."""
    written = dict(re.findall(r"^\| `([A-Z_]+)` \| ([^|]+?) \|", protocol, re.MULTILINE))
    used = settings()
    wrong = [name for name in sorted({*written, *used}) if written.get(name) != used.get(name)]
    if wrong:
        raise DataError(f"the code and the protocol differ on {', '.join(wrong)}")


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


def unscored(
    days: pd.Index, origins: pd.Index, horizon: int, disproved: Collection[pd.Timestamp] = ()
) -> pd.Series:
    """Why each origin has no score, or an empty text when it has one."""
    first = days.get_indexer(origins)
    length = (days[first + horizon] - days[first]).days
    reasons = np.where(length > np.ceil(7 * horizon / 5) + 6, "covers a long hole in the data", "")
    before = np.concatenate([[0], np.cumsum(days.isin(list(disproved)))])
    touched = before[first + 1 + horizon] > before[first + 1]
    return pd.Series(np.where(touched, "covers a day proved wrong", reasons), origins)


def losses(
    forecasts: RollingForecasts,
    table: pd.DataFrame,
    target: str,
    horizon: int,
    loss: str,
    disproved: Collection[pd.Timestamp] = (),
) -> pd.DataFrame:
    """Losses of every model on the same dates, comparable between assets.

    A realized measure takes the level of the squared returns with the factor known at each date.
    Squared errors are divided by the squared mean variance of the first estimation window.
    A forecast that covers a ``disproved`` day has no loss.
    """
    proxy = None if target == SQUARED else table[target]
    result = forecasts.evaluate(proxy, horizon=horizon, rescale=proxy is not None)
    found = result.losses(loss)
    if loss == "mse":
        found = found / float((forecasts.returns.iloc[:TRAIN_SIZE] ** 2).mean()) ** 2
    return found[unscored(forecasts.returns.index, found.index, horizon, disproved) == ""]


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
    forecasts: RollingForecasts,
    table: pd.DataFrame,
    target: str,
    horizon: int,
    disproved: Collection[pd.Timestamp] = (),
) -> pd.DataFrame:
    """The QLIKE of :func:`losses`, by target day instead of by origin."""
    returns = forecasts.returns
    proxy = returns**2 if target == SQUARED else table[target]
    measure = proxy.reindex(returns.index).to_numpy()[TRAIN_SIZE:]
    result = forecasts.evaluate(proxy.rename(target), horizon=horizon, rescale=target != SQUARED)
    raw = np.lib.stride_tricks.sliding_window_view(measure, horizon).mean(axis=1)
    known = result.forecasts.to_numpy()
    level = (result.realized.to_numpy() / np.where(raw > 0, raw, 1.0))[:, None]
    reasons = unscored(returns.index, result.forecasts.index, horizon, disproved)
    kept = (reasons == "").to_numpy(dtype=float)[:, None]
    values = by_day(kept * np.log(known), kept * level / known, measure[:, None], horizon)
    covered = np.convolve(kept[:, 0], np.ones(horizon)) > 0.5
    return pd.DataFrame(values, returns.index[TRAIN_SIZE:], result.forecasts.columns)[covered]


def whole_days(table: pd.DataFrame, splits: Mapping[pd.Timestamp, float]) -> pd.DataFrame:
    """The same table from close to close: the squared night is added to each measure.

    Every probable split needs a confirmed ratio, 1 when it was not a split.
    """
    flags = quality.check(table, INTERVALS["stocks"], quotes=False)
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
    reviewed: quality.Reviews = field(default_factory=dict)
    splits: Mapping[pd.Timestamp, float] = field(default_factory=dict)

    def left_out(self, scenario: str) -> set[pd.Timestamp]:
        """Sessions that a scenario does not use. This was known on the evening of each one."""
        proved = {
            day
            for day, review in self.reviewed.items()
            if review.verdict == "error" and review.at_once
        }
        out = quality.impossible(self.flags) | proved
        if SCENARIOS[scenario]:
            out |= quality.suspects(self.flags)
        return out & set(self.table.index)

    @property
    def disproved(self) -> set[pd.Timestamp]:
        """Sessions proved wrong too late for the forecasts. Only the scores leave them out."""
        late = {day for day, review in self.reviewed.items() if review.verdict == "error"}
        return (late & set(self.table.index)) - self.left_out(MAIN)


Key = tuple[str, str, int, str]  # scenario, target, horizon, loss


# --- where the suspect days act ------------------------------------------------------------------


@dataclass(frozen=True)
class TwoSeriesHAR:
    """HAR estimated on one series and fed with another one, to tell both effects apart."""

    estimated: pd.Series
    read: pd.Series

    @property
    def name(self) -> str:
        """Name of the model that reads the second series."""
        return HARModel(self.read).name

    def fit(self, returns: pd.Series) -> HARFit:
        """Estimate on the first series, then run over the second one."""
        fitted = HARModel(self.estimated).fit(returns)
        return replace(fitted, _model=HARModel(self.read)).apply(returns)


def neutral(measure: pd.Series, days: Collection[pd.Timestamp]) -> pd.Series:
    """The measure with a usual value on some days: the median of the usable sessions before."""
    found = measure.copy()
    usable = ~measure.index.isin(list(days))
    for place in np.flatnonzero(~usable):
        before = measure.iloc[:place][usable[:place]].iloc[-NEUTRAL:]
        if len(before):
            found.iloc[place] = before.median()
    return found


def exposed(suspect: npt.NDArray[np.bool_], horizon: int) -> dict[str, npt.NDArray[np.bool_]]:
    """Does each origin read a suspect day, by place?"""
    origins = np.arange(TRAIN_SIZE - 1, len(suspect) - horizon)
    estimated = origins - (origins - (TRAIN_SIZE - 1)) % REFIT_EVERY
    before = np.concatenate([[0], np.cumsum(suspect)])

    def among(first: npt.NDArray[np.int_], last: npt.NDArray[np.int_]) -> npt.NDArray[np.bool_]:
        found: npt.NDArray[np.bool_] = before[last + 1] > before[first]
        return found

    found = {
        "estimation": among(estimated - TRAIN_SIZE + 1, estimated),
        "inputs": among(origins - 21, origins),
        "scale of the target": among(origins - TRAIN_SIZE + 1, origins),
        "targets": among(origins + 1, origins + horizon),
    }
    return found | {"everywhere": np.logical_or.reduce(list(found.values()))}


def impact(asset: Asset, table: pd.DataFrame, forecasts: RollingForecasts) -> pd.DataFrame:
    """Main gap of an asset when the suspect days take a usual value in one place at a time.

    Only ``rv5_ss`` changes, so the references keep their forecasts. This describes where the
    suspect days act. It decides nothing.
    """
    days = (quality.suspects(asset.flags) | asset.disproved) & set(table.index)
    if not days:
        return pd.DataFrame()
    returns, raw = forecasts.returns, table["rv5_ss"]
    calm = neutral(raw, days)
    known = {(False, False): forecasts.variance}
    for estimated, read in ((True, False), (False, True), (True, True)):
        model = TwoSeriesHAR(calm if estimated else raw, calm if read else raw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ModelWarning)  # the main forecasts report theirs
            known[estimated, read] = walk_forward(
                [model],
                returns,
                horizon=max(HORIZONS),
                train_size=TRAIN_SIZE,
                expanding=False,
                refit_every=REFIT_EVERY,
            ).variance
    squares = (returns**2).rolling(TRAIN_SIZE).mean()
    rows = []
    for horizon in HORIZONS:
        count = len(returns) - TRAIN_SIZE + 1 - horizon
        origins = forecasts.variance.index[:count]
        kept = (unscored(returns.index, origins, horizon, asset.disproved) == "").to_numpy()
        touched = exposed(returns.index.isin(list(days)), horizon)

        def gap(
            reference: str,
            estimated: bool = False,
            read: bool = False,
            scale: bool = False,
            target: bool = False,
            horizon: int = horizon,
            count: int = count,
            kept: npt.NDArray[np.bool_] = kept,
        ) -> float:
            measure = (calm if target else raw).to_numpy()
            ahead = np.lib.stride_tricks.sliding_window_view(measure, horizon)[TRAIN_SIZE:]
            level = squares / (calm if scale else raw).rolling(TRAIN_SIZE).mean()
            realized = ahead.mean(axis=1) * level.to_numpy()[TRAIN_SIZE - 1 :][:count]
            first, second = (
                variance[[name]].iloc[:count, :horizon].mean(axis=1).to_numpy()
                for variance, name in (
                    (known[estimated, read], INTRADAY),
                    (forecasts.variance, reference),
                )
            )
            each = np.log(first / second) + realized * (1 / first - 1 / second)
            return float(each[kept].mean())

        for reference in REFERENCES:
            usual = gap(reference)
            for number, place in enumerate(PLACES):
                where = [number == n or place == "everywhere" for n in range(4)]
                rows.append(
                    {
                        "symbol": asset.symbol,
                        "horizon": horizon,
                        "reference": reference,
                        "place": place,
                        "suspect_days": len(days),
                        "forecasts": float(touched[place][kept].mean()),
                        "gap": usual,
                        "neutral_gap": gap(reference, *where),
                    }
                )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Answer:
    """What a worker sends back: losses by scenario, impact of the suspect days, problems."""

    losses: dict[Key, pd.DataFrame]
    impact: pd.DataFrame
    problems: list[str]


def analyse(asset: Asset) -> Answer:
    """Losses of every scenario of an asset, effect of its suspect days, and what went wrong."""
    found: dict[Key, pd.DataFrame] = {}
    effect = pd.DataFrame()
    problems: list[str] = []
    for scenario in SCENARIOS:
        if scenario == WHOLE_DAYS and asset.kind != "stocks":
            continue  # the night of a future can hold a change of contract
        messages: list[str] = []
        if scenario == FILTERED and asset.left_out(scenario) == asset.left_out(MAIN):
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
                    forecasts, table, target, horizon, loss, asset.disproved
                )
            for target, horizon in product(TARGETS, HORIZONS):
                found[scenario, target, horizon, BY_DAY] = losses_by_day(
                    forecasts, table, target, horizon, asset.disproved
                )
            if scenario == MAIN:
                effect = impact(asset, table, forecasts)
        except (DataError, ModelError) as error:
            messages.append(f"left out of this scenario, {error}")
        problems += [f"{asset.symbol}, {scenario}: {message}" for message in messages]
    return Answer(found, effect, problems)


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
Cell = tuple[str, int]  # class, horizon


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


def robustness(
    name: str, found: Losses, common: pd.Timestamp | None, analysis: str = MAIN
) -> pd.DataFrame:
    """Sign of the main comparison of an analysis when one choice changes, at each horizon.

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
                    "scenario": analysis,
                    "horizon": at,
                    "check": check,
                    "first": sizes[0],
                    "second": sizes[1],
                    "clearly_worse": any(t.difference > 0 and t.p_value < LEVEL for t in tests),
                }
            )

        def pair(
            scenario: str = analysis,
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
        if analysis == MAIN and all(pair(WHOLE_DAYS)):
            add(WHOLE_DAYS, means(pair(WHOLE_DAYS)))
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


def answers(table: pd.DataFrame, checks: pd.DataFrame, analysis: str) -> dict[Cell, dict]:
    """Answer of one analysis for each class and horizon, as section 7 of the protocol says."""
    main = table[
        (table["scenario"] == analysis)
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
    directions = {cell: joint(*tests) for cell, tests in cells.items()}
    # A class without data still counts in the family, so that the correction does not get weaker.
    adjusted = holm(
        {
            f"{name}|{horizon}": directions.get((name, horizon), (0, 1.0))[1]
            for name, horizon in product(CLASSES, HORIZONS)
        }
    )
    found = {}
    for (name, horizon), (sign, _) in directions.items():
        p_value = adjusted[f"{name}|{horizon}"]
        near = checks[
            (checks["class"] == name)
            & (checks["horizon"] == horizon)
            & (checks["scenario"] == analysis)
        ]
        ranked = near[near["check"] != "squared error"]
        same = (ranked[["first", "second"]] < 0).all(axis=1)
        control = all(test.second == sign for test in cells[name, horizon])
        worse = bool(near["clearly_worse"].any())
        if p_value >= LEVEL:
            answer = "not established"
        elif sign > 0:
            answer = "worse"
        elif same.all() and control and not worse:
            answer = "improves, robust"
        else:
            answer = "improves, fragile"
        found[name, horizon] = {
            "answer": answer,
            "tests": cells[name, horizon],
            "adjusted_p": p_value,
            "control_agrees": control,
            "checks_opposed": ", ".join(
                [*ranked.loc[~same, "check"], *(["squared error"] if worse else [])]
            ),
        }
    return found


def conclusion(main: Mapping, filtered: Mapping) -> str:
    """Answer of the study from both analyses. A gain that only one of them finds is fragile.

    So is an answer whose gap, in one analysis, is outside the 95% interval of the other one.
    """
    one, two = main["answer"], filtered["answer"]
    if one == two == "not established":
        return "not established"
    moved = any(
        not low <= other.difference <= high
        for first, second in zip(main["tests"], filtered["tests"], strict=True)
        for low, high, other in (
            (first.low, first.high, second),
            (second.low, second.high, first),
        )
    )
    if one.split(",")[0] != two.split(",")[0] or moved:
        return DEPENDS
    return one if one == two else "improves, fragile"


def verdicts(table: pd.DataFrame, checks: pd.DataFrame) -> pd.DataFrame:
    """Both analyses side by side, and the conclusion of each class at each horizon."""
    main, filtered = (answers(table, checks, analysis) for analysis in ANALYSES)
    rows = []
    for (name, horizon), one in main.items():
        row = {"class": name, "horizon": horizon}
        two = filtered.get((name, horizon))
        for label, side in (("with", one), ("without", two)):
            if side is None:
                row |= {f"{label}_answer": "no data"}
                continue
            row |= {
                f"{label}_gap_garch": side["tests"][0].difference,
                f"{label}_gap_daily_har": side["tests"][1].difference,
                f"{label}_adjusted_p": side["adjusted_p"],
                f"{label}_control_agrees": side["control_agrees"],
                f"{label}_checks_opposed": side["checks_opposed"],
                f"{label}_answer": side["answer"],
            }
        rows.append(row | {"conclusion": DEPENDS if two is None else conclusion(one, two)})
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
            flags = quality.check(table, INTERVALS[kind], quotes=kind != "stocks")
            asset = Asset(symbol, kind, table, flags)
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


def exclusions(asset: Asset) -> list[dict[str, object]]:
    """Every session that an analysis leaves out, where, why, and who decided."""
    natures = quality.natures(asset.flags, asset.reviewed)
    rows: list[dict[str, object]] = []
    for scenario in ANALYSES:
        out = asset.left_out(scenario)
        for day in sorted(out | asset.disproved):
            flags = asset.flags[
                (asset.flags["session"] == day) & asset.flags["verdict"].isin(["error", "suspect"])
            ]
            # A rule comes first: it did not need a person.
            person = day in asset.reviewed and not (
                day in quality.impossible(asset.flags)
                or (SCENARIOS[scenario] and day in quality.suspects(asset.flags))
            )
            reasons = [
                f"{flag.code} = {flag.value:.4g} ({quality.RULES[flag.code]})"
                for flag in flags.itertuples()
            ]
            rows.append(
                {
                    "scenario": scenario,
                    "symbol": asset.symbol,
                    "session": day,
                    "leaves": "inputs, estimations, targets" if day in out else "scores only",
                    "nature": natures[day],
                    "decided_by": "person" if person else "rule",
                    "reason": asset.reviewed[day].source if person else "; ".join(reasons),
                }
            )
    return rows


def without_score(asset: Asset) -> list[dict[str, object]]:
    """Every forecast that no comparison reads, and why."""
    rows: list[dict[str, object]] = []
    for scenario, horizon in product(ANALYSES, HORIZONS):
        days = asset.table.index.drop(list(asset.left_out(scenario)))
        origins = days[TRAIN_SIZE - 1 : len(days) - horizon]
        reasons = unscored(days, origins, horizon, asset.disproved)
        rows += [
            {
                "scenario": scenario,
                "symbol": asset.symbol,
                "horizon": horizon,
                "origin": origin,
                "reason": reason,
            }
            for origin, reason in reasons[reasons != ""].items()
        ]
    return rows


def write_quality(assets: dict[str, list[Asset]], output: Path) -> None:
    """Write every flag, every missing session and everything that an analysis leaves out."""
    everyone = [asset for group in assets.values() for asset in group]
    natures = {asset.symbol: quality.natures(asset.flags, asset.reviewed) for asset in everyone}
    flags = pd.concat(
        [
            asset.flags.assign(
                symbol=asset.symbol,
                nature=asset.flags["session"]
                .map(natures[asset.symbol])
                .where(asset.flags["verdict"] != "split", "split"),
            )
            for asset in everyone
        ]
    )
    flags.to_csv(output / "flags.csv", index=False)
    missing = []
    for kind, calendar in CALENDARS.items():
        tables = {asset.symbol: asset.table for asset in everyone if asset.kind == kind}
        for symbol, days in quality.missing_sessions(tables, calendar).items():
            missing += [{"symbol": symbol, "session": day} for day in days]
    holes = pd.DataFrame(missing, columns=["symbol", "session"])
    holes.to_csv(output / "missing.csv", index=False)
    columns = ["scenario", "symbol", "session", "leaves", "nature", "decided_by", "reason"]
    pd.DataFrame([row for asset in everyone for row in exclusions(asset)], columns=columns).to_csv(
        output / "exclusions.csv", index=False
    )
    columns = ["scenario", "symbol", "horizon", "origin", "reason"]
    pd.DataFrame(
        [row for asset in everyone for row in without_score(asset)], columns=columns
    ).to_csv(output / "unscored.csv", index=False)
    rows = [
        {
            "Class": name,
            "Asset": asset.symbol,
            "Sessions": len(asset.table),
            "First": f"{asset.table.index[0]:%F}",
            "Last": f"{asset.table.index[-1]:%F}",
            "Missing": int((holes["symbol"] == asset.symbol).sum()),
            **{
                nature.capitalize(): int((natures[asset.symbol] == nature).sum())
                for nature in quality.NATURES
            },
            "Split": int((asset.flags["verdict"] == "split").sum()),
        }
        for name, group in assets.items()
        for asset in group
    ]
    text = (
        "# Quality of the archives\n\nPrivate. Days of each nature, by asset. Nothing was "
        f"changed.\n\n{markdown(pd.DataFrame(rows))}\n"
    )
    (output / "quality.md").write_text(text, encoding="utf-8")


def effects(effect: pd.DataFrame, sizes: Mapping[str, int]) -> pd.DataFrame:
    """Mean effect of the suspect days on the gap of a class, by place.

    An asset without a suspect day counts as zero.
    """
    keys = ["class", "horizon", "place"]
    change = effect.assign(change=effect["gap"] - effect["neutral_gap"])
    wide = change.pivot_table(
        index=keys, columns="reference", values="change", aggfunc="sum", observed=True
    )
    # The share of forecasts is the same for both references.
    wide["forecasts"] = effect.groupby(keys, observed=True)["forecasts"].sum() / len(REFERENCES)
    found = wide.div(wide.index.get_level_values("class").map(sizes), axis=0).reset_index()
    order = found["place"].map({place: n for n, place in enumerate(PLACES)})
    return found.assign(order=order).sort_values(["class", "horizon", "order"])[
        [*keys, "forecasts", *REFERENCES]
    ]


def report(
    table: pd.DataFrame,
    checks: pd.DataFrame,
    found: pd.DataFrame,
    effect: pd.DataFrame,
    origin: Mapping[str, str],
) -> str:
    """Write the report. It only holds numbers that cover a whole class or a whole asset."""

    def number(value: float) -> str:
        return f"{value:+.4f}"

    parts = [
        "# Does intraday information improve volatility forecasting across asset classes?",
        "Written by intraday_study.py. A negative gap favours the model that reads intraday "
        "prices. The answers follow section 7 of the protocol.",
        "\n".join(f"- {name}: {value}" for name, value in origin.items()),
        "## Suspect days, kept and left out",
        "The main analysis keeps the suspect days, the second one leaves them out. A conclusion "
        "that depends on them is fragile.",
    ]
    if not found.empty:
        shown = found[["class", "horizon"]].rename(columns=str.capitalize)
        for label, title in (("with", "Kept"), ("without", "Left out")):
            for column, reference in (("gap_garch", GARCH), ("gap_daily_har", "daily HAR")):
                shown[f"{title}: gap with {reference}"] = found[f"{label}_{column}"].map(number)
            shown[f"{title}: p"] = found[f"{label}_adjusted_p"].map("{:.3f}".format)
            shown[f"{title}: answer"] = found[f"{label}_answer"]
        parts.append(markdown(shown.assign(Conclusion=found["conclusion"])))
        opposed = [
            f"- {row['class']}, {row['horizon']}, {title}: {row[f'{label}_checks_opposed']}"
            for _, row in found.iterrows()
            for label, title in zip(("with", "without"), ANALYSES, strict=True)
            if row[f"{label}_answer"].startswith("improves") and row[f"{label}_checks_opposed"]
        ]
        if opposed:
            parts += ["Checks that disagree with a gain:", "\n".join(opposed)]
    parts += [
        "## Where the suspect days act",
        "Mean change of the gap that the suspect days cause in each place, and share of the "
        "forecasts that read one there. It is measured by giving them a usual value, known at "
        "that time. A positive change hides a gain. This describes, it decides nothing.",
        "No suspect day."
        if effect.empty
        else markdown(
            effect.assign(
                forecasts=effect["forecasts"].map("{:.1%}".format),
                **{name: effect[name].map(number) for name in REFERENCES},
            ).rename(columns={name: f"change with {name}" for name in REFERENCES})
        ),
    ]
    main = table[table["scenario"].isin(ANALYSES) & (table["target"] == PRIMARY["target"])]
    for name in [*CLASSES, *sorted(set(table["class"]) - set(CLASSES))]:
        rows = main[(main["class"] == name) & (main["model"] == INTRADAY)]
        if rows.empty:
            continue
        shown = pd.DataFrame(
            {
                "Analysis": rows["scenario"],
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
        done = [analyse(asset) for asset in work]
    else:
        with ProcessPoolExecutor(jobs) as pool:
            done = list(pool.map(analyse, work))
    effects_by_asset = []
    for (name, asset), answer in zip(everyone, done, strict=True):
        problems += answer.problems
        if any(key[0] == MAIN for key in answer.losses):
            found.setdefault(name, {})[asset.symbol] = answer.losses
        if not answer.impact.empty:
            effects_by_asset.append(answer.impact.assign(**{"class": name}))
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
        [
            robustness(name, one, common, analysis)
            for name, one in found.items()
            for analysis in ANALYSES
        ],
        ignore_index=True,
    )
    conclusions = verdicts(table, checks)
    impacts = pd.concat(effects_by_asset, ignore_index=True) if effects_by_asset else pd.DataFrame()
    table.to_csv(output / "results.csv", index=False)
    checks.to_csv(output / "robustness.csv", index=False)
    conclusions.to_csv(output / "verdicts.csv", index=False)
    impacts.to_csv(output / "impact.csv", index=False)
    (output / "problems.txt").write_text("\n".join([*problems, ""]), encoding="utf-8")
    out = sum(len(asset.left_out(MAIN)) for asset in work)
    more = sum(len(asset.left_out(FILTERED)) for asset in work) - out
    late = sum(len(asset.disproved) for asset in work)
    total = sum(len(asset.table) for asset in work)
    origin["Days"] = (
        f"{total:,}. Both analyses leave out {out} impossible or proved errors, and the scores of "
        f"{late} days proved wrong later. The second one also leaves out {more} suspect days. "
        "Each one has its reason in exclusions.csv"
    )
    origin["Problems"] = f"{len(problems)}, listed in problems.txt"
    summary = impacts
    if not impacts.empty:
        summary = effects(impacts, {name: len(one) for name, one in found.items()})
    (output / "report.md").write_text(
        report(table, checks, conclusions, summary, origin), encoding="utf-8"
    )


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
        check_settings(PROTOCOL.read_text(encoding="utf-8"))
        if (options.output / "results.csv").exists():
            raise DataError(f"{options.output} already holds results, choose another folder")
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
                "Scripts": ", ".join(
                    f"{path.name} ({hashlib.sha256(path.read_bytes()).hexdigest()[:12]})"
                    for path in sorted(Path(__file__).parent.glob("intraday_*.py"))
                ),
                "Software": software(),
            }
            run(assets, options.output, origin, options.jobs)
    except DataError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
