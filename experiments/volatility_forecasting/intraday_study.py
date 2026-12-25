"""Does intraday information improve volatility forecasting across asset classes?

    uv run experiments/volatility_forecasting/intraday_study.py synthetic FOLDER
    uv run experiments/volatility_forecasting/intraday_study.py check FOLDER --output PRIVATE
    uv run experiments/volatility_forecasting/intraday_study.py run FOLDER --output PRIVATE \
        --protocol SHA256 --library SHA256

``synthetic`` invents archives with the layout of VOLARE. ``check`` verifies the checksums and the
quality of the archives, without any model. ``run`` compares the models as intraday_protocol.md
says, and asks for the SHA-256 of that file and the one of the library, so neither can change
unnoticed. intraday_rehearsal.md gives both. FOLDER holds the archives and their SHA256SUMS. PRIVATE
must be outside every Git repository: its quality files describe single days of the data.
"""

import argparse
import hashlib
import re
import time
import warnings
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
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
import scipy.optimize
import scipy.stats
from garch_benchmark import software

import volatilitylab
from volatilitylab.core import DataError, ModelError, ModelWarning, VolatilityModel
from volatilitylab.core.measures import windows
from volatilitylab.forecasting import diebold_mariano, qlike, walk_forward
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
FEWEST_DATES = 1000  # of a class, for an inference that can be trusted
# Highest autocorrelation of the ratio of two forecasts, after the dates divided by MEMORY_LAG.
MEMORY_LAG, LASTING = 20, 0.3

LOGS = "logarithm of the forecast"  # in place of a loss, to compare forecasts without any target
SAME_LEVEL = "qlike at the same level"  # without the constant distance between two forecasts

SQUARED = "squared return"
UNSCALED = "rv5_ss, not rescaled"
TARGETS = ("rv5_ss", "rv5", "bv5", SQUARED, UNSCALED)
COMPARABLE = (0.8, 1.25)  # factor of the first window that allows a target without a factor
GARCH, DAILY_HAR = "GARCH(1,1)", f"HAR(1,5,22) on {SQUARED}"
REFERENCES = (GARCH, DAILY_HAR)
INTRADAY, OTHER_INPUTS = "HAR(1,5,22) on rv5_ss", ("HAR(1,5,22) on rv5", "HAR(1,5,22) on bv5")
PRIMARY = {"target": "rv5_ss", "loss": "qlike"}
MAIN, FILTERED, WHOLE_DAYS = "main", "without the suspect days", "whole days"
EXPANDING = {MAIN: "main, growing window", FILTERED: "without the suspect days, growing window"}
# Are the suspect days left out?
SCENARIOS = {
    MAIN: False,
    FILTERED: True,
    WHOLE_DAYS: False,
    EXPANDING[MAIN]: False,
    EXPANDING[FILTERED]: True,
}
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
# Conclusions, from the first that is tried to the last. Exactly one applies.
NO_DATA, UNRELIABLE = "not enough data", "inference not reliable"
UNCLEAR = "not established"
DEPENDS = "fragile, depends on the suspect days"
WORSE, FRAGILE, ROBUST = "worse", "improves, fragile", "improves, robust"
CONCLUSIONS = (NO_DATA, UNRELIABLE, UNCLEAR, DEPENDS, WORSE, FRAGILE, ROBUST)

FloatArray = npt.NDArray[np.float64]

INTERVALS = {"stocks": 79, "forex": 288, "futures": 276}  # 5-minute returns in a full session
CALENDARS = {"stocks": "XNYS", "forex": None, "futures": None}
FUTURES = {"ES": "Equity index future"} | dict.fromkeys(
    ("CL", "NG", "GC", "C"), "Commodity futures"
)
CLASSES = ("Equities", "Exchange rates", "Commodity futures")
TINY = 1e-12  # in place of a zero that a model reads
SIGNS = {-1: "better", 0: "unclear", 1: "worse"}  # for the intraday model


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
        "FEWEST_DATES": FEWEST_DATES,
        "MEMORY_LAG": MEMORY_LAG,
        "LASTING": LASTING,
        "NEUTRAL": NEUTRAL,
        "COMPARABLE": COMPARABLE,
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


def library(folder: Path | None = None) -> str:
    """SHA-256 of the list of the files of VolatilityLab, each with its own SHA-256.

    A version number does not change while a version is prepared. This does, with any file.
    """
    folder = folder or Path(volatilitylab.__file__).parent
    files = {path.relative_to(folder).as_posix(): path for path in folder.rglob("*.py")}
    lines = (
        f"{hashlib.sha256(files[name].read_bytes()).hexdigest()}  {name}\n"
        for name in sorted(files)
    )
    return hashlib.sha256("".join(lines).encode()).hexdigest()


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


def readable(measure: pd.Series) -> pd.Series:
    """The measure that a model reads. A variance of zero is possible, but HARModel refuses it."""
    return measure.clip(lower=TINY)


@dataclass(frozen=True, slots=True, eq=False)
class PositiveHAR(HARModel):
    """The HAR of the library, estimated with a constant and weights that cannot be negative.

    A regression without this limit can expect a negative variance after an extreme day. HARModel
    then takes the lowest value of the window. For a squared return, that is almost zero, and QLIKE
    punishes it without limit: one such day decides the comparison of a whole class.
    """

    def fit(self, returns: pd.Series) -> HARFit:
        """Estimate the regression by least squares, among the weights that are not negative."""
        with warnings.catch_warnings():  # it may warn about weights that are not kept
            warnings.filterwarnings("ignore", ".*persistence is", ModelWarning)
            fitted = HARModel(self.measure, self.lags).fit(returns)
        level = float(fitted._variance.mean())
        relative = fitted._variance.to_numpy() / level
        longest = max(self.lags)
        past = windows(relative[:-1], longest)
        design = np.column_stack(
            [np.ones(len(past)), *(past[:, -lag:].mean(axis=1) for lag in self.lags)]
        )
        target = relative[longest:]
        weights, _ = scipy.optimize.nnls(design, target)
        persistence = float(weights[1:].sum())
        if persistence >= 1:
            warnings.warn(
                f"{self.name}: persistence is {persistence:.4f}, long horizons are unreliable",
                ModelWarning,
                stacklevel=2,
            )
        betas = zip(self.lags, weights[1:], strict=True)
        parameters = dict(fitted.parameters) | {"const": float(weights[0]) * level}
        parameters |= {f"beta[{lag}]": float(value) for lag, value in betas}
        missed = target - design @ weights
        diagnostics = replace(
            fitted.diagnostics,
            persistence=persistence,
            r_squared=1 - float((missed**2).mean() / target.var()),
        )
        return replace(fitted, parameters=parameters, diagnostics=diagnostics)


def models(table: pd.DataFrame) -> list[VolatilityModel]:
    """Models of the protocol. Only the last three read intraday prices."""
    squares = readable(session_returns(table) ** 2).rename(SQUARED)
    daily_range = readable(table["pr"]).rename("daily range")
    return [
        GARCHModel(),
        PositiveHAR(squares),
        EWMA(),
        GJRGARCHModel(),
        PositiveHAR(daily_range),
        *(PositiveHAR(readable(table[name])) for name in ("rv5_ss", "rv5", "bv5")),
    ]


@dataclass(frozen=True)
class Version:
    """The usable sessions of an asset, as they were known from the session ``since``."""

    since: pd.Timestamp
    table: pd.DataFrame


@dataclass(frozen=True)
class Forecasts:
    """Forecasts of every model by origin, and the factor of each target at the same moment."""

    variance: pd.DataFrame
    level: pd.DataFrame
    unit: float  # mean squared return of the first estimation window


def forecast(
    versions: Sequence[Version],
    problems: list[str] | None = None,
    make: Callable[[pd.DataFrame], Sequence[VolatilityModel]] | None = None,
    expanding: bool = False,
) -> Forecasts:
    """Forecasts of one asset, each made with the version of the data known at its origin.

    A new version never changes the forecasts made before it. From its first session, the models
    are estimated again on the corrected past, with the same calendar of estimations. Only the
    models of the main question must work.
    """
    problems = [] if problems is None else problems
    longest = max(HORIZONS)
    pieces: dict[str, list[pd.DataFrame]] = {}
    levels, unit = [], None
    failed: set[str] = set()
    for number, version in enumerate(versions):
        table = version.table
        until = versions[number + 1].since if number + 1 < len(versions) else None
        if until is not None:  # the later sessions belong to the next version
            end = int(table.index.searchsorted(until))
            if end < TRAIN_SIZE:
                continue
            table = table.iloc[: end + longest]
        returns = session_returns(table)

        def own(values: pd.DataFrame, version: Version = version, until=until) -> pd.DataFrame:
            chosen = values.index >= version.since
            if until is not None:
                chosen &= values.index < until
            return values[chosen]

        for model in (make or models)(version.table):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ModelWarning)
                try:
                    done = walk_forward(
                        [model],
                        returns,
                        horizon=longest,
                        train_size=TRAIN_SIZE,
                        expanding=expanding,
                        refit_every=REFIT_EVERY,
                    )
                    pieces.setdefault(model.name, []).append(own(done.variance))
                except ModelError as error:
                    if model.name in (*REFERENCES, INTRADAY):
                        raise
                    failed.add(model.name)
                    problems.append(f"{model.name}: {error}")
            problems += [str(item.message) for item in caught]
        squares = returns**2
        unit = float(squares.iloc[:TRAIN_SIZE].mean()) if unit is None else unit
        past = pd.concat([squares.rename(SQUARED), table[["rv5_ss", "rv5", "bv5"]]], axis=1)
        means = (past.expanding() if expanding else past.rolling(TRAIN_SIZE)).mean()
        level = pd.DataFrame({name: means[SQUARED] / means[name] for name in means})
        # The first window decides, before any forecast, if the target needs no factor.
        first = float(level["rv5_ss"].iloc[TRAIN_SIZE - 1]) if not levels else np.nan
        level[UNSCALED] = 1.0
        if not levels and not COMPARABLE[0] <= first <= COMPARABLE[1]:
            failed.add(UNSCALED)
        levels.append(own(level.iloc[TRAIN_SIZE - 1 :]))
    if unit is None:
        raise DataError("no session has a full estimation window before it")
    return Forecasts(
        variance=pd.concat(
            [pd.concat(parts) for name, parts in pieces.items() if name not in failed], axis=1
        ),
        level=pd.concat(levels).drop(columns=[UNSCALED] if UNSCALED in failed else []),
        unit=unit,
    )


def unscored(
    calendar: pd.DatetimeIndex,
    origins: pd.Index,
    horizon: int,
    table: pd.DataFrame,
    final: pd.Index,
) -> pd.Series:
    """Why each origin has no score, or an empty text when it has one.

    The horizon counts the sessions of the ``calendar``, usable or not. So a session left out
    removes every forecast that covers it, and never moves the end of a horizon. ``final`` holds
    the sessions whose measures can be trusted once every proof is known.
    """
    place = calendar.get_indexer(origins)
    if len(place) and place.max() + horizon >= len(calendar):
        raise ValueError("a target ends after the last session")

    def covered(days: pd.Index) -> npt.NDArray[np.bool_]:
        before = np.concatenate([[0], np.cumsum(calendar.isin(days))])
        found: npt.NDArray[np.bool_] = before[place + 1 + horizon] > before[place + 1]
        return found

    length = (calendar[place + horizon] - calendar[place]).days
    found = np.select(
        [
            covered(calendar.difference(table.index)),
            covered(table.index.difference(final)),
            length > np.ceil(7 * horizon / 5) + 6,
        ],
        ["covers a session without data", "covers a session left out", "covers a long hole"],
        "",
    )
    return pd.Series(found, origins, dtype="object")


@dataclass
class Scores:
    """What the scores of an asset need, on its own calendar of sessions."""

    forecasts: dict[int, pd.DataFrame]  # by horizon: scored origins, mean variance of each model
    level: pd.DataFrame  # by origin: factor of each target
    measures: pd.DataFrame  # by session of the calendar, missing when it cannot be trusted
    unit: float
    _values: dict[tuple[str, int, str], FloatArray] = field(default_factory=dict, repr=False)
    _factors: dict[tuple[str, int], FloatArray] = field(default_factory=dict, repr=False)

    def factor(self, target: str, horizon: int) -> FloatArray:
        """Factor of a target at the scored origins."""
        key = target, horizon
        if key not in self._factors:
            place = self.level.index.get_indexer(self.forecasts[horizon].index)
            self._factors[key] = self.level[target].to_numpy()[place]
        return self._factors[key]

    def realized(self, target: str, horizon: int) -> FloatArray:
        """Mean measure of the sessions ahead at each scored origin, rescaled for the forecasts."""
        place = self.measures.index.get_indexer(self.forecasts[horizon].index)
        measure = self.measures[target].to_numpy()
        ahead = np.lib.stride_tricks.sliding_window_view(measure, horizon).mean(axis=1)
        found: FloatArray = ahead[place + 1] * self.factor(target, horizon)
        return found

    def same_level(self, target: str, horizon: int, first: str, second: str) -> FloatArray:
        """QLIKE gap of two models, once one number has multiplied the forecasts of the first one.

        With this number, the logarithm of the ratio of both forecasts is zero on average.
        """
        known = self.forecasts[horizon]
        one, two = known[first].to_numpy(), known[second].to_numpy()
        one = one / np.exp(np.nanmean(np.log(one / two)))
        realized = self.realized(target, horizon)
        found: FloatArray = qlike(realized, one) - qlike(realized, two)
        return found

    def values(self, target: str, horizon: int, loss: str) -> FloatArray:
        """Losses by origin and model, comparable between assets, or logarithms of the forecasts.

        A realized measure takes the level of the squared returns with the factor known at each
        origin. Squared errors are divided by the squared mean variance of the first window.
        """
        key = target, horizon, loss
        if key not in self._values:
            realized = self.realized(target, horizon)[:, None]
            known = self.forecasts[horizon].to_numpy()
            if loss == LOGS:
                self._values[key] = np.log(known)
            elif loss == "qlike":
                self._values[key] = qlike(realized, known)
            else:
                self._values[key] = ((realized - known) / self.unit) ** 2
        return self._values[key]

    def losses(self, target: str, horizon: int, loss: str) -> pd.DataFrame:
        """Losses of every model on the same origins."""
        forecasts = self.forecasts[horizon]
        return pd.DataFrame(self.values(target, horizon, loss), forecasts.index, forecasts.columns)


def score(
    forecasts: Forecasts, table: pd.DataFrame, final: pd.DataFrame, calendar: pd.DatetimeIndex
) -> Scores:
    """Match the forecasts with the measures of the sessions that follow on the calendar."""
    measures = final[["rv5_ss", "rv5", "bv5"]].copy()
    measures[SQUARED] = session_returns(final) ** 2
    measures[UNSCALED] = measures["rv5_ss"]
    mean = {}
    names = forecasts.variance.columns.unique("model")
    for horizon in HORIZONS:
        place = calendar.get_indexer(forecasts.variance.index)
        origins = forecasts.variance.index[place + horizon < len(calendar)]
        reasons = unscored(calendar, origins, horizon, table, final.index)
        chosen = forecasts.variance.loc[origins[(reasons == "").to_numpy()]]
        mean[horizon] = pd.DataFrame(
            {name: chosen[name].iloc[:, :horizon].mean(axis=1) for name in names}
        )
    return Scores(mean, forecasts.level, measures.reindex(calendar), forecasts.unit)


def by_day(
    place: npt.NDArray[np.int_],
    logs: FloatArray,
    inverses: FloatArray,
    measure: FloatArray,
    horizon: int,
) -> FloatArray:
    """Losses of the forecasts made at ``place``, by target day instead of by origin.

    The loss of an origin is ``log + inverse * mean of the measure over its horizon``, the QLIKE.
    Each origin gives one part in ``horizon`` of its loss to each day that it covers, so the sum
    does not change. Two days then share no measure, as in Hodrick (1992). A day that no origin
    covers is missing. ``measure`` has one value for each session of the calendar. The last axis
    of every argument is the session or the origin, the others are free.
    """
    size = measure.shape[-1]

    def covering(values: FloatArray) -> FloatArray:
        each = np.zeros((*values.shape[:-1], size + 1))
        each[..., place + 1] = values
        total = each.cumsum(axis=-1)
        day = np.arange(size)
        found: FloatArray = total[..., day] - total[..., np.maximum(day - horizon, 0)]
        return found

    covered = covering(np.ones(len(place))) > 0.5
    usable = np.where(covered, measure, 0.0)
    found = (covering(logs) + usable * covering(inverses)) / horizon
    result: FloatArray = np.where(covered, found, np.nan)
    return result


def whole_days(
    table: pd.DataFrame,
    splits: Mapping[pd.Timestamp, float],
    calendar: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """The same table from close to close: the squared night is added to each measure.

    Every probable split needs a confirmed ratio, 1 when it was not a split. A session is left out
    when the close before it, on the ``calendar``, is missing or left out.
    """
    flags = quality.check(table, INTERVALS["stocks"], quotes=False)
    unknown = set(flags.loc[flags["verdict"] == "split", "session"]) - set(splits)
    if unknown:
        raise DataError(f"confirm {len(unknown)} probable splits, the first on {min(unknown):%F}")
    ratios = pd.Series(1.0, table.index)
    for day, ratio in splits.items():
        if day in ratios.index:
            ratios[day] = ratio
    sessions = table.index if calendar is None else calendar
    before = table["close_price"].reindex(sessions).shift(1).reindex(table.index) / ratios
    night = np.log(table["open_price"] / before) ** 2
    whole = table.assign(open_price=before)
    for name in ("rv5_ss", "rv5", "bv5", "pr"):
        whole[name] += night
    return whole[before.notna()]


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

    missing: Sequence[pd.Timestamp] = ()

    @property
    def calendar(self) -> pd.DatetimeIndex:
        """Every session of the asset, with those that the archive lacks."""
        return pd.DatetimeIndex(self.table.index.union(pd.DatetimeIndex(self.missing)))

    def left_out(self, scenario: str) -> set[pd.Timestamp]:
        """Sessions that the rules leave out on the same evening, before any proof."""
        out = quality.impossible(self.flags)
        if SCENARIOS[scenario]:
            out |= quality.suspects(self.flags)
        return out & set(self.table.index)

    def first_use(self, known: pd.Timestamp) -> pd.Timestamp:
        """First session whose forecast may read something public since ``known``."""
        return quality.first_use(known, self.kind == "stocks")

    def known(self, scenario: str, origin: pd.Timestamp | None = None) -> pd.DataFrame:
        """Usable sessions for a forecast made at ``origin``, or once every proof is known."""
        out, table = self.left_out(scenario), self.table

        def public(moment: pd.Timestamp | None) -> bool:
            return moment is not None and (origin is None or self.first_use(moment) <= origin)

        fixed = {}
        for day, review in self.reviewed.items():
            if day not in table.index or not public(review.known):
                continue
            if review.verdict == "event":
                out -= {day} - quality.impossible(self.flags)
            elif public(review.corrected_known):
                fixed[day] = review.corrected
                out -= {day}
            else:
                out |= {day}
        if fixed:
            table = table.copy()
            for day, values in fixed.items():
                table.loc[day, quality.CORRECTED] = values
        return table.drop(index=list(out))

    def versions(self, scenario: str) -> list[Version]:
        """The versions of the data, each from the first session that may read it."""
        moments = {
            self.first_use(moment)
            for review in self.reviewed.values()
            for moment in (review.known, review.corrected_known)
            if moment is not None
        }
        found: list[Version] = []
        for since in [self.table.index[0], *sorted(moments)]:
            table = self.known(scenario, since)
            if not found or not table.equals(found[-1].table):
                found.append(Version(since, table))
        return found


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
        fitted = PositiveHAR(readable(self.estimated)).fit(returns)
        return replace(fitted, _model=HARModel(readable(self.read))).apply(returns)


def neutral(measure: pd.Series, days: Collection[pd.Timestamp]) -> pd.Series:
    """The measure with a usual value on some days: the median of the usable sessions before."""
    found = measure.copy()
    usable = ~measure.index.isin(list(days))
    for place in np.flatnonzero(~usable):
        before = measure.iloc[:place][usable[:place]].iloc[-NEUTRAL:]
        if len(before):
            found.iloc[place] = before.median()
    return found


def exposed(suspect: npt.NDArray[np.bool_]) -> pd.DataFrame:
    """Does each origin read a suspect day, by place? ``suspect`` has one value per session."""
    origins = np.arange(TRAIN_SIZE - 1, len(suspect))
    estimated = origins - (origins - (TRAIN_SIZE - 1)) % REFIT_EVERY
    before = np.concatenate([[0], np.cumsum(suspect)])

    def among(first: npt.NDArray[np.int_], last: npt.NDArray[np.int_]) -> npt.NDArray[np.bool_]:
        found: npt.NDArray[np.bool_] = before[last + 1] > before[first]
        return found

    return pd.DataFrame(
        {
            "estimation": among(estimated - TRAIN_SIZE + 1, estimated),
            "inputs": among(origins - 21, origins),
            "scale of the target": among(origins - TRAIN_SIZE + 1, origins),
        }
    )


def impact(asset: Asset, versions: Sequence[Version], forecasts: Forecasts) -> pd.DataFrame:
    """Main gap of an asset when the suspect days take a usual value in one place at a time.

    Only ``rv5_ss`` changes, so the references keep their forecasts. This describes where the
    suspect days act. It decides nothing.
    """
    raw, final = asset.table["rv5_ss"], asset.known(MAIN)
    doubtful = quality.suspects(asset.flags) | {
        day for day, review in asset.reviewed.items() if review.verdict == "error"
    }

    def among(table: pd.DataFrame) -> set[pd.Timestamp]:
        """Suspect days that a table still holds as they were first published."""
        same = table.index[table["rv5_ss"] == raw.reindex(table.index)]
        return doubtful & set(same)

    days = set().union(*(among(version.table) for version in versions))
    if not days:
        return pd.DataFrame()

    def calm(table: pd.DataFrame) -> pd.DataFrame:
        return table.assign(rv5_ss=neutral(table["rv5_ss"], among(table)))

    def alone(make: Callable[[pd.DataFrame], VolatilityModel], column: str) -> Forecasts:
        """Forecasts of one form of the intraday model, with the usual values in a column."""
        changed = [
            Version(one.since, one.table.assign(**{column: calm(one.table)["rv5_ss"]}))
            for one in versions
        ]
        # The main forecasts report the same warnings.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ModelWarning)
            return forecast(changed, make=lambda table: [make(table)])

    def usual(table: pd.DataFrame) -> pd.Series:
        return table["usual"].rename("rv5_ss")

    everywhere = alone(lambda table: PositiveHAR(readable(table["rv5_ss"])), "rv5_ss")
    others = forecasts.variance.drop(columns=INTRADAY, level="model")
    variances = {
        choice: pd.concat([one.variance, others], axis=1)
        for choice, one in {
            (True, False): alone(lambda t: TwoSeriesHAR(usual(t), t["rv5_ss"]), "usual"),
            (False, True): alone(lambda t: TwoSeriesHAR(t["rv5_ss"], usual(t)), "usual"),
            (True, True): everywhere,
        }.items()
    }

    def scores(estimated: bool, read: bool, scale: bool, target: bool) -> Scores:
        return score(
            Forecasts(
                variances.get((estimated, read), forecasts.variance),
                everywhere.level if scale else forecasts.level,
                forecasts.unit,
            ),
            asset.table,
            calm(final) if target else final,
            asset.calendar,
        )

    touched = []
    for number, version in enumerate(versions):
        table = version.table
        if len(table) < TRAIN_SIZE:
            continue
        shares = exposed(table.index.isin(list(among(table))))
        shares.index = table.index[TRAIN_SIZE - 1 :]
        until = versions[number + 1].since if number + 1 < len(versions) else None
        chosen = shares.index >= version.since
        touched.append(shares[chosen & (shares.index < until)] if until else shares[chosen])
    reads = pd.concat(touched)
    suspect = asset.calendar.isin(list(among(final)))

    variants = {None: scores(False, False, False, False)}
    for number, place in enumerate(PLACES):
        variants[place] = scores(*(number == n or place == "everywhere" for n in range(4)))
    rows = []
    for horizon, reference in product(HORIZONS, REFERENCES):
        gap = {}
        for place, one in variants.items():
            table = one.losses("rv5_ss", horizon, "qlike")
            gap[place] = float((table[INTRADAY] - table[reference]).mean())
        origins = variants[None].forecasts[horizon].index
        ahead = np.lib.stride_tricks.sliding_window_view(suspect, horizon).any(axis=1)
        share = reads.loc[origins].assign(
            targets=ahead[asset.calendar.get_indexer(origins) + 1],
        )
        share["everywhere"] = share.any(axis=1)
        rows += [
            {
                "symbol": asset.symbol,
                "horizon": horizon,
                "reference": reference,
                "place": place,
                "suspect_days": len(days),
                "forecasts": float(share[place].mean()),
                "gap": gap[None],
                "neutral_gap": gap[place],
            }
            for place in PLACES
        ]
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Answer:
    """What a worker sends back: scores by scenario, impact of the suspect days, problems."""

    scores: dict[str, Scores]
    impact: pd.DataFrame
    problems: list[str]


def main_models(table: pd.DataFrame) -> list[VolatilityModel]:
    """The three models of the main question."""
    return [model for model in models(table) if model.name in (*REFERENCES, INTRADAY)]


def analyse(asset: Asset) -> Answer:
    """Scores of every scenario of an asset, effect of its suspect days, and what went wrong."""
    found: dict[str, Scores] = {}
    effect = pd.DataFrame()
    problems: list[str] = []
    same = asset.left_out(FILTERED) == asset.left_out(MAIN)
    for scenario in SCENARIOS:
        if scenario == WHOLE_DAYS and asset.kind != "stocks":
            continue  # the night of a future can hold a change of contract
        twin = {FILTERED: MAIN, EXPANDING[FILTERED]: EXPANDING[MAIN]}.get(scenario)
        if twin is not None and same:
            found |= {scenario: found[twin]} if twin in found else {}
            continue
        messages: list[str] = []
        growing = scenario in EXPANDING.values()
        try:
            versions, final = asset.versions(scenario), asset.known(scenario)
            if scenario == WHOLE_DAYS:
                versions = [
                    Version(one.since, whole_days(one.table, asset.splits, asset.calendar))
                    for one in versions
                ]
                final = whole_days(final, asset.splits, asset.calendar)
            forecasts = forecast(
                versions, messages, main_models if growing else None, expanding=growing
            )
            scores = score(forecasts, asset.table, final, asset.calendar)
            count = len(scores.forecasts[max(HORIZONS)])
            if count < SMALLEST_SAMPLE:
                raise DataError(f"{count} scored forecasts, the protocol asks {SMALLEST_SAMPLE}")
            found[scenario] = scores
            if scenario == MAIN:
                try:
                    effect = impact(asset, versions, forecasts)
                except ModelError as error:
                    messages.append(f"effect of the suspect days not measured, {error}")
        except (DataError, ModelError) as error:
            messages.append(f"left out of this scenario, {error}")
        problems += [f"{asset.symbol}, {scenario}: {message}" for message in messages]
    return Answer(found, effect, problems)


# --- one class -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Comparison:
    """Mean gap between two models in a class, its 95% interval and its tests.

    A negative ``difference`` favours the first model. ``second`` is the answer of the control
    test, :func:`subsampling`: -1, 0 or 1, or None without it. ``memory`` tells how long the
    forecasts of both models stay apart, see :func:`memory`. ``level`` is the answer of the main
    test at 5% when both forecasts of each asset have the same level, and ``level_difference`` the
    mean gap that is left then. They are a control, not a performance.
    """

    difference: float
    low: float
    high: float
    p_value: float
    second: int | None
    dates: int
    memory: float | None = None
    level: int | None = None
    level_difference: float | None = None


def class_mean(table: pd.DataFrame) -> pd.Series:
    """Mean gap of the assets on each date that at least half of them have.

    One series per class allows for the correlation between assets, whatever its form.
    """
    values = table.to_numpy(dtype=float)
    known = ~np.isnan(values)
    count = known.sum(axis=1)
    kept = (count >= max(values.shape[1], 1) / 2) & (count > 0)
    total = np.where(known, values, 0.0)[kept].sum(axis=1)
    return pd.Series(total / count[kept], table.index[kept])


def without_each(table: pd.DataFrame) -> FloatArray:
    """Mean of :func:`class_mean` without each asset in turn, missing if no date is left."""
    values = table.to_numpy(dtype=float)
    known = ~np.isnan(values)
    filled = np.where(known, values, 0.0)
    count = known.sum(axis=1, keepdims=True) - known
    kept = (count >= (values.shape[1] - 1) / 2) & (count > 0)
    means = (filled.sum(axis=1, keepdims=True) - filled) / np.maximum(count, 1)
    dates = kept.sum(axis=0)
    found: FloatArray = np.where(
        dates > 0, np.where(kept, means, 0.0).sum(axis=0) / np.maximum(dates, 1), np.nan
    )
    return found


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


def memory(ratios: pd.DataFrame) -> float:
    """Autocorrelation of the logarithm of a ratio of forecasts, after a twentieth of the dates.

    It covers all assets (columns), so opposite ones do not hide each other. It reads no target, so
    it cannot tell which model wins. When it is high, one model stays above the other one for a
    long part of the sample, which then holds few independent gaps.
    """
    values = ratios.to_numpy(dtype=float)
    values = values - np.nanmean(values, axis=0)
    size = float(np.nansum(values**2))
    lag = len(values) // MEMORY_LAG
    if lag == 0 or size < TINY:
        return 0.0
    return float(np.nansum(values[lag:] * values[:-lag])) / size


def compare(
    gap: pd.Series,
    horizon: int,
    days: pd.Series | None = None,
    ratios: pd.DataFrame | None = None,
    level: pd.Series | None = None,
) -> Comparison:
    """Test whether the mean gap of a class is zero, with two methods.

    The mean over many assets hides their own noise, so what is left lasts longer. The test treats
    every horizon as at least ``SLOWEST`` sessions, which leaves it fewer and slower waves.
    The control test reads the same gaps by target ``days``, and ``ratios`` holds the logarithm
    of the ratio of the two forecasts for each asset. ``level`` holds the gaps at the same level.
    """
    values = gap.to_numpy(dtype=float)
    test = diebold_mariano(values, np.zeros(len(values)), horizon=max(horizon, SLOWEST))
    error = abs(test.mean_difference / test.statistic) if test.statistic else 0.0
    margin = float(scipy.stats.t.ppf(0.975, test.degrees)) * error
    even = None if level is None else compare(level, horizon)
    return Comparison(
        difference=test.mean_difference,
        low=test.mean_difference - margin,
        high=test.mean_difference + margin,
        p_value=test.p_value,
        second=None if days is None else subsampling(days.to_numpy(dtype=float)),
        dates=len(values),
        memory=None if ratios is None else memory(ratios),
        level=None if even is None else int(np.sign(even.difference)) * (even.p_value < LEVEL),
        level_difference=None if even is None else even.difference,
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


Found = Mapping[str, Mapping[str, Scores]]  # by asset, then by scenario
Cell = tuple[str, int]  # class, horizon


def gaps(
    found: Found, scenario: str, target: str, horizon: int, loss: str, first: str, second: str
) -> pd.DataFrame:
    """Loss of the first model minus loss of the second one: origins, then assets.

    With ``LOGS`` as the loss, it is the logarithm of the ratio of both forecasts. For
    ``SAME_LEVEL``, see :meth:`Scores.same_level`.
    """
    names, columns, dates = [], [], []
    for symbol, scenarios in found.items():
        scores = scenarios.get(scenario)
        if scores is None or target not in scores.level:
            continue
        models = list(scores.forecasts[horizon].columns)
        if first in models and second in models:
            names.append(symbol)
            if loss == SAME_LEVEL:
                columns.append(scores.same_level(target, horizon, first, second))
            else:
                values = scores.values(target, horizon, loss)
                columns.append(values[:, models.index(first)] - values[:, models.index(second)])
            dates.append(scores.forecasts[horizon].index)
    if not names:
        return pd.DataFrame()
    if all(index is dates[0] for index in dates):
        return pd.DataFrame(np.column_stack(columns), dates[0], names)
    every = pd.DatetimeIndex(np.unique(np.concatenate([index.to_numpy() for index in dates])))
    table = np.full((len(every), len(names)), np.nan)
    for number, (index, values) in enumerate(zip(dates, columns, strict=True)):
        table[every.searchsorted(index), number] = values
    return pd.DataFrame(table, every, names)


def class_by_day(
    found: Found, scenario: str, target: str, horizon: int, first: str, second: str
) -> pd.Series:
    """QLIKE gap of the class by target day, with the sum of its gaps by origin.

    The weight of an asset at an origin is the one of :func:`class_mean`, and goes with its loss to
    every day of the horizon. A mean by day would use other weights, so the sum would change.
    """
    table = gaps(found, scenario, target, horizon, "qlike", first, second)
    dates = class_mean(table).index
    counts = np.isfinite(table.to_numpy()).sum(axis=1)[table.index.isin(dates)]
    days = found[table.columns[0]][scenario].measures.index
    for symbol in table.columns[1:]:
        days = days.union(found[symbol][scenario].measures.index)
    total = np.full(len(days), np.nan)
    for symbol in table.columns:
        scores = found[symbol][scenario]
        known = scores.forecasts[horizon]
        place = dates.get_indexer(known.index)
        kept = place >= 0
        weight = 1 / counts[place[kept]]
        origins = known.index[kept]
        one, two = known[first].to_numpy()[kept], known[second].to_numpy()[kept]
        own = scores.measures.index
        values = by_day(
            own.get_indexer(origins),
            weight * np.log(one / two),
            weight * scores.factor(target, horizon)[kept] * (1 / one - 1 / two),
            scores.measures[target].to_numpy(),
            horizon,
        )
        where = days.get_indexer(own)
        total[where] = np.where(
            np.isnan(values), total[where], np.nan_to_num(total[where]) + np.nan_to_num(values)
        )
    covered = ~np.isnan(total)
    return pd.Series(total[covered], days[covered])


@dataclass(frozen=True)
class Panel:
    """What the tests read of a class. The simulation has another one, made of invented gaps."""

    found: Found

    def models(self, scenario: str, target: str) -> set[str]:
        """Models with a score for at least one asset."""
        return {
            model
            for one in self.found.values()
            if scenario in one and target in one[scenario].level
            for model in one[scenario].forecasts[HORIZONS[0]].columns
        }

    def gaps(
        self, scenario: str, target: str, horizon: int, loss: str, first: str, second: str
    ) -> pd.DataFrame:
        """See :func:`gaps`."""
        return gaps(self.found, scenario, target, horizon, loss, first, second)

    def by_day(
        self, scenario: str, target: str, horizon: int, first: str, second: str
    ) -> pd.Series:
        """See :func:`class_by_day`."""
        return class_by_day(self.found, scenario, target, horizon, first, second)


def results(name: str, panel: Panel, primary: Sequence[str] = ()) -> pd.DataFrame:
    """Every comparison of a class, one per row.

    With some analyses in ``primary``, only the comparisons that their answers read.
    """
    rows = []
    scenarios = primary or tuple(SCENARIOS)
    targets = (PRIMARY["target"],) if primary else TARGETS
    kinds = (PRIMARY["loss"],) if primary else ("qlike", "mse")
    for scenario, target, horizon, loss in product(scenarios, targets, HORIZONS, kinds):
        others = panel.models(scenario, target)
        if not others:
            continue
        pairs = [(INTRADAY, other) for other in sorted(others - {INTRADAY})]
        pairs += list(product([model for model in OTHER_INPUTS if model in others], REFERENCES))
        if primary:
            pairs = list(product([INTRADAY], REFERENCES))
        for first, second in pairs:
            each = panel.gaps(scenario, target, horizon, loss, first, second)
            days = ratios = level = None
            if loss == "qlike":
                days = panel.by_day(scenario, target, horizon, first, second)
                ratios = panel.gaps(scenario, target, horizon, LOGS, first, second)
                level = class_mean(panel.gaps(scenario, target, horizon, SAME_LEVEL, first, second))
            rows.append(
                {
                    "class": name,
                    "scenario": scenario,
                    "target": target,
                    "horizon": horizon,
                    "loss": loss,
                    "model": first,
                    "reference": second,
                    **vars(compare(class_mean(each), horizon, days, ratios, level)),
                    "assets": each.shape[1],
                    "assets_better": int((each.mean() < 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def robustness(
    name: str,
    panel: Panel,
    common: pd.Timestamp | None,
    analysis: str = MAIN,
    diagnostics: bool = True,
) -> pd.DataFrame:
    """Sign of the main comparison of an analysis when one choice changes, at each horizon.

    ``first`` and ``second`` are the mean gaps with the two references of the main question. They
    are missing when the check has no data, and a check that ``decides`` then fails.
    """
    rows = []
    for horizon in HORIZONS:

        def add(
            check: str, pair: Sequence[pd.Series], decides: bool = True, at: int = horizon
        ) -> None:
            sizes = [float(gap.mean()) if len(gap) else np.nan for gap in pair]
            # Only the squared error needs a test: the other checks read the sign.
            tests = []
            if check == "squared error":
                tests = [compare(gap, at) for gap in pair if len(gap)]
            rows.append(
                {
                    "class": name,
                    "scenario": analysis,
                    "horizon": at,
                    "check": check,
                    "decides": decides,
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
            at: int = horizon,
        ) -> list[pd.DataFrame]:
            return [panel.gaps(scenario, target, at, loss, model, other) for other in REFERENCES]

        def means(each: Sequence[pd.DataFrame]) -> list[pd.Series]:
            return [class_mean(one) for one in each]

        for target in ("rv5", "bv5", SQUARED):
            add(f"target {target}", means(pair(target=target)))
        for model in OTHER_INPUTS:
            add(f"model {model}", means(pair(model=model)))
        if analysis == MAIN and name == CLASSES[0]:
            add(WHOLE_DAYS, means(pair(WHOLE_DAYS)))
        add("squared error", means(pair(loss="mse")))
        main = pair()
        series = means(main)
        middle = [len(gap) // 2 for gap in series]
        add("first half", [gap[:cut] for gap, cut in zip(series, middle, strict=True)])
        add("second half", [gap[cut:] for gap, cut in zip(series, middle, strict=True)])
        if common is not None:
            add("dates shared by the classes", means([one.loc[common:] for one in main]))
        if main[0].shape[1] > 1:
            each = [without_each(one) for one in main]
            for symbol, *sizes in zip(main[0].columns, *each, strict=True):
                add(f"without {symbol}", [pd.Series([size]).dropna() for size in sizes])

        if not diagnostics:
            continue
        add("growing window", means(pair(EXPANDING[analysis])), decides=False)
        add("target not rescaled", means(pair(target=UNSCALED)), decides=False)
        other = pair(FILTERED if analysis == MAIN else MAIN)
        both = [
            one.where(two.reindex(index=one.index, columns=one.columns).notna())
            for one, two in zip(main, other, strict=True)
        ]
        add("forecasts that both analyses score", means(both), decides=False)
    return pd.DataFrame(rows)


def doubts(tests: Sequence[Comparison], sign: int, p_value: float) -> list[str]:
    """Why the inference on a class cannot be trusted. No rule depends on which model is better.

    ``sign`` and ``p_value`` are the answer of the main test. The control test and the comparison at
    the same level are only asked to confirm a gap that the main test finds.
    """
    found = []
    if min(test.dates for test in tests) < FEWEST_DATES:
        found.append("too few dates")
    if any(test.memory is not None and test.memory > LASTING for test in tests):
        found.append("the forecasts stay apart for too long")
    if p_value < LEVEL and any(test.second != sign for test in tests):
        found.append("the control test does not confirm the gap")
    if p_value < LEVEL and any(test.level not in (None, sign) for test in tests):
        found.append("the gap needs a constant distance between the forecasts")
    return found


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
        same = (near[["first", "second"]] < 0).all(axis=1)
        squared = near["check"] == "squared error"
        same = same.where(~squared, near["first"].notna() & ~near["clearly_worse"])
        decides = near["decides"].astype(bool)
        reasons = doubts(cells[name, horizon], sign, p_value)
        if reasons:
            answer = UNRELIABLE
        elif p_value >= LEVEL:
            answer = UNCLEAR
        elif sign > 0:
            answer = WORSE
        elif same[decides].all():
            answer = ROBUST
        else:
            answer = FRAGILE
        found[name, horizon] = {
            "answer": answer,
            "tests": cells[name, horizon],
            "adjusted_p": p_value,
            "doubts": ", ".join(reasons),
            "checks_opposed": ", ".join(near.loc[decides & ~same, "check"]),
            "diagnostics_opposed": ", ".join(near.loc[~decides & ~same, "check"]),
        }
    return found


def conclusion(main: Mapping | None, filtered: Mapping | None) -> str:
    """The one answer of the study, from both analyses. The first rule that applies decides."""
    if main is None or filtered is None:
        return NO_DATA
    one, two = main["answer"], filtered["answer"]
    if UNRELIABLE in (one, two):
        return UNRELIABLE
    if one == two == UNCLEAR:
        return UNCLEAR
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
    if one == WORSE:
        return WORSE
    return FRAGILE if FRAGILE in (one, two) else ROBUST


def verdicts(table: pd.DataFrame, checks: pd.DataFrame) -> pd.DataFrame:
    """Both analyses side by side, and the conclusion of each class at each horizon."""
    main, filtered = (answers(table, checks, analysis) for analysis in ANALYSES)
    rows = []
    for cell in product(CLASSES, HORIZONS):
        row: dict[str, object] = {"class": cell[0], "horizon": cell[1]}
        for label, side in (("with", main.get(cell)), ("without", filtered.get(cell))):
            tests = [test.difference for test in side["tests"]] if side else [np.nan, np.nan]
            row |= {
                f"{label}_gap_garch": tests[0],
                f"{label}_gap_daily_har": tests[1],
                f"{label}_adjusted_p": side["adjusted_p"] if side else np.nan,
                f"{label}_doubts": side["doubts"] if side else "",
                f"{label}_checks_opposed": side["checks_opposed"] if side else "",
                f"{label}_diagnostics_opposed": side["diagnostics_opposed"] if side else "",
                f"{label}_answer": side["answer"] if side else NO_DATA,
            }
        rows.append(row | {"conclusion": conclusion(main.get(cell), filtered.get(cell))})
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
        read = archives.read(folder / names[0], expected[names[0]])
        tables = {symbol: measures.table for symbol, measures in read.items()}
        missing = quality.missing_sessions(tables, CALENDARS[kind])
        for symbol, table in tables.items():
            flags = quality.check(table, INTERVALS[kind], quotes=kind != "stocks")
            asset = Asset(symbol, kind, table, flags, missing=missing[symbol])
            found.setdefault(asset_class(kind, symbol), []).append(asset)
    return found, expected


def confirmed(
    assets: dict[str, list[Asset]],
    reviews: Path | None,
    splits: Path | None,
    corrections: Path | None = None,
) -> None:
    """Add the decisions of a person to the assets."""
    decisions = quality.reviews(reviews) if reviews else {}
    if corrections:
        decisions = quality.corrections(corrections, decisions)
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
    """Every decision on a session of an analysis: what it does, from when, why, and who took it."""
    natures = quality.natures(asset.flags, asset.reviewed)
    rows: list[dict[str, object]] = []
    for scenario in ANALYSES:
        out = asset.left_out(scenario)
        for day in sorted(out | (set(asset.reviewed) & set(asset.table.index))):
            row = {"scenario": scenario, "symbol": asset.symbol, "session": day}
            if day in out:
                flags = asset.flags[
                    (asset.flags["session"] == day)
                    & asset.flags["verdict"].isin(["error", "suspect"])
                ]
                reasons = [
                    f"{flag.code} = {flag.value:.4g} ({quality.RULES[flag.code]})"
                    for flag in flags.itertuples()
                ]
                rows.append(
                    row
                    | {
                        "action": "left out of inputs, estimations and targets",
                        "from": day,
                        "nature": quality.natures(asset.flags)[day],
                        "decided_by": "rule",
                        "reason": "; ".join(reasons),
                    }
                )
            review = asset.reviewed.get(day)
            if review is None:
                continue
            actions = {review.known: "left out of inputs, estimations and targets"}
            if review.verdict == "event":
                kept = day not in quality.impossible(asset.flags)
                actions = {review.known: "back in" if kept and day in out else "label only"}
            elif review.corrected_known is not None:
                actions[review.corrected_known] = "corrected, and its targets are scored"
            rows += [
                row
                | {
                    "action": action,
                    "from": asset.first_use(known),
                    "nature": natures[day],
                    "decided_by": "person",
                    "reason": review.source,
                }
                for known, action in actions.items()
            ]
    return rows


def without_score(asset: Asset) -> list[dict[str, object]]:
    """Every session after the first forecast without a forecast or a score, and why."""
    rows: list[dict[str, object]] = []
    for scenario, horizon in product(ANALYSES, HORIZONS):
        made = pd.DatetimeIndex([])
        versions = asset.versions(scenario)
        for number, version in enumerate(versions):
            origins = version.table.index[TRAIN_SIZE - 1 :]
            origins = origins[origins >= version.since]
            if number + 1 < len(versions):
                origins = origins[origins < versions[number + 1].since]
            made = made.union(origins)
        calendar = asset.calendar
        last = calendar[: len(calendar) - horizon]
        made = made.intersection(last)
        if made.empty:
            continue
        reasons = unscored(calendar, made, horizon, asset.table, asset.known(scenario).index)
        without = last[last >= made[0]].difference(made)
        silent = pd.Series("no usable session at the origin", without, dtype="object")
        reasons = pd.concat([reasons[reasons != ""], silent]).sort_index()
        rows += [
            {
                "scenario": scenario,
                "symbol": asset.symbol,
                "horizon": horizon,
                "origin": origin,
                "reason": reason,
            }
            for origin, reason in reasons.items()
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
    missing = [
        {"symbol": asset.symbol, "session": day} for asset in everyone for day in asset.missing
    ]
    holes = pd.DataFrame(missing, columns=["symbol", "session"])
    holes.to_csv(output / "missing.csv", index=False)
    columns = ["scenario", "symbol", "session", "action", "from", "nature", "decided_by", "reason"]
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
        unsure = [
            f"- {row['class']}, {row['horizon']}, {title}: {row[f'{label}_doubts']}"
            for _, row in found.iterrows()
            for label, title in zip(("with", "without"), ANALYSES, strict=True)
            if row[f"{label}_doubts"]
        ]
        if unsure:
            parts += ["Why an inference is not reliable:", "\n".join(unsure)]
        if opposed:
            parts += ["Checks that disagree with a gain:", "\n".join(opposed)]
        noted = [
            f"- {row['class']}, {row['horizon']}, {title}: {row[f'{label}_diagnostics_opposed']}"
            for _, row in found.iterrows()
            for label, title in zip(("with", "without"), ANALYSES, strict=True)
            if row[f"{label}_answer"].startswith("improves") and row[f"{label}_diagnostics_opposed"]
        ]
        if noted:
            parts += [
                "Diagnostics that disagree with a gain, or have no data. They do not change the "
                "conclusion:",
                "\n".join(noted),
            ]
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
                "Control": rows["second"].map(SIGNS).fillna("not used"),
                "Memory": rows["memory"].map("{:.2f}".format).where(rows["memory"].notna(), ""),
                "Assets better": rows["assets_better"].astype(str)
                + " of "
                + rows["assets"].astype(str),
                "Dates": rows["dates"],
            }
        )
        note = "" if name in CLASSES else "\n\nOne asset, not a class: described, no answer above."
        decides = rows[rows["loss"] == PRIMARY["loss"]]
        even = pd.DataFrame(
            {
                "Analysis": decides["scenario"],
                "Horizon": decides["horizon"],
                "Reference": decides["reference"],
                "Original gap": decides["difference"].map(number),
                "Gap at the same level": decides["level_difference"].map(number),
                "Answer of the control": decides["level"].map(SIGNS),
            }
        )
        parts += [
            f"## {name}{note}",
            f"**Performance of the original forecasts.** {INTRADAY} against each model.",
            markdown(shown),
            "**Control at the same level.** The QLIKE gap that is left once one number for each "
            "asset has multiplied the intraday forecasts, so that both models have the same mean "
            "level. It is not a performance: nobody made these forecasts, and the number is only "
            "known at the end. This control can refuse an answer, never give one.",
            markdown(even),
        ]
        near = checks[checks["class"] == name].assign(
            first=lambda t: t["first"].map(number), second=lambda t: t["second"].map(number)
        )
        near = near[~near["check"].str.fullmatch(r"without .*")]
        names = {"first": f"Gap with {GARCH}", "second": f"Gap with {DAILY_HAR}"}
        parts += ["Robustness:", markdown(near.drop(columns="class").rename(columns=names))]
    return "\n\n".join(parts) + "\n"


def run(assets: dict[str, list[Asset]], output: Path, origin: dict[str, str], jobs: int) -> None:
    """Forecast, compare and write the results."""
    found: dict[str, dict[str, dict[str, Scores]]] = {}
    problems: list[str] = []
    everyone = [(name, asset) for name, group in assets.items() for asset in group]
    work = [asset for _, asset in everyone]
    done, began = [], time.perf_counter()

    def keep(found: Iterable[Answer]) -> None:
        for asset, answer in zip(work, found, strict=True):
            done.append(answer)
            seconds = time.perf_counter() - began
            print(f"{len(done)} of {len(work)} assets, {asset.symbol}, {seconds:.0f} s", flush=True)

    if jobs == 1:
        keep(map(analyse, work))
    else:
        with ProcessPoolExecutor(jobs) as pool:
            keep(pool.map(analyse, work))
    effects_by_asset = []
    for (name, asset), answer in zip(everyone, done, strict=True):
        problems += answer.problems
        if MAIN in answer.scores:
            found.setdefault(name, {})[asset.symbol] = answer.scores
        if not answer.impact.empty:
            effects_by_asset.append(answer.impact.assign(**{"class": name}))
    if not found:
        raise DataError("no asset has enough sessions")
    longest = max(HORIZONS)
    starts = [
        class_mean(
            gaps(found[name], MAIN, PRIMARY["target"], longest, "qlike", INTRADAY, GARCH)
        ).index[0]
        for name in CLASSES
        if name in found
    ]
    common = max(starts) if len(starts) > 1 else None
    table = pd.concat([results(name, Panel(one)) for name, one in found.items()], ignore_index=True)
    checks = pd.concat(
        [
            robustness(name, Panel(one), common, analysis)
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
    proofs = sum(len(asset.reviewed) for asset in work)
    total = sum(len(asset.table) for asset in work)
    origin["Days"] = (
        f"{total:,}. The rules leave {out} impossible days out of both analyses, and {more} "
        f"suspect days out of the second one. People decided on {proofs} days. Each decision has "
        "its reason in exclusions.csv"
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
        command.add_argument("--corrections", type=Path, help="published values of proved errors")
        command.add_argument("--splits", type=Path, help="confirmed splits")
    command.add_argument("--protocol", required=True, help="SHA-256 of intraday_protocol.md")
    command.add_argument("--library", required=True, help="SHA-256 of the files of VolatilityLab")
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
        if options.command == "run" and options.library != library():
            raise DataError(f"the library has the SHA-256 {library()}, not the one you gave")
        checksums = options.checksums or options.folder / "SHA256SUMS"
        assets, expected = load(options.folder, checksums)
        confirmed(assets, options.reviews, options.splits, options.corrections)
        options.output.mkdir(parents=True, exist_ok=True)
        # The days that are left out are on disk before any model runs.
        write_quality(assets, options.output)
        if options.command == "run":
            given = (options.reviews, options.corrections, options.splits)
            decisions = [path for path in given if path]
            origin = {
                "Protocol": protocol,
                "Library": library(),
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
