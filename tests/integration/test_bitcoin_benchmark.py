"""The bitcoin benchmark script, with invented prices, fast models and no network."""

import gzip
import hashlib
import importlib.util
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from tests import bitcoin_report
from tests.helpers import Stub

from volatilitylab.core import DataError
from volatilitylab.forecasting import BoostedModel, rescaled, squared_returns, walk_forward
from volatilitylab.volatility import EWMA, HARModel, HistoricalVolatility

pytest.importorskip("sklearn")

SCRIPT = Path(__file__).parents[2] / "experiments/volatility_forecasting/bitcoin_benchmark.py"
OLD, NEW, HALTS = "historical/old.csv.gz", "updates/new.csv", "provenance/halts.csv"
CLOSED = pd.to_datetime(["2013-04-06 20:00", "2013-04-08 03:00"])
PERIOD = {"early": ("2013-03-01", "2013-05-10")}


@pytest.fixture(scope="module")
def minutes() -> pd.DataFrame:
    """Prices of every minute from 28 February to 14 June 2013, with a halt around 7 April.

    Every third day is three times more volatile than the first one.
    """
    times = pd.date_range("2013-02-28", "2013-06-15", freq="min", inclusive="left")
    closed = (times >= CLOSED[0]) & (times < CLOSED[1])
    rng = np.random.default_rng(0)
    scale = 0.0005 * (1 + times.day.to_numpy() % 3) * ~closed
    returns = scale * rng.standard_normal(len(times))
    close = (100 * np.exp(returns.cumsum())).round(4)
    before = np.concatenate([[100.0], close[:-1]])
    return pd.DataFrame(
        {
            "timestamp": times.as_unit("s").asi8,
            "open": before,
            "high": np.maximum(before, close),
            "low": np.minimum(before, close),
            "close": close,
            "volume": np.where(closed | (times.minute == 0), 0.0, 1.0),
        }
    )


@pytest.fixture(scope="module")
def listed() -> pd.DataFrame:
    """The halt, a short one, and a long incident during which trades go on."""
    halts = [
        (*CLOSED, "suspected_outage"),
        (*pd.to_datetime(["2013-05-02 12:00", "2013-05-02 12:01"]), "suspected_outage"),
        (*pd.to_datetime(["2013-05-03", "2013-05-06"]), "scheduled_maintenance"),
    ]
    seconds = [(start.timestamp(), end.timestamp()) for start, end, _ in halts]
    return pd.DataFrame(
        {
            "start_timestamp": [int(start) for start, _ in seconds],
            "end_timestamp": [int(end) for _, end in seconds],
            "duration_minutes": [int(end - start) // 60 for start, end in seconds],
            "flag": [flag for *_, flag in halts],
        }
    )


@pytest.fixture
def script(
    monkeypatch: pytest.MonkeyPatch, minutes: pd.DataFrame, listed: pd.DataFrame
) -> ModuleType:
    monkeypatch.syspath_prepend(SCRIPT.parent)
    specification = importlib.util.spec_from_file_location("bitcoin_benchmark", SCRIPT)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    half = len(minutes) // 2
    served = {
        OLD: gzip.compress(minutes[:half].to_csv(index=False).encode(), mtime=0),
        NEW: minutes[half:].to_csv(index=False).encode(),
        HALTS: listed.to_csv(index=False).encode(),
    }
    monkeypatch.setattr(
        module, "FILES", {name: hashlib.sha256(text).hexdigest() for name, text in served.items()}
    )
    monkeypatch.setattr(module, "download", lambda url: served[url.partition("/data/")[2]])
    monkeypatch.setattr(module, "ProcessPoolExecutor", lambda count: ThreadPoolExecutor(1))
    monkeypatch.setattr(module, "TRAIN_SIZE", 21)
    monkeypatch.setattr(module, "freedom", lambda returns: 3.21)
    return module


def test_a_file_is_downloaded_once_and_checked(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    asked = []
    original = script.download
    monkeypatch.setattr(script, "download", lambda url: asked.append(url) or original(url))
    assert script.fetch(NEW, tmp_path) == script.fetch(NEW, tmp_path) == tmp_path / "new.csv"
    assert asked == [
        "https://raw.githubusercontent.com/ff137/bitstamp-btcusd-minute-data/"
        f"{script.RELEASE}/data/updates/new.csv"
    ]
    (tmp_path / "new.csv").write_bytes(b"other prices")
    with pytest.raises(DataError, match=r"new\.csv is not the expected version"):
        script.fetch(NEW, tmp_path)


def test_a_period_only_holds_its_own_days(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    minutes: pd.DataFrame,
    listed: pd.DataFrame,
) -> None:
    monkeypatch.setattr(script, "PERIODS", PERIOD)
    halts = script.long_halts(listed, minutes)
    assert halts == [tuple(CLOSED)]
    period = script.read("early", minutes, halts)
    days = pd.date_range("2013-03-01", "2013-05-10").drop("2013-04-07")
    for series in (period.returns, period.variance, period.span):
        assert list(series.index) == list(days)

    close = minutes.set_index(pd.to_datetime(minutes["timestamp"], unit="s"))["close"]
    midnight = close.groupby(close.index.normalize()).last()
    returns = np.log(midnight).diff().loc[days]
    assert period.returns.to_numpy() == pytest.approx(returns.to_numpy(), abs=1e-12)
    day = close["2013-03-05"]
    every_five = np.log([close["2013-03-04"].iloc[-1], *day[day.index.minute % 5 == 4]])
    assert period.variance["2013-03-05"] == pytest.approx((np.diff(every_five) ** 2).sum())
    height = np.log(day.max() / day.min()) ** 2 / (4 * np.log(2))
    assert period.span["2013-03-05"] == pytest.approx(height, rel=0.01)

    notes = "; ".join(period.notes)
    assert "70 daily returns, from 2013-03-01 to 2013-05-10" in notes
    ratio = period.variance.mean() / (returns**2).mean()
    assert f"The 5-minute variance is {ratio:.2f} times the squared return" in notes
    factors = [
        (returns.iloc[end - 21 : end] ** 2).mean() / period.variance.iloc[end - 21 : end].mean()
        for end in range(21, 71)
    ]
    assert f"goes from {min(factors):.2f} to {max(factors):.2f}" in notes
    assert "estimates 3.2 degrees of freedom" in notes
    # 31 hours of halt, and one minute of each other hour, out of 72 days
    assert "3% of the minutes have no trade" in notes
    assert "The dataset lists a halt from 2013-04-06 20:00 to 2013-04-08 03:00" in notes
    assert "the price never moved: 2013-04-07" in notes
    late = minutes.assign(close=minutes["close"].where(minutes.index < 72 * 1440, 1e6))
    pd.testing.assert_series_equal(script.read("early", late, halts).returns, period.returns)


def test_the_days_of_a_halt_can_be_left_out(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, minutes: pd.DataFrame
) -> None:
    changes = {"PERIODS": PERIOD | {"recent": ("2013-05-10", "2013-06-14")}}
    monkeypatch.setattr(script, "PERIODS", changes["PERIODS"])
    halts = [tuple(CLOSED)]
    period = script.read("early", minutes, halts)
    halt = pd.date_range("2013-04-06", "2013-04-08")
    assert list(period.closed) == list(halt)
    reduced = script.without_outage(period)
    assert (reduced.name, len(reduced.closed)) == ("early without outage", 0)
    for part, whole in (
        (reduced.returns, period.returns),
        (reduced.variance, period.variance),
        (reduced.span, period.span),
    ):
        pd.testing.assert_series_equal(part, whole.drop(halt[[0, 2]]))
    # The halt has nothing to do with the other period, and a halt until midnight stops there.
    assert script.read("recent", minutes, halts).closed.empty
    until = [(CLOSED[0], pd.Timestamp("2013-04-08"))]
    assert list(script.read("early", minutes, until).closed) == list(halt[:2])


def test_a_day_without_movement_needs_a_known_halt(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, minutes: pd.DataFrame
) -> None:
    monkeypatch.setattr(script, "PERIODS", PERIOD)
    with pytest.raises(DataError, match="without a known halt"):
        script.read("early", minutes, [])


def test_the_tail_of_the_shocks(script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    dates = pd.date_range("2000-01-01", periods=4000)
    shocks = np.random.default_rng(0).standard_t(5, len(dates))
    assert script.freedom(pd.Series(0.01 * shocks, dates)) == pytest.approx(5, abs=0.6)


def test_the_references_are_among_the_models(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, minutes: pd.DataFrame
) -> None:
    monkeypatch.setattr(script, "PERIODS", PERIOD)
    models = script.models(script.read("early", minutes, [tuple(CLOSED)]))
    assert {model.horizon for model in models if isinstance(model, BoostedModel)} == {21}
    assert [model.name for model in models] == [
        script.GARCH,
        f"{script.GARCH} + trees",
        script.SPAN,
        script.HAR,
        "HAR(1,7,30) on range",
        "HAR(1,7,30) on 5-minute variance",
        f"{script.GARCH} + trees on 5-minute variance",
        f"{script.HAR} + trees",
    ]
    lags = {model.name: model.lags for model in models if isinstance(model, HARModel)}
    assert {
        name: name.replace("(1,7,30)", "(1,5,22)")
        for name, value in lags.items()
        if value == (1, 7, 30)
    } == script.USUAL
    assert set(script.USUAL.values()) == {script.SPAN, script.HAR}


@pytest.fixture
def models(script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> list:
    """Fast models in the place of the real ones."""
    # The stubs make the same forecasts, as trees that find nothing do.
    first, span, near = EWMA(), HistoricalVolatility(5), HistoricalVolatility(10)
    others = [HistoricalVolatility(7), HistoricalVolatility(20)]
    models = [first, Stub("A"), span, near, *others, Stub("B"), Stub("C")]
    changes = {
        "PERIODS": {"recent": ("2013-04-09", "2013-06-14"), "early": ("2013-03-01", "2013-06-10")},
        "models": lambda period: models,
        "GARCH": first.name,
        "SPAN": span.name,
        "HAR": near.name,
        "USUAL": {others[0].name: span.name, others[1].name: near.name},
        "HORIZONS": (1, 2),
        "SHORTEST_YEAR": 50,
        "SHORTEST_BLOCK": 8,
    }
    for name, value in changes.items():
        monkeypatch.setattr(script, name, value)
    return models


def test_the_results_match_direct_comparisons(
    script: ModuleType,
    models: list,
    monkeypatch: pytest.MonkeyPatch,
    minutes: pd.DataFrame,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr("sys.argv", ["bitcoin_benchmark.py", "--output", str(tmp_path)])
    script.main()
    results = pd.read_csv(tmp_path / "results.csv")
    keys = [
        "period",
        "variant",
        "estimation",
        "measure",
        "horizon",
        "dates",
        "loss",
        "model",
    ]
    assert list(results)[: len(keys)] == keys
    assert not results.duplicated(keys).any()
    rows = results.set_index(keys).sort_index()

    period = script.read("early", minutes, [tuple(CLOSED)])
    reduced = script.without_outage(period)
    recent = script.read("recent", minutes, [tuple(CLOSED)])
    six, five = [*models[:4], *models[6:]], [models[0], *models[2:6]]
    near, square = "5-minute variance", "squared return"
    seen = 0

    def verify(name: str, variant: str, estimation: str, measure: str, result: object) -> None:
        """Compare the rows of a comparison with the library itself."""
        nonlocal seen
        for loss in ("qlike", "mse"):
            part = rows.loc[(name, variant, estimation, measure, result.horizon, "all", loss)]
            seen += len(part)
            losses, chances = result.losses(loss), result.confidence_set(loss)
            assert set(part.index) == set(losses)
            assert set(part["forecasts"]) == {len(losses)}
            assert set(part["first"]) == {str(losses.index[0].date())}
            assert set(part["last"]) == {str(losses.index[-1].date())}
            assert set(part["cosines"]) == {chances.degrees}
            for model, row in part.iterrows():
                assert row["score"] == pytest.approx(losses[model].mean())
                assert row["confidence"] == pytest.approx(chances.p_values[model])
                references = {"garch": script.GARCH, "har": script.HAR}
                references["usual_lags"] = script.USUAL.get(model, model)
                for label, reference in references.items():
                    values = row[[column for column in row.index if column.startswith(label)]]
                    if model == reference:
                        assert values.isna().all()
                        continue
                    test = result.diebold_mariano(model, reference, loss)
                    assert values.iloc[0] == pytest.approx(test.mean_difference)
                    assert values.iloc[1] == pytest.approx(test.statistic)
                    assert values.iloc[2] == pytest.approx(test.p_value)
                    gaps = (losses[model] - losses[reference]).to_numpy()[:, None]
                    names = {-1: "better", 0: "unclear", 1: "worse"}
                    assert values.iloc[3] == names[int(script.bartlett(gaps)[0])]
                    if int(1.5 * len(gaps) ** 0.5) >= 8 * result.horizon:
                        assert values.iloc[4] == names[int(script.subsampling(gaps)[0])]
                    else:
                        assert pd.isna(values.iloc[4])

    for sample, (expanding, label), horizon in product(
        (period, reduced), ((False, "rolling"), (True, "expanding")), (1, 2)
    ):
        settings = {"horizon": 2, "train_size": 21, "expanding": expanding}
        main, lags = (walk_forward(part, sample.returns, **settings) for part in (six, five))
        for variant, forecasts in (("main", main), ("lags", lags)):
            plain = forecasts.evaluate(squared_returns(sample.returns), horizon=horizon)
            verify(sample.name, variant, label, square, plain)
            scaled = forecasts.evaluate(sample.variance, horizon=horizon, rescale=True)
            verify(sample.name, variant, label, near, scaled)
        for variant, proxy in (
            ("one factor", rescaled(sample.variance, sample.returns)),
            ("no factor", sample.variance),
        ):
            result = main.evaluate(proxy, horizon=horizon)
            verify(sample.name, variant, label, near, result)
        if sample is period and not expanding:
            # The first window without the halt ends on 29 April, but these forecasts still come
            # from the estimation of 12 April. The next one is made on 3 May.
            after = main.evaluate(horizon=horizon).between("2013-05-03")
            verify("early", "after outage", label, square, after)
            after = main.evaluate(sample.variance, horizon=horizon, rescale=True)
            verify("early", "after outage", label, near, after.between("2013-05-03"))
        if sample is period:
            others = walk_forward(six, recent.returns, **settings)
            for measure, first, second in (
                (square, main.evaluate(horizon=horizon), others.evaluate(horizon=horizon)),
                (
                    near,
                    main.evaluate(sample.variance, horizon=horizon, rescale=True),
                    others.evaluate(recent.variance, horizon=horizon, rescale=True),
                ),
            ):
                both = replace(
                    first,
                    forecasts=pd.concat([first.forecasts, second.forecasts]),
                    realized=pd.concat([first.realized, second.realized]),
                )
                verify("both", "main", label, measure, both)
    chosen = results[(results["period"] != "recent") & (results["dates"] == "all")]
    assert seen == len(chosen)

    years = results.groupby(["period", "variant"])["dates"].agg(set).to_dict()
    assert years.pop(("early", "main")) == {"all", "2013"}
    assert years.pop(("early without outage", "main")) == {"all", "2013"}
    assert set(map(frozenset, years.values())) == {frozenset({"all"})}
    # Every forecast of this period is in the same year.
    whole, year = (
        rows.xs(dates, level="dates").loc[("early", "main")] for dates in ("all", "2013")
    )
    pd.testing.assert_frame_equal(year, whole.loc[year.index])

    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert bitcoin_report.check(report, results) > 300
    text = re.sub(" +", " ", report)
    for words in (
        script.RELEASE,
        "Zielak (mczielinski), Bitcoin Historical Data, Kaggle",
        "CC BY-SA 4.0",
        "on the last 21 returns",
        "This is not a trading performance",
        "67 daily returns, from 2013-04-09 to 2013-06-14",
        "80 forecasts one day ahead, made from 2013-03-21 to 2013-06-09",
        "The tests use 7 and 7 cosines at 1 and 2 days",
        "The dataset lists a halt from 2013-04-06 20:00 to 2013-04-08 03:00",
        "the price never moved: 2013-04-07",
        "the days from 2013-04-06 to 2013-04-08 are left out",
        "78 forecasts one day ahead, made from 2013-03-21 to 2013-06-09",
        "Then, only the forecasts of models that were estimated on returns after the outage",
        "38 forecasts one day ahead, made from 2013-05-03 to 2013-06-09",
        "We chose the cut between the two periods",
        f"until {script.SEEN}",
        "Nobody outside the project",
    ):
        assert words in text
    assert text.count("### The outage") == 1
