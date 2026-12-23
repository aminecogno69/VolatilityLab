"""The bitcoin benchmark script, with invented prices, fast models and no network."""

import gzip
import hashlib
import importlib.util
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from tests.helpers import Stub

from volatilitylab.core import DataError
from volatilitylab.forecasting import BoostedModel, rescaled, squared_returns, walk_forward
from volatilitylab.volatility import EWMA, HistoricalVolatility

pytest.importorskip("sklearn")

SCRIPT = Path(__file__).parents[2] / "experiments/volatility_forecasting/bitcoin_benchmark.py"
OLD, NEW = "historical/old.csv.gz", "updates/new.csv"


@pytest.fixture(scope="module")
def minutes() -> pd.DataFrame:
    """Prices of every minute from 28 February to 31 May 2013, still on 7 April.

    Every third day is three times more volatile than the first one.
    """
    times = pd.date_range("2013-02-28", "2013-06-01", freq="min", tz="UTC", inclusive="left")
    rng = np.random.default_rng(0)
    scale = 0.0005 * (1 + times.day.to_numpy() % 3) * (times.strftime("%m-%d") != "04-07")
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
            "volume": np.where(times.minute == 0, 0.0, 1.0),
        }
    )


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch, minutes: pd.DataFrame) -> ModuleType:
    monkeypatch.syspath_prepend(SCRIPT.parent)
    specification = importlib.util.spec_from_file_location("bitcoin_benchmark", SCRIPT)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    half = len(minutes) // 2
    served = {
        OLD: gzip.compress(minutes[:half].to_csv(index=False).encode(), mtime=0),
        NEW: minutes[half:].to_csv(index=False).encode(),
    }
    monkeypatch.setattr(
        module, "FILES", {name: hashlib.sha256(text).hexdigest() for name, text in served.items()}
    )
    monkeypatch.setattr(module, "download", lambda url: served[url.partition("/data/")[2]])
    monkeypatch.setattr(module, "ProcessPoolExecutor", lambda count: ThreadPoolExecutor(1))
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
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, minutes: pd.DataFrame
) -> None:
    monkeypatch.setattr(script, "PERIODS", {"early": ("2013-03-01", "2013-05-10")})
    period = script.read("early", minutes)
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
    assert "2% of the minutes have no trade" in notes
    assert "the price never moved: 2013-04-07" in notes
    late = minutes.assign(close=minutes["close"].where(minutes.index < 72 * 1440, 1e6))
    pd.testing.assert_series_equal(script.read("early", late).returns, period.returns)


def test_the_references_are_among_the_models(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, minutes: pd.DataFrame
) -> None:
    monkeypatch.setattr(script, "PERIODS", {"early": ("2013-03-01", "2013-05-10")})
    models = script.models(script.read("early", minutes))
    assert {model.horizon for model in models if isinstance(model, BoostedModel)} == {21}
    assert [model.name for model in models] == [
        script.GARCH,
        f"{script.GARCH} + trees",
        "HAR(1,5,22) on range",
        script.HAR,
        f"{script.GARCH} + trees on 5-minute variance",
        f"{script.HAR} + trees",
    ]


def test_the_results_match_direct_comparisons(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, minutes: pd.DataFrame, tmp_path: Path
) -> None:
    # The stubs make the same forecasts, as trees that find nothing do.
    first, second = EWMA(), HistoricalVolatility(5)
    models = [first, Stub("A"), Stub("B"), second, Stub("C"), HistoricalVolatility(10)]
    changes = {
        "PERIODS": {"recent": ("2013-04-08", "2013-05-31"), "early": ("2013-03-01", "2013-05-10")},
        "models": lambda period: models,
        "GARCH": first.name,
        "HAR": second.name,
        "TRAIN_SIZE": 21,
        "HORIZONS": (1, 2),
        "SHORTEST_YEAR": 45,
    }
    for name, value in changes.items():
        monkeypatch.setattr(script, name, value)
    monkeypatch.setattr("sys.argv", ["bitcoin_benchmark.py", "--output", str(tmp_path)])
    script.main()
    results = pd.read_csv(tmp_path / "results.csv")
    keys = ["period", "estimation", "measure", "horizon", "dates", "loss", "model"]
    results = results.set_index(keys).sort_index()
    assert results.index.is_unique

    period = script.read("early", minutes)
    for expanding, label in ((False, "rolling"), (True, "expanding")):
        direct = walk_forward(models, period.returns, horizon=2, train_size=21, expanding=expanding)
        proxies = {
            "squared return": squared_returns(period.returns),
            "5-minute variance": rescaled(period.variance, period.returns),
        }
        for measure, horizon, loss in product(proxies, (1, 2), ("qlike", "mse")):
            result = direct.evaluate(proxies[measure], horizon=horizon)
            rows = results.loc[("early", label, measure, horizon, "all", loss)]
            assert set(rows["forecasts"]) == {len(result.forecasts)}
            assert set(rows["first"]) == {str(result.forecasts.index[0].date())}
            assert set(rows["last"]) == {str(result.forecasts.index[-1].date())}
            for name, row in rows.iterrows():
                assert row["score"] == pytest.approx(result.losses(loss)[name].mean())
                chances = result.confidence_set(loss).p_values
                assert row["confidence"] == pytest.approx(chances[name])
                for column, reference in (("garch", first.name), ("har", second.name)):
                    if name == reference:
                        assert np.isnan(row[f"{column}_p_value"])
                        continue
                    test = result.diebold_mariano(name, reference, loss)
                    assert row[f"{column}_difference"] == pytest.approx(test.mean_difference)
                    assert row[f"{column}_statistic"] == pytest.approx(test.statistic)
                    assert row[f"{column}_p_value"] == pytest.approx(test.p_value)
    years = results.reset_index().groupby("period")["dates"].agg(set)
    assert years["early"] == {"all", "2013"}
    assert years["recent"] == {"all"}
    # Every forecast of this period is in the same year.
    whole, year = (results.xs(dates, level="dates").loc["early"] for dates in ("all", "2013"))
    pd.testing.assert_frame_equal(year, whole.loc[year.index])

    report = re.sub(" +", " ", (tmp_path / "report.md").read_text(encoding="utf-8"))
    for text in (
        script.RELEASE,
        "Zielak (mczielinski), Bitcoin Historical Data, Kaggle",
        "CC BY-SA 4.0",
        "on the last 21 returns",
        "This is not a trading performance",
        "54 daily returns, from 2013-04-08 to 2013-05-31",
        "49 forecasts one day ahead, made from 2013-03-21 to 2013-05-09",
        "the price never moved: 2013-04-07",
        f"until {script.SEEN}",
        "Nobody outside the project",
        "| Model | 1 day | 2 days |",
    ):
        assert text in report
    rows = results.loc[("early", "rolling", "squared return")].xs("all", level="dates")
    for loss in ("qlike", "mse"):
        for model in ("A", second.name):
            cells = []
            for horizon in (1, 2):
                row, base = (rows.loc[(horizon, loss, name)] for name in (model, first.name))
                gap = row["garch_difference"]
                text = f"{gap:+.4f}" if loss == "qlike" else f"{gap / base['score']:+.1%}"
                chance = row["garch_p_value"]
                text += " (p < 0.001)" if chance < 0.001 else f" (p = {chance:.3f})"
                cells.append(f"**{text}**" if row["confidence"] >= 0.1 else text)
            line = " | ".join([model, *cells])
            assert f"| {line} |" in report
