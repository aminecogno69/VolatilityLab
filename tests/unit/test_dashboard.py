"""The page shows the numbers of the library, and says where they come from."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volatilitylab.core import ModelError
from volatilitylab.dashboard import score_table, write_dashboard
from volatilitylab.forecasting import RollingForecasts, squared_returns, walk_forward
from volatilitylab.regimes import RegimeModel, simulate_regimes
from volatilitylab.volatility import EWMA, HistoricalVolatility

ROOT = Path(__file__).parents[2]
WORDS = {"title": "A study", "source": "Invented returns", "limits": ["Not a real market"]}
EWMA94, HISTORICAL, HMM = "EWMA(0.94)", "HistoricalVolatility(21)", "HMM(2)"


@pytest.fixture(scope="module")
def returns() -> pd.Series:
    market = simulate_regimes(700, [0.5e-4, 4e-4], [[0.98, 0.02], [0.05, 0.95]], seed=3)
    return market["return"]


@pytest.fixture(scope="module")
def made(returns: pd.Series) -> RollingForecasts:
    models = [EWMA(), HistoricalVolatility(), RegimeModel()]
    return walk_forward(models, returns, horizon=5, train_size=400, refit_every=100)


def content(page: Path) -> dict:
    """What the page received, before it draws anything."""
    text = page.read_text(encoding="utf-8")
    block = re.search(r'<script type="application/json" id="data">(.*?)</script>', text, re.DOTALL)
    return json.loads(block[1])


def dated(study: dict, values: list) -> pd.Series:
    return pd.Series(values, pd.to_datetime(study["dates"]["values"], unit="s"), dtype=float)


def test_charts_show_each_forecast_at_its_date(made: RollingForecasts, tmp_path: Path) -> None:
    page = write_dashboard(tmp_path / "page.html", **WORDS, forecasts=made, horizons=(1, 5))
    study = content(page)["study"]
    for shown, horizon in zip(study["series"], (1, 5), strict=True):
        found = made.evaluate(horizon=horizon)
        assert shown["horizon"] == horizon
        for name, values in shown["forecasts"].items():
            expected = 100 * found.forecasts[name] ** 0.5
            np.testing.assert_allclose(dated(study, values)[expected.index], expected, rtol=1e-5)
        measured = dated(study, shown["measured"])
        np.testing.assert_allclose(
            measured[found.realized.index], 100 * found.realized**0.5, rtol=1e-5
        )
        # The last dates have a forecast, but nothing to compare it with yet.
        assert measured.isna().sum() == horizon


def test_scores_are_those_of_the_library(made: RollingForecasts) -> None:
    table = score_table(made, reference=HISTORICAL, horizons=(1, 5))
    assert len(table) == 2 * 2 * 3
    for row in table.itertuples():
        found = made.evaluate(horizon=row.horizon)
        assert row.score == found.losses(row.loss)[row.model].mean()
        assert row.confidence == found.confidence_set(row.loss).p_values[row.model]
        assert row.forecasts == len(found.forecasts)
        assert (row.first, row.last) == tuple(str(found.forecasts.index[k].date()) for k in (0, -1))
        if row.model == HISTORICAL:
            assert pd.isna(row.difference)
            assert pd.isna(row.p_value)
        else:
            test = found.diebold_mariano(row.model, HISTORICAL, row.loss)
            assert (row.difference, row.p_value) == (test.mean_difference, test.p_value)


@pytest.fixture(scope="module")
def low(returns: pd.Series) -> pd.Series:
    """A measure that misses a part of each day, as 5-minute prices miss the night."""
    noise = np.random.default_rng(8).gamma(20, 1 / 20, len(returns))
    return (0.6 * noise * returns**2).rename("invented measure")


def test_a_measure_can_take_the_level_of_the_returns(
    made: RollingForecasts, low: pd.Series, tmp_path: Path
) -> None:
    measures = [squared_returns(made.returns), low]
    page = write_dashboard(
        tmp_path / "page.html", **WORDS, forecasts=made, measures=measures, rescale=True
    )
    given = content(page)
    squares, scaled = given["study"]["series"]
    found = made.evaluate(low, horizon=1, rescale=True)
    assert scaled["measure"] == found.proxy == "invented measure, rescaled before each forecast"
    np.testing.assert_allclose(
        dated(given["study"], scaled["measured"])[found.realized.index],
        100 * found.realized**0.5,
        rtol=1e-5,
    )
    # The squared returns already have this level, so their name does not change.
    assert squares["measure"] == made.evaluate(horizon=1).proxy
    assert any("rescaled before each forecast" in text for text in given["assumptions"])


def test_the_scores_use_the_rescaled_measure(made: RollingForecasts, low: pd.Series) -> None:
    table = score_table(made, measures=[low], rescale=True).set_index(["loss", "model"])
    found = made.evaluate(low, horizon=1, rescale=True)
    for loss in ("qlike", "mse"):
        expected = found.diebold_mariano(HMM, EWMA94, loss)
        assert table.loc[(loss, HMM), "difference"] == expected.mean_difference
        assert table.loc[(loss, HMM), "p_value"] == expected.p_value
    raw = score_table(made, measures=[low]).set_index(["loss", "model"])
    assert (raw["measure"] == "invented measure").all()
    assert (raw["score"] != table["score"]).all()


def test_a_page_without_rescaling_does_not_mention_it(
    made: RollingForecasts, low: pd.Series, tmp_path: Path
) -> None:
    page = write_dashboard(tmp_path / "page.html", **WORDS, forecasts=made, measures=[low])
    assert not any("rescaled" in text for text in content(page)["assumptions"])


@pytest.mark.parametrize("loss", ["qlike", "mse"])
def test_gaps_build_up_to_the_gap_of_the_table(
    made: RollingForecasts, tmp_path: Path, loss: str
) -> None:
    study = content(write_dashboard(tmp_path / "page.html", **WORDS, forecasts=made))["study"]
    losses = made.evaluate(horizon=1).losses(loss)
    gap = losses[HMM].mean() - losses[EWMA94].mean()
    if loss == "mse":
        gap *= 100 / losses[EWMA94].mean()
    line = dated(study, study["series"][0]["gaps"][loss][HMM]).dropna()
    assert line.iloc[-1] == pytest.approx(gap, rel=1e-5)
    middle = (losses[HMM] - losses[EWMA94]).iloc[:100].sum() / len(losses)
    assert line.iloc[99] == pytest.approx(
        middle if loss == "qlike" else 100 * middle / losses[EWMA94].mean(), rel=1e-5
    )
    assert EWMA94 not in study["series"][0]["gaps"][loss]

    scores = study["scores"]
    settings = [
        each["values"].index(loss) if each["name"] == "loss" else 0 for each in scores["settings"]
    ]
    row = next(row for row in scores["rows"] if row[:4] == [*settings, scores["models"].index(HMM)])
    assert row[5] == pytest.approx(gap, rel=1e-5)


def test_regimes_are_those_known_on_each_date(
    made: RollingForecasts, returns: pd.Series, tmp_path: Path
) -> None:
    page = write_dashboard(tmp_path / "page.html", **WORDS, forecasts=made, regimes=RegimeModel())
    regimes, study = content(page)["regimes"], content(page)["study"]
    known = RegimeModel().known_probabilities(returns, train_size=400, refit_every=100)
    assert regimes["names"] == ["low", "high"]
    for name, values in zip(regimes["names"], regimes["known"], strict=True):
        np.testing.assert_allclose(dated(study, values)[known.index], known[name], atol=1e-5)
    later = RegimeModel().fit(returns).smoothed()["high"]
    shown = dated(study, regimes["hindsight"][1])
    np.testing.assert_allclose(shown, later[shown.index], atol=1e-5)
    assert (later[shown.index] - known["high"]).abs().max() > 0.1


def test_the_same_study_gives_the_same_file(made: RollingForecasts, tmp_path: Path) -> None:
    pages = [
        write_dashboard(tmp_path / name, **WORDS, forecasts=made, regimes=RegimeModel())
        for name in ("one.html", "two.html")
    ]
    assert pages[0].read_bytes() == pages[1].read_bytes()


def test_the_page_says_its_source_limits_and_settings(
    made: RollingForecasts, tmp_path: Path
) -> None:
    page = content(write_dashboard(tmp_path / "page.html", **WORDS, forecasts=made))
    assert {name: page[name] for name in WORDS} == WORDS
    said = " ".join(page["assumptions"])
    assert "estimated every 100 periods, on every past return, at least 400" in said
    assert "Diebold-Mariano" in said


def test_one_limit_can_be_a_single_sentence(made: RollingForecasts, tmp_path: Path) -> None:
    words = WORDS | {"limits": "Not a real market"}
    assert content(write_dashboard(tmp_path / "page.html", **words, forecasts=made))["limits"] == [
        "Not a real market"
    ]


def test_volatility_is_annualised_when_the_returns_say_how(
    returns: pd.Series, tmp_path: Path
) -> None:
    yearly = returns.copy()
    yearly.attrs["periods_per_year"] = 252
    made = walk_forward([EWMA()], yearly, train_size=600)
    page = content(write_dashboard(tmp_path / "page.html", **WORDS, forecasts=made))
    expected = 100 * (252 * made.evaluate().forecasts[EWMA94].iloc[0]) ** 0.5
    assert page["study"]["series"][0]["forecasts"][EWMA94][0] == pytest.approx(expected, rel=1e-5)
    assert page["study"]["periods"] == 252
    assert "annualised with 252 periods" in " ".join(page["assumptions"])


def test_numbered_returns_keep_their_numbers(returns: pd.Series, tmp_path: Path) -> None:
    numbered = pd.Series(returns.to_numpy(), name="return")
    made = walk_forward([EWMA(), HistoricalVolatility()], numbered, train_size=600)
    page = content(write_dashboard(tmp_path / "page.html", **WORDS, forecasts=made))
    dates = page["study"]["dates"]
    assert (dates["unit"], dates["values"][0], dates["values"][-1]) == ("period", 599, 699)


def test_times_are_in_utc(returns: pd.Series, tmp_path: Path) -> None:
    hours = pd.date_range("2024-01-01 09:30", periods=700, freq="h", tz="America/New_York")
    made = walk_forward([EWMA()], pd.Series(returns.to_numpy(), hours), train_size=600)
    page = content(write_dashboard(tmp_path / "page.html", **WORDS, forecasts=made))
    dates = page["study"]["dates"]
    assert dates["unit"] == "second"
    assert dates["values"][0] == int(hours[599].timestamp())


def test_names_cannot_add_code_to_the_page(tmp_path: Path) -> None:
    attack = '</script><script>alert("read")</script><!--data-->'
    results = pd.DataFrame(
        {"asset": attack, "model": ["A", attack], "score": [1.0, 2.0], "difference": [None, 1.0]}
    )
    words = {"title": attack, "source": attack, "limits": [attack]}
    page = write_dashboard(tmp_path / "page.html", **words, results=results)
    text = page.read_text(encoding="utf-8")
    assert text.count("<script") == 2
    assert "<title>&lt;/script&gt;" in text
    found = content(page)
    assert [found["title"], found["limits"][0], found["benchmark"]["models"][1]] == [attack] * 3


def test_the_page_never_calls_another_site(made: RollingForecasts, tmp_path: Path) -> None:
    text = write_dashboard(tmp_path / "page.html", **WORDS, forecasts=made).read_text("utf-8")
    assert "default-src 'none'" in text
    assert set(re.findall(r"https?://[^\s\"'<]+", text)) == {"http://www.w3.org/2000/svg"}
    assert not re.search(r"\b(fetch|XMLHttpRequest|WebSocket|innerHTML|eval)\b", text)


def test_the_published_scores_can_be_explored(tmp_path: Path) -> None:
    results = pd.read_csv(ROOT / "experiments/volatility_forecasting/published/results.csv")
    table = content(write_dashboard(tmp_path / "page.html", **WORDS, results=results))["benchmark"]
    settings = [each["name"] for each in table["settings"]]
    assert settings == ["asset", "estimation", "measure", "horizon", "period", "loss"]
    assert len(table["rows"]) == len(results)
    reference = results[results["difference"].isna()].set_index(settings)["score"]
    for shown, row in zip(table["rows"], results.to_dict("records"), strict=True):
        chosen = [each["values"][k] for each, k in zip(table["settings"], shown, strict=False)]
        assert chosen == [row[name] for name in settings]
        fields = shown[len(settings) :]
        _, score, gap, p_value, confidence, forecasts, first, last, *_ = fields
        assert table["models"][shown[len(settings)]] == row["model"]
        assert score == pytest.approx(row["score"], rel=1e-5)
        assert confidence == row["confidence"]
        assert (forecasts, first, last) == (row["forecasts"], row["first"], row["last"])
        if pd.isna(row["difference"]):
            assert gap is None
            assert p_value is None
        else:
            share = 100 / reference[tuple(chosen)] if row["loss"] == "mse" else 1
            assert gap == pytest.approx(share * row["difference"], rel=1e-5)
            assert p_value == row["p_value"]


def test_tables_of_several_markets_join(made: RollingForecasts, tmp_path: Path) -> None:
    tables = []
    for market in ("one", "two"):
        table = score_table(made)
        table.insert(0, "market", market)
        tables.append(table)
    page = write_dashboard(tmp_path / "page.html", **WORDS, results=pd.concat(tables))
    benchmark = content(page)["benchmark"]
    assert benchmark["settings"][0] == {"name": "market", "values": ["one", "two"]}
    assert len(benchmark["rows"]) == 2 * len(tables[0])
    assert "study" not in content(page)
    shown = [row[-2] for row in benchmark["rows"]]
    study = content(write_dashboard(tmp_path / "one.html", **WORDS, forecasts=made))["study"]
    assert benchmark["verdicts"] == study["scores"]["verdicts"]
    assert shown == 2 * [row[-2] for row in study["scores"]["rows"]]


GOOD = pd.DataFrame(
    {"asset": "A", "model": ["one", "two"], "score": [1.0, 2.0], "difference": [np.nan, 1.0]}
)


@pytest.mark.parametrize(
    ("results", "message"),
    [
        (GOOD.drop(columns="score"), "no score"),
        (GOOD.drop(columns="model"), "no model"),
        (GOOD.drop(columns="difference"), "no difference"),
        (GOOD.iloc[:0], "no row"),
        (GOOD.drop(columns="asset"), "need a setting"),
        (GOOD.assign(model="one"), "same model and the same settings"),
        (GOOD.assign(asset=["A", None]), "setting or a model is missing"),
        (GOOD.assign(score=[1.0, np.inf]), "missing or infinite"),
        (GOOD.assign(difference=np.nan), "one reference"),
        (GOOD.assign(difference=0.5), "one reference"),
    ],
)
def test_results_that_would_mislead_are_refused(
    results: pd.DataFrame, message: str, tmp_path: Path
) -> None:
    with pytest.raises(ModelError, match=message):
        write_dashboard(tmp_path / "page.html", **WORDS, results=results)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"limits": []}, "at least one limit"),
        ({"limits": ["  "]}, "at least one limit"),
        ({"source": ""}, "a source"),
        ({"title": " "}, "a title"),
        ({"forecasts": None}, "forecasts, results or both"),
        ({"forecasts": None, "results": GOOD, "regimes": RegimeModel()}, "pass both"),
        ({"reference": "GARCH(1,1)"}, "no model named"),
        ({"horizons": ()}, "at least one horizon"),
        ({"horizons": (6,)}, "only cover 5 periods"),
        ({"measures": pd.Series([1.0], name="one")}, "must be a list"),
    ],
)
def test_a_page_without_its_context_is_refused(
    made: RollingForecasts, change: dict, message: str, tmp_path: Path
) -> None:
    with pytest.raises(ModelError, match=message):
        write_dashboard(tmp_path / "page.html", **(WORDS | {"forecasts": made} | change))


def test_more_models_than_colours_are_refused(returns: pd.Series, tmp_path: Path) -> None:
    models = [HistoricalVolatility(window) for window in range(10, 19)]
    made = walk_forward(models, returns, train_size=600)
    with pytest.raises(ModelError, match="at most 8 models, got 9"):
        write_dashboard(tmp_path / "page.html", **WORDS, forecasts=made)
    assert len(score_table(made)) == 18
