"""The study of the gaps that last, and its fast version of the criteria of the library."""

import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from tests.helpers import tables

from volatilitylab.forecasting import Evaluation

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def script() -> ModuleType:
    sys.path.insert(0, str(ROOT / "experiments/volatility_forecasting"))
    try:
        import lasting_gaps
    finally:
        sys.path.pop(0)
    return lasting_gaps


@pytest.mark.parametrize("horizon", [1, 5])
def test_the_criteria_are_those_of_the_library(script: ModuleType, horizon: int) -> None:
    rng = np.random.default_rng(0)
    chosen = {"halving": "69 days", "markets": 40, "prices": script.PRICES}
    measured, (first, second) = script.simulate(rng, script.LOW, 1200, horizon, **chosen)
    together, refused, nothing = script.judged(
        np.log(first / second), 1 / first - 1 / second, measured, horizon
    )
    dates = pd.date_range("2020-01-01", periods=1200 + horizon - 1)
    answers = []
    for market in range(40):
        found = Evaluation(
            forecasts=pd.DataFrame({"A": first[:, market], "B": second[:, market]}, dates[:1200]),
            realized=pd.Series(script.ahead(measured, 1200, horizon)[:, market], dates[:1200]),
            horizon=horizon,
            train_size=1,
            expanding=True,
            refit_every=1,
            periods_per_year=None,
            measured=pd.Series(measured[: 1200 + horizon - 1, market], dates),
        ).compare("A", "B")
        assert (found.memory > script.MOST) == refused[market]
        tests = (found.usual, found.cautious, found.blocks)
        assert all(test.p_value < 0.05 for test in tests) == together[market]
        answers.append(found.answer)
    np.testing.assert_array_equal(np.array(answers) == "gap", together & ~refused)
    np.testing.assert_array_equal(np.array(answers) == "no gap", nothing & ~refused)
    assert 0 < refused.sum() < 40
    shares = script.shares(np.stack([together, refused, nothing]))
    assert shares[2] == np.mean(np.array(answers) == "gap")
    assert shares[3] == np.mean(np.array(answers) != "not reliable")


def test_the_share_among_the_answers_needs_enough_answers(script: ModuleType) -> None:
    found = script.among(np.array([0.1, 0.01, 0.0]), np.array([0.4, 0.019, 0.0]))
    np.testing.assert_allclose(found, [0.25, np.nan, np.nan])


def test_every_model_is_made_as_bad_as_the_other_one(script: ModuleType) -> None:
    rng = np.random.default_rng(0)
    good, bad = np.exp(0.1 * rng.standard_normal((2, 300, 50)) * [[[1]], [[2]]])
    usual, realized = np.full_like(good, 1.4), rng.chisquare(10, good.shape) / 10
    target = np.mean(np.log(bad) + realized / bad)
    found = script.equally_good(good, bad, usual, realized)
    assert len(found) == 3
    for worse in found:
        assert np.mean(np.log(worse) + realized / worse) == pytest.approx(target, abs=1e-4)
    low, high, _ = (float(np.mean(worse / good)) for worse in found)
    assert low < 1 < high


@pytest.mark.parametrize("kind", ["One level", "Two speeds", "A level that changes"])
def test_the_measures_have_the_same_mean(script: ModuleType, kind: str, monkeypatch) -> None:
    monkeypatch.setattr(script, "DAYS", 1500)
    squares, precise = script.invent(kind, np.random.default_rng(1), 400)
    assert squares.mean() == pytest.approx(1, abs=0.08)
    assert precise.mean() == pytest.approx(squares.mean(), rel=0.02)


@pytest.mark.skipif(not (ROOT / "docs").exists(), reason="needs the docs")
def test_the_page_gives_the_results_of_the_simulation(script: ModuleType) -> None:
    page = (ROOT / "docs/accuracy-tests.md").read_text(encoding="utf-8")
    _, _, _, _, before, after, shared, real, *_ = tables(page)
    found = script.lasting("one model too low", "139 days", "Moderate", 1000, 1)
    row = "Moderate, 139 days", "1,000, 1 day"
    for table, share in ((before, found[0]), (after, found[2] / found[3])):
        assert float(table.loc[row].strip("%")) / 100 == pytest.approx(share, abs=0.002)
    for measure, name in (("precise", "Precise"), ("squared return", "Squared return")):
        found = script.sharing(measure, "139 days", 1000, 1)
        share = float(shared.loc[f"{name}, 139 days", "1,000, 1 day"].strip("%")) / 100
        assert share == pytest.approx(found[2] / found[3], abs=0.002)
    assert list(real.index) == [
        f"{kind}, {size:,}"
        for kind in (script.ONE, script.TWO, script.CHANGES)
        for size in script.SIZES
        if size >= script.FEWEST
    ]
