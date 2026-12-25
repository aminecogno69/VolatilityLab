"""The comparison of the tests of accuracy, and its fast version of the tests of the library."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
import scipy.stats
from tests.helpers import tables

from volatilitylab.forecasting import Evaluation, diebold_mariano, subsampling_test

ROOT = Path(__file__).parents[2]
FOLDER = ROOT / "experiments/volatility_forecasting"
HARD = "Extreme returns, one model too low"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    sys.path.insert(0, str(FOLDER))
    try:
        specification = importlib.util.spec_from_file_location(
            "accuracy_tests", FOLDER / "accuracy_tests.py"
        )
        module = importlib.util.module_from_spec(specification)
        # The dataclass of the script looks for its module.
        sys.modules["accuracy_tests"] = module
        specification.loader.exec_module(module)
    finally:
        sys.path.remove(str(FOLDER))
    return module


@pytest.mark.parametrize("horizon", [1, 21])
def test_the_fast_versions_are_the_tests_of_the_library(script: ModuleType, horizon: int) -> None:
    values, days = script.gaps(HARD, 500, horizon, markets=200)
    found = script.scores(values, days, horizon, tuple(script.TESTS))
    nothing = np.zeros(len(values))
    usual = [diebold_mariano(gap, nothing, horizon=horizon) for gap in values.T]
    fewer = [diebold_mariano(gap, nothing, horizon=horizon, degrees=8) for gap in values.T]
    for name, tests in {"Cosines": usual, "8 cosines": fewer}.items():
        limit = scipy.stats.t.ppf(0.975, tests[0].degrees)
        expected = [abs(test.statistic) / limit for test in tests]
        np.testing.assert_allclose(found[name], expected, rtol=1e-9)
    blocks = [subsampling_test(gap, 0 * gap, horizon=horizon).p_value for gap in days.T]
    np.testing.assert_array_equal(found["Subsampling"] > 1, np.array(blocks) < 0.05)
    # Beyond every block, the p-value cannot fall, but the score still grows.
    inside = np.array(blocks) > 1.01 * min(blocks)
    np.testing.assert_allclose(0.05 / found["Subsampling"][inside], np.array(blocks)[inside])
    clear = [
        max(one.p_value, two.p_value, three) < 0.05
        for one, two, three in zip(usual, fewer, blocks, strict=True)
    ]
    assert (found["All three"] > 1).tolist() == clear


def test_the_other_tests_match_their_definition(script: ModuleType) -> None:
    values, _ = script.gaps("Ordinary", 500, 1, markets=60)
    means = [part.mean(axis=0) for part in np.array_split(values, 8)]
    expected = scipy.stats.ttest_1samp(means, 0).pvalue < 0.05
    np.testing.assert_array_equal(script.groups(values) > 1, expected)
    from false_alarms import bartlett

    np.testing.assert_array_equal(script.bartlett(values) > 1, bartlett(values) != 0)
    noise = np.random.default_rng(0).standard_normal((1000, 4000))
    # The critical value of Lobato (2001) gives 5% on independent draws.
    assert np.mean(script.self_normalized(noise) > 1) == pytest.approx(0.05, abs=0.012)
    assert np.mean(script.bootstrap(noise[:, :1000], 20) > 1) == pytest.approx(0.05, abs=0.03)


@pytest.mark.parametrize("name", [HARD, "Squared error, one model too low"])
def test_the_share_of_each_day_is_the_one_of_an_evaluation(script: ModuleType, name: str) -> None:
    case, loss = script.SITUATIONS[name], script.SITUATIONS[name].loss
    values, days = script.gaps(name, 100, 5, markets=2)
    rng = np.random.default_rng([100, 5, list(script.SITUATIONS).index(name)])
    chosen = {"shocks": case.shocks, "halving": case.halving, "markets": 2}
    measured, known = script.simulate(rng, case.forecasters, 100, 5, **chosen)
    dates = pd.date_range("2024-01-01", periods=104, tz="UTC")
    for market in range(2):
        result = Evaluation(
            forecasts=pd.DataFrame(known[:, :, market].T, dates[:100], ["A", "B"]),
            realized=pd.Series(script.ahead(measured, 100, 5)[:, market], dates[:100]),
            horizon=5,
            train_size=1,
            expanding=True,
            refit_every=1,
            periods_per_year=None,
            measured=pd.Series(measured[:104, market], dates),
        )
        for table, expected in (
            (result.losses(loss), values),
            (result.losses(loss, by_period=True), days),
        ):
            np.testing.assert_allclose(table["A"] - table["B"], expected[:, market], atol=1e-9)
    np.testing.assert_allclose(values.sum(axis=0), days.sum(axis=0), rtol=1e-9)


def test_the_forecasters_are_equally_good(script: ModuleType) -> None:
    for name, case in script.SITUATIONS.items():
        if case.shocks == "Normal":
            values, _ = script.gaps(name, 200, 1, markets=2000)
            means = values.mean(axis=0)
            assert abs(means.mean()) < 4 * means.std() / 2000**0.5


@pytest.mark.skipif(not (ROOT / "docs").exists(), reason="needs the docs")
def test_the_page_gives_the_results_of_the_simulations(script: ModuleType) -> None:
    page = (ROOT / "docs/accuracy-tests.md").read_text(encoding="utf-8")
    _, day, month, agree, _, _, _, _, lengths, real, power, lost = tables(page)

    def share(text: str) -> float:
        return float(text.strip("%")) / 100

    # The same draws on another computer: only rounding could move a market.
    found = script.study(HARD, 2000, 1)
    for test, (alarms, better, worse) in found.items():
        assert share(day.loc[HARD, test]) == pytest.approx(alarms, abs=0.002)
        assert share(power.loc[f"{HARD}, and worse", test]) == pytest.approx(worse, abs=0.005)
        assert share(power.loc[f"{HARD}, but better", test]) == pytest.approx(better, abs=0.005)
    slow = "Errors halve in 69 days, precise measure"
    for test, (alarms,) in script.study(slow, 2000, 21, script.OURS, False).items():
        assert share(month.loc[slow, test]) == pytest.approx(alarms, abs=0.002)
        if test == script.TOGETHER:
            assert share(agree.loc[slow, "2,000, 21 days"]) == pytest.approx(alarms, abs=0.002)
    for test, shares in script.power("Ordinary", 2000, 1).items():
        assert [share(text) for text in real.loc[test]] == pytest.approx(shares, abs=0.005)
    alarms, better = zip(*script.by_length(HARD, 500, 21).values(), strict=True)
    found = [share(text) for text in lengths.loc[f"{HARD}, 500, 21 days"]]
    assert found == pytest.approx([*alarms, *better], abs=0.005)
    assert share(lost.loc[f"{slow}, 6 models, 8 cosines", "500, 1 day"]) == pytest.approx(
        script.lost(slow, 500, 1, 8), abs=0.01
    )
