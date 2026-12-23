"""The simulations of the accuracy tests, and the tests that only the scripts use."""

import importlib.util
import math
from itertools import product
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import statsmodels.api
from tests.helpers import tables

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "experiments/volatility_forecasting/false_alarms.py"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    specification = importlib.util.spec_from_file_location("false_alarms", SCRIPT)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def gaps() -> np.ndarray:
    """Correlated gaps with extreme values, one column per mean."""
    noise = np.random.default_rng(0).standard_t(3, (403, 1))
    smooth = np.lib.stride_tricks.sliding_window_view(noise[:, 0], 4).mean(axis=1)
    return smooth[:, None] + np.array([-0.5, -0.2, 0.0, 0.2, 0.5])


def test_both_forecasters_have_the_same_expected_qlike(script: ModuleType) -> None:
    for pair in script.FORECASTERS.values():
        first, second = (mean + math.exp(size**2 / 2 - mean) for mean, size in pair)
        assert first == pytest.approx(second, abs=1e-5)
    # The simulated losses have this mean, beyond the loss of the true variance.
    for shocks, pair in product(script.SHOCKS, script.FORECASTERS):
        first, second = script.losses(200, 1, shocks, pair, markets=2000).mean(axis=(1, 2))
        assert first == pytest.approx(second, abs=0.02)


def test_the_bartlett_kernel_is_the_one_of_statsmodels(
    script: ModuleType, gaps: np.ndarray
) -> None:
    width = int(1.3 * len(gaps) ** 0.5)
    expected = []
    for column in gaps.T:
        model = statsmodels.api.OLS(column, np.ones(len(column)))
        settings = {"maxlags": width - 1, "use_correction": False}
        expected.append(model.fit(cov_type="HAC", cov_kwds=settings).tvalues[0])
    found = script.statistic(gaps, 1 - np.arange(1, width) / width)
    np.testing.assert_allclose(found, expected, rtol=1e-10)

    # Kiefer and Vogelsang (2005): a 5% test needs more than 1.96 when the variance is noisy.
    share = width / len(gaps)
    limit = np.polyval([-0.5324, 0.4160, 2.9694, 1.96], share)
    assert limit > 2.1
    assert script.bartlett(gaps).tolist() == [
        int(value > limit) - int(value < -limit) for value in expected
    ]
    assert script.bartlett(gaps).tolist() == [-1, -1, 0, 1, 1]


def test_subsampling_compares_the_sample_with_its_blocks(
    script: ModuleType, gaps: np.ndarray
) -> None:
    def ratio(values: np.ndarray) -> float:
        return math.fsum(values) / math.sqrt(math.fsum(values**2)) if values.any() else 0.0

    # The last columns are models with the same forecasts, always or until the last 60 dates.
    ties = np.zeros((len(gaps), 2))
    ties[-60:, 1] = gaps[-60:, 2]
    values = np.hstack([gaps, ties])
    length = int(1.5 * len(values) ** 0.5)
    expected = []
    for column in values.T:
        blocks = sorted(
            ratio(column[start : start + length]) for start in range(len(column) - length + 1)
        )
        low, high = (blocks[math.ceil(share * len(blocks)) - 1] for share in (0.025, 0.975))
        expected.append(int(ratio(column) > high) - int(ratio(column) < low))
    assert script.subsampling(values).tolist() == expected
    assert expected[0] == -1
    assert expected[4] == 1
    assert expected[5] == 0


def test_rounding_never_makes_a_tie_clear(script: ModuleType) -> None:
    """Models that differ on ten days only: 19 of the 339 blocks hold the whole gap."""
    for days in np.random.default_rng(0).normal(-1, 1, (300, 10)):
        gaps = np.zeros((366, 1))
        gaps[200:210, 0] = days
        assert script.subsampling(gaps).item() == 0


@pytest.mark.skipif(not (ROOT / "docs").exists(), reason="needs the docs")
def test_the_docs_give_the_results_of_the_simulations(script: ModuleType) -> None:
    page = (ROOT / "docs/comparison.md").read_text(encoding="utf-8")
    alarms, lasting, lost = tables(page)
    cases = [", ".join(case) for case in product(script.SHOCKS, script.FORECASTERS)]
    assert list(alarms.index) == list(lost.index) == cases
    for shocks, pair in product(script.SHOCKS, script.FORECASTERS):
        found = script.alarms(365, 5, shocks, pair)
        text = alarms.loc[f"{shocks}, {pair}", "365, 5 days"]
        assert found["Cosines, as here"] == pytest.approx(float(text.strip("%")) / 100, abs=0.01)
    # The level that Holm's correction asks for the smallest of 30 p-values.
    assert 0.02 < found["Cosines, as here, at the level of 5% / 30"] < 0.1
    assert list(lasting.index) == list(script.REMAINS)
    assert list(lasting.iloc[0]) == list(alarms.iloc[0])
    found = script.alarms(365, 1, *cases[0].split(", "), "69 days")
    text = lasting.loc["69 days", "365, 1 day"]
    assert found["Cosines, as here"] == pytest.approx(float(text.strip("%")) / 100, abs=0.02)
    found = script.lost(365, 1, "Extreme", "one noisy, one 27% too low")
    text = lost.loc["Extreme, one noisy, one 27% too low", "365, 1 day"]
    assert found == pytest.approx(float(text.strip("%")) / 100, abs=0.03)
