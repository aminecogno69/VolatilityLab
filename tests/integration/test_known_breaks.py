"""The experiment on markets with breaks, with fewer and shorter markets."""

import importlib.util
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from volatilitylab.regimes import simulate_breaks

ROOT = Path(__file__).parents[2]
SMALL = {
    "SEEDS": range(2),
    "SIZES": (500,),
    "MARKETS": ("Constant", "2 regimes", "Slow moves"),
    "BREAKS": {"3 times, halfway": ([1, 3], [0.5])},
    "BREAK_SIZE": 1000,
    "FORECASTS": 100,
    "REFIT_EVERY": 100,
    "FORECAST_MARKETS": {
        "No break": ([1], []),
        "Doubled before": ([1, 2], [750]),
        "Halved before": ([1, 0.5], [750]),
        "Doubles after": ([1, 2], [1050]),
    },
    "FORECAST_SEEDS": range(2),
}


@pytest.fixture
def script():
    path = ROOT / "experiments/regimes/known_breaks.py"
    specification = importlib.util.spec_from_file_location("known_breaks", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_the_experiment_prints_the_tables_of_the_page(script, monkeypatch, capsys) -> None:
    for name, value in SMALL.items():
        monkeypatch.setattr(script, name, value)
    monkeypatch.setattr(script, "ProcessPoolExecutor", lambda **_: ThreadPoolExecutor(1))
    script.main()
    printed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("| ")]
    page = (ROOT / "docs/breaks.md").read_text(encoding="utf-8").splitlines()

    def heads(lines: list[str]) -> set[str]:
        """Titles of the columns: the lines before a line of dashes."""
        return {
            re.sub(" +", " ", line) for line, below in pairwise(lines) if below.startswith("| -")
        }

    assert len(heads(printed)) == 3
    assert heads(printed) <= heads(page)
    clear = next(line for line in printed if line.startswith("| 3 times"))
    assert re.findall(r"(\d+)%", clear) == ["0", "100", "0", "100", "100"]


def test_the_usual_tests_are_wrong_as_often_as_announced(script) -> None:
    """They see every clear break, and 5% of the time a break that does not exist."""
    for variances, breaks, expected in (([1.0], [], 0.05), ([1.0, 9.0], [500], 1.0)):
        seen = []
        for seed in range(200):
            market = simulate_breaks(1000, variances, breaks, alpha=0, beta=0, seed=seed)
            squares = (market["return"] ** 2).to_numpy()
            seen.append([test(squares) for test in script.TESTS.values()])
        assert np.mean(seen, axis=0) == pytest.approx(expected, abs=0.03)
