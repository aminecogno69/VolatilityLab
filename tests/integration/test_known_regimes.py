"""The experiment on invented markets, with fewer and shorter markets."""

import importlib.util
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).parents[2]
SMALL = {
    "SEEDS": range(2),
    "RATIOS": (3.0,),
    "SIZES": (1000,),
    "MARKETS": ("2 regimes",),
    "SIZE": 800,
    "FORECASTS": 100,
    "REFIT_EVERY": 100,
    "FORECAST_MARKETS": ("2 regimes", "GARCH(1,1)"),
    "SEARCH_MARKETS": ("2 regimes",),
    "SEARCH_SIZE": 500,
    "OTHER_STARTS": 4,
    "CLIMBS": 2,
}


def test_the_experiment_prints_the_tables_of_the_page(monkeypatch, capsys) -> None:
    path = ROOT / "experiments/regimes/known_regimes.py"
    specification = importlib.util.spec_from_file_location("known_regimes", path)
    script = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(script)
    for name, value in SMALL.items():
        monkeypatch.setattr(script, name, value)
    monkeypatch.setattr(script, "ProcessPoolExecutor", lambda **_: ThreadPoolExecutor(1))
    script.main()
    printed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("| ")]
    page = (ROOT / "docs/regimes.md").read_text(encoding="utf-8").splitlines()

    def heads(lines: list[str]) -> set[str]:
        """Titles of the columns: the lines before a line of dashes."""
        return {
            re.sub(" +", " ", line) for line, below in pairwise(lines) if below.startswith("| -")
        }

    assert len(heads(printed)) == 4
    assert heads(printed) <= heads(page)
    filtered, smoothed = (int(share) for share in re.findall(r"(\d+)%", printed[2])[:2])
    assert filtered > 85
    assert smoothed >= filtered - 1
