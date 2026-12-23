"""The experiment on unexpected shocks, with fewer markets."""

import importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parents[2]


def test_the_experiment_prints_the_table_of_the_page(monkeypatch, capsys) -> None:
    path = ROOT / "experiments/volatility_forecasting/unexpected_shocks.py"
    specification = importlib.util.spec_from_file_location("unexpected_shocks", path)
    script = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(script)
    names = ("Laplace", "Jumps")
    monkeypatch.setattr(script, "SHOCKS", {name: script.SHOCKS[name] for name in names})
    monkeypatch.setattr(script, "SEEDS", range(5))
    monkeypatch.setattr(script, "SIZES", (1000,))
    monkeypatch.setattr(script, "ProcessPoolExecutor", lambda **_: ThreadPoolExecutor(1))
    script.main()

    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("| ")]
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    head, _, *rows = cells
    assert len(cells) == 4 * 4
    page = (ROOT / "docs/models.md").read_text(encoding="utf-8").splitlines()
    assert head in [[cell.strip() for cell in line.strip("|").split("|")] for line in page]

    # The second table has the levels one day ahead.
    levels = {row[0]: [float(cell) for cell in row[2:]] for row in rows[4:6]}
    assert levels["Laplace"][1] > 1.05
    assert levels["Jumps"][1] < 0.95
    for _, _, matched in levels.values():
        assert 0.93 < matched < 1.07


def test_every_kind_of_shock_has_a_mean_of_0_and_a_variance_of_1() -> None:
    path = ROOT / "experiments/volatility_forecasting/unexpected_shocks.py"
    specification = importlib.util.spec_from_file_location("unexpected_shocks", path)
    script = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(script)
    for name, shocks in script.SHOCKS.items():
        drawn = shocks(script.np.random.default_rng(0), 2_000_000)
        assert abs(drawn.mean()) < 0.005, name
        # The variance of a Student t with 3 degrees of freedom is slow to appear.
        assert abs(drawn.var() - 1) < (0.1 if "3" in name else 0.02), name
