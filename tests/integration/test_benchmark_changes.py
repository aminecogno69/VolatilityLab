"""The comparison of two runs of the GARCH benchmark."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

FOLDER = Path(__file__).parents[2] / "experiments/volatility_forecasting"
PUBLISHED = FOLDER / "published/results.csv"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    specification = importlib.util.spec_from_file_location(
        "benchmark_changes", FOLDER / "benchmark_changes.py"
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def run(script: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys, table: pd.DataFrame, tmp_path):
    path = tmp_path / "results.csv"
    table.to_csv(path, index=False)
    monkeypatch.setattr("sys.argv", ["benchmark_changes.py", str(path)])
    script.main()
    return capsys.readouterr().out


def test_the_same_results_have_no_change(script, monkeypatch, capsys, tmp_path) -> None:
    text = run(script, monkeypatch, capsys, pd.read_csv(PUBLISHED), tmp_path)
    assert "2,160 rows are in both runs, 0 only in the old one and 0 only in the new one." in text
    assert "Both runs have the same dates and the same number of forecasts." in text
    assert "0 of 1,800 comparisons have another conclusion, 0 of them on the whole period." in text


def test_every_kind_of_change_is_found(script, monkeypatch, capsys, tmp_path) -> None:
    table = pd.read_csv(PUBLISHED)
    chosen = (
        (table["asset"] == "US")
        & (table["model"] == "GJR-GARCH(1,1,1)")
        & (table["estimation"] == "rolling")
        & (table["horizon"] == 1)
        & (table["loss"] == "qlike")
        & (table["period"] == "all")
    )
    assert chosen.sum() == 1
    table.loc[chosen, "score"] += 0.02
    table.loc[chosen, "p_value"] = 0.4
    table.loc[table["asset"] == "Yen", "last"] = "2026-01-30"
    table = table[(table["asset"] != "Euro") | (table["model"] != "EWMA(0.94)")]
    text = run(script, monkeypatch, capsys, table, tmp_path)
    assert "Only in the old run: EWMA(0.94) on Euro." in text
    assert "The dates or the number of forecasts are not the same for Yen." in text
    assert "+0.02000" in text
    assert "1 of 1,740 comparisons have another conclusion, 1 of them on the whole period." in text
    (line,) = (line for line in text.splitlines() if line.startswith("| GJR-GARCH(1,1,1) on US"))
    assert "better (p < 0.001)" in line
    assert "unclear (p = 0.400)" in line


def test_another_file_is_refused(script, monkeypatch, capsys, tmp_path) -> None:
    table = pd.read_csv(PUBLISHED)
    with pytest.raises(SystemExit, match="has no column 'horizon'"):
        run(script, monkeypatch, capsys, table.drop(columns="horizon"), tmp_path)
    with pytest.raises(SystemExit, match="the same comparison twice"):
        run(script, monkeypatch, capsys, pd.concat([table, table[:1]]), tmp_path)


def test_the_answers_of_the_three_tests_are_counted(script, monkeypatch, capsys, tmp_path) -> None:
    table = pd.read_csv(PUBLISHED)
    asked = (table["loss"] == "qlike") & table["p_value"].notna()
    table["answer"] = pd.Series("not reliable", table.index).where(asked)
    text = run(script, monkeypatch, capsys, table, tmp_path)
    whole = table[asked & (table["period"] == "all")]
    assert f"finds {(whole['p_value'] < 0.05).sum()} gaps in the new run" in text.replace("\n", " ")
    assert "keep 0 of them" in text


def test_rows_of_one_run_only_are_described_exactly(script, monkeypatch, capsys, tmp_path) -> None:
    table = pd.read_csv(PUBLISHED)
    asked = (table["loss"] == "qlike") & table["p_value"].notna()
    table["answer"] = pd.Series("gap", table.index).where(asked)
    found = (table["p_value"] < 0.05) & asked & (table["period"] == "all")
    # A new model, whose gaps are in the new run too, and a period that this run does not have.
    added = table[table["model"] == "EWMA(0.94)"].assign(model="Another")
    more = (found & (table["model"] == "EWMA(0.94)")).sum()
    assert more > 0
    last = table["period"].unique()[-1]
    table = table[(table["asset"] != "Euro") | (table["period"] != last)]
    text = run(script, monkeypatch, capsys, pd.concat([table, added]), tmp_path)
    published = pd.read_csv(PUBLISHED)
    euro = published[(published["asset"] == "Euro") & (published["model"] == "EWMA(0.94)")]
    missing = (euro["period"] == last).sum()
    assert f"EWMA(0.94) on Euro ({missing} of {len(euro)} rows)" in text
    assert "Only in the new run: Another on " in text
    text = text.replace("\n", " ")
    assert f"the usual test finds {found.sum() + more} gaps in the new run" in text
