"""The benchmark script, with fast models and no network."""

import importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
from tests.helpers import Stub

from volatilitylab import MarketData
from volatilitylab.core import DataError, ModelError
from volatilitylab.forecasting import range_variance, rescaled, walk_forward
from volatilitylab.market_data import yahoo
from volatilitylab.volatility import EWMA, HistoricalVolatility

SCRIPT = Path(__file__).parents[2] / "experiments/volatility_forecasting/garch_benchmark.py"


class Failing(Stub):
    """Model that never works."""

    def fit(self, returns: pd.Series) -> None:
        raise ModelError("no estimate")


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    specification = importlib.util.spec_from_file_location("garch_benchmark", SCRIPT)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    monkeypatch.setattr(module, "REFERENCE", EWMA())
    monkeypatch.setattr(module, "MODELS", (EWMA(), Stub(), Failing("Failing")))
    monkeypatch.setattr(module, "ProcessPoolExecutor", lambda count: ThreadPoolExecutor(1))
    return module


def run(script: ModuleType, monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr("sys.argv", ["garch_benchmark.py", *arguments])
    script.main()


@pytest.mark.parametrize("expanding", [True, False])
def test_the_rows_match_direct_comparisons(expanding: bool, script: ModuleType, sample) -> None:
    results, _ = script.compare(sample, expanding)
    results = results.set_index(["measure", "horizon", "period", "loss", "model"])
    assert results.index.is_unique
    forecasts = walk_forward([Stub(), EWMA()], sample.returns, horizon=5, expanding=expanding)
    direct = forecasts.evaluate(rescaled(range_variance(sample), sample.returns))
    for period, dates in {
        "2015 to 2019": ("2015-01-01", "2019-12-31"),
        "from 2020": ("2020-01-01", None),
    }.items():
        part = direct.between(*dates)
        test = part.diebold_mariano("Stub", "EWMA(0.94)", "mse")
        row = results.loc[("range", 5, period, "mse", "Stub")]
        assert row["forecasts"] == test.observations
        assert row["first"] == part.forecasts.index[0].date()
        assert row["last"] == part.forecasts.index[-1].date()
        assert row["score"] == pytest.approx(part.scores().loc["Stub", "mse"])
        assert row["difference"] == pytest.approx(test.mean_difference)
        assert row["p_value"] == pytest.approx(test.p_value)
        assert row["confidence"] == part.confidence_set("mse").p_values["Stub"]


def test_the_summary_counts_the_significant_gaps(script: ModuleType) -> None:
    rows = [
        ("GARCH", None, None, 1.0),
        ("GARCH", None, None, 0.04),
        ("Other", -0.1, 0.01, 1.0),
        ("Other", 0.1, 0.20, 0.5),
        ("Third", 0.1, 0.01, 0.09),
        ("Third", -0.1, 0.05, 1.0),
    ]
    results = pd.DataFrame(rows, columns=["model", "difference", "p_value", "confidence"])
    lines = script.summary(results.assign(asset="SPY")).splitlines()
    assert len({len(line) for line in lines}) == 1
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    assert cells[0] == ["Model", "SPY"]
    assert cells[2:] == [["GARCH", "(1)"], ["Other", "+1 -0 (2)"], ["Third", "+0 -1 (1)"]]


def test_the_report_names_the_failures(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    def refuse(symbol: str, start: str) -> pd.DataFrame:
        raise DataError(f"no data for {symbol}")

    monkeypatch.setattr(yahoo, "_fetch", refuse)
    run(script, monkeypatch, "sample", "MISSING", "--output", str(tmp_path))
    assert "MISSING is left out: no data for MISSING" in capsys.readouterr().out

    results = pd.read_csv(tmp_path / "results.csv")
    assert set(results["model"]) == {"EWMA(0.94)", "Stub"}
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    for text in ("Failing is left out: no estimate", "Apache-2.0", "2516 rows", "Limits"):
        assert text in report
    assert "nan" not in report

    (snapshot,) = (tmp_path / "snapshots").iterdir()
    assert snapshot.name in report
    run(script, monkeypatch, snapshot.name, "--output", str(tmp_path))
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "results.csv"), results)


def test_a_model_missing_from_the_first_run_keeps_its_place(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    compare = script.compare

    def incomplete(data: MarketData, expanding: bool) -> tuple[pd.DataFrame, list[str]]:
        table, messages = compare(data, expanding)
        return table[expanding | (table["model"] != "Stub")], messages

    monkeypatch.setattr(script, "compare", incomplete)
    monkeypatch.setattr(script, "MODELS", (EWMA(), Stub(), HistoricalVolatility()))
    run(script, monkeypatch, "sample", "--output", str(tmp_path))
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "EWMA(0.94), Stub, HistoricalVolatility(21)." in report
