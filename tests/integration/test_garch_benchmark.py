"""The benchmark script, with fast models and no network."""

import importlib.util
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from urllib.error import URLError

import numpy as np
import pandas as pd
import pytest
import truststore
from tests.helpers import Stub

from volatilitylab.core import DataError, ModelError, TradingCalendar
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


def zipped(name: str, text: str) -> bytes:
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        archive.writestr(name, text)
    return content.getvalue()


def french(rows: str) -> bytes:
    """A file with the layout of the library of Kenneth French."""
    return zipped(
        "Market.csv",
        "This file was created using the 202510 Bloomberg database.\r\n"
        "Missing data are indicated by -99.99.\r\n\r\n"
        f",Mkt-RF,SMB,HML,RF\r\n{rows}\r\n"
        "Copyright 2025 Eugene F. Fama and Kenneth R. French\r\n",
    )


def test_a_stock_market_return_includes_the_riskless_rate(script: ModuleType) -> None:
    rows = "19900702,   -1.55,    0.10,    0.20,    0.030\r\n19900703,    0.97, 0.1, 0.2, 0.030\r\n"
    returns = script.stock_market(french(rows))
    assert list(returns.index) == [pd.Timestamp("1990-07-02"), pd.Timestamp("1990-07-03")]
    assert returns.to_list() == pytest.approx([np.log(0.9848), np.log(1.01)])
    with pytest.raises(DataError, match="missing"):
        script.stock_market(french(rows + "19900704, -99.99, 0.1, 0.2, 0.030\r\n"))


def test_exchange_rates_are_in_dollars_and_in_time_order(script: ModuleType) -> None:
    content = zipped(
        "eurofxref-hist.csv",
        "Date,USD,JPY,CYP,\n"
        "1999-01-07,1.1632,129.43,N/A,\n"
        "1999-01-06,N/A,N/A,N/A,\n"
        "1999-01-05,1.1790,130.96,0.58230,\n"
        "1999-01-04,1.1789,133.73,0.58231,\n",
    )
    euro, yen = (script.exchange_rate(content, currency) for currency in ("EUR", "JPY"))
    assert list(euro.index) == list(yen.index) == list(pd.to_datetime(["1999-01-05", "1999-01-07"]))
    assert euro.to_list() == pytest.approx([np.log(1.1790 / 1.1789), np.log(1.1632 / 1.1790)])
    assert yen.iloc[0] == pytest.approx(np.log((1.1790 / 130.96) / (1.1789 / 133.73)))


def test_the_return_of_a_closed_day_goes_to_the_next_session(script: ModuleType) -> None:
    """Easter closes London and Frankfurt for two weekdays, and 2 May 2005 closes London alone."""
    returns = pd.Series(
        [0.01, 0.002, 0.003, 0.02, 0.01, 0.004],
        index=pd.to_datetime(
            ["2005-03-24", "2005-03-25", "2005-03-28", "2005-03-29", "2005-05-02", "2005-12-26"]
        ),
    )
    kept = script.between_sessions(returns, {"XLON": "London", "XFRA": "Frankfurt"})
    assert kept.to_dict() == {
        pd.Timestamp("2005-03-24"): 0.01,
        pd.Timestamp("2005-03-29"): pytest.approx(0.025),
        pd.Timestamp("2005-05-02"): 0.01,
    }


def test_every_region_has_calendars_that_cover_its_returns(script: ModuleType) -> None:
    regions = {name: source for name, source in script.OPEN.items() if source.exchanges}
    assert set(regions) == {"Europe", "Japan", "Pacific"}
    for source in regions.values():
        dates = pd.bdate_range(source.start, script.END)
        returns = pd.Series(1.0, index=dates)
        kept = script.between_sessions(returns, source.exchanges)
        assert kept.index[0] < pd.Timestamp(source.start) + pd.Timedelta(days=7)
        assert pd.Timestamp("2025-01-01") not in kept.index


def test_downloads_trust_the_certificates_of_the_computer(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Python of uv does not know the certificate of the ECB on macOS."""
    contexts = []

    def urlopen(url: str, timeout: int, context: object) -> io.BytesIO:
        contexts.append(context)
        return io.BytesIO(b"rates")

    monkeypatch.setattr(script.urllib.request, "urlopen", urlopen)
    assert script.download("https://www.ecb.europa.eu/rates.zip") == b"rates"
    assert isinstance(contexts[0], truststore.SSLContext)


def test_the_default_run_uses_open_data(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    dates = pd.bdate_range("2004-01-01", "2010-12-31")
    percent = np.random.default_rng(0).normal(scale=1.0, size=len(dates)).round(2)
    rows = "".join(
        f"{d:%Y%m%d}, {r:.2f}, 0.1, 0.1, 0.01\r\n" for d, r in zip(dates, percent, strict=True)
    )
    monkeypatch.setattr(script, "download", lambda url: french(rows))
    chosen = {name: replace(script.OPEN[name], start="2004-06-01") for name in ("US", "Japan")}
    monkeypatch.setattr(script, "OPEN", chosen)
    monkeypatch.setattr(script, "END", "2010-06-30")
    run(script, monkeypatch, "--output", str(tmp_path))
    weekdays = pd.bdate_range("2004-06-01", "2010-06-30")
    sessions = TradingCalendar("XTKS").sessions(weekdays[0], weekdays[-1])
    printed = capsys.readouterr().out
    assert f"US: {len(weekdays)} returns from 2004-06-01 to 2010-06-30" in printed
    assert f"Japan: {len(sessions)} returns from 2004-06-01 to 2010-06-30" in printed

    results = pd.read_csv(tmp_path / "results.csv")
    assert set(results["asset"]) == {"US", "Japan"}
    assert set(results["measure"]) == {"squared return"}
    assert set(results["period"]) == {"all", "2005 to 2014"}
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    for text in (
        "Kenneth R. French",
        "in US dollars",
        "SHA-256",
        "3 comparisons, one for each horizon",
    ):
        assert text in report
    flat = (percent == -0.01)[(dates >= "2004-06-01") & (dates <= "2010-06-30")].sum()
    assert f"Quality: 261 returns a year, {flat} below 0.005%, longest gap in days: 3." in report
    closed = len(weekdays) - len(sessions)
    assert f"{closed} weekdays without an open exchange (Tokyo)" in report
    assert "range" not in report.lower().replace("arrange", "")

    def refuse(url: str) -> bytes:
        raise AssertionError("the files are already there")

    monkeypatch.setattr(script, "download", refuse)
    run(script, monkeypatch, "--output", str(tmp_path))
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "results.csv"), results)


def test_an_error_page_is_not_kept(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    monkeypatch.setattr(script, "download", lambda url: b"<html>Try again later</html>")
    with pytest.raises(SystemExit, match="nothing to compare"):
        run(script, monkeypatch, "US", "Euro", "--output", str(tmp_path))
    printed = capsys.readouterr().out
    assert all(f"{name} is left out" in printed for name in ("US", "Euro"))
    assert not list(tmp_path.rglob("*.*"))


def test_a_failed_download_says_which_file_to_save(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
) -> None:
    def fail(url: str) -> bytes:
        raise URLError("no route to host")

    monkeypatch.setattr(script, "download", fail)
    with pytest.raises(SystemExit, match="nothing to compare"):
        run(script, monkeypatch, "Euro", "--output", str(tmp_path))
    printed = capsys.readouterr().out
    assert "Euro is left out: <urlopen error no route to host>" in printed
    assert f"save {script.OPEN['Euro'].url} in {tmp_path / 'downloads'}" in printed
    assert (tmp_path / "downloads").is_dir()


@pytest.mark.parametrize("expanding", [True, False])
def test_the_rows_match_direct_comparisons(expanding: bool, script: ModuleType, sample) -> None:
    results, _ = script.compare(script.priced(sample, []), expanding)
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
        assert pd.isna(row["answer"])
        judged = part.compare("Stub", "EWMA(0.94)")
        row = results.loc[("range", 5, period, "qlike", "Stub")]
        assert (row["answer"], row["memory"]) == (judged.answer, pytest.approx(judged.memory))
        assert row["cautious_p_value"] == pytest.approx(judged.cautious.p_value)
        assert row["blocks_p_value"] == pytest.approx(judged.blocks.p_value)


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


def test_the_second_summary_counts_the_answers_of_three_tests(script: ModuleType) -> None:
    rows = [
        ("GARCH", None, None),
        ("Other", -0.1, "gap"),
        ("Other", 0.1, "not reliable"),
        ("Third", 0.1, "gap"),
        ("Third", -0.1, "no gap"),
    ]
    results = pd.DataFrame(rows, columns=["model", "difference", "answer"])
    lines = script.answers(results.assign(asset="SPY")).splitlines()
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    assert cells[2:] == [["Other", "+1 -0 ?1"], ["Third", "+0 -1 ?0"]]


def test_a_period_too_short_for_blocks_has_no_reliable_answer(script: ModuleType, sample) -> None:
    forecasts = walk_forward([Stub(), EWMA()], sample.returns.iloc[:1420], horizon=21)
    part = forecasts.evaluate()
    assert len(part.forecasts) == 400  # fewer than 21 squared
    assert script.judge(part, "Stub") == {"answer": "not reliable"}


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
    assert "3 comparisons per measure, one for each horizon" in report
    assert "nan" not in report

    (snapshot,) = (tmp_path / "snapshots").iterdir()
    assert snapshot.name in report
    run(script, monkeypatch, snapshot.name, "--output", str(tmp_path))
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "results.csv"), results)


def test_a_model_missing_from_the_first_run_keeps_its_place(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    compare = script.compare

    def incomplete(asset: object, expanding: bool) -> tuple[pd.DataFrame, list[str]]:
        table, messages = compare(asset, expanding)
        return table[expanding | (table["model"] != "Stub")], messages

    monkeypatch.setattr(script, "compare", incomplete)
    monkeypatch.setattr(script, "MODELS", (EWMA(), Stub(), HistoricalVolatility()))
    run(script, monkeypatch, "sample", "--output", str(tmp_path))
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "EWMA(0.94), Stub, HistoricalVolatility(21)." in report
