"""Reading and checks of archives with the layouts of the Oxford-Man library.

Every number is invented. No file of the library is read, and the network is not used.
"""

import hashlib
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from volatilitylab.core import DataError

FOLDER = Path(__file__).parents[2] / "experiments/volatility_forecasting"


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.syspath_prepend(FOLDER)
    import oxford_man_archives
    import oxford_man_check
    import oxford_man_quality
    import oxford_man_synthetic

    return SimpleNamespace(
        archives=oxford_man_archives,
        check=oxford_man_check,
        quality=oxford_man_quality,
        synthetic=oxford_man_synthetic,
    )


@pytest.fixture
def tables(study) -> dict[str, pd.DataFrame]:
    """Five months of two indices, with a change of clock in London and different holidays."""
    return {
        symbol: study.synthetic.simulate(symbol, seed, "2019-01-01", "2019-05-31")
        for seed, symbol in enumerate((".SPX", ".FTMIB"))
    }


def load(study, path: Path, text: str, **options):
    return study.archives.read(path, study.synthetic.write(path, text), **options)


def test_the_invented_measures_follow_their_definitions(study) -> None:
    rng = np.random.default_rng(3)
    returns = rng.standard_normal((2, 40)) / 100
    kernels = study.synthetic._kernels(returns, lags=2)
    for day, row in enumerate(returns):
        products = [sum(row[i] * row[i - lag] for i in range(lag, 40)) for lag in range(3)]
        # Bartlett weights of the lags 1 and 2, out of 3.
        expected = products[0] + 2 * (2 / 3 * products[1] + 1 / 3 * products[2])
        assert kernels["rk_twoscale"][day] == pytest.approx(expected)
        # Parzen weights: 1 - 6/9 + 6/27 and 2 (1/3)^3.
        expected = products[0] + 2 * (5 / 9 * products[1] + 2 / 27 * products[2])
        assert kernels["rk_parzen"][day] == pytest.approx(expected)


@pytest.mark.parametrize("suffix", [".csv", ".zip"])
def test_version_03_is_read_from_a_csv_and_from_a_zip(study, tables, tmp_path, suffix) -> None:
    text = study.synthetic.layout_03(tables)
    assert "2019-05-31 00:00:00+01:00" in text  # summer time in London
    archive = load(study, tmp_path / f"copy{suffix}", text)
    assert archive.version == "0.3"
    assert sorted(archive.indices) == [".FTMIB", ".SPX"]
    for symbol, table in tables.items():
        found = archive.indices[symbol].table
        assert list(found.index) == list(table.index)  # no session moved to the day before
        np.testing.assert_allclose(found["rv5"], table["rv5"], rtol=1e-15)
    assert archive.indices[".SPX"].provenance.source_sha256 == archive.sha256


@pytest.mark.parametrize(("layout", "version"), [("layout_02", "0.2"), ("layout_01", "0.1")])
def test_the_older_versions_give_the_same_names(study, tables, tmp_path, layout, version) -> None:
    archive = load(study, tmp_path / "old.csv", getattr(study.synthetic, layout)(tables))
    assert archive.version == version
    assert sorted(archive.indices) == [".FTMIB", ".SPX"]
    assert archive.ignored == ()
    for symbol, table in tables.items():
        found = archive.indices[symbol].table
        assert list(found.index) == list(table.index)  # a holiday in one market gives no row
        np.testing.assert_allclose(found["rv5"], table["rv5"], rtol=1e-15)
        np.testing.assert_allclose(found["rk_parzen"], table["rk_parzen"], rtol=1e-15)


def test_a_column_of_an_old_version_that_is_not_read_is_named(study, tables, tmp_path) -> None:
    text = study.synthetic.layout_01(tables).replace("SPX_rk", "SPX_mystery")
    assert load(study, tmp_path / "old.csv", text).ignored == ("SPX_mystery",)


def test_other_spellings_are_known_and_other_names_are_refused(study, tables, tmp_path) -> None:
    text = study.synthetic.layout_03(tables)
    head, body = text.split("\n", 1)
    spelled = head.replace("rv5_ss", "RV5.SS").replace("Symbol", "symbol")
    archive = load(study, tmp_path / "spelled.csv", f"date{spelled}\n{body}")
    assert "rv5_ss" in archive.indices[".SPX"].table

    strange = head.replace("medrv", "robust")
    with pytest.raises(DataError, match=r"unknown columns: \['robust'\]"):
        load(study, tmp_path / "strange.csv", f"{strange}\n{body}")
    named = load(study, tmp_path / "strange.csv", f"{strange}\n{body}", columns={"robust": "medrv"})
    np.testing.assert_allclose(named.indices[".SPX"].table["medrv"], tables[".SPX"]["medrv"])
    with pytest.raises(DataError, match="columns not found"):
        load(study, tmp_path / "again.csv", text, columns={"robust": "medrv"})


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("rv10_ss", "rv10", "two columns|unknown columns"),
        ("rv5,", "date,", "two columns"),
        (",Symbol", ",Index", "unknown columns"),
        ("2019-01-02 00:00:00+00:00", "2019-01-02 09:30:00+00:00", "not the name of a session"),
        ("2019-01-02 00:00:00+00:00", "02/01/2019", "not the name of a session"),
        ("2019-01-03 00:00:00+00:00", "2019-01-02 00:00:00+00:00", "several rows"),
    ],
)
def test_a_doubtful_file_is_refused(study, tables, tmp_path, old, new, message) -> None:
    text = study.synthetic.layout_03(tables)
    assert old in text
    with pytest.raises(DataError, match=message):
        load(study, tmp_path / "doubtful.csv", text.replace(old, new))


def test_a_changed_file_is_never_opened(study, tables, tmp_path, monkeypatch) -> None:
    path = tmp_path / "copy.zip"
    digest = study.synthetic.write(path, study.synthetic.layout_03(tables))
    path.write_bytes(path.read_bytes() + b" ")
    monkeypatch.setattr(study.archives.zipfile, "ZipFile", lambda *_: pytest.fail("opened"))
    with pytest.raises(DataError, match="does not match its SHA-256"):
        study.archives.read(path, digest)


def test_a_zip_must_hold_one_table(study, tables, tmp_path) -> None:
    text = study.synthetic.layout_03(tables)
    path = tmp_path / "copy.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("one.csv", text)
        archive.writestr("__MACOSX/._one.csv", "metadata")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert study.archives.read(path, digest).version == "0.3"
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("two.csv", text)
    with pytest.raises(DataError, match="2 CSV files"):
        study.archives.read(path, hashlib.sha256(path.read_bytes()).hexdigest())
    path.write_bytes(b"not a zip")
    with pytest.raises(DataError, match="damaged"):
        study.archives.read(path, hashlib.sha256(b"not a zip").hexdigest())


@pytest.mark.parametrize(
    "line", ["abc  file.csv", f"{'a' * 64}  ../file.csv", f"{'a' * 64}  /etc/file.csv", ""]
)
def test_a_wrong_list_of_checksums_is_refused(study, tmp_path, line) -> None:
    path = tmp_path / "SHA256SUMS"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(DataError):
        study.archives.checksums(path)


@pytest.mark.parametrize(
    ("unit", "change"),
    [
        (("variance", "decimal", "daily"), lambda x: x),
        (("variance", "percent", "daily"), lambda x: 1e4 * x),
        (("variance", "decimal", "annual"), lambda x: 252 * x),
        (("variance", "percent", "annual"), lambda x: 252e4 * x),
        (("volatility", "decimal", "daily"), lambda x: x**0.5),
        (("volatility", "percent", "daily"), lambda x: 100 * x**0.5),
        (("volatility", "decimal", "annual"), lambda x: (252 * x) ** 0.5),
        (("volatility", "percent", "annual"), lambda x: 100 * (252 * x) ** 0.5),
    ],
)
def test_the_unit_is_found_from_the_prices(study, tables, unit, change) -> None:
    table = tables[".SPX"].assign(rv5=change(tables[".SPX"]["rv5"]))
    assert unit in study.quality.units(table)
    expected = unit == study.quality.EXPECTED
    assert (study.quality.unit_issues(table) == []) == expected


def test_a_unit_that_the_prices_cannot_tell_is_said_to_be_doubtful(study, tables) -> None:
    # Near 1% a day, a number in percent is close to its square.
    table = tables[".SPX"].assign(rv5=1e4 * tables[".SPX"]["rv5"])
    assert len(study.quality.units(table)) == 2
    assert " or " in study.quality.unit_issues(table)[0]


def test_a_unit_that_changes_on_the_way_is_found(study) -> None:
    table = study.synthetic.simulate(".SPX", 0, "2015-01-01", "2018-12-31")
    assert study.quality.unit_issues(table) == []
    # The mean of all the years hides a year that is too low.
    table.loc["2016", "rv5"] /= 252
    assert study.quality.unit_issues(table) == ["rv5 has another level than the prices in 2016"]
    table = study.synthetic.simulate(".SPX", 0, "2015-01-01", "2018-12-31")
    table.loc["2016", "rv5"] *= 252
    assert "is not a daily variance" in study.quality.unit_issues(table)[0]


def test_each_market_is_read_with_its_own_calendar(study, tables) -> None:
    table = tables[".SPX"]
    clean = study.quality.calendar_gaps(".SPX", table)
    assert not any(len(days) for days in clean.values())
    saturday = pd.Timestamp("2019-03-02")
    broken = table.drop(pd.Timestamp("2019-04-02"))
    broken.loc[saturday] = table.iloc[0]
    broken = broken.sort_index()
    broken = broken.drop(broken.loc["2019-05-06":"2019-05-17"].index)
    found = study.quality.calendar_gaps(".SPX", broken)
    assert pd.Timestamp("2019-04-02") in found["missing"]
    assert len(found["missing"]) == 11
    assert list(found["unexpected"]) == list(found["weekend"]) == [saturday]
    assert list(found["holes"]) == [pd.Timestamp("2019-05-20")]
    # Wall Street is open on 22 April 2019, Easter Monday, and Milan is not.
    wrong = study.quality.calendar_gaps(".FTMIB", table)
    assert pd.Timestamp("2019-04-22") in wrong["unexpected"]


def test_the_31_indices_have_a_calendar(study) -> None:
    assert len(study.quality.EXCHANGES) == 31
    day = pd.DatetimeIndex(["2019-03-13"], name="session")  # open everywhere
    for symbol in study.quality.EXCHANGES:
        assert len(study.quality.closes(symbol, day)) == 1
    with pytest.raises(DataError, match="no calendar"):
        study.quality.closes(".XXX", day)


def test_the_same_date_does_not_close_at_the_same_time(study) -> None:
    day = pd.DatetimeIndex(["2019-03-13"], name="session")
    closes = {name: study.quality.closes(name, day).iloc[0] for name in (".N225", ".FTSE", ".SPX")}
    assert closes[".N225"] == pd.Timestamp("2019-03-13 06:00", tz="UTC")
    assert closes[".FTSE"] == pd.Timestamp("2019-03-13 16:30", tz="UTC")
    assert closes[".SPX"] == pd.Timestamp("2019-03-13 20:00", tz="UTC")


@pytest.mark.parametrize("scale", ["level", "log"])
def test_interpolated_and_copied_days_are_found(study, tables, scale) -> None:
    table = tables[".SPX"].copy()
    names = study.quality.measures(table)
    assert not study.quality.filled(table).to_numpy().any()
    values = np.log(table[names]) if scale == "log" else table[names].copy()
    values.iloc[20:23] = np.nan
    values = values.interpolate()
    table[names] = np.exp(values) if scale == "log" else values
    table.loc[table.index[40], names] = table.loc[table.index[39], names]
    found = study.quality.filled(table)
    assert list(np.flatnonzero(found["interpolated"])) == [20, 21, 22]
    assert list(np.flatnonzero(found["copied"])) == [40]


def test_one_measure_on_a_line_is_not_enough(study, tables) -> None:
    table = tables[".SPX"].copy()
    place = table.columns.get_loc("rv5")
    table.iloc[20, place] = (table.iloc[19, place] + table.iloc[21, place]) / 2
    assert not study.quality.filled(table).to_numpy().any()


def test_a_repeated_measure_does_not_hide_a_filled_day(study, tables) -> None:
    table = tables[".SPX"].assign(rv5_ss=tables[".SPX"]["rv5"])
    assert study.quality.repeated_measures(table) == [("rv5", "rv5_ss")]
    assert study.quality.repeated_measures(tables[".SPX"]) == []


def test_values_that_a_model_cannot_read_are_counted(study, tables) -> None:
    table = tables[".SPX"].copy()
    table.iloc[3, table.columns.get_loc("rv5")] = 0.0
    table.iloc[4, table.columns.get_loc("bv")] = np.nan
    table.iloc[5, table.columns.get_loc("rk_th2")] = -1e-6
    counts = study.quality.values_to_know(table)
    assert counts == {"missing": 1, "negative": 1, "zero": 1, "rv5_zero": 1, "rsv_above_rv5": 1}


def copies(study, tables, folder: Path, change) -> object:
    changed = {symbol: table.copy() for symbol, table in tables.items()}
    changed = change(changed) or changed
    first = load(study, folder / "a.csv", study.synthetic.layout_03(tables))
    second = load(study, folder / "b.csv", study.synthetic.layout_03(changed))
    return study.quality.compare(first, second)


def test_copies_are_identical_shorter_rounded_or_revised(study, tables, tmp_path) -> None:
    def shorter(changed):
        return {symbol: table.loc[:"2019-04-30"] for symbol, table in changed.items()}

    def rounded(changed):
        return {symbol: table.round(8) for symbol, table in changed.items()}

    def revised(changed):
        changed[".SPX"].loc["2019-02-05", "rv5"] *= 1.001

    def absent(changed):
        return {name: table.drop(table.index[30]) for name, table in changed.items()}

    assert copies(study, tables, tmp_path, lambda same: same).verdict == "identical"
    assert copies(study, tables, tmp_path, shorter).verdict == "identical"
    assert copies(study, tables, tmp_path, rounded).verdict == "rounded"
    assert copies(study, tables, tmp_path, absent).verdict == "revised"
    found = copies(study, tables, tmp_path, revised)
    assert found.verdict == "revised"
    row = found.table.query("symbol == '.SPX' and measure == 'rv5'").iloc[0]
    assert (row["different"], row["clearly_different"]) == (1, 0)
    assert row["first_day"] == row["last_day"] == pd.Timestamp("2019-02-05")
    assert found.table["different"].sum() == 1


def test_a_copy_whose_dates_moved_by_a_day_is_named(study, tables, tmp_path) -> None:
    def moved(changed):
        table = changed[".SPX"]
        changed[".SPX"] = table.set_axis(table.index - pd.Timedelta(days=1))

    found = copies(study, tables, tmp_path, moved)
    assert found.verdict == "revised"
    assert set(found.one_day_apart) == {".SPX"}
    # The first and the last session fall outside the period that both copies cover.
    assert found.one_day_apart[".SPX"] == len(tables[".SPX"]) - 2


def test_two_versions_are_never_called_identical(study, tables, tmp_path) -> None:
    new = load(study, tmp_path / "new.csv", study.synthetic.layout_03(tables))
    old = load(study, tmp_path / "old.csv", study.synthetic.layout_02(tables))
    assert study.quality.compare(new, old).verdict == "other version"


def test_the_command_reports_every_file(study, tmp_path, capsys) -> None:
    folder, output = tmp_path / "copies", tmp_path / "report"
    study.check.main(["synthetic", str(folder)])
    (folder / "stranger.csv").write_text("not listed", encoding="utf-8")
    (folder / "revised.csv").write_text("changed", encoding="utf-8")
    (folder / "rounded.csv").unlink()
    study.check.main(["check", str(folder), "--output", str(output)])
    assert "Written in" in capsys.readouterr().out
    page = (output / "report.md").read_text(encoding="utf-8")
    assert "| stranger.csv | not listed, not read |" in page
    assert "| revised.csv | not read: revised.csv does not match its SHA-256" in page
    assert "| rounded.csv | missing |" in page
    assert "| version-0.1.csv | version 0.1, 4 indices |" in page
    days = pd.read_csv(output / "days.csv")
    filled = days[days["reason"] == "interpolated"]
    assert set(filled["file"]) == {"interpolated.csv"}
    assert (len(filled), set(filled["symbol"])) == (3, {".N225"})
    with pytest.raises(SystemExit, match="nothing is replaced"):
        study.check.main(["check", str(folder), "--output", str(output)])


def test_the_command_refuses_a_git_repository(study, tmp_path) -> None:
    (tmp_path / ".git").mkdir()
    with pytest.raises(SystemExit, match="inside a Git repository"):
        study.check.main(["synthetic", str(tmp_path / "copies")])
    assert not (tmp_path / "copies").exists()
