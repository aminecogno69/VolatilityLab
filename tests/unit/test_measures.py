import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.helpers import utc

from volatilitylab import RealizedMeasures
from volatilitylab.core import DataError, ModelError, TimestampError
from volatilitylab.volatility import HARModel

DAYS = pd.date_range("2024-01-01", periods=5)


def invented(days: int = 5, seed: int = 0, **extra: object) -> pd.DataFrame:
    """Invented measures, with one row per day."""
    variance = 1e-4 * np.exp(np.random.default_rng(seed).standard_normal(days))
    dates = pd.date_range("2024-01-01", periods=days).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "rv5": variance, "bv5": 0.9 * variance, **extra})


def load(frame: pd.DataFrame, **options: object) -> RealizedMeasures:
    return RealizedMeasures.from_frame(frame, **options)


def test_each_column_is_a_measure_indexed_by_day() -> None:
    frame = invented()
    table = load(frame.iloc[::-1].rename(columns={"date": "Date", "rv5": " RV5"})).table
    assert list(table.columns) == ["rv5", "bv5"]
    assert list(table.index) == list(DAYS)
    assert table.index.name == "session"
    np.testing.assert_array_equal(table["rv5"], frame["rv5"])


@pytest.mark.parametrize(
    "dates",
    [
        DAYS,
        DAYS.tz_localize("America/New_York"),
        DAYS.strftime("%Y%m%d"),
        DAYS.strftime("%Y%m%d").astype(int),
        DAYS.strftime("%Y-%m-%dT%H:%M:%SZ"),
    ],
    ids=["dates", "with a timezone", "text", "numbers", "midnight in UTC"],
)
def test_days_can_be_written_in_several_ways(dates: pd.Index) -> None:
    assert list(load(invented().assign(date=dates)).table.index) == list(DAYS)


def test_the_date_column_is_named_date_or_named_by_the_caller() -> None:
    assert list(load(invented(time="16:00")).table.index) == list(DAYS)
    frame = invented().rename(columns={"date": "Day"})
    assert list(load(frame, columns={"Day": "date"}).table.index) == list(DAYS)


@pytest.mark.parametrize("name", ["symbol", "Ticker", "ASSET"])
def test_one_instrument_is_taken_from_a_table_of_several(name: str) -> None:
    first, second = invented(seed=1), invented(seed=2)
    both = pd.concat([second.assign(**{name: "BBB"}), first.assign(**{name: "AAA"})])
    data = load(both, symbol="BBB")
    assert data.symbol == "BBB"
    assert list(data.table.columns) == ["rv5", "bv5"]
    np.testing.assert_array_equal(data.table["rv5"], second["rv5"])
    with pytest.raises(DataError, match="2 instruments, pass symbol= with one of them: AAA, BBB"):
        load(both)
    with pytest.raises(DataError, match="no instrument named 'CCC', the table has AAA, BBB"):
        load(both, symbol="CCC")


def test_the_symbol_is_only_needed_when_there_are_several() -> None:
    assert load(invented(symbol="AAA")).symbol == "AAA"
    assert load(invented()).symbol is None
    assert load(invented(), symbol="AAA").symbol == "AAA"
    numbered = load(invented(id=10107), columns={"id": "symbol"})
    assert (numbered.symbol, list(numbered.table.columns)) == ("10107", ["rv5", "bv5"])


def test_only_ten_instruments_are_listed() -> None:
    names = [f"S{number:02}" for number in range(12)]
    many = pd.concat([invented(symbol=name) for name in names])
    with pytest.raises(DataError, match=r"12 instruments.*: S00, S01, .*, S09, \.\.\.$"):
        load(many)
    with pytest.raises(DataError, match=r"has S00, S01, .*, S09$"):
        load(many[many["symbol"] < "S10"], symbol="S10")


def test_files_give_the_same_table_and_keep_their_origin(tmp_path: Path) -> None:
    frame, now = invented(), utc("2024-02-01")
    csv, parquet = tmp_path / "library.csv", tmp_path / "library.parquet"
    frame.to_csv(csv, index=False)
    frame.assign(date=DAYS).set_index("date").to_parquet(parquet)
    options = {"symbol": "AAA", "license_note": "written permission", "ingested_at": now}
    first = RealizedMeasures.from_csv(csv, **options)
    second = RealizedMeasures.from_parquet(parquet, **options)
    for data, file in ((first, csv), (second, parquet)):
        pd.testing.assert_frame_equal(data.table, load(frame).table)
        origin = data.provenance
        assert (data.symbol, origin.source) == ("AAA", file.suffix[1:])
        assert origin.request == (("file", file.name),)
        assert origin.source_sha256 == hashlib.sha256(file.read_bytes()).hexdigest()
        assert (origin.license_note, origin.ingested_at) == ("written permission", now)


def test_text_is_left_out_and_reported() -> None:
    data = load(invented(exchange="XNYS", note=None))
    assert list(data.table.columns) == ["rv5", "bv5"]
    assert data.provenance.assumptions == ("columns without any number left out: exchange, note",)
    assert load(invented()).provenance.assumptions == ()


def test_a_har_model_reads_a_measure_whatever_its_unit() -> None:
    frame = invented(400)
    dates = pd.date_range("2024-01-01", periods=400)
    returns = np.random.default_rng(1).standard_normal(400) * np.sqrt(frame["rv5"])
    returns = pd.Series(returns.to_numpy(), dates)
    known = HARModel(pd.Series(frame["rv5"].to_numpy(), dates, name="known")).fit(returns)
    percent = load(frame.assign(rv5=1e4 * frame["rv5"])).table["rv5"]
    model = HARModel(percent)
    assert model.name == "HAR(1,5,22) on rv5"
    np.testing.assert_allclose(model.fit(returns).forecast(5).variance, known.forecast(5).variance)


def test_a_missing_value_stays_missing() -> None:
    frame = invented(200)
    frame.loc[3, "rv5"] = np.nan
    variance = load(frame).table["rv5"]
    assert variance.isna().sum() == 1
    returns = pd.Series(np.random.default_rng(0).standard_normal(200) / 100, variance.index)
    with pytest.raises(ModelError, match="no positive value on 1 dates, the first is 2024-01-04"):
        HARModel(variance).fit(returns)
    assert HARModel(variance).fit(returns[variance > 0]).origin == variance.index[-1]


def test_the_table_is_a_copy() -> None:
    data = load(invented())
    table = data.table
    table["rv5"] = 0.0
    assert (data.table["rv5"] > 0).all()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: t.iloc[:0], "the table is empty"),
        (lambda t: t.rename(columns={"date": "day"}), "one date column.*'its name': 'date'"),
        (
            lambda t: t.rename(columns={"date": "session"}).assign(time="16:00"),
            r"one date column.*found \['time', 'session'\]",
        ),
        (lambda t: t.assign(RV5=1.0), "same name once case is ignored"),
        (lambda t: pd.concat([t, t]), "several rows for 2024-01-01.*'symbol'"),
        (lambda t: t.assign(date=t["date"] + "T16:00"), "one row per day, without a time"),
        (lambda t: t.assign(date=[1704067200 + 86400 * day for day in range(5)]), "ISO 8601"),
        (lambda t: t.assign(date=["01/02/2024"] * 5), "ISO 8601"),
        (lambda t: t.assign(rv5=[1, 2, "n/d", 4, "?"]), "rv5 has 2 values.*first is 'n/d'"),
        (lambda t: t.assign(rv5=[1, np.inf, 3, 4, 5]), "rv5 is infinite on 1 days"),
        (lambda t: t[["date"]].assign(note="x"), "no column of numbers"),
    ],
)
def test_a_table_that_cannot_be_read_is_refused(change, message: str) -> None:
    with pytest.raises(DataError, match=message):
        load(change(invented()))


@pytest.mark.parametrize(
    ("day", "message"),
    [
        (None, "1 timestamps are missing"),
        ("1712-10-24", "1 timestamps fall outside 1800-01-01"),
        ("2024-02-03", "1 timestamps fall outside.*to 2024-02-02"),
    ],
)
def test_an_implausible_day_is_refused(day: str | None, message: str) -> None:
    frame = invented()
    frame.loc[2, "date"] = day
    with pytest.raises(TimestampError, match=message):
        load(frame, ingested_at=utc("2024-02-01"))
