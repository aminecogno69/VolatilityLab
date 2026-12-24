"""The quality checks find faults whose place is known, and keep real moves apart."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volatilitylab.core import DataError

FOLDER = Path(__file__).parents[2] / "experiments/volatility_forecasting"
DAY = pd.Timestamp


@pytest.fixture
def scripts(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(FOLDER)
    import intraday_quality
    import intraday_synthetic

    return intraday_quality, intraday_synthetic


@pytest.fixture
def make(scripts):
    """Table of an invented asset, indexed by session, with faults at known places."""
    _, synthetic = scripts

    def build(sessions: int = 400, minutes: int = 395, seed: int = 0, **faults) -> pd.DataFrame:
        asset = synthetic.Asset("AA", minutes, 0.01, "2018-01-01", sessions)
        table = synthetic.simulate(asset, seed, faults=synthetic.Faults(**faults))
        table.index = pd.DatetimeIndex(table["date"], name="session")
        return table.drop(columns=["date", "symbol"])

    return build


def codes(flags: pd.DataFrame, session: pd.Timestamp) -> set[str]:
    return set(flags.loc[flags["session"] == session, "code"])


def test_a_clean_market_has_no_error_and_no_suspect(scripts, make) -> None:
    quality, _ = scripts
    for seed in range(5):
        for minutes in (395, 1440):
            flags = quality.check(make(2000, minutes, seed), minutes // 5)
            assert set(flags["verdict"]) <= {"event"}, flags


@pytest.mark.parametrize("minutes", [395, 1440])
@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("sampled_ticks", "reversed_spike"),
        ("sampled_ticks", "grid_disagreement"),
        ("off_grid_ticks", "grid_disagreement"),
        ("off_grid_ticks", "half_price"),
        ("brief_ticks", "hidden_spike"),
    ],
)
def test_a_wrong_price_is_suspect(scripts, make, minutes: int, fault: str, code: str) -> None:
    table = make(minutes=minutes, **{fault: [300]})
    flags = scripts[0].check(table, minutes // 5)
    suspects = flags[flags["verdict"] == "suspect"]
    assert set(suspects["session"]) == {table.index[300]}
    assert code in set(suspects["code"])


def test_a_wrong_price_reaches_the_subsampled_variance_more_often(make) -> None:
    clean, touched = make(), make(off_grid_ticks=[300])
    ratio = (touched / clean).iloc[300]
    assert ratio["rv5"] == pytest.approx(1)
    assert ratio["rv5_ss"] > 100


def test_real_moves_are_events_and_not_suspects(scripts, make) -> None:
    table = make(jumps=[250], crises=[300, 301], flash_crashes=[350])
    flags = scripts[0].check(table, 79)
    assert "volatile_day" in codes(flags, table.index[350])  # it comes back, but not at once
    assert "jump" in codes(flags, table.index[250])
    for day in (300, 301):
        assert "volatile_day" in codes(flags, table.index[day])
    assert set(flags["verdict"]) == {"event"}


@pytest.mark.parametrize(
    ("column", "change", "code"),
    [
        ("rv5_ss", lambda _: 0.0, "impossible_zero"),
        ("rv5", lambda _: 0.0, "impossible_zero"),
        ("bv5", lambda _: -1e-6, "negative_variance"),
        ("rv5", lambda _: np.nan, "missing_value"),
        ("close_price", lambda _: 0.0, "nonpositive_price"),
        ("low_price", lambda row: row["high_price"] * 1.01, "inconsistent_prices"),
        ("close_price", lambda row: row["high_price"] * 1.01, "inconsistent_prices"),
        ("rsp5", lambda row: row["rsp5"] * 1.1, "inconsistent_measures"),
        ("pr", lambda row: row["pr"] * 1e4, "inconsistent_measures"),
    ],
)
def test_an_impossible_row_is_an_error(scripts, make, column, change, code) -> None:
    table = make()
    day = table.index[200]
    table.loc[day, column] = change(table.loc[day])
    flags = scripts[0].check(table, 79)
    assert code in codes(flags[flags["verdict"] == "error"], day)
    assert set(flags.loc[flags["verdict"] == "error", "session"]) == {day}


def test_a_variance_of_zero_is_possible_when_no_price_moved(scripts, make) -> None:
    quality, _ = scripts
    table = make()
    still, jumped, closed = table.index[[200, 210, 220]]
    # No price moved at all.
    price = table.loc[still, "open_price"]
    table.loc[still, [f"{name}_price" for name in ("high", "low", "close")]] = price
    table.loc[still, [c for c in table.columns if not c.endswith("price")]] = 0.0
    # One jump alone: products of neighbours are zero, squares are not.
    table.loc[jumped, "bv5"] = 0.0
    # The range moved, no grid did, and the session came back: possible, but doubtful.
    table.loc[closed, "close_price"] = table.loc[closed, "open_price"]
    table.loc[closed, ["rv5", "rv5_ss", "bv5", "rsp5", "rsn5", "rq5"]] = 0.0
    flags = quality.check(table, 79)
    assert "error" not in set(flags["verdict"])
    assert codes(flags, still) == {"zero_variance"}
    assert codes(flags, jumped) == {"zero_variance"}
    assert "hidden_spike" in codes(flags, closed)
    natures = quality.natures(flags)
    assert natures[[still, jumped, closed]].tolist() == [quality.QUIET] * 2 + [quality.UNCERTAIN]


def test_rounded_prices_are_not_errors(scripts, make) -> None:
    table = make(2000, 1440, 3)
    for name in ("open_price", "high_price", "low_price", "close_price"):
        table[name] = (table[name] / 100).round(4)
    assert "error" not in set(scripts[0].check(table, 288)["verdict"])


def test_a_copied_row_is_suspect(scripts, make) -> None:
    table = make()
    table.iloc[200] = table.iloc[199]
    flags = scripts[0].check(table, 79)
    assert codes(flags[flags["verdict"] == "suspect"], table.index[200]) == {"copied_prices"}


@pytest.mark.parametrize("ratio", [2.0, 3.0, 1.5, 20.0, 1 / 8])
def test_a_split_is_reported_with_its_ratio(scripts, make, ratio: float) -> None:
    table = make(splits={200: ratio})
    flags = scripts[0].check(table, 79)
    split = flags[flags["verdict"] == "split"]
    assert list(split["session"]) == [table.index[200]]
    assert split["value"].iloc[0] == pytest.approx(ratio)


def test_a_large_night_that_is_no_split_is_an_event(scripts, make) -> None:
    table = make(splits={200: 1.25})
    flags = scripts[0].check(table, 79)
    assert "large_night" in codes(flags[flags["verdict"] == "event"], table.index[200])


def test_a_flag_never_depends_on_later_sessions(scripts, make) -> None:
    quality, _ = scripts
    table = make(sampled_ticks=[260], crises=[300], jumps=[310], splits={320: 2.0})
    whole = quality.check(table, 79)
    for end in (261, 301, 305, 311, 321):
        known = quality.check(table.iloc[:end], 79)
        before = whole[whole["session"] <= table.index[end - 1]].reset_index(drop=True)
        pd.testing.assert_frame_equal(known, before)


def test_missing_sessions_come_from_the_other_assets_and_from_the_calendar(scripts, make) -> None:
    quality, _ = scripts
    full = make(30)
    holes = {"AA": full, "BB": full.drop(full.index[[4, 5]]), "CC": full}
    holes = {name: table.drop(full.index[12]) for name, table in holes.items()}
    assert quality.missing_sessions(holes) == {
        "AA": [],
        "BB": list(full.index[[4, 5]]),
        "CC": [],
    }
    # New York was closed on 2018-01-01, 2018-01-15 and 2018-02-19 (after the end)
    found = quality.missing_sessions(holes, calendar="XNYS")
    assert found["AA"] == [full.index[12]]
    late = {"AA": full, "BB": full.iloc[10:]}
    assert quality.missing_sessions(late)["BB"] == []  # an asset can start later


HEADER = "symbol,session,verdict,source,known_at\n"


def test_each_flagged_day_has_a_nature(scripts, make, tmp_path: Path) -> None:
    quality, _ = scripts
    table = make(sampled_ticks=[200, 210], crises=[300])
    copied, broken = table.index[[230, 240]]
    table.loc[copied] = table.iloc[229]
    table.loc[broken, "rv5_ss"] = -1.0
    flags = quality.check(table, 79)
    one, two, crisis = table.index[[200, 210, 300]]
    assert quality.impossible(flags) == {broken}
    assert quality.suspects(flags) == {one, two, copied}
    found = quality.natures(flags)
    assert found[[one, copied, broken, crisis]].tolist() == [
        "probable quote anomaly",
        "uncertain",
        "impossible",
        "market event",
    ]
    path = tmp_path / "reviews.csv"
    path.write_text(
        f"{HEADER}AA,{one.date()},error,exchange notice,{one.date()}\n"
        f"AA,{two.date()},event,newspaper,2026-01-05\n"
    )
    reviews = quality.reviews(path)["AA"]
    found = quality.natures(flags, reviews)
    assert found[[one, two]].tolist() == ["proved error", "confirmed event"]


def test_half_a_price_only_points_to_quotes(scripts, make) -> None:
    quality, _ = scripts
    table = make(sampled_ticks=[200])
    flags = quality.check(table, 79, quotes=False)
    assert codes(flags, table.index[200]) == {"reversed_spike", "grid_disagreement"}
    assert quality.natures(flags).tolist() == ["uncertain"]


def test_every_reason_to_leave_a_day_out_is_explained(scripts) -> None:
    source = (FOLDER / "intraday_quality.py").read_text()
    codes = re.findall(r'add\("(\w+)", "error"', source)
    codes += re.findall(r'^        "(\w+)": \(', source, re.MULTILINE)
    assert {*codes, "kernel_spike"} == set(scripts[0].RULES)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("AA,2018-01-02,error,,2018-01-02", "source"),
        ("AA,2018-01-02,maybe,x,2018-01-02", "verdict"),
        ("AA,2018-01-02,error,x,", "known_at"),
        ("AA,2018-01-02,error,x,2018-01-01", "known_at"),
        ("AA,2018-01-02,error,x,2018-01-02T15:00", "offset"),
        ("AA,2018-01-02,error,x,2018-01-02\nAA,2018-01-02,event,y,2018-01-02", "twice"),
    ],
)
def test_a_review_without_a_clear_answer_is_refused(scripts, tmp_path, row, message) -> None:
    path = tmp_path / "reviews.csv"
    path.write_text(f"{HEADER}{row}\n")
    with pytest.raises(DataError, match=message):
        scripts[0].reviews(path)


def test_a_doubt_on_an_unread_measure_leaves_the_day_in(scripts, make) -> None:
    table = make()
    day = table.index[200]
    table.loc[day, "rk"] *= 50
    flags = scripts[0].check(table, 79)
    assert codes(flags, day) == {"kernel_spike"}
    assert scripts[0].suspects(flags) == set()


@pytest.mark.parametrize(
    ("known", "stocks", "first"),
    [
        ("2020-03-02", True, "2020-03-03"),  # the hour is not known
        ("2020-03-02", False, "2020-03-03"),
        ("2020-03-02T16:05-05:00", True, "2020-03-02"),
        ("2020-03-02T16:06-05:00", True, "2020-03-03"),
        ("2020-03-02T20:30+00:00", True, "2020-03-02"),
        ("2020-03-02T00:00+00:00", False, "2020-03-02"),
        ("2020-03-02T00:01+00:00", False, "2020-03-03"),
        ("2020-03-02T19:01-05:00", False, "2020-03-04"),
    ],
)
def test_a_proof_is_only_used_once_it_is_public(scripts, known, stocks, first) -> None:
    assert scripts[0].first_use(DAY(known), stocks) == DAY(first)


@pytest.mark.parametrize(
    ("zone", "hours"),
    [
        ("America/New_York", 9.25),  # a short holiday session of the S&P 500 future
        ("America/New_York", 14 + 1 / 3),  # corn
        ("America/New_York", 17),  # the pause of the currencies and of the other futures
        ("America/New_York", 24),
        ("UTC", 24),
        ("America/New_York", 24 + 17),  # the date is the one of the opening
    ],
)
def test_a_proof_never_counts_after_the_deadline_nor_the_deadline_after_a_close(
    scripts, zone, hours
) -> None:
    first_use = scripts[0].first_use
    for day in pd.date_range("2009-09-25", "2026-11-30"):  # with every change of hour
        close = (day + pd.Timedelta(hours=hours)).tz_localize(zone)
        deadline = day.tz_localize("UTC")
        assert first_use(deadline, stocks=False) == day
        assert first_use(deadline + pd.Timedelta(minutes=1), stocks=False) > day
        assert deadline < close
        # Without an hour, the day of the proof is over everywhere before the next close.
        yesterday = day - pd.Timedelta(days=1)
        assert first_use(yesterday, stocks=False) == day
        assert deadline + pd.Timedelta(hours=12) < close


def test_a_correction_needs_a_proof_and_possible_values(scripts, make, tmp_path) -> None:
    quality, _ = scripts
    day = DAY("2018-03-01")
    reviews = {"AA": {day: quality.Review("error", "x", day)}}
    good = make().loc[day, quality.CORRECTED]
    path = tmp_path / "corrections.csv"

    def read(row: pd.Series, symbol: str = "AA", reviews=reviews, known: str = "2018-03-05"):
        cells = {"symbol": symbol, "session": f"{day:%F}", "known_at": known, **row}
        pd.DataFrame([cells]).to_csv(path, index=False)
        return quality.corrections(path, reviews)

    pd.testing.assert_series_equal(read(good)["AA"][day].corrected, good, check_names=False)
    assert reviews["AA"][day].corrected is None
    late = {"AA": {day: quality.Review("error", "x", DAY("2018-03-06"))}}
    with pytest.raises(DataError, match="older than the proof"):
        read(good, reviews=late)
    with pytest.raises(DataError, match="proved error"):
        read(good, "BB")
    with pytest.raises(DataError, match="proved error"):
        read(good, reviews={"AA": {day: quality.Review("event", "x", day)}})
    for name, value in (("rv5", -1.0), ("rv5_ss", 0.0), ("low_price", 1e9), ("pr", np.nan)):
        with pytest.raises(DataError, match="impossible"):
            read(good.where(good.index != name, value))
