"""The page of the bitcoin benchmark says what its results say."""

import hashlib
import re
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.helpers import tables

FOLDER = Path(__file__).parents[2] / "benchmarks/bitcoin"
if not FOLDER.exists():
    pytest.skip("the source package leaves out these results", allow_module_level=True)

RESULTS = pd.read_csv(FOLDER / "results.csv")
PAGE, REPORT, LICENCE = (
    (FOLDER / name).read_text(encoding="utf-8") for name in ("README.md", "report.md", "LICENSE.md")
)
TEXT = " ".join(PAGE.split())

RANGE, HAR = "HAR(1,5,22) on range", "HAR(1,5,22) on 5-minute variance"
MODELS = {
    "GARCH + trees": "GARCH(1,1) + trees",
    "HAR on daily range": RANGE,
    "HAR-RV": HAR,
    "GARCH + trees on 5-minute prices": "GARCH(1,1) + trees on 5-minute variance",
    "HAR-RV + trees": f"{HAR} + trees",
}
HORIZONS = {"Next day": 1, "Next 5 days": 5, "Next 21 days": 21}


def select(**conditions: object) -> pd.DataFrame:
    """Rows of the main comparison, unless a condition says otherwise."""
    main = {
        "estimation": "rolling",
        "measure": "squared return",
        "dates": "all",
        "loss": "qlike",
        "model": list(MODELS.values()),
    }
    rows = RESULTS
    for column, value in (main | conditions).items():
        rows = rows[rows[column].isin(np.atleast_1d(value))]
    clear = rows["garch_p_value"] < 0.05
    gap = rows["garch_difference"]
    return rows.assign(better=clear & (gap < 0), worse=clear & (gap > 0))


def shown(gap: float, chance: float) -> str:
    """Cell of a table: bold when the gap is significant."""
    return f"**{gap:+.3f}**" if chance < 0.05 else f"{gap:+.3f}"


@pytest.mark.parametrize(
    ("place", "period", "words"), [(0, "recent", "since September 2020"), (1, "early", "before")]
)
def test_tables_of_the_gaps(place: int, period: str, words: str) -> None:
    table = tables(PAGE)[place]
    assert [*table.index, *table.columns] == [*MODELS, *HORIZONS]
    for (name, model), (title, horizon) in product(MODELS.items(), HORIZONS.items()):
        (row,) = select(period=period, model=model, horizon=horizon).itertuples()
        assert table.loc[name, title] == shown(row.garch_difference, row.garch_p_value)
    (count,) = select(period=period, horizon=1)["forecasts"].unique()
    assert f"The {count:,} forecasts {words}:" in PAGE


def test_table_of_the_trees() -> None:
    table = tables(PAGE)[2]
    lines = list(product(("recent", "early"), ("squared return", "5-minute variance")))
    assert list(table["Measured with"]) == ["Squared returns", "5-minute variance"] * 2
    assert [name.split()[0] for name in table.index] == ["Since", "Since", "Before", "Before"]
    for (period, measure), (_, line) in zip(lines, table.iterrows(), strict=True):
        for title, horizon in HORIZONS.items():
            chosen = {"period": period, "measure": measure, "horizon": horizon}
            (row,) = select(model=MODELS["HAR-RV + trees"], **chosen).itertuples()
            assert line[title] == shown(row.har_difference, row.har_p_value)
            if measure == "squared return":
                assert row.har_p_value > 0.05
    assert "With QLIKE, the trees only have clear gains with the second one." in TEXT


def test_dates() -> None:
    dates = select(horizon=1).groupby("period")[["first", "last"]].agg(["min", "max"])
    assert dates.loc["early"].str[:7].tolist() == ["2015-11", "2015-11", "2020-09", "2020-09"]
    assert dates.loc["recent"].str[:7].tolist() == ["2020-09", "2020-09", "2026-11", "2026-11"]


def test_gains_since_september_2020() -> None:
    rows = select(period="recent").set_index(["model", "horizon"])
    har, span = rows.loc[HAR], rows.loc[RANGE]
    assert har["better"].tolist() == span["better"].tolist() == [True, True, False]
    day, week = -har["garch_difference"][1], -har["garch_difference"][5]
    assert f"by {day:.3f} the next day and by {week:.3f} over the next 5 days" in TEXT
    small_day, small_week = -span["garch_difference"][1], -span["garch_difference"][5]
    assert small_day > day / 2
    assert small_week > week / 2
    assert f"more than half of that gain: {small_day:.3f} and {small_week:.3f}" in TEXT
    assert (span["har_difference"] > 0).all()
    assert (span["har_p_value"] < 0.05).all()
    # A perfect variance forecast multiplied by exp(x) loses x + exp(-x) - 1.
    x = np.linspace(0, 1, 100_001)
    x = x[np.argmin(np.abs(x + np.exp(-x) - 1 - day))]
    assert f"lose as much as {day:.3f} if its volatility were always" in TEXT
    assert f"always {np.exp(x / 2) - 1:.0%} too high" in TEXT


def test_trees_that_only_read_returns() -> None:
    rows = select(period="recent", model=MODELS["GARCH + trees"])
    assert not rows["better"].any()
    assert rows["garch_difference"].abs().max() < 0.002


def test_no_gain_before() -> None:
    rows = select(period="early", estimation=["rolling", "expanding"])
    assert len(rows) == 30
    assert not rows["better"].any()


def test_gains_that_remain_after_the_correction_of_holm() -> None:
    rows = select().sort_values("garch_p_value")
    # The k-th smallest p-value is compared with 5% / (n - k + 1), until the first failure.
    passes = rows["garch_p_value"] * np.arange(len(rows), 0, -1) < 0.05
    kept = rows[passes.cummin()]
    assert f"for the {len(rows)} comparisons with GARCH(1,1) above, {len(kept)} gains" in TEXT
    found = set(zip(kept["model"], kept["period"], kept["horizon"], strict=True))
    assert found == {(HAR, "recent", 1), (HAR, "recent", 5)}


def test_gain_of_har_by_year() -> None:
    years = [str(year) for year in range(2016, 2027)]
    rows = select(model=HAR, horizon=1, dates=years).set_index("dates").loc[years]
    ahead = rows["garch_difference"] < 0
    assert ahead["2021":].all()
    assert f"From 2016 to 2020, it is in {ahead[:'2020'].sum()} years of 5." in TEXT


def test_har_with_every_past_return() -> None:
    rows = select(model=HAR, period="recent", estimation="expanding").set_index("horizon")
    assert rows["better"].all()
    first, second, third = (-rows["garch_difference"][horizon] for horizon in (1, 5, 21))
    assert f"by {first:.3f}, {second:.3f} and {third:.3f}" in TEXT


def test_squared_errors() -> None:
    rows = select(loss="mse", model=[*MODELS.values(), "GARCH(1,1)"])
    rows = rows.set_index(["model", "period", "horizon"]).sort_index()
    assert not rows.loc[(HAR, "recent"), "better"].any()
    early, garch = rows.loc[(HAR, "early")], rows.loc[("GARCH(1,1)", "early")]
    assert early["better"].tolist() == [False, True, True]
    lower = -early["garch_difference"] / garch["score"]
    assert f"{lower[5]:.0%} lower over the next 5 days and {lower[21]:.0%} lower over" in TEXT
    month = rows.xs(("early", 21), level=["period", "horizon"]).drop([HAR, "GARCH(1,1)"])
    assert month["better"].tolist() == [True] * 4
    lower = -month["garch_difference"] / garch.loc[21, "score"]
    assert [lower.idxmin(), lower.idxmax()] == [MODELS["GARCH + trees"], MODELS["HAR-RV + trees"]]
    assert "Over 21 days, the four other models also have a clear gain before" in TEXT
    words = f"from {lower.min():.0%} for GARCH + trees to {lower.max():.0%} for HAR-RV + trees"
    assert words in TEXT


def test_warnings_about_the_persistence_of_garch() -> None:
    recent, early = REPORT.split("\n## Prices ")[1:3]
    warning = r"GARCH\(1,1\): (\d+) of (\d+) estimations gave a warning.* persistence is 1\.0000"
    assert not re.search(warning, recent)
    count, total = re.search(warning, early).groups()
    assert f"of its {total} estimations before September 2020" in TEXT
    assert f"{count} here" in TEXT


def test_minutes_without_a_trade() -> None:
    recent, early = REPORT.split("\n## Prices ")[1:3]
    assert "2% of the minutes have no trade" in recent
    assert "17% of the minutes have no trade" in early
    assert "17% of the minutes have no trade, against 2% since 2018" in TEXT


def test_sources_and_licences() -> None:
    for text in (PAGE, REPORT, LICENCE):
        words = " ".join(text.replace("[", "").replace("]", " ").split())
        for credit in ("Zielak (mczielinski)", "Bitcoin Historical Data", "CC BY-SA 4.0"):
            assert credit in words
        assert "github.com/ff137/bitstamp-btcusd-minute-data" in words


def test_figure_shows_these_results() -> None:
    content = hashlib.sha256((FOLDER / "results.csv").read_bytes()).hexdigest()
    assert content.encode() in (FOLDER / "figure.png").read_bytes()
