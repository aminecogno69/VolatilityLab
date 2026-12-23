"""The page of the bitcoin benchmark says what its results say."""

import hashlib
import json
import re
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.stats
from tests import bitcoin_report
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
NEAR = "5-minute variance"
# What each line of the last tables and of the second figure changes.
CHOICES = {
    "Main comparison": {},
    "Lags of 1, 7 and 30 days": {"variant": "lags", "model": "HAR(1,7,30) on 5-minute variance"},
    "Estimated on every past return": {"estimation": "expanding"},
    "Measured with the 5-minute variance": {"measure": NEAR},
    "Same, one factor for every date": {"measure": NEAR, "variant": "one factor"},
    "Same, without any factor": {"measure": NEAR, "variant": "no factor"},
}
OUTAGE = {
    "Without the days of the outage": {"period": "early without outage"},
    "Only returns after the outage": {"variant": "after outage"},
}


def select(**conditions: object) -> pd.DataFrame:
    """Rows of the main comparison, unless a condition says otherwise."""
    main = {
        "variant": "main",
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


def after(period: str, change: dict[str, str], **conditions: object) -> pd.DataFrame:
    """Gaps of HAR-RV at each horizon after a change of the main comparison."""
    rows = select(**({"period": period, "model": HAR} | conditions | change))
    return rows.set_index("horizon").loc[list(HORIZONS.values())]


def shown(gap: float, chance: float) -> str:
    """Cell of a table: bold when the gap is significant."""
    return f"**{gap:+.3f}**" if chance < 0.05 else f"{gap:+.3f}"


@pytest.mark.parametrize(
    ("place", "period", "words"),
    [
        (0, "recent", "since September 2020"),
        (1, "early", "before"),
        (2, "both", "of both periods together"),
    ],
)
def test_tables_of_the_gaps(place: int, period: str, words: str) -> None:
    table = tables(PAGE)[place]
    assert [*table.index, *table.columns] == [*MODELS, *HORIZONS]
    for (name, model), (title, horizon) in product(MODELS.items(), HORIZONS.items()):
        (row,) = select(period=period, model=model, horizon=horizon).itertuples()
        assert table.loc[name, title] == shown(row.garch_difference, row.garch_p_value)
    (count,) = select(period=period, horizon=1)["forecasts"].unique()
    assert f"the {count:,} forecasts {words}:" in TEXT.replace("The ", "the ")


def test_table_of_the_trees() -> None:
    table = tables(PAGE)[3]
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


@pytest.mark.parametrize(
    ("place", "period", "choices"), [(4, "recent", CHOICES), (5, "early", CHOICES | OUTAGE)]
)
def test_tables_of_the_choices(place: int, period: str, choices: dict[str, dict[str, str]]) -> None:
    table = tables(PAGE)[place]
    assert [*table.index, *table.columns] == [*choices, *HORIZONS]
    for name, change in choices.items():
        rows = after(period, change)
        cells = map(shown, rows["garch_difference"], rows["garch_p_value"])
        assert table.loc[name].tolist() == list(cells)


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


def test_no_gain_over_both_periods() -> None:
    parts, whole = select(period=["recent", "early"]), select(period="both")
    counts = [rows.groupby("horizon")["forecasts"].unique().map(sum) for rows in (parts, whole)]
    assert counts[0].equals(counts[1])
    assert not whole["better"].any()
    assert "none has one over both periods together" in TEXT


def test_gains_that_remain_after_the_correction_of_holm() -> None:
    rows = select(period=["recent", "early"]).sort_values("garch_p_value")
    # The k-th smallest p-value is compared with 5% / (n - k + 1), until the first failure.
    passes = rows["garch_p_value"] * np.arange(len(rows), 0, -1) < 0.05
    kept = rows[passes.cummin()]
    assert f"for the {len(rows)} comparisons of the first two tables, {len(kept)} gains" in TEXT
    found = set(zip(kept["model"], kept["period"], kept["horizon"], strict=True))
    assert found == {(HAR, "recent", 1), (HAR, "recent", 5)}


def test_gain_of_har_by_year() -> None:
    years = [str(year) for year in range(2016, 2027)]
    rows = select(period=["recent", "early"], model=HAR, horizon=1, dates=years)
    ahead = rows.set_index("dates")["garch_difference"] < 0
    assert sorted(ahead.index) == years
    ahead = ahead[years]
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


def test_har_whatever_the_choice() -> None:
    recent = {name: after("recent", change)["better"] for name, change in CHOICES.items()}
    assert all(better[1] and better[5] for better in recent.values())
    assert [name for name, better in recent.items() if better[21]] == [
        "Estimated on every past return"
    ]
    returns, near = (after("early", {"measure": name}) for name in ("squared return", NEAR))
    assert (returns["garch_difference"][[1, 5]] > 0).all()
    assert (near["garch_difference"] < 0).all()
    assert not (returns["better"] | returns["worse"] | near["better"] | near["worse"]).any()


def test_lags_of_a_market_that_never_closes() -> None:
    lags = CHOICES["Lags of 1, 7 and 30 days"]
    recent, early = (after(period, lags) for period in ("recent", "early"))
    assert (recent["usual_lags_p_value"] < 0.05).tolist() == [True, True, False]
    day, week = -recent["usual_lags_difference"][1], -recent["usual_lags_difference"][5]
    assert f"by {day:.3f} the next day and by {week:.3f} over the next 5 days. Before, they" in TEXT
    assert (early["usual_lags_p_value"] > 0.05).all()


def test_factor_of_the_5_minute_variance() -> None:
    whole, before = (
        after("early", {"measure": NEAR, "variant": variant}) for variant in ("one factor", "main")
    )
    assert whole["better"].tolist() == [True, False, True]
    assert not before["better"].any()


def test_outage() -> None:
    halt = "The dataset lists a halt from 2015-01-05 09:13 to 2015-01-09 21:05"
    still = "the price never moved: 2015-01-06, 2015-01-07, 2015-01-08"
    recent, early = REPORT.split("\n## Prices ")[1:3]
    assert halt in early
    assert still in early
    assert "The dataset lists a halt" not in recent
    main, without, later = (after("early", change) for change in ({}, *OUTAGE.values()))
    assert main["better"].tolist() == without["better"].tolist() == [False] * 3
    assert main["worse"].tolist() == without["worse"].tolist() == [False] * 3
    assert not later["better"].any()
    lower = []
    for change in ({}, *OUTAGE.values()):
        rows = after("early", change, loss="mse")
        garch = after("early", {**change, "model": "GARCH(1,1)"}, loss="mse")
        assert rows["better"].tolist() == [False, True, True]
        lower.append(-rows["garch_difference"][21] / garch["score"][21])
    assert f"falls from {lower[0]:.0%} to {lower[2]:.0%}." in TEXT


def test_answers_of_the_other_tests() -> None:
    rows = select(loss=["qlike", "mse"], period=["recent", "early"])
    clear = np.where(rows["better"], "better", np.where(rows["worse"], "worse", "unclear"))
    assert (rows["garch_bartlett"] == clear).all()
    gains = select(period="recent").query("better").set_index(["model", "horizon"])
    confirmed = gains["garch_subsampling"] == "better"
    assert set(gains.index[confirmed]) == {(HAR, 1), (HAR, 5), (RANGE, 1), (RANGE, 5)}
    assert set(gains.index[~confirmed]) == {
        (MODELS["GARCH + trees on 5-minute prices"], 1),
        (MODELS["HAR-RV + trees"], 1),
    }
    assert select(horizon=21)["garch_subsampling"].isna().all()


def test_report_shows_these_results() -> None:
    assert bitcoin_report.check(REPORT, RESULTS) > 500


def described(figure: str) -> dict[str, str]:
    """Texts stored in a PNG file."""
    content, place, texts = (FOLDER / figure).read_bytes(), 8, {}
    while place < len(content):
        size = int.from_bytes(content[place : place + 4])
        kind, data = content[place + 4 : place + 8], content[place + 8 : place + 8 + size]
        if kind == b"tEXt":
            name, _, text = data.decode("latin-1").partition("\0")
            texts[name] = text
        place += size + 12
    return texts


@pytest.mark.parametrize("figure", ["figure.png", "choices.png"])
def test_figures_show_these_results(figure: str) -> None:
    texts = described(figure)
    content = hashlib.sha256((FOLDER / "results.csv").read_bytes()).hexdigest()
    assert texts["Source"] == f"results.csv {content}"
    wanted = {}
    if figure == "figure.png":
        for row in select(period="recent").itertuples():
            wanted[f"{row.model}, {row.horizon}"] = row
    else:
        for period, choices in {"recent": CHOICES, "early": CHOICES | OUTAGE}.items():
            for name, change in choices.items():
                for row in after(period, change).reset_index().itertuples():
                    wanted[f"{period}, {name}, {row.horizon}"] = row
    drawn = json.loads(texts["Description"])
    assert set(drawn) == set(wanted)
    for name, row in wanted.items():
        low, high = scipy.stats.t.interval(
            0.95, row.cosines, row.garch_difference, row.garch_difference / row.garch_statistic
        )
        assert drawn[name] == pytest.approx([row.garch_difference, low, high], abs=1e-6)


def test_first_version_is_unchanged() -> None:
    fingerprints = {
        "report.md": "ef07813da38ec10b0c9e85eb514519afe4b3ad780a406e81467200341d437dd2",
        "results.csv": "3230b9922c27ad28403e12df4caa6673e9eb965721fd8446ebb7938082abd2a5",
        "figure.png": "d217d0bbc1c4a1815f5e3bb512908ea4194c2f58e9f16fa75713d2ef95e494a9",
    }
    for name, fingerprint in fingerprints.items():
        content = (FOLDER / "version-1" / name).read_bytes()
        assert hashlib.sha256(content).hexdigest() == fingerprint


def test_squared_returns_give_the_scores_of_the_first_version() -> None:
    first = pd.read_csv(FOLDER / "version-1/results.csv")
    keys = ["period", "estimation", "measure", "horizon", "dates", "loss", "model"]
    first = first[first["measure"] == "squared return"].set_index(keys)
    main = RESULTS[RESULTS["variant"] == "main"].set_index(keys).loc[first.index, first.columns]
    pd.testing.assert_frame_equal(main, first)
