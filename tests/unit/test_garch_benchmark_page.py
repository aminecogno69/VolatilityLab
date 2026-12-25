"""The page of the GARCH benchmark says what its results say."""

import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.helpers import tables

ROOT = Path(__file__).parents[2]
RESULTS = ROOT / "experiments/volatility_forecasting/published/results.csv"
PAGE = (ROOT / "docs/garch-benchmark.md").read_text(encoding="utf-8")
TEXT = " ".join(PAGE.split())
README = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())

STOCKS = {
    "US stocks": "US",
    "European stocks": "Europe",
    "Japanese stocks": "Japan",
    "Asia-Pacific stocks": "Pacific",
}
OTHERS = {"Euro": "Euro", "Yen": "Yen"}
ASSETS = STOCKS | OTHERS
MODELS = {
    "GJR-GARCH": "GJR-GARCH(1,1,1)",
    "EGARCH": "EGARCH(1,1,1)",
    "APARCH": "APARCH(1,1,1)",
    "EWMA": "EWMA(0.94)",
    "Historical": "HistoricalVolatility(21)",
}


def gaps(**conditions: object) -> pd.DataFrame:
    """Gaps with GARCH(1,1), on the whole period unless another one is given."""
    table = pd.read_csv(RESULTS)
    table = table[table["model"].isin(MODELS.values())]
    table["better"] = (table["p_value"] < 0.05) & (table["difference"] < 0)
    table["worse"] = (table["p_value"] < 0.05) & (table["difference"] > 0)
    for column, value in ({"period": "all"} | conditions).items():
        table = table[table[column].isin(np.atleast_1d(value))]
    return table


def test_table_of_the_gaps_one_session_ahead() -> None:
    shown = tables(PAGE)[0]
    assert [*shown.index, *shown.columns] == [*ASSETS, *MODELS]
    for asset, model in product(ASSETS, MODELS):
        cell = shown.loc[asset, model]
        (gap,) = gaps(
            asset=ASSETS[asset], model=MODELS[model], estimation="rolling", horizon=1, loss="qlike"
        ).itertuples()
        assert cell.strip("*") == f"{gap.difference:+.3f}"
        assert cell.startswith("**") == (gap.p_value < 0.05)


@pytest.mark.parametrize(("place", "assets"), [(1, STOCKS), (2, OTHERS)])
def test_tables_of_the_counts_by_horizon(place: int, assets: dict[str, str]) -> None:
    shown = tables(PAGE)[place]
    assert list(shown.index) == list(MODELS)
    assert f"each cell covers {2 * len(assets)} comparisons" in TEXT
    for model, column in product(MODELS, shown):
        loss, horizon = column.lower().split(", ")
        rows = gaps(asset=[*assets.values()], model=MODELS[model], horizon=int(horizon), loss=loss)
        assert len(rows) == 2 * len(assets)
        better, worse = rows["better"].sum(), rows["worse"].sum()
        counts = [f"+{better}"] * bool(better) + [f"-{worse}"] * bool(worse)
        assert shown.loc[model, column] == (" ".join(counts) or "0")


def test_table_of_the_gaps_that_can_be_trusted() -> None:
    shown = tables(PAGE)[3]
    lines = []
    for (model, name), (gap, column) in product(
        MODELS.items(), [("gain", "better"), ("loss", "worse")]
    ):
        found = gaps(model=name, loss="qlike", **{column: True})
        counts = [found[found["horizon"] == horizon]["answer"] == "gap" for horizon in (1, 5, 21)]
        if len(found):
            lines.append([model, gap, *(f"{kept.sum()} of {len(kept)}" for kept in counts)])
    assert shown.reset_index().to_numpy().tolist() == lines

    trusted = gaps(loss="qlike", answer="gap")
    assert trusted["better"].sum() + trusted["worse"].sum() == len(trusted)
    gains = trusted[trusted["better"]]
    assert set(gains["asset"]) == {"US", "Japan", "Pacific"}
    assert "are on the stocks of the US, Japan and Asia-Pacific. In Europe, no gain passes" in TEXT
    rows = gaps(model=MODELS["GJR-GARCH"], loss="qlike")
    kept = (rows["better"] & (rows["answer"] == "gap")).sum()
    assert f"Of the {rows['better'].sum()} gains of GJR-GARCH with QLIKE, {kept} also pass" in TEXT


def test_table_of_the_dates() -> None:
    shown = tables(PAGE)[4]
    assert list(shown.index) == list(ASSETS)
    for asset, line in shown.iterrows():
        rows = gaps(asset=ASSETS[asset], horizon=1)[["first", "last", "forecasts"]]
        ((first, last, count),) = rows.drop_duplicates().to_numpy()
        assert line.tolist() == [first, last, f"{count:,}"]


def test_gains_of_gjr_garch_on_stocks() -> None:
    rows = gaps(asset=[*STOCKS.values()], model=MODELS["GJR-GARCH"])
    wins = rows.groupby(["loss", "horizon"])["better"].sum()
    headline = f"GJR-GARCH beats GARCH(1,1) in {wins['qlike', 1]} of 8 comparisons"
    assert headline in TEXT
    assert f"{headline} on stocks with QLIKE, and in {wins['mse', 1]} of 8 with MSE" in README
    assert (
        f"{wins['qlike', 5]} of 8 comparisons at five sessions, and {wins['qlike', 21]} of 8 at 21"
    ) in TEXT
    assert f"GJR-GARCH wins {wins['mse', 1]} of 8 comparisons one session ahead" in TEXT

    (exception,) = rows[
        (rows["loss"] == "qlike") & (rows["horizon"] == 1) & ~rows["better"]
    ].itertuples()
    assert (exception.asset, exception.estimation) == ("Europe", "rolling")
    assert "The exception is Europe with the last 1,000 returns." in TEXT


def test_no_other_gain_with_qlike() -> None:
    assert not gaps(asset=[*OTHERS.values()], loss="qlike")["better"].any()
    assert not gaps(model=[MODELS["EWMA"], MODELS["Historical"]], loss="qlike")["better"].any()


def test_size_of_the_largest_gain() -> None:
    drawn = [MODELS[name] for name in ("GJR-GARCH", "EGARCH", "APARCH")]
    largest = -gaps(loss="qlike", horizon=1, estimation="rolling", model=drawn)["difference"].min()
    assert f"The largest one in the figure is {largest:.3f}." in TEXT
    # A perfect variance forecast multiplied by exp(x) loses x + exp(-x) - 1.
    x = np.linspace(0, 1, 100_001)
    x = x[np.argmin(np.abs(x + np.exp(-x) - 1 - largest))]
    assert f"if its volatility were always {np.exp(x / 2) - 1:.0%} too high" in TEXT


def test_gains_that_remain_after_the_correction_of_holm() -> None:
    rows = gaps(loss="qlike").sort_values("p_value")
    # The k-th smallest p-value is compared with 5% / (n - k + 1), until the first failure.
    passes = rows["p_value"] * np.arange(len(rows), 0, -1) < 0.05
    kept = rows[passes.cummin() & rows["better"]]
    assert f"for the {len(rows)} QLIKE comparisons, {len(kept)} gains remain" in TEXT
    wins = rows[rows["better"] & (rows["model"] == MODELS["GJR-GARCH"]) & (rows["horizon"] == 1)]
    remain = wins.index.isin(kept.index).sum()
    assert (
        f"After a correction for the {len(rows)} QLIKE comparisons of the benchmark, {remain} of "
        f"the {len(wins)} remain"
    ) in README
    assert set(kept["asset"]) <= set(STOCKS.values())
    assert set(kept["horizon"]) == {1}


def test_gains_of_gjr_garch_by_period() -> None:
    rows = gaps(
        asset=[*STOCKS.values()],
        model=MODELS["GJR-GARCH"],
        loss="qlike",
        horizon=1,
        period=["to 2004", "2005 to 2014", "2015 to 2019", "from 2020"],
    )
    assert f"in {(rows['difference'] < 0).sum()} of {len(rows)} cases" in TEXT


def test_ewma_on_the_yen() -> None:
    rows = gaps(asset="Yen", model=MODELS["EWMA"], loss="qlike", horizon=1).set_index("estimation")
    short, long = rows.loc["rolling"], rows.loc["expanding"]
    assert f"EWMA is ahead by {-short['difference']:.3f} with the last 1,000 returns" in TEXT
    assert f"the p-value is {short['p_value']:.3f}" in TEXT
    assert long["difference"] > 0


def test_japan_and_its_decisive_estimate() -> None:
    rows = gaps(asset="Japan", estimation="rolling", loss="qlike", horizon=1).set_index("model")
    aparch, egarch = rows.loc[MODELS["APARCH"]], rows.loc[MODELS["EGARCH"]]
    assert aparch["better"]
    assert aparch["answer"] == "gap"
    assert egarch["answer"] == "no gap"
    assert not egarch["better"]
    assert "APARCH now beats GARCH(1,1) and EGARCH no longer does" in TEXT


def test_figure_shows_these_results() -> None:
    content = hashlib.sha256(RESULTS.read_bytes()).hexdigest()
    assert content.encode() in (ROOT / "docs/assets/garch-benchmark.png").read_bytes()
