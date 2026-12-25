# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.11,<4", "pandas>=3,<4", "scipy>=1.14,<2"]
# ///
"""Draw the figure of docs/garch-benchmark.md and print its tables, from the published results.

uv run experiments/volatility_forecasting/garch_benchmark_page.py
"""

import hashlib
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import scipy.stats

RESULTS = Path(__file__).parent / "published/results.csv"
FIGURE = Path(__file__).parents[2] / "docs/assets/garch-benchmark.png"
TITLE = "Only on stocks does a more complex model beat GARCH(1,1)"

MODELS = {
    "GJR-GARCH(1,1,1)": "GJR-GARCH",
    "EGARCH(1,1,1)": "EGARCH",
    "APARCH(1,1,1)": "APARCH",
    "EWMA(0.94)": "EWMA",
    "HistoricalVolatility(21)": "Historical",
}
DRAWN = list(MODELS)[:3]  # the gaps of the other two are too large for the same axis
STOCKS = {
    "US": "US stocks",
    "Europe": "European stocks",
    "Japan": "Japanese stocks",
    "Pacific": "Asia-Pacific stocks",
}
OTHERS = {"Euro": "Euro", "Yen": "Yen"}
ASSETS = STOCKS | OTHERS
PLACES = {"US": 0, "Europe": 1, "Japan": 2, "Pacific": 3, "Euro": 4.5, "Yen": 5.5}
HORIZONS = (1, 5, 21)
BETTER, UNCLEAR, WORSE = "#257de0", "#8a8a8a", "#ec4647"
TEXT, QUIET, GRID, SURFACE = "#1f1f1f", "#5f5f5f", "#e4e4e4", "#ffffff"


def one_ahead(gaps: pd.DataFrame) -> pd.DataFrame:
    """Keep the main comparison: QLIKE, one session ahead, on the last 1,000 returns."""
    return gaps.query("loss == 'qlike' and horizon == 1 and estimation == 'rolling'")


def table(head: list[str], rows: list[list[str]]) -> str:
    """Write a Markdown table with aligned columns."""
    widths = [max(map(len, column)) for column in zip(head, *rows, strict=True)]
    lines = [head, ["-" * width for width in widths], *rows]
    cells = [
        [cell.ljust(width) for cell, width in zip(line, widths, strict=True)] for line in lines
    ]
    return "\n".join(f"| {' | '.join(line)} |" for line in cells)


def gap_table(gaps: pd.DataFrame) -> str:
    """One row per asset and one column per model, in bold when the gap is significant."""
    rows = one_ahead(gaps).set_index(["asset", "model"])

    def cell(asset: str, model: str) -> str:
        row = rows.loc[(asset, model)]
        text = f"{row['difference']:+.3f}"
        return f"**{text}**" if row["p_value"] < 0.05 else text

    return table(
        ["Asset", *MODELS.values()],
        [[ASSETS[asset], *(cell(asset, model) for model in MODELS)] for asset in ASSETS],
    )


def count_table(gaps: pd.DataFrame, assets: dict[str, str]) -> str:
    """Count the significant gaps of each model, by score and by horizon."""
    clear = gaps[gaps["asset"].isin(assets) & (gaps["p_value"] < 0.05)]
    columns = [(loss, horizon) for loss in ("qlike", "mse") for horizon in HORIZONS]
    rows = []
    for model, name in MODELS.items():
        row = [name]
        for loss, horizon in columns:
            found = clear[
                (clear["model"] == model) & (clear["loss"] == loss) & (clear["horizon"] == horizon)
            ]["difference"]
            better, worse = (found < 0).sum(), (found > 0).sum()
            row.append(f"{better:+d} {-worse:+d}".replace("+0", "").strip() or "0")
        rows.append(row)
    return table(["Model", *(f"{loss.upper()}, {horizon}" for loss, horizon in columns)], rows)


def trust_table(gaps: pd.DataFrame) -> str:
    """Count the gaps that the three tests keep, among those of the usual test, with QLIKE.

    A model that has gains and losses gets two rows.
    """
    clear = gaps[(gaps["loss"] == "qlike") & (gaps["p_value"] < 0.05)]
    rows = []
    for (model, name), gap in product(MODELS.items(), ("gain", "loss")):
        found = clear[(clear["model"] == model) & ((clear["difference"] < 0) == (gap == "gain"))]
        kept = found["answer"] == "gap"
        counts = [kept[found["horizon"] == horizon] for horizon in HORIZONS]
        if len(found):
            rows.append([name, gap, *(f"{count.sum()} of {len(count)}" for count in counts)])
    return table(["Model", "Gap", "1 session", "5 sessions", "21 sessions"], rows)


def date_table(gaps: pd.DataFrame) -> str:
    """Dates and number of the forecasts of each asset."""
    rows = one_ahead(gaps).drop_duplicates("asset").set_index("asset")
    return table(
        ["Asset", "First forecast", "Last forecast", "Forecasts"],
        [
            [
                ASSETS[asset],
                *rows.loc[asset, ["first", "last"]],
                f"{rows.loc[asset, 'forecasts']:,}",
            ]
            for asset in ASSETS
        ],
    )


def draw(gaps: pd.DataFrame, path: Path) -> None:
    """Draw one panel per model, with the 95% interval of each gap."""
    rows = one_ahead(gaps)
    # The degrees of freedom of the Diebold-Mariano test in volatilitylab, one session ahead.
    degrees = (0.4 * rows["forecasts"] ** (2 / 3)).astype(int)
    width = scipy.stats.t.ppf(0.975, degrees) * rows["difference"] / rows["statistic"]
    rows = rows.assign(low=rows["difference"] - width, high=rows["difference"] + width)

    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"]
    figure, panels = plt.subplots(1, len(DRAWN), figsize=(8, 5.2), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.195, right=0.965, top=0.79, bottom=0.25, wspace=0.08)
    drawn = set()
    for panel, model in zip(panels, DRAWN, strict=True):
        panel.set_title(
            MODELS[model], loc="left", fontsize=11, fontweight="bold", color=TEXT, pad=8
        )
        panel.axvline(0, color=QUIET, linewidth=1.1, dashes=(5, 3), zorder=1)
        for row in rows[rows["model"] == model].itertuples():
            better = BETTER if row.difference < 0 else WORSE
            color = better if row.p_value < 0.05 else UNCLEAR
            drawn.add(color)
            place = PLACES[row.asset]
            panel.plot(
                [row.low, row.high], [place, place], color=color, lw=2, solid_capstyle="round"
            )
            panel.plot(
                row.difference, place, "o", color=color, ms=8.5, mec=SURFACE, mew=1.5, zorder=3
            )
        panel.grid(axis="x", color=GRID, linewidth=0.8)
        panel.set_axisbelow(True)
        panel.tick_params(length=0, labelsize=9.5, labelcolor=QUIET)
        panel.spines[:].set_visible(False)
        panel.xaxis.set_major_locator(plt.MultipleLocator(0.04))
        panel.xaxis.set_major_formatter(lambda value, _: f"{value:+.2f}" if value else "0")
    panels[0].set_yticks([PLACES[asset] for asset in ASSETS], list(ASSETS.values()))
    panels[0].tick_params(axis="y", labelsize=10.5, labelcolor=TEXT, pad=8)
    panels[0].set_ylim(max(PLACES.values()) + 0.6, -0.6)

    figure.text(0.015, 0.945, TITLE, fontsize=14, fontweight="bold", color=TEXT)
    keys = [(BETTER, "Better"), (UNCLEAR, "No clear difference"), (WORSE, "Worse")]
    keys = [(color, label) for color, label in keys if color in drawn]
    figure.legend(
        handles=[
            plt.Line2D([], [], color=color, marker="o", ms=7, lw=2, label=label)
            for color, label in keys
        ],
        loc="upper left",
        bbox_to_anchor=(0.008, 0.925),
        ncols=len(keys),
        frameon=False,
        fontsize=10,
        labelcolor=TEXT,
        columnspacing=1.6,
        handlelength=1.8,
    )
    figure.supxlabel(
        "QLIKE gap with GARCH(1,1), one session ahead (left of the dashed line is better)",
        fontsize=10,
        color=QUIET,
        x=0.59,
        y=0.16,
    )
    years = f"{rows['first'].min()[:4]} to {rows['last'].max()[:4]}"
    figure.text(
        0.015,
        0.022,
        f"Lines are 95% intervals. Forecasts from {years}, with models estimated on the last 1,000 "
        "returns, compared with\nsquared returns. Nothing is traded: this is not a trading "
        "performance.\nSources: data library of Kenneth R. French, European Central Bank.",
        fontsize=8.5,
        color=QUIET,
        linespacing=1.35,
    )
    # The hash tells which results the figure shows.
    content = hashlib.sha256(RESULTS.read_bytes()).hexdigest()
    figure.savefig(path, dpi=200, facecolor=SURFACE, metadata={"Source": f"results.csv {content}"})


if __name__ == "__main__":
    results = pd.read_csv(RESULTS)
    against_garch = results[(results["period"] == "all") & results["model"].isin(MODELS)]
    print(gap_table(against_garch), end="\n\n")
    print(count_table(against_garch, STOCKS), end="\n\n")
    print(count_table(against_garch, OTHERS), end="\n\n")
    print(trust_table(against_garch), end="\n\n")
    print(date_table(against_garch))
    draw(against_garch, FIGURE)
