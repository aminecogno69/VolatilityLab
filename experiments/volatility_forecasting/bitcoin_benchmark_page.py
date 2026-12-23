# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.11,<4", "pandas>=3,<4", "scipy>=1.14,<2"]
# ///
"""Draw the figure of benchmarks/bitcoin and print its tables, from the published results.

uv run experiments/volatility_forecasting/bitcoin_benchmark_page.py
"""

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import scipy.stats
from garch_benchmark_page import BETTER, GRID, QUIET, SURFACE, TEXT, UNCLEAR, WORSE, table

FOLDER = Path(__file__).parents[2] / "benchmarks/bitcoin"
RESULTS, FIGURE = FOLDER / "results.csv", FOLDER / "figure.png"
TITLE = "5-minute prices improve the volatility forecasts of bitcoin, for a few days"

GARCH, HAR = "GARCH(1,1)", "HAR(1,5,22) on 5-minute variance"
MODELS = {
    f"{GARCH} + trees": "GARCH + trees",
    "HAR(1,5,22) on range": "HAR on daily range",
    HAR: "HAR-RV",
    f"{GARCH} + trees on 5-minute variance": "GARCH + trees on 5-minute prices",
    f"{HAR} + trees": "HAR-RV + trees",
}
# What the models of each group read, and their place in the figure.
GROUPS = {
    "Daily returns": (0, [f"{GARCH} + trees"]),
    "Daily high and low": (1.75, ["HAR(1,5,22) on range"]),
    "5-minute prices": (3.5, [HAR, f"{GARCH} + trees on 5-minute variance", f"{HAR} + trees"]),
}
SHORT = {f"{GARCH} + trees on 5-minute variance": "GARCH + trees"}
HORIZONS = {1: "Next day", 5: "Next 5 days", 21: "Next 21 days"}
PERIODS = ("recent", "early")
MEASURES = {"squared return": "Squared returns", "5-minute variance": "5-minute variance"}


def select(results: pd.DataFrame, period: str, measure: str = "squared return") -> pd.DataFrame:
    """Keep QLIKE on all the dates of a period, for models estimated on the last 1,000 returns."""
    return results[
        (results["period"] == period)
        & (results["measure"] == measure)
        & (results["loss"] == "qlike")
        & (results["estimation"] == "rolling")
        & (results["dates"] == "all")
    ].set_index(["model", "horizon"])


def cells(rows: pd.DataFrame, model: str, reference: str) -> list[str]:
    """Gap of a model at each horizon, in bold when it is significant."""
    shown = []
    for horizon in HORIZONS:
        row = rows.loc[(model, horizon)]
        text = f"{row[f'{reference}_difference']:+.3f}"
        shown.append(f"**{text}**" if row[f"{reference}_p_value"] < 0.05 else text)
    return shown


def gap_table(results: pd.DataFrame, period: str) -> str:
    """Gap of every model with GARCH(1,1)."""
    rows = select(results, period)
    lines = [[name, *cells(rows, model, "garch")] for model, name in MODELS.items()]
    return table(["Model", *HORIZONS.values()], lines)


def tree_table(results: pd.DataFrame) -> str:
    """Gap of HAR-RV with trees and HAR-RV without them."""
    lines = []
    for period, name in zip(PERIODS, ("Since September 2020", "Before"), strict=True):
        for measure, title in MEASURES.items():
            rows = select(results, period, measure)
            lines.append([name, title, *cells(rows, f"{HAR} + trees", "har")])
    return table(["Forecasts", "Measured with", *HORIZONS.values()], lines)


def draw(results: pd.DataFrame, path: Path) -> None:
    """Draw one panel per horizon, with the 95% interval of each gap."""
    rows = select(results, "recent").reset_index()
    # The degrees of freedom of the Diebold-Mariano test in volatilitylab.
    degrees = (0.4 * rows["forecasts"] ** (2 / 3)).astype(int)
    degrees = degrees.clip(upper=rows["forecasts"] // (2 * rows["horizon"]))
    gap = rows["garch_difference"]
    width = scipy.stats.t.ppf(0.975, degrees) * gap / rows["garch_statistic"]
    rows = rows.assign(gap=gap, low=gap - width, high=gap + width)
    rows = rows.set_index(["horizon", "model"])

    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"]
    figure, panels = plt.subplots(1, len(HORIZONS), figsize=(8, 5.6), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.195, right=0.97, top=0.79, bottom=0.27, wspace=0.17)
    for (horizon, title), panel in zip(HORIZONS.items(), panels, strict=True):
        panel.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT, pad=8)
        panel.axvline(0, color=QUIET, linewidth=1.1, dashes=(5, 3), zorder=1)
        for group, (top, members) in GROUPS.items():
            for place, model in enumerate(members, start=1):
                row = rows.loc[(horizon, model)]
                y = top + 0.75 * place
                better = BETTER if row["gap"] < 0 else WORSE
                color = better if row["garch_p_value"] < 0.05 else UNCLEAR
                panel.plot(
                    [row["low"], row["high"]], [y, y], color=color, lw=2, solid_capstyle="round"
                )
                panel.plot(row["gap"], y, "o", color=color, ms=8.5, mec=SURFACE, mew=1.5, zorder=3)
                if panel is panels[0]:
                    name = SHORT.get(model, MODELS[model])
                    label(panel, y, name, fontsize=10.5, color=TEXT)
            if panel is panels[0]:
                label(panel, top + 0.05, group, fontsize=9, color=QUIET)
        panel.grid(axis="x", color=GRID, linewidth=0.8)
        panel.set_axisbelow(True)
        panel.tick_params(length=0, labelsize=9, labelcolor=QUIET)
        panel.spines[:].set_visible(False)
        panel.xaxis.set_major_locator(plt.MultipleLocator(0.02))
        panel.xaxis.set_major_formatter(lambda value, _: f"{value:+.2f}" if value else "0")
    panels[0].set_yticks([])
    panels[0].set_ylim(6.2, -0.4)

    figure.text(0.015, 0.945, TITLE, fontsize=14, fontweight="bold", color=TEXT)
    keys = ((BETTER, "Better than GARCH(1,1)"), (UNCLEAR, "No clear difference"))
    figure.legend(
        handles=[
            plt.Line2D([], [], color=color, marker="o", ms=7, lw=2, label=name)
            for color, name in keys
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
        "QLIKE gap with GARCH(1,1) (left of the dashed line is better)",
        fontsize=10,
        color=QUIET,
        x=0.59,
        y=0.185,
    )
    figure.text(
        0.015,
        0.022,
        "Forecasts from September 2020 to November 2026. Nothing is traded: this is not a trading "
        "performance.\n"
        "From November 2015 to September 2020, no model has a clear gain with this score.\n"
        "Lines are 95% intervals. The models are estimated on the last 1,000 returns, and compared "
        "with squared returns.\n"
        "Data: prices of Bitstamp, from Zielak (Kaggle) and ff137 (GitHub). Figure under CC BY-SA "
        "4.0.",
        fontsize=8.5,
        color=QUIET,
        linespacing=1.35,
    )
    # The hash tells which results the figure shows.
    content = hashlib.sha256(RESULTS.read_bytes()).hexdigest()
    figure.savefig(path, dpi=200, facecolor=SURFACE, metadata={"Source": f"results.csv {content}"})


def label(panel: plt.Axes, y: float, text: str, **style: object) -> None:
    """Write a name on the left of a panel."""
    panel.annotate(
        text,
        (0, y),
        xytext=(-8, 0),
        xycoords=("axes fraction", "data"),
        textcoords="offset points",
        ha="right",
        va="center",
        **style,
    )


if __name__ == "__main__":
    scores = pd.read_csv(RESULTS)
    for period in PERIODS:
        print(gap_table(scores, period), end="\n\n")
    print(tree_table(scores))
    draw(scores, FIGURE)
