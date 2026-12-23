# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.11,<4", "pandas>=3,<4", "scipy>=1.14,<2"]
# ///
"""Draw the figures of benchmarks/bitcoin and print its tables, from the published results.

uv run experiments/volatility_forecasting/bitcoin_benchmark_page.py
"""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import scipy.stats
from garch_benchmark_page import BETTER, GRID, QUIET, SURFACE, TEXT, UNCLEAR, WORSE, table

FOLDER = Path(__file__).parents[2] / "benchmarks/bitcoin"
RESULTS = FOLDER / "results.csv"

GARCH, HAR = "GARCH(1,1)", "HAR(1,5,22) on 5-minute variance"
MODELS = {
    f"{GARCH} + trees": "GARCH + trees",
    "HAR(1,5,22) on range": "HAR on daily range",
    HAR: "HAR-RV",
    f"{GARCH} + trees on 5-minute variance": "GARCH + trees on 5-minute prices",
    f"{HAR} + trees": "HAR-RV + trees",
}
HORIZONS = {1: "Next day", 5: "Next 5 days", 21: "Next 21 days"}
PERIODS = {"recent": "Since September 2020", "early": "Before"}
NEAR = "5-minute variance"

# The rows of a table: this comparison, or another one that changes some of its choices.
MAIN = {
    "variant": "main",
    "estimation": "rolling",
    "measure": "squared return",
    "loss": "qlike",
    "dates": "all",
}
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


def select(results: pd.DataFrame, **choices: str) -> pd.DataFrame:
    """Rows of the main comparison, or of another one, by model and horizon."""
    for column, value in (MAIN | choices).items():
        results = results[results[column] == value]
    return results.set_index(["model", "horizon"])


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
    rows = select(results, period=period)
    lines = [[name, *cells(rows, model, "garch")] for model, name in MODELS.items()]
    return table(["Model", *HORIZONS.values()], lines)


def tree_table(results: pd.DataFrame) -> str:
    """Gap of HAR-RV with trees and HAR-RV without them."""
    lines = []
    for period, name in PERIODS.items():
        for measure, title in {"squared return": "Squared returns", NEAR: NEAR}.items():
            rows = select(results, period=period, measure=measure)
            lines.append([name, title, *cells(rows, f"{HAR} + trees", "har")])
    return table(["Forecasts", "Measured with", *HORIZONS.values()], lines)


def choices(period: str) -> dict[str, dict[str, str]]:
    """Every choice that was tested on a period."""
    return CHOICES | (OUTAGE if period == "early" else {})


def choice_table(results: pd.DataFrame, period: str) -> str:
    """Gap of HAR-RV with GARCH(1,1) after a change of each choice."""
    lines = []
    for name, changes in choices(period).items():
        model = changes.get("model", HAR)
        rows = select(results, **{"period": period, "model": model} | changes)
        lines.append([name, *cells(rows, model, "garch")])
    return table(["Choice", *HORIZONS.values()], lines)


def draw_gap(panel: plt.Axes, y: float, row: pd.Series) -> list[float]:
    """Draw a gap with GARCH(1,1) and its 95% interval, and return these three numbers."""
    gap = row["garch_difference"]
    # The interval of the Diebold-Mariano test, with one degree of freedom per cosine.
    width = scipy.stats.t.ppf(0.975, row["cosines"]) * gap / row["garch_statistic"]
    color = UNCLEAR
    if row["garch_p_value"] < 0.05:
        color = BETTER if gap < 0 else WORSE
    panel.plot([gap - width, gap + width], [y, y], color=color, lw=2, solid_capstyle="round")
    panel.plot(gap, y, "o", color=color, ms=8.5, mec=SURFACE, mew=1.5, zorder=3)
    return [round(value, 6) for value in (gap, gap - width, gap + width)]


def new_figure(rows: int, size: tuple[float, float], **places: float) -> tuple[plt.Figure, list]:
    """Create one panel per horizon and row, with a line at zero."""
    plt.rcParams["font.sans-serif"] = ["Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"]
    figure, panels = plt.subplots(
        rows, len(HORIZONS), figsize=size, sharex="row", sharey="row", squeeze=False
    )
    figure.subplots_adjust(**places)
    for panel in panels.flat:
        panel.axvline(0, color=QUIET, linewidth=1.1, dashes=(5, 3), zorder=1)
        panel.grid(axis="x", color=GRID, linewidth=0.8)
        panel.set_axisbelow(True)
        panel.tick_params(length=0, labelsize=9, labelcolor=QUIET)
        panel.spines[:].set_visible(False)
        panel.xaxis.set_major_formatter(lambda value, _: f"{value:+.2f}" if value else "0")
    for panel, title in zip(panels[0], HORIZONS.values(), strict=True):
        panel.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT, pad=8)
    for panel in panels[:, 0]:
        panel.set_yticks([])
    return figure, list(panels)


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


def finish(figure: plt.Figure, title: str, note: str, name: str, drawn: dict[str, list]) -> None:
    """Add the title, the legend and the note, then save the figure with the numbers it shows."""
    height = figure.get_figheight()
    figure.text(0.015, 1 - 0.31 / height, title, fontsize=14, fontweight="bold", color=TEXT)
    keys = ((BETTER, f"Better than {GARCH}"), (UNCLEAR, "No clear difference"))
    figure.legend(
        handles=[
            plt.Line2D([], [], color=color, marker="o", ms=7, lw=2, label=words)
            for color, words in keys
        ],
        loc="upper left",
        bbox_to_anchor=(0.008, 1 - 0.42 / height),
        ncols=len(keys),
        frameon=False,
        fontsize=10,
        labelcolor=TEXT,
        columnspacing=1.6,
        handlelength=1.8,
    )
    figure.text(0.015, 0.12 / height, note, fontsize=8.5, color=QUIET, linespacing=1.35)
    # The hash tells which results the figure shows.
    source = f"results.csv {hashlib.sha256(RESULTS.read_bytes()).hexdigest()}"
    metadata = {"Source": source, "Description": json.dumps(drawn)}
    figure.savefig(FOLDER / name, dpi=200, facecolor=SURFACE, metadata=metadata)


def draw_models(results: pd.DataFrame) -> None:
    """Draw the gap of every model since September 2020."""
    # What the models of each group read, and their place.
    groups = {
        "Daily returns": (0, {f"{GARCH} + trees": "GARCH + trees"}),
        "Daily high and low": (1.75, {"HAR(1,5,22) on range": "HAR on daily range"}),
        "5-minute prices": (
            3.5,
            {
                HAR: "HAR-RV",
                f"{GARCH} + trees on 5-minute variance": "GARCH + trees",
                f"{HAR} + trees": "HAR-RV + trees",
            },
        ),
    }
    places = {"left": 0.195, "right": 0.97, "top": 0.797, "bottom": 0.29, "wspace": 0.17}
    figure, (panels,) = new_figure(1, (8, 5.8), **places)
    rows, drawn = select(results, period="recent"), {}
    for group, (top, members) in groups.items():
        label(panels[0], top + 0.05, group, fontsize=9, color=QUIET)
        for place, (model, name) in enumerate(members.items(), start=1):
            y = top + 0.75 * place
            label(panels[0], y, name, fontsize=10.5, color=TEXT)
            for horizon, panel in zip(HORIZONS, panels, strict=True):
                drawn[f"{model}, {horizon}"] = draw_gap(panel, y, rows.loc[(model, horizon)])
    panels[0].set_ylim(6.2, -0.4)
    panels[0].xaxis.set_major_locator(plt.MultipleLocator(0.02))
    figure.supxlabel(
        f"QLIKE gap with {GARCH} (left of the dashed line is better)",
        fontsize=10,
        color=QUIET,
        x=0.59,
        y=0.207,
    )
    note = (
        "Forecasts from September 2020 to November 2026. Nothing is traded: this is not a trading "
        "performance.\n"
        "From November 2015 to September 2020, no model has a clear gain with this score. None has "
        "one either\n"
        "over both periods together.\n"
        "Lines are 95% intervals. The models are estimated on the last 1,000 returns, and compared "
        "with squared returns.\n"
        "Data: prices of Bitstamp, from Zielak (Kaggle) and ff137 (GitHub). Figure under CC BY-SA "
        "4.0."
    )
    title = "Bitcoin since September 2020: 5-minute prices improve short-term forecasts"
    finish(figure, title, note, "figure.png", drawn)


def draw_choices(results: pd.DataFrame) -> None:
    """Draw the gap of HAR-RV after a change of each choice, for both periods."""
    lines = {period: choices(period) for period in PERIODS}
    places = {"left": 0.335, "right": 0.97, "top": 0.85, "bottom": 0.175, "wspace": 0.17}
    figure, panels = new_figure(2, (8, 7.6), **places, hspace=0.3)
    drawn = {}
    for (period, title), row in zip(PERIODS.items(), panels, strict=True):
        label(row[0], -1, title, fontsize=10.5, fontweight="bold", color=TEXT)
        for y, (name, changes) in enumerate(lines[period].items()):
            label(row[0], y, name, fontsize=10, color=TEXT)
            model = changes.get("model", HAR)
            rows = select(results, **{"period": period, "model": model} | changes)
            for horizon, panel in zip(HORIZONS, row, strict=True):
                numbers = draw_gap(panel, y, rows.loc[(model, horizon)])
                drawn[f"{period}, {name}, {horizon}"] = numbers
        row[0].set_ylim(len(lines[period]) - 0.4, -1.4)
    panels[0][0].xaxis.set_major_locator(plt.MultipleLocator(0.04))
    panels[1][0].xaxis.set_major_locator(plt.MultipleLocator(0.1))
    figure.supxlabel(
        f"QLIKE gap of HAR-RV with {GARCH} (left of the dashed line is better)",
        fontsize=10,
        color=QUIET,
        x=0.635,
        y=0.118,
    )
    note = (
        "Each line changes one choice of the main comparison: squared returns, lags of 1, 5 and 22 "
        "days, models\n"
        "estimated on the last 1,000 returns. Lines are 95% intervals. The two rows have different "
        "scales.\n"
        "Bitstamp was closed from 5 to 9 January 2015: this is the outage.\n"
        "Data: prices of Bitstamp, from Zielak (Kaggle) and ff137 (GitHub). Figure under CC BY-SA "
        "4.0."
    )
    title = "Since September 2020, HAR-RV leads at 1 and 5 days whatever the choice"
    finish(figure, title, note, "choices.png", drawn)


if __name__ == "__main__":
    scores = pd.read_csv(RESULTS)
    for shown in (*PERIODS, "both"):
        print(gap_table(scores, shown), end="\n\n")
    print(tree_table(scores), end="\n\n")
    for shown in PERIODS:
        print(choice_table(scores, shown), end="\n\n")
    draw_models(scores)
    draw_choices(scores)
