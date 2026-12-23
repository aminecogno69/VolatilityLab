"""What changed between two runs of the GARCH benchmark?

    uv run experiments/volatility_forecasting/benchmark_changes.py garch-benchmark/results.csv

It compares a ``results.csv`` with the published one, or with a second file, and prints a report:
the rows that only one of them has, the largest changes of the scores, and every conclusion that is
no longer the same at the 5% level. It reads two files and writes nothing.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PUBLISHED = Path(__file__).parent / "published/results.csv"
KEYS = ["asset", "estimation", "measure", "horizon", "period", "loss", "model"]
NEEDED = [*KEYS, "first", "last", "forecasts", "score", "difference", "p_value"]
SIGNIFICANCE = 0.05
SMALL = 1e-6  # Another computer can move a score by less than this without any reason to look.


def read(path: Path) -> pd.DataFrame:
    """Read the results of a run, one row per comparison and model."""
    table = pd.read_csv(path)
    missing = [name for name in NEEDED if name not in table]
    if missing:
        raise SystemExit(
            f"{path} has no column {missing[0]!r}, so it does not come from the benchmark"
        )
    if table.duplicated(KEYS).any():
        raise SystemExit(f"{path} has the same comparison twice")
    return table.set_index(KEYS)


def conclusion(table: pd.DataFrame) -> pd.Series:
    """What the usual test says of each model against the reference."""
    clear = table["p_value"] < SIGNIFICANCE
    words = np.where(clear, np.where(table["difference"] < 0, "better", "worse"), "unclear")
    return pd.Series(words, table.index).where(table["p_value"].notna(), "reference")


def shown(p_value: float) -> str:
    """A probability as text, and never as zero."""
    return "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"


def markdown(head: list[str], rows: list[list[str]]) -> str:
    """Write a Markdown table."""
    widths = [max(map(len, column)) for column in zip(head, *rows, strict=True)]
    lines = [head, ["-" * width for width in widths], *rows]
    return "\n".join(
        f"| {' | '.join(cell.ljust(width) for cell, width in zip(line, widths, strict=True))} |"
        for line in lines
    )


def changes(old: pd.DataFrame, new: pd.DataFrame) -> str:
    """Describe every difference that matters between two runs."""
    both = old.index.intersection(new.index, sort=False)
    lines = [
        "# What changed",
        f"{len(both):,} rows are in both runs, {len(old) - len(both):,} only in the old one and "
        f"{len(new) - len(both):,} only in the new one.",
    ]
    for name, table in (("old", old), ("new", new)):
        alone = table.index.difference(both)
        if len(alone):
            pairs = ["asset", "model"]
            every = table.groupby(pairs).size()
            listed = []
            for pair, count in (
                alone.to_frame(index=False).groupby(pairs, sort=False).size().items()
            ):
                part = "" if count == every[pair] else f" ({count} of {every[pair]} rows)"
                listed.append(f"{pair[1]} on {pair[0]}{part}")
            lines.append(f"Only in the {name} run: {', '.join(listed)}.")
    if both.empty:
        return "\n\n".join(lines)
    before, after = old.loc[both], new.loc[both]

    dates = (before[["first", "last", "forecasts"]] != after[["first", "last", "forecasts"]]).any(
        axis=1
    )
    moved = dates.groupby("asset").any()
    if moved.any():
        names = ", ".join(moved.index[moved])
        lines.append(
            f"**The dates or the number of forecasts are not the same for {names}.** The source "
            "has updated its file, so a change there does not only come from the code."
        )
    else:
        lines.append("Both runs have the same dates and the same number of forecasts.")

    # The MSE of a variance is tiny, so its change is a share of the old score.
    gap = after["score"] - before["score"]
    mse = both.get_level_values("loss") == "mse"
    gap = gap.where(~mse, 100 * gap / before["score"])
    rows = []
    for (loss, model), values in gap.groupby(["loss", "model"], sort=False):
        largest = values.abs().idxmax()
        unit = "%" if loss == "mse" else ""
        rows.append(
            [
                model,
                loss.upper(),
                f"{(values.abs() > SMALL).mean():.0%}",
                f"{values.median():+.5f}{unit}",
                f"{values[largest]:+.5f}{unit}",
                f"{largest[0]}, {largest[1]}, {largest[3]} ahead, {largest[4]}",
            ]
        )
    head = ["Model", "Score", "Changed", "Median change", "Largest change", "Where"]
    lines += ["## Scores", "A negative change is a better score.", markdown(head, rows)]

    was, now = conclusion(before), conclusion(after)
    flips = both[(was != now).to_numpy()]
    whole = [key for key in flips if key[4] == "all"]
    lines += [
        "## Conclusions of the usual test, at 5%",
        f"{len(flips)} of {(was != 'reference').sum():,} comparisons have another conclusion, "
        f"{len(whole)} of them on the whole period.",
    ]
    if whole:
        rows = [
            [
                f"{key[6]} on {key[0]}, {key[1]}, {key[3]} ahead, {key[5].upper()}",
                f"{was[key]} ({shown(before.loc[key, 'p_value'])})",
                f"{now[key]} ({shown(after.loc[key, 'p_value'])})",
            ]
            for key in whole
        ]
        lines.append(markdown(["Whole period", "Old", "New"], rows))
    if "answer" in new:
        asked = new[new["answer"].notna() & (new.index.get_level_values("period") == "all")]
        usual = conclusion(asked).isin(["better", "worse"])
        kept = (asked["answer"] == "gap") & usual
        lines += [
            "## Three tests",
            f"On the whole period with QLIKE, the usual test finds {usual.sum()} gaps in the new "
            f"run. The three tests and their criteria keep {kept.sum()} of them.",
        ]
    return "\n\n".join(lines)


def main() -> None:
    """Read two runs and print what changed."""
    parser = argparse.ArgumentParser(description="Compare two runs of the GARCH benchmark.")
    parser.add_argument("new", type=Path, help="results.csv of the new run")
    parser.add_argument("old", type=Path, nargs="?", default=PUBLISHED, help="published by default")
    options = parser.parse_args()
    print(changes(read(options.old), read(options.new)))


if __name__ == "__main__":
    main()
