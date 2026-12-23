"""Compare every table of a bitcoin benchmark report with the scores behind it."""

import re

import pandas as pd

MAIN = {
    "variant": "main",
    "estimation": "rolling",
    "measure": "squared return",
    "loss": "qlike",
    "dates": "all",
}
QLIKE, NEAR = "QLIKE with squared returns", "QLIKE with the 5-minute variance"
GARCH, HAR = "against GARCH(1,1)", "against HAR-RV"
LAGS, FACTORS = "Lags of 1, 7 and 30 days", "Other factors for the 5-minute variance"
OUTAGE, OTHERS = "The outage", "Other tests"
WITHOUT = {"without outage": True}
# Subsection and title of each table, then the rows that it shows and their reference.
TABLES = {
    ("", f"{QLIKE}, {GARCH}"): ({}, "garch"),
    ("", f"{QLIKE}, {HAR}"): ({}, "har"),
    ("", f"{NEAR}, {GARCH}"): ({"measure": "5-minute variance"}, "garch"),
    ("", f"{NEAR}, {HAR}"): ({"measure": "5-minute variance"}, "har"),
    ("", f"MSE with squared returns, {GARCH}"): ({"loss": "mse"}, "garch"),
    ("", f"{QLIKE}, {GARCH}, one day ahead, by year"): ({"dates": "year"}, "garch"),
    ("", f"{QLIKE}, {GARCH}, when the models use every past return"): (
        {"estimation": "expanding"},
        "garch",
    ),
    (LAGS, f"{QLIKE}, {GARCH}"): ({"variant": "lags"}, "garch"),
    (LAGS, f"{QLIKE}, against the same model with the usual lags"): (
        {"variant": "lags"},
        "usual_lags",
    ),
    (FACTORS, f"{NEAR}, {GARCH}, with one factor for every date"): (
        {"variant": "one factor", "measure": "5-minute variance"},
        "garch",
    ),
    (FACTORS, f"{NEAR}, {GARCH}, without any factor"): (
        {"variant": "no factor", "measure": "5-minute variance"},
        "garch",
    ),
    (OUTAGE, f"{QLIKE}, {GARCH}, without these days"): (WITHOUT, "garch"),
    (OUTAGE, f"MSE with squared returns, {GARCH}, without these days"): (
        WITHOUT | {"loss": "mse"},
        "garch",
    ),
    (OUTAGE, f"{QLIKE}, {GARCH}, after the outage"): ({"variant": "after outage"}, "garch"),
    (OUTAGE, f"MSE with squared returns, {GARCH}, after the outage"): (
        {"variant": "after outage", "loss": "mse"},
        "garch",
    ),
}
PERIODS = {
    "Prices since 2018": "recent",
    "Prices from March 2013 to September 2020": "early",
    "Both periods together": "both",
}
# Titles of the tables that show every forecast.
WHOLE = [
    f"{QLIKE}, {GARCH}",
    f"{NEAR}, {GARCH}",
    f"MSE with squared returns, {GARCH}",
    f"{QLIKE}, {GARCH}, when the models use every past return",
]


def split(report: str) -> dict[tuple[str, str], str]:
    """Text of each subsection of each period."""
    parts = {}
    for chapter in re.split(r"\n## ", report)[1:]:
        title, _, body = chapter.partition("\n")
        if title in PERIODS:
            first, *others = re.split(r"\n### ", body)
            parts[PERIODS[title], ""] = first
            for other in others:
                name, _, text = other.partition("\n")
                parts[PERIODS[title], name] = text
    return parts


def cells(text: str) -> dict[str, dict[tuple[str, str], str]]:
    """Cells of each table of a subsection, by title, model and column."""
    found = {}
    for title, block in re.findall(r"([^\n]+):\n\n((?:\|[^\n]+\n?)+)", text):
        head, _, *lines = (
            [cell.strip() for cell in line.split("|")[1:-1]] for line in block.splitlines()
        )
        found[title] = {
            (line[0], column): cell
            for line in lines
            for column, cell in zip(head[1:], line[1:], strict=True)
        }
    return found


def select(results: pd.DataFrame, period: str, choices: dict[str, object]) -> pd.DataFrame:
    """Rows of a table."""
    wanted = MAIN | choices
    if wanted.pop("without outage", False):
        period = f"{period} without outage"
    rows = results[results["period"] == period]
    if wanted["dates"] == "year":
        del wanted["dates"]
        rows = rows[(rows["dates"] != "all") & (rows["horizon"] == 1)]
        rows = rows.assign(column=rows["dates"])
    else:
        rows = rows.assign(
            column=[f"{days} day{'s' if days > 1 else ''}" for days in rows["horizon"]]
        )
    for column, value in wanted.items():
        rows = rows[rows[column] == value]
    return rows


def expected(rows: pd.DataFrame, reference: str) -> dict[tuple[str, str], str]:
    """Cells that a table must have."""
    table = {}
    for _, group in rows.groupby("column"):
        gaps = group[f"{reference}_difference"]
        alone = group.loc[gaps.isna(), "score"]
        for (_, row), gap in zip(group.iterrows(), gaps, strict=True):
            relative = row["loss"] == "mse"
            if pd.isna(gap):
                if reference == "usual_lags":
                    continue
                text = f"{row['score']:.3e}" if relative else f"{row['score']:.4f}"
            else:
                text = f"{gap / alone.item():+.1%}" if relative else f"{gap:+.4f}"
                chance = row[f"{reference}_p_value"]
                text += " (p < 0.001)" if chance < 0.001 else f" (p = {chance:.3f})"
            table[row["model"], row["column"]] = f"**{text}**" if row["confidence"] >= 0.1 else text
    return table


def other_tests(results: pd.DataFrame, period: str) -> dict[tuple[str, str], str]:
    """Cells of the table that compares three tests."""
    table = {}
    rows = pd.concat([select(results, period, {"loss": loss}) for loss in ("qlike", "mse")])
    for row in rows[rows["garch_p_value"].notna()].itertuples():
        answers = ["unclear", row.garch_bartlett, row.garch_subsampling]
        if row.garch_p_value < 0.05:
            answers[0] = "better" if row.garch_difference < 0 else "worse"
        if {"better", "worse"} & set(answers):
            name = f"{row.loss.upper()}, {row.column}: {row.model}"
            for test, answer in zip(("Cosines", "Bartlett", "Subsampling"), answers, strict=True):
                table[name, test] = answer if isinstance(answer, str) else "not used"
    return table


def check(report: str, results: pd.DataFrame) -> int:
    """Check every table of a report, and count the cells."""
    parts, count = split(report), 0
    assert {period for period, _ in parts} == set(PERIODS.values())
    for (period, name), text in parts.items():
        found = cells(text)
        if name == OTHERS:
            wanted = other_tests(results, period)
            assert list(found.values()) == ([wanted] if wanted else [])
            count += len(wanted)
            continue
        titles = [title for section, title in TABLES if section == name]
        if period == "both":
            titles = WHOLE
        assert list(found) == titles
        for title in titles:
            choices, reference = TABLES[name, title]
            wanted = expected(select(results, period, choices), reference)
            assert found[title] == wanted, (period, name, title)
            count += len(wanted)
    return count
