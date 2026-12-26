"""Words and colours of a comparison. They repeat ``Evaluation.compare``, and decide nothing."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import inf, isnan, nan, sqrt
from typing import Literal

import pandas as pd

from volatilitylab.core.errors import ModelError
from volatilitylab.forecasting.accuracy import (
    BLOCK_LENGTH,
    FEWEST_FORECASTS,
    MEMORY_PART,
    MINIMUM_BLOCKS,
    MOST_MEMORY,
    SIGNIFICANCE,
)

Tone = Literal["gain", "loss", ""]

ANSWERS = ("gap", "no gap", "not reliable")
TESTS = ("p_value", "cautious_p_value", "blocks_p_value")
DETAILS = (*TESTS[1:], "memory", "answer")  # columns that only a comparison gives


@dataclass(frozen=True, slots=True)
class Verdict:
    """What a cell says about a gap. Without a tone, it has no colour."""

    text: str
    tone: Tone = ""
    reasons: tuple[str, ...] = ()


ROUNDING = 1e-9
NOT_CHECKED = Verdict("not checked")


def testable(forecasts: float, horizon: float) -> bool:
    """Whether the forecasts cover enough periods for the subsampling test of ``compare``."""
    root = sqrt(forecasts + horizon - 1)
    return root >= MINIMUM_BLOCKS * BLOCK_LENGTH and root >= horizon


def verdicts(results: pd.DataFrame, settings: list[str]) -> list[Verdict | None]:
    """Read the answer of every row, and ``None`` for the references.

    Raises:
        ModelError: ``compare`` cannot give this answer with the other values of the row.
    """
    given = [name for name in DETAILS if name in results and name not in settings]
    if "answer" not in given:  # The other columns can then hold anything.
        gaps = numbers(results, "difference")
        return [None if isnan(gap) else NOT_CHECKED for gap in gaps]
    table = pd.DataFrame(
        {
            name: numbers(results, name)
            for name in ("forecasts", "difference", "p_value", *given)
            if name in results and name != "answer"
        }
    )
    table["horizon"] = (
        pd.to_numeric(results["horizon"], errors="coerce").astype(float)
        if "horizon" in results
        else nan
    )
    losses = results["loss"] if "loss" in results else pd.Series("qlike", results.index)
    found: list[Verdict | None] = []
    rows = zip(results["answer"], losses, table.to_dict("records"), strict=True)
    for position, (answer, loss, values) in enumerate(rows):
        row = {str(name): value for name, value in values.items() if not isnan(value)}
        reference = "difference" not in row
        if pd.isna(answer) or (isinstance(answer, str) and not answer):
            found.append(None if reference else NOT_CHECKED)
            continue
        problem = _problem(answer, str(loss), row)
        if problem:
            place = ", ".join(str(results[name].iloc[position]) for name in [*settings, "model"])
            raise ModelError(
                f'row {position + 1} of the results ({place}) has the answer "{answer}", but '
                f"{problem}. Correct the row, pass values that are not rounded, or remove the "
                'column "answer"'
            )
        found.append(_verdict(answer, row))
    return found


def numbers(results: pd.DataFrame, name: str) -> pd.Series:
    """A column of numbers, where an empty text is a missing value."""
    try:
        return pd.to_numeric(results[name]).astype(float)
    except (TypeError, ValueError) as error:
        raise ModelError(f"{name} must hold numbers in the results") from error


def _verdict(answer: str, row: dict[str, float]) -> Verdict:
    """Put an answer that agrees with its row into words."""
    if answer == "no gap":
        return Verdict("no gap found")
    if answer == "gap":
        lower = row["difference"] < 0
        return Verdict(
            f"gap found: {'lower' if lower else 'higher'} loss", "gain" if lower else "loss"
        )
    if _impossible(row):
        count, horizon = int(row["forecasts"]), int(row["horizon"])
        unit = "period" if horizon == 1 else "periods"
        return Verdict(
            "not tested: too few forecasts",
            reasons=(f"{count:,} forecasts are too few to test a horizon of {horizon} {unit}",),
        )
    reasons = list(_reasons(row))
    if not reasons:
        return Verdict("not reliable: reason not given", reasons=("the results do not say why",))
    full = [text for _, text in reasons]
    if not _complete(row):
        full.append("the results do not give every test, so there can be other reasons")
    return Verdict(f"not reliable: {', '.join(name for name, _ in reasons)}", reasons=tuple(full))


def _reasons(row: dict[str, float]) -> Iterator[tuple[str, str]]:
    """Why inference is not reliable, from the values that the row holds and nothing else.

    With a complete row, the long texts are those of ``Comparison.reasons``.
    """
    count, memory = row.get("forecasts"), row.get("memory")
    if count is not None and count < FEWEST_FORECASTS:
        yield "too few forecasts", f"{count:.0f} forecasts are fewer than {FEWEST_FORECASTS:,}"
    if memory is not None and memory > MOST_MEMORY:
        after = "" if count is None else f" after {max(1, int(count) // MEMORY_PART)} periods"
        yield (
            "the gap lasts",
            f"the gap between the forecasts lasts: its autocorrelation{after} is {memory:.2f}, "
            f"above {MOST_MEMORY}",
        )
    tests = [row[name] < SIGNIFICANCE for name in TESTS if name in row]
    if any(tests) and not all(tests):
        found, verb = sum(tests), "finds" if sum(tests) == 1 else "find"
        yield (
            "tests disagree",
            f"only {found} of {len(tests)} tests {verb} a gap at {SIGNIFICANCE:.0%}",
        )


def _problem(answer: object, loss: str, row: dict[str, float]) -> str | None:
    """Say why ``compare`` cannot give this answer with these values, if this is the case."""
    if not isinstance(answer, str) or answer not in ANSWERS:
        return f"it is not an answer of Evaluation.compare: use {', '.join(ANSWERS)} or nothing"
    if "difference" not in row:
        return "the model is the reference, which is not compared with itself"
    if loss.lower() != "qlike":
        return f"compare only reads QLIKE and the loss is {loss}"
    if not (row.get("forecasts", 1) >= 1 and row.get("forecasts", 1) < inf):
        return f"its forecasts is {row['forecasts']!r}, which is not a number of forecasts"
    if abs(row.get("memory", 0)) > 1 + ROUNDING:
        return f"its memory is {row['memory']!r}, which is not an autocorrelation"
    for name in TESTS:
        if name in row and not 0 <= row[name] <= 1:
            return f"its {name} is {row[name]!r}, which is not a probability"
    if _impossible(row) and (answer != "not reliable" or "blocks_p_value" in row):
        return (
            f"{row['forecasts']:,.0f} forecasts are too few for the three tests at a horizon of "
            f"{row['horizon']:g}"
        )
    if answer == "not reliable":
        known = any(_reasons(row)) or not _complete(row)
        return None if known else "nothing in the row is a reason to doubt it"
    if row.get("forecasts", FEWEST_FORECASTS) < FEWEST_FORECASTS:
        return f"its forecasts is {row['forecasts']:g}, fewer than {FEWEST_FORECASTS:,}"
    if row.get("memory", 0) > MOST_MEMORY:
        return f"its memory is {row['memory']!r}, above {MOST_MEMORY}"
    for name in TESTS:
        if name in row and (row[name] < SIGNIFICANCE) != (answer == "gap"):
            side = "not below" if answer == "gap" else "below"
            return f"its {name} is {row[name]!r}, {side} {SIGNIFICANCE:.0%}"
    if answer == "gap" and row["difference"] == 0:
        return "its difference is 0"
    return None


def _complete(row: dict[str, float]) -> bool:
    """Whether the row holds everything that ``compare`` looks at."""
    return all(name in row for name in ("forecasts", "memory", *TESTS))


def _impossible(row: dict[str, float]) -> bool:
    """Whether the size of the sample proves that the tests could not be made."""
    if "forecasts" not in row or row.get("horizon", 0) < 1:
        return False
    return not testable(row["forecasts"], row["horizon"])
