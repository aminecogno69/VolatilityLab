"""Does the multi-asset study see a false gain when all its models make the same errors?

    uv run experiments/volatility_forecasting/intraday_common_errors.py

The criterion ``LASTING`` of the protocol reads the ratio of two forecasts. An error that both
models share disappears from this ratio. When one model is also always a little lower than the
other one, it wins for months, then loses for months. This script invents such markets and runs the
whole procedure of the study on them, like intraday_false_alarms.py: with the three criteria of the
second version of the protocol, then with the comparison at the same level. The intraday model beats
GARCH(1,1) and is exactly as good as the daily HAR, so every gain is false.
intraday_rehearsal.md gives the results. It takes about 10 minutes on four cores and downloads
nothing.
"""

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import intraday_false_alarms as simulation
import numpy as np
import pandas as pd
import scipy.optimize
from intraday_study import CLASSES, HORIZONS, INTRADAY, LASTING, markdown

OWN, WORSE = 0.1, 0.35  # deviations of the errors of each model alone, and of those of GARCH(1,1)


def excess(mean: float, variance: float) -> float:
    """Expected QLIKE of a forecaster above the best one, for normal errors."""
    return float(mean + np.exp(variance / 2 - mean) - 1)


def tie(ratio: float, common: float) -> tuple[float, float]:
    """Mean errors of two equally good models, when the first forecast is ``ratio`` times lower."""
    variance, step = common**2 + OWN**2, float(np.log(ratio))
    second = scipy.optimize.brentq(
        lambda mean: excess(mean, variance) - excess(mean + step, variance),
        variance / 2,
        variance / 2 + 1,
    )
    return second + step, second


def case(ratio: float, common: float, halving: str) -> simulation.Case:
    """The intraday model ties with the daily HAR, and every model shares an error."""
    low, high = tie(ratio, common)
    errors = ((low, OWN), ((common**2 + WORSE**2) / 2, WORSE), (high, OWN))
    return simulation.Case(errors, equal=(1,), common=common, common_halving=halving)


# Ratio of the two forecasts, deviation of the shared error, days until it halves, correlation.
LINES = [
    (0.90, 0.30, "277 days", 0.0),
    (0.90, 0.30, "277 days", 0.5),
    (0.90, 0.30, "277 days", 0.9),
    (0.90, 0.15, "277 days", 0.5),
    (0.95, 0.15, "277 days", 0.5),
    (0.90, 0.30, "69 days", 0.5),
    (0.90, 0.30, "23 days", 0.5),
    (1.00, 0.30, "277 days", 0.5),
]
NAMES = {line: f"Shared errors, {line[:3]}" for line in LINES}
SETTINGS: list[simulation.Setting] = [(NAMES[line], line[3], False) for line in LINES]
# The simulation reads its situations by name, and draws from their position in this list.
simulation.CASES |= {NAMES[line]: case(*line[:3]) for line in LINES}
simulation.SETTINGS += SETTINGS


def summary(line: tuple[float, float, str, float], rows: pd.DataFrame) -> dict[str, str]:
    """One line of the table."""
    ratio, common, halving, correlation = line
    cells = [f"{name}, {horizon}" for name in CLASSES for horizon in HORIZONS]
    memory = rows[[f"memory|{cell}" for cell in cells]].to_numpy()
    found = simulation.criteria(rows)
    return {
        "Intraday forecast": "the same level" if ratio == 1 else f"{1 - ratio:.0%} lower",
        "Shared error": f"{common:.2f}, halves in {halving}",
        "Correlation": f"{correlation}",
        "Main test alone": simulation.steps(rows)["Main test"].split(",")[0],
        "False gain in any cell, three criteria": found["Gain, three criteria"],
        "False gain in any cell, four criteria": found["Gain, four criteria"],
        "Seen by `LASTING`": f"{(memory > LASTING).mean():.0%}",
    }


def main(arguments: Sequence[str] | None = None) -> None:
    """Simulate every line, and print the table."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--markets", type=int, default=500)
    parser.add_argument("--jobs", type=int)
    options = parser.parse_args(arguments)
    seeds, table = range(options.markets // simulation.BATCH), []
    with ProcessPoolExecutor(options.jobs) as pool:
        for line, setting in zip(LINES, SETTINGS, strict=True):
            found = pool.map(simulation.batch, [setting] * len(seeds), seeds)
            rows = pd.DataFrame([row for one in found for row in one])
            table.append(summary(line, rows))
            print(table[-1], flush=True)
    print(f"\n{INTRADAY}, {options.markets} markets for each line\n")
    print(markdown(pd.DataFrame(table)))


if __name__ == "__main__":
    main()
