"""Write the synthetic sample dataset: a simulated GARCH(1,1) price, not a real asset."""

from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

OMEGA, ALPHA, BETA, DRIFT = 2e-6, 0.08, 0.90, 3e-4
TARGET = Path(__file__).parents[1] / "datasets" / "sample" / "synthetic_daily.csv"


def main() -> None:
    """Simulate ten years of sessions and save them."""
    sessions = xcals.get_calendar("XNYS", start="2015-01-01").sessions_in_range(
        "2015-01-02", "2024-12-31"
    )
    rng = np.random.default_rng(20250101)
    count = len(sessions)
    returns = np.empty(count)
    variance = np.empty(count)
    variance[0] = OMEGA / (1 - ALPHA - BETA)
    for step in range(count):
        if step:
            shock = returns[step - 1] - DRIFT
            variance[step] = OMEGA + ALPHA * shock**2 + BETA * variance[step - 1]
        returns[step] = DRIFT + rng.standard_normal() * np.sqrt(variance[step])

    close = 100 * np.exp(np.cumsum(returns))
    spread = np.sqrt(variance)
    opening = np.concatenate([[100.0], close[:-1]]) * np.exp(0.2 * spread * rng.normal(size=count))
    high = np.maximum(opening, close) * np.exp(0.4 * spread * np.abs(rng.normal(size=count)))
    low = np.minimum(opening, close) * np.exp(-0.4 * spread * np.abs(rng.normal(size=count)))
    frame = pd.DataFrame({"open": opening, "high": high, "low": low, "close": close}).round(4)
    frame.insert(0, "date", sessions.strftime("%Y-%m-%d"))
    frame["volume"] = rng.integers(1_000_000, 5_000_000, size=count)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TARGET, index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
