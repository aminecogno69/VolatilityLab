"""Markets whose regimes are known, to check what a model finds."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from volatilitylab.core.errors import ModelError
from volatilitylab.core.returns import positive_integer
from volatilitylab.regimes.markov import NAMES


def simulate_regimes(
    size: int,
    variances: Sequence[float],
    transitions: Sequence[Sequence[float]],
    *,
    mean: float = 0.0,
    nu: float | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Draw returns from regimes that are known.

    Args:
        size: Number of returns.
        variances: Variance of each regime, from the calmest to the most volatile.
        transitions: Probability to go from each regime (rows) to each regime (columns).
        mean: Mean of the returns in every regime.
        nu: Degrees of freedom of Student t shocks, above 2, or they have no variance. The shocks
            are normal without it.
        seed: The same seed gives the same market.

    Returns:
        One row per business day, with its ``return`` and its ``regime``.
    """
    levels, moves = np.asarray(variances, float), np.asarray(transitions, float)
    if len(levels) not in NAMES or not (np.diff(levels, prepend=0) > 0).all():
        raise ModelError("variances must be 2, 3 or 4 positive numbers in increasing order")
    if moves.shape != (len(levels), len(levels)) or (moves < 0).any():
        raise ModelError("transitions must have one row and one column per regime")
    if not np.allclose(moves.sum(1), 1):
        raise ModelError("each row of transitions must have a sum of 1")
    if nu is not None and not 2 < nu < np.inf:
        raise ModelError("nu must be above 2 and finite. Leave it out for normal shocks")
    generator = np.random.default_rng(seed)
    draws = generator.random(positive_integer("size", size))
    limits = np.cumsum(moves, axis=1)[:, :-1]
    regime = np.empty(size, dtype=int)
    regime[0] = int(draws[0] * len(levels))
    for day in range(1, size):
        regime[day] = np.searchsorted(limits[regime[day - 1]], draws[day], side="right")
    if nu is None:
        shocks = generator.standard_normal(size)
    else:
        shocks = generator.standard_t(nu, size) * (1 - 2 / nu) ** 0.5
    returns = mean + np.sqrt(levels[regime]) * shocks
    return pd.DataFrame(
        {"return": returns, "regime": np.array(NAMES[len(levels)])[regime]},
        index=pd.bdate_range("2000-01-03", periods=size, name="date"),
    )
