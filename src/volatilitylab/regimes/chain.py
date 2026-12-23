"""Exact probabilities of a hidden Markov chain, for several sets of parameters at once.

``mean`` has one value per set, ``variances`` one row per set and one column per regime, and
``moves[set, i, j]`` is the probability to go from regime ``i`` to regime ``j`` in one period.
Every regime has the same probability on the first period.
"""

from __future__ import annotations

from math import ceil, pi, sqrt
from typing import NamedTuple

import numpy as np


class Parameters(NamedTuple):
    """Several sets of parameters."""

    mean: np.ndarray
    variances: np.ndarray
    moves: np.ndarray


class Filtered(NamedTuple):
    """Probability of each regime, by period, set and regime."""

    before: np.ndarray
    """Given the values before the period."""
    now: np.ndarray
    """Given these values and the one of the period."""
    log_likelihood: np.ndarray


class Smoothed(NamedTuple):
    """Probability of each regime given every value, later ones included."""

    probabilities: np.ndarray
    moves: np.ndarray
    """Expected number of moves between two regimes, by set."""


def walk(first: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Return ``first``, then ``first @ steps[0]``, ``first @ steps[0] @ steps[1]`` and so on.

    Each row is divided by its sum. The steps are cut into blocks that advance together, which is
    faster than one loop over all of them.
    """
    number, sets, regimes = steps.shape[:3]
    if number == 0:
        return first[None]
    length = ceil(sqrt(number))
    idle = np.broadcast_to(np.eye(regimes), (-number % length, sets, regimes, regimes))
    blocks = np.concatenate([steps, idle]).reshape(-1, length, sets, regimes, regimes)
    products = np.empty_like(blocks)
    products[:, 0] = blocks[:, 0]
    for step in range(1, length):
        product = products[:, step - 1] @ blocks[:, step]
        products[:, step] = product / product.sum((-2, -1), keepdims=True)
    row, rows = first[:, None, :], []
    for block in products[:, -1]:
        rows.append(row)
        row = row @ block
        row = row / row.sum(-1, keepdims=True)
    path = (np.stack(rows)[:, None] @ products).reshape(-1, sets, regimes)[:number]
    return np.concatenate([first[None], path / path.sum(-1, keepdims=True)])


def run_filter(values: np.ndarray, given: Parameters) -> Filtered:
    """Read the values in their order, without looking ahead."""
    gaps = values[:, None, None] - given.mean[:, None]
    logs = -(gaps**2 / given.variances + np.log(2 * pi * given.variances)) / 2
    # Divided by the largest of its period, so that an extreme value does not make every one 0.
    top = logs.max(-1, keepdims=True)
    density = np.exp(logs - top)
    now = walk(
        density[0] / density[0].sum(-1, keepdims=True), given.moves * density[1:, :, None, :]
    )
    even = np.full((1, *now.shape[1:]), 1 / now.shape[-1])
    before = np.concatenate([even, (now[:-1, :, None, :] @ given.moves)[..., 0, :]])
    likelihood = np.log((before * density).sum(-1)).sum(0) + top[..., 0].sum(0)
    return Filtered(before, now, likelihood)


def smooth(found: Filtered, moves: np.ndarray) -> Smoothed:
    """Correct the probabilities of each period with the values that came later."""
    back = found.now[:-1, :, :, None] * moves / found.before[1:, :, None, :]
    probabilities = walk(found.now[-1], np.swapaxes(back, -1, -2)[::-1])[::-1]
    return Smoothed(probabilities, np.einsum("tsj,tsij->sij", probabilities[1:], back))
