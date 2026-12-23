"""The study of docs/models.md on boosted trees and markets whose formula is known."""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

FOLDER = Path(__file__).parents[2] / "experiments/volatility_forecasting"


@pytest.fixture(scope="module")
def study() -> ModuleType:
    pytest.importorskip("sklearn")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(FOLDER))
        specification = importlib.util.spec_from_file_location(
            "known_trees", FOLDER / "known_trees.py"
        )
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
    return module


def test_the_true_variance_is_the_one_of_the_next_day(study: ModuleType) -> None:
    returns, following = study.draw(200_000, 0)
    shocks = returns.to_numpy()[1:] / following[:-1] ** 0.5
    assert shocks.mean() == pytest.approx(0, abs=0.01)
    assert (shocks**2).mean() == pytest.approx(1, abs=0.02)
    # A shock says nothing about the variance that was already known before it.
    assert np.corrcoef(shocks**2, following[:-1])[0, 1] == pytest.approx(0, abs=0.01)


def test_the_right_formula_does_best(study: ModuleType) -> None:
    losses = np.array([study.lost(4000, seed) for seed in range(3)])
    garch, trees, right = losses.mean(axis=0)
    assert 0 < right < trees < garch
    assert study.removed(losses) == pytest.approx([1 - trees / garch, 1 - right / garch])
