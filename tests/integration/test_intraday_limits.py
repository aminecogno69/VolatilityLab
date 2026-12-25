"""The study of the two limits, on small invented samples."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import nnls

from volatilitylab.forecasting import walk_forward
from volatilitylab.volatility import HARModel

FOLDER = Path(__file__).parents[2] / "experiments/volatility_forecasting"
TRAIN = 250


@pytest.fixture
def limits(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(FOLDER)
    import intraday_limits

    monkeypatch.setattr(intraday_limits, "TRAIN", TRAIN)
    return intraday_limits


@pytest.fixture
def measure() -> np.ndarray:
    """Six measures of a variance that lasts, with a few extreme days."""
    rng = np.random.default_rng(5)
    level = np.exp(0.3 * rng.standard_normal((400, 6)).cumsum(axis=0) / 5)
    found = 1e-4 * level * rng.chisquare(1, level.shape)
    found[rng.integers(100, 390, 12), rng.integers(0, 6, 12)] *= 60
    return found


def test_the_fast_har_gives_the_forecasts_of_the_library(limits, measure) -> None:
    made, _ = limits.har(measure, limits.LOWEST)
    days = pd.bdate_range("2020-01-01", periods=len(measure), tz="UTC")
    for column, values in enumerate(measure.T):
        series = pd.Series(values, days, name="measure")
        returns = np.sqrt(series).rename("returns")
        done = walk_forward(
            [HARModel(series)],
            returns,
            horizon=21,
            train_size=TRAIN,
            expanding=False,
            refit_every=21,
        )
        steps = done.variance.to_numpy()
        for horizon, ours in made.items():
            expected = steps[: len(ours), :horizon].mean(axis=1)  # the last origin has no target
            np.testing.assert_allclose(ours[:, column], expected, rtol=1e-6)


def test_positive_weights_are_the_best_ones_that_are_not_negative(limits) -> None:
    rng = np.random.default_rng(0)
    design = rng.standard_normal((200, 30, 4)) + 0.5
    target = rng.standard_normal((200, 30))
    found = limits.positive(
        np.einsum("cdi,cdj->cij", design, design), np.einsum("cdi,cd->ci", design, target)
    )
    expected = np.array([nnls(*one)[0] for one in zip(design, target, strict=True)])
    np.testing.assert_allclose(found, expected, atol=1e-8)
    assert ((expected == 0).any(axis=1) & (expected > 0).any(axis=1)).sum() > 100


def test_each_rule_changes_the_small_forecasts_only(limits, measure) -> None:
    lowest, raw = limits.har(measure, limits.LOWEST)
    assert (raw < 0).any()
    window = np.stack([measure[21 * k : 21 * k + TRAIN] for k in range(8)])
    usual = window.mean(axis=1)[np.arange(len(raw)) // 21]
    for rule, below in ((limits.MEAN, 0.0), *limits.SHARES.items()):
        one = limits.har(measure, rule)[0][1]
        small = raw < below if below else lowest[1] > raw * usual * (1 + 1e-9)
        assert small.any()
        np.testing.assert_allclose(one[small], usual[small])
        np.testing.assert_allclose(one[~small], lowest[1][~small])
    best, _ = limits.har(measure, limits.POSITIVE)
    assert (best[1] > 0.01 * usual).all()


def test_forecasts_only_read_the_past(limits, measure) -> None:
    changed = measure.copy()
    changed[330:] *= 7
    for rule in limits.RULES:
        before, after = (limits.har(one, rule)[0] for one in (measure, changed))
        for horizon in before:
            past = slice(0, 330 - TRAIN + 1)  # origins until session 329
            np.testing.assert_allclose(before[horizon][past], after[horizon][past], rtol=1e-9)
            assert not np.allclose(before[horizon][past.stop], after[horizon][past.stop])


def test_a_comparison_at_the_same_level_ignores_a_constant_factor(limits) -> None:
    import intraday_false_alarms as alarms
    import intraday_study as study

    setting = ("Real gain of 0.025", 0.5, False)
    market = alarms.markets("Exchange rates", setting, 0)[0]
    ours = market.forecasts[study.MAIN][5]
    expected = limits.same_level(market, 5, limits.DAILY)
    ours[study.INTRADAY] = ours[study.INTRADAY] * np.array([0.5, 0.9, 1.0, 1.1, 2.0])
    found = limits.same_level(market, 5, limits.DAILY)
    assert found.difference == pytest.approx(expected.difference)
    assert found.p_value == pytest.approx(expected.p_value)
    assert found.difference < 0
    # The study computes it in another way.
    pair = (study.INTRADAY, limits.DAILY)
    level = study.class_mean(market.gaps(study.MAIN, "rv5_ss", 5, study.SAME_LEVEL, *pair))
    assert level.mean() == pytest.approx(expected.difference)


def test_a_model_made_worse_is_as_good_as_the_other(limits, monkeypatch) -> None:
    rng = np.random.default_rng(1)
    kind = limits.CHANGES
    variance, surprise, squares = limits.world(rng, kind, (TRAIN + 400, 25, 8), limits.DEGREES)
    truth, usual = limits.flat(variance), limits.mean_level(limits.flat(squares))
    ours, _ = limits.har(limits.flat(variance * surprise), limits.POSITIVE)
    noise = rng.standard_normal(usual.shape)
    target = limits.later(truth, 5)
    before = limits.loss(ours[5], target).mean()
    for way in limits.WAYS:
        assert np.allclose(limits.moved(ours[5], usual, noise, way, 0.0), ours[5])
        made = limits.moved(ours[5], usual, noise, way, 0.5)
        assert limits.loss(made, target).mean() > before


def test_each_estimated_forecast_meets_the_sessions_that_follow_its_origin(
    limits, monkeypatch
) -> None:
    import intraday_study as study

    def perfect(measure: np.ndarray, rule: str) -> tuple[dict[int, np.ndarray], np.ndarray]:
        ends = len(measure) - TRAIN
        made = {h: np.full((ends, measure.shape[1]), np.nan) for h in limits.HORIZONS}
        for horizon, table in made.items():
            known = limits.later(measure, horizon)
            table[: len(known)] = known
        return made, np.empty(0)

    monkeypatch.setattr(limits, "har", perfect)
    monkeypatch.setattr(
        limits, "handicaps", lambda kind: {("noisier", h): (True, 0.0) for h in (1, 5, 21)}
    )
    monkeypatch.setattr(limits.simulation, "BATCH", 2)
    monkeypatch.setattr(limits.simulation, "SIZES", {"Exchange rates": (3, 60)})
    case = limits.Estimated((), equal=(1,), kind=limits.SLOW, way=limits.NOISY)
    measures, forecasts = case.build(np.random.default_rng(0), "Exchange rates", 0.5)
    target = measures["rv5_ss"]
    for horizon, models in forecasts.items():
        made = models[study.INTRADAY]
        assert len(made) == len(target) - horizon
        ahead = [target[n + 1 : n + 1 + horizon].mean(axis=0) for n in range(len(made))]
        np.testing.assert_allclose(made, ahead)
