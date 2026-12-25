"""The new scenarios of the third protocol, on small invented samples."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volatilitylab.forecasting import walk_forward
from volatilitylab.volatility import GARCHModel

FOLDER = Path(__file__).parents[2] / "experiments/volatility_forecasting"
TRAIN = 300


@pytest.fixture
def validation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(FOLDER)
    import intraday_limits
    import intraday_validation

    monkeypatch.setattr(intraday_limits, "TRAIN", TRAIN)
    monkeypatch.setattr(intraday_validation, "BATCH", 2)
    sizes = dict.fromkeys(intraday_validation.simulation.SIZES, (3, 60))
    monkeypatch.setattr(intraday_validation.simulation, "SIZES", sizes)
    return intraday_validation


def test_the_fast_garch_is_close_to_the_one_of_the_library(validation, monkeypatch) -> None:
    monkeypatch.setattr(validation.limits, "TRAIN", 800)
    rng = np.random.default_rng(4)
    variance, squares = np.ones(2), np.empty((1020, 2))
    for day in range(len(squares)):
        squares[day] = variance * rng.standard_normal(2) ** 2
        variance = 0.05 + 0.10 * squares[day] + 0.85 * variance
    made = validation.garch(squares)
    days = pd.bdate_range("2020-01-01", periods=len(squares), tz="UTC")
    for column, values in enumerate(squares.T):
        returns = pd.Series(0.01 * np.sqrt(values) * rng.choice([-1, 1], len(values)), days)
        done = walk_forward(
            [GARCHModel(mean="zero")],
            returns.rename("returns"),
            horizon=21,
            train_size=800,
            expanding=False,
            refit_every=21,
        ).variance.to_numpy()
        for horizon, ours in made.items():
            expected = 1e4 * done[: len(ours), :horizon].mean(axis=1)
            ratio = ours[: len(expected), column] / expected
            assert np.median(np.abs(ratio - 1)) < 0.05
            assert np.corrcoef(ours[: len(expected), column], expected)[0, 1] > 0.95


def test_the_fast_garch_never_reads_a_later_session(validation) -> None:
    squares = np.random.default_rng(1).chisquare(1, (420, 3))
    before = validation.garch(squares)
    changed = squares.copy()
    changed[380:] *= 5
    after = validation.garch(changed)
    for horizon in before:  # the origin of row ``n`` is the session ``TRAIN - 1 + n``
        same = slice(0, 380 - TRAIN + 1)
        np.testing.assert_allclose(before[horizon][same], after[horizon][same])
        assert not np.allclose(before[horizon][same.stop], after[horizon][same.stop])


@pytest.mark.parametrize("known", [False, True])
def test_each_forecast_meets_the_sessions_that_follow_its_origin(
    validation, monkeypatch, known: bool
) -> None:
    # Without any noise, a measure is the true variance of its session.
    monkeypatch.setattr(validation, "SPREAD", 0.0)
    monkeypatch.setattr(validation, "MARGINS", dict.fromkeys(validation.MARGINS, 0.0))
    study, name = validation.study, "Exchange rates"
    if known:
        one, target = validation.forecasters(name, next(iter(validation.KNOWN)), 0), "bv5"
    else:
        one = validation.modelled(name, validation.LONG, validation.PRICES, 0)
        target = "rv5_ss"
    market = validation.markets_of(name, one, validation.POSITIVE, 0)[1]
    place = slice(3, 6)
    for horizon in (1,) if known else (1, 5, 21):
        truth = one.truth[horizon][:, place]
        forecasts = market.forecasts[study.MAIN][horizon]
        assert all(len(each) == len(truth) for each in forecasts.values())
        days = market.measures[study.MAIN][target]
        ahead = np.stack([days[n + 1 : n + 1 + horizon].mean(axis=0) for n in range(len(truth))])
        if known:  # this measure does not see the jumps
            ahead = ahead + validation.JUMPING
        np.testing.assert_allclose(ahead, truth)


def test_the_expected_losses_of_the_known_forecasters_are_the_announced_ones(validation) -> None:
    study, size = validation.study, 4000
    rng = np.random.default_rng(0)
    for case in validation.KNOWN.values():
        error = validation.shared_error(rng, case.shared, size, 3000)
        weight = validation.cost(case.shared, size)
        assert np.exp(-error).mean() == pytest.approx(weight, rel=0.01)

        def loss(mean: np.ndarray, deviation: float, weight: float = weight) -> float:
            return float((mean + weight * np.exp(deviation**2 / 2 - mean)).mean())

        found = validation.mean_errors(case, size)
        ours, daily, garch = (
            loss(*found[model])
            for model in (validation.INTRADAY, validation.DAILY, validation.GARCH)
        )
        expected = case.gain if not case.bias else np.exp(-case.bias) + case.bias - 1
        assert daily - ours == pytest.approx(expected, abs=1e-9)
        assert garch - ours > 0.045
        ratio = found[study.INTRADAY][0] - found[validation.DAILY][0]
        if not case.gain and not case.bias:
            assert np.exp(ratio[0]) == pytest.approx(case.ratio)
            assert ratio[-1] == pytest.approx(-ratio[0] if case.drift else ratio[0])


def test_the_control_at_the_same_level_ignores_a_constant_factor(validation) -> None:
    rng = np.random.default_rng(2)
    truth = np.exp(0.3 * rng.standard_normal((500, 3)))
    ours, theirs = (truth * np.exp(0.2 * rng.standard_normal(truth.shape)) for _ in range(2))
    original, even = validation.true_gaps(ours, theirs, truth)
    expected = validation.limits.loss(ours, truth) - validation.limits.loss(theirs, truth)
    assert original == pytest.approx(expected.mean())
    moved = validation.true_gaps(ours * np.array([0.5, 1.0, 1.4]), theirs, truth)
    assert moved[1] == pytest.approx(even)
    assert moved[0] != pytest.approx(original)


def test_the_tables_tell_a_false_gain_from_a_true_one(validation) -> None:
    study = validation.study
    rows = []
    for market in range(4):
        for name in study.CLASSES:
            for horizon in study.HORIZONS:
                true = name == study.CLASSES[0]
                for rule in (validation.FORMER, validation.POSITIVE):
                    rows.append(
                        {
                            "market": market,
                            "rule": rule,
                            "class": name,
                            "horizon": horizon,
                            "true garch": -0.1,
                            "true daily": -0.1 if true else 0.1,
                            "former gain": rule == validation.POSITIVE and (true or market == 0),
                            "gain": rule == validation.POSITIVE and true,
                            "loss": False,
                            "unreliable": False,
                        }
                    )
    found = validation.replies({}, pd.DataFrame(rows), tie=False)
    assert found["Cells with a true gain"] == "3 of 9"
    assert found["True gains found"] == "0.0%, 100.0%, 100.0%"
    assert found["False gain in any cell, version 2"].startswith("0.0%")
    assert found["False gain in any cell, change 1"].startswith("25.0%")
    assert found["False gain in any cell, both changes"].startswith("0.0%")
    tie = validation.replies({}, pd.DataFrame(rows), tie=True)
    assert tie["True gains found"] == "none to find"
    assert tie["False gain in any cell, both changes"].startswith("100.0%")
