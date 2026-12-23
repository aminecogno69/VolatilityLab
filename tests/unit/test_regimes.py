import warnings
from functools import partial

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from volatilitylab.core import ConvergenceError, ModelError, ModelWarning
from volatilitylab.forecasting import walk_forward
from volatilitylab.regimes import RegimeModel, simulate_regimes
from volatilitylab.regimes.chain import Parameters, run_filter, smooth, walk
from volatilitylab.volatility import GARCHModel

VARIANCES = [0.5e-4, 1.5e-4, 6e-4, 25e-4]
MOVES = {
    2: [[0.99, 0.01], [0.03, 0.97]],
    3: [[0.98, 0.02, 0.0], [0.01, 0.97, 0.02], [0.0, 0.05, 0.95]],
    4: [
        [0.97, 0.03, 0.0, 0.0],
        [0.02, 0.95, 0.03, 0.0],
        [0.0, 0.04, 0.94, 0.02],
        [0.0, 0.0, 0.10, 0.90],
    ],
}


def market(regimes: int, size: int = 4000, seed: int = 0) -> pd.DataFrame:
    return simulate_regimes(size, VARIANCES[:regimes], MOVES[regimes], mean=5e-4, seed=seed)


@pytest.fixture(scope="module")
def two() -> pd.DataFrame:
    return market(2)


@pytest.fixture(scope="module")
def fit(two):
    return RegimeModel().fit(two["return"])


@pytest.mark.parametrize("number", [0, 1, 2, 5, 37])
def test_blocks_give_the_same_path_as_one_loop(number: int) -> None:
    generator = np.random.default_rng(number)
    first, steps = generator.random((2, 3)), generator.random((number, 2, 3, 3))
    first /= first.sum(-1, keepdims=True)
    expected = [first]
    for step in steps:
        row = np.einsum("si,sij->sj", expected[-1], step)
        expected.append(row / row.sum(-1, keepdims=True))
    np.testing.assert_allclose(walk(first, steps), expected, rtol=1e-12)


@pytest.mark.parametrize("regimes", [2, 3, 4])
def test_probabilities_agree_with_statsmodels(regimes: int) -> None:
    """Hamilton's filter and Kim's smoother, written by others."""
    values = market(regimes, 500)["return"].to_numpy() * 100
    variances = np.array(VARIANCES[:regimes]) * 1e4
    # The columns have a sum of 1 too, so equal probabilities stay equal before the first day.
    row = np.array([0.9, 0.06, 0.03, 0.01][:regimes])
    moves = np.array([np.roll(row / row.sum(), shift) for shift in range(regimes)])
    theirs = MarkovRegression(
        values, regimes, trend="c", switching_trend=False, switching_variance=True
    )
    theirs.initialize_known(np.full(regimes, 1 / regimes))
    expected = theirs.smooth(np.r_[moves[:, :-1].T.ravel(), 0.05, variances])

    given = Parameters(np.array([0.05]), variances[None], moves[None])
    found = run_filter(values, given)
    past = smooth(found, given.moves)
    close = partial(np.testing.assert_allclose, rtol=1e-9, atol=1e-12)
    close(found.now[:, 0], expected.filtered_marginal_probabilities)
    close(past.probabilities[:, 0], expected.smoothed_marginal_probabilities)
    close(past.moves[0], expected.smoothed_joint_probabilities[..., 1:].sum(-1).T)
    close(found.log_likelihood[0], expected.llf)


@pytest.mark.parametrize("regimes", [2, 3, 4])
def test_known_regimes_are_found(regimes: int) -> None:
    true = market(regimes, 10_000)
    fit = RegimeModel(regimes).fit(true["return"])
    names = ["low", "normal", "high", "extreme"] if regimes > 2 else ["low", "high"]
    assert list(fit.regimes.index) == names[:regimes]
    np.testing.assert_allclose(fit.regimes["variance"], VARIANCES[:regimes], rtol=0.1)
    np.testing.assert_allclose(fit.transitions, MOVES[regimes], atol=0.04)
    assert fit.parameters["mu"] == pytest.approx(5e-4, abs=2e-4)
    share = true["regime"].value_counts(normalize=True)[fit.regimes.index]
    np.testing.assert_allclose(fit.regimes["share"], share, atol=0.03)
    began = true["regime"].ne(true["regime"].shift()).groupby(true["regime"]).sum()
    np.testing.assert_allclose(fit.regimes["began"], began[fit.regimes.index], rtol=0.3)


def test_the_estimate_is_a_peak(fit, two) -> None:
    """No small step in any direction makes the returns more likely."""
    values = two["return"].to_numpy()
    generator = np.random.default_rng(0)
    for _ in range(100):
        step = generator.normal(0, 0.05, 5)
        stay = 1 / (1 + np.exp(-step[3:]) * (1 / np.diag(fit.transitions) - 1))
        moves = np.array([[stay[0], 1 - stay[0]], [1 - stay[1], stay[1]]])
        mean = fit.parameters["mu"] + step[0] * values.std()
        variances = fit.regimes["variance"].to_numpy() * np.exp(step[1:3])
        found = run_filter(values, Parameters(np.array([mean]), variances[None], moves[None]))
        assert found.log_likelihood[0] < fit.diagnostics.log_likelihood


def test_the_peak_is_as_high_as_the_one_of_statsmodels(fit, two) -> None:
    values = two["return"] * 100
    theirs = MarkovRegression(values, 2, switching_trend=False, switching_variance=True)
    theirs.initialize_known(np.full(2, 0.5))
    start = [0.99, 0.03, 0.05, 0.5, 4.0]
    expected = theirs.fit(start, disp=False).llf + len(values) * np.log(100)
    # Their first day does not have equal probabilities, which moves the likelihood a little.
    assert fit.diagnostics.log_likelihood == pytest.approx(expected, abs=0.05)


@pytest.mark.parametrize("regimes", [2, 3])
def test_later_returns_only_change_the_smoothed_probabilities(regimes: int) -> None:
    returns = market(regimes)["return"]
    fit = RegimeModel(regimes).fit(returns)
    other = returns.copy()
    other.iloc[3000:] *= 5
    before, after = fit.apply(returns), fit.apply(other)
    for name in ("probabilities", "conditional_variance"):
        first, second = (getattr(result, name).iloc[:3000] for result in (before, after))
        np.testing.assert_allclose(first, second, rtol=1e-9)
    gaps = (before.smoothed() - after.smoothed()).abs().max(axis=1)
    assert gaps.iloc[2990:3000].max() > 0.05
    assert gaps.iloc[:2000].max() < 1e-6


def test_both_kinds_of_probabilities_agree_on_the_last_day(fit) -> None:
    np.testing.assert_allclose(fit.smoothed().iloc[-1], fit.probabilities.iloc[-1])


def test_hindsight_is_closer_to_the_true_regimes(fit, two) -> None:
    high = two["regime"] == "high"
    filtered, smoothed = (table["high"] for table in (fit.probabilities, fit.smoothed()))
    assert ((smoothed - high) ** 2).mean() < 0.8 * ((filtered - high) ** 2).mean()
    assert ((filtered > 0.5) == high).mean() > 0.85


@pytest.mark.parametrize("expanding", [True, False])
def test_known_probabilities_only_use_earlier_returns(expanding: bool, two) -> None:
    returns = two["return"].iloc[:1200]
    known = partial(
        RegimeModel().known_probabilities, train_size=600, expanding=expanding, refit_every=250
    )
    table = known(returns)
    assert table.index.equals(returns.index[599:])
    np.testing.assert_allclose(table.sum(axis=1), 1)
    # The same rows with other returns after the 1,000th.
    other = returns.copy()
    other.iloc[1000:] *= -4
    pd.testing.assert_frame_equal(known(other).loc[: returns.index[999]], table.iloc[:401])
    # Rows 0 and 250 follow an estimation, on every return known then or on the last 600.
    for row in (0, 250):
        window = returns.iloc[0 if expanding else row : 600 + row]
        expected = RegimeModel().fit(window).probabilities.iloc[-1]
        np.testing.assert_allclose(table.iloc[row], expected, rtol=1e-9)
    # Then the parameters stay the same until the next estimation.
    fit = RegimeModel().fit(returns.iloc[:600])
    expected = fit.apply(returns.iloc[:849]).probabilities.iloc[599:]
    np.testing.assert_allclose(table.iloc[:250], expected, rtol=1e-9)


def test_known_probabilities_agree_with_the_forecasts_of_walk_forward(two) -> None:
    returns = two["return"].iloc[:900]
    settings = {"train_size": 600, "expanding": False, "refit_every": 100}
    known = RegimeModel().known_probabilities(returns, **settings)
    forecasts = walk_forward([RegimeModel()], returns, **settings).variance.iloc[:, 0]
    for row in range(0, 300, 100):
        fit = RegimeModel().fit(returns.iloc[row : 600 + row])
        days = slice(row, row + 100)
        ahead = fit.transitions.to_numpy() @ fit.regimes["variance"].to_numpy()
        np.testing.assert_allclose(forecasts.iloc[days], known.iloc[days] @ ahead, rtol=1e-9)


def test_known_probabilities_keep_the_last_parameters_that_worked(two) -> None:
    returns = two["return"].iloc[:1000].copy()
    returns.iloc[400:800:3] = 0.0
    settings = {"train_size": 400, "expanding": False, "refit_every": 400}
    with pytest.warns(ModelWarning, match="kept the previous parameters"):
        table = RegimeModel().known_probabilities(returns, **settings)
    first = RegimeModel().fit(returns.iloc[:400])
    expected = first.apply(returns.iloc[400:]).probabilities.iloc[399:]
    np.testing.assert_allclose(table.iloc[400:], expected)
    with pytest.raises(ConvergenceError, match="hardly moves"):
        RegimeModel().known_probabilities(returns.iloc[400:], **settings)


def test_forecasts_match_the_powers_of_the_transitions(fit) -> None:
    moves, variances = fit.transitions.to_numpy(), fit.regimes["variance"].to_numpy()
    today = fit.probabilities.iloc[-1].to_numpy()
    probabilities, variance = fit.forecast_probabilities(5), fit.forecast(5).variance
    by_regime = fit.forecast_by_regime(5)
    for step in range(1, 6):
        ahead = np.linalg.matrix_power(moves, step)
        np.testing.assert_allclose(probabilities.loc[step], today @ ahead)
        np.testing.assert_allclose(by_regime[step], ahead @ variances)
        assert variance[step] == pytest.approx(today @ ahead @ variances)


def test_the_forecast_goes_back_to_the_long_run_variance(fit) -> None:
    long = fit.forecast_by_regime(2000)[2000]
    assert long["low"] == pytest.approx(long["high"], rel=1e-9)
    gaps = fit.forecast_by_regime(2) - long["low"]
    np.testing.assert_allclose(gaps[2] / gaps[1], fit.diagnostics.persistence, rtol=1e-6)


@pytest.mark.parametrize("unit", [1e-4, 100.0])
def test_the_unit_and_the_level_of_the_returns_do_not_matter(unit: float, fit, two) -> None:
    other = RegimeModel().fit(two["return"] * unit + unit)
    np.testing.assert_allclose(other.probabilities, fit.probabilities, atol=1e-4)
    np.testing.assert_allclose(other.forecast(3).variance / unit**2, fit.forecast(3).variance, 1e-4)
    gap = len(two) * np.log(unit)
    assert other.diagnostics.log_likelihood + gap == pytest.approx(
        fit.diagnostics.log_likelihood, abs=1e-3
    )


def test_a_zero_mean_is_not_estimated(two) -> None:
    fit = RegimeModel(mean="zero").fit(two["return"])
    assert fit.parameters["mu"] == 0


def test_bic_finds_the_number_of_regimes() -> None:
    returns = market(3)["return"]
    results = {number: RegimeModel(number).fit(returns).diagnostics for number in (2, 3, 4)}
    assert min(results, key=lambda number: results[number].bic) == 3
    size, level = len(returns), returns.var(ddof=0)
    normal = -2 * np.sum(-((returns - returns.mean()) ** 2) / level / 2) + size * np.log(
        2 * np.pi * level
    )
    assert results[2].constant_bic == pytest.approx(normal + 2 * np.log(size))


def test_a_constant_variance_gives_a_warning() -> None:
    calm = pd.Series(np.random.default_rng(3).normal(0, 0.01, 1000))
    with pytest.warns(ModelWarning, match="constant variance"):
        RegimeModel().fit(calm)


def test_returns_that_repeat_one_value_are_refused(two) -> None:
    """Their likelihood is infinite in a regime that never moves."""
    returns = two["return"].where(np.arange(len(two)) % 3 > 0, 0.0)
    with pytest.raises(ConvergenceError, match="hardly moves"):
        RegimeModel().fit(returns)


@pytest.mark.parametrize("regimes", [2, 3, 4])
def test_one_extreme_return_does_not_stop_the_estimation(regimes: int, two) -> None:
    returns = two["return"].iloc[:1500].copy()
    returns.iloc[700] = -0.5
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fit = RegimeModel(regimes).fit(returns)
    assert np.isfinite(fit.smoothed()).all(axis=None)


@pytest.mark.parametrize("regimes", [1, 5, 2.5, "2", None])
def test_impossible_number_of_regimes(regimes) -> None:
    with pytest.raises(ModelError, match="regimes must be"):
        RegimeModel(regimes)


def test_impossible_mean() -> None:
    with pytest.raises(ModelError, match="mean must be"):
        RegimeModel(mean="median")


def test_more_regimes_need_more_returns(two) -> None:
    with pytest.raises(ModelError, match="at least 400"):
        RegimeModel(4).fit(two["return"].iloc[:399])


def test_regimes_are_compared_with_the_other_models(two) -> None:
    returns = two["return"].iloc[:1600]
    models = [GARCHModel(), RegimeModel()]
    result = walk_forward(models, returns, horizon=5, train_size=1000, refit_every=250)
    assert list(result.variance.columns.unique("model")) == ["GARCH(1,1)", "HMM(2)"]
    assert (result.variance > 0).all(axis=None)


def test_simulated_markets_follow_their_settings() -> None:
    true = market(3, 50_000, seed=5)
    for name, variance in zip(("low", "normal", "high"), VARIANCES[:3], strict=True):
        chosen = true["return"][true["regime"] == name]
        assert chosen.var() == pytest.approx(variance, rel=0.05)
        assert chosen.mean() == pytest.approx(5e-4, abs=1e-3)
    moves = pd.crosstab(true["regime"], true["regime"].shift(-1), normalize="index")
    order = ["low", "normal", "high"]
    np.testing.assert_allclose(moves.loc[order, order], MOVES[3], atol=0.01)
    pd.testing.assert_frame_equal(market(3, 100, seed=5), market(3, 100, seed=5))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"variances": [2.0, 1.0]}, "increasing"),
        ({"variances": [0.0, 1.0]}, "positive"),
        ({"variances": [1.0]}, "2, 3 or 4"),
        ({"transitions": [[1.0]]}, "one row and one column"),
        ({"transitions": [[1.5, -0.5], [0.5, 0.5]]}, "one row and one column"),
        ({"transitions": [[0.9, 0.2], [0.5, 0.5]]}, "sum of 1"),
        ({"size": 0}, "size"),
    ],
)
def test_impossible_markets_are_refused(change: dict, message: str) -> None:
    settings = {"size": 10, "variances": [1.0, 2.0], "transitions": MOVES[2]}
    with pytest.raises(ModelError, match=message):
        simulate_regimes(**settings | change)
