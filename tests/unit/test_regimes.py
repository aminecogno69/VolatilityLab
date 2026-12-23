import warnings
from functools import partial

import numpy as np
import pandas as pd
import pytest
from scipy import stats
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


NU = 5.0


def market(
    regimes: int, size: int = 4000, seed: int = 0, distribution: str = "normal"
) -> pd.DataFrame:
    nu = NU if distribution == "t" else None
    return simulate_regimes(size, VARIANCES[:regimes], MOVES[regimes], mean=5e-4, nu=nu, seed=seed)


@pytest.fixture(scope="module")
def two() -> pd.DataFrame:
    return market(2)


@pytest.fixture(scope="module")
def fit(two):
    return RegimeModel().fit(two["return"])


@pytest.fixture(scope="module")
def extreme() -> pd.DataFrame:
    return market(2, distribution="t")


@pytest.fixture(scope="module")
def unexpected() -> pd.Series:
    """Returns of two regimes with Laplace shocks, which no model expects.

    The most likely level is too high on this sample. It is not on every one.
    """
    variance = market(2)["regime"].map({"low": VARIANCES[0], "high": VARIANCES[1]})
    shocks = np.random.default_rng(3).laplace(scale=0.5**0.5, size=len(variance))
    return 5e-4 + variance**0.5 * shocks


@pytest.fixture(scope="module")
def likely(unexpected):
    return RegimeModel(distribution="t").fit(unexpected)


@pytest.fixture(scope="module")
def matched(unexpected):
    return RegimeModel(distribution="t", match_variance=True).fit(unexpected)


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


@pytest.mark.parametrize("regimes", [2, 3])
def test_student_probabilities_agree_with_a_plain_loop(regimes: int) -> None:
    """One loop over the days, and the densities of SciPy."""
    values = market(regimes, 500, distribution="t")["return"].to_numpy()
    variances, moves = np.array(VARIANCES[:regimes]), np.array(MOVES[regimes])
    scale = np.sqrt(variances * (NU - 2) / NU)
    density = stats.t.pdf(values[:, None], NU, 5e-4, scale)
    total, now, later = 0.0, [], [np.ones(regimes)]
    for day, row in enumerate(density):
        joint = (now[-1] @ moves if day else np.full(regimes, 1 / regimes)) * row
        total += np.log(joint.sum())
        now.append(joint / joint.sum())
    for row in density[:0:-1]:
        back = moves @ (row * later[-1])
        later.append(back / back.sum())
    past = np.array(now) * later[::-1]

    given = Parameters(np.array([5e-4]), variances[None], moves[None], np.array([NU]))
    found = run_filter(values, given)
    close = partial(np.testing.assert_allclose, rtol=1e-9, atol=1e-12)
    close(found.now[:, 0], now)
    close(smooth(found, given.moves).probabilities[:, 0], past / past.sum(1, keepdims=True))
    close(found.log_likelihood[0], total)


@pytest.mark.parametrize("distribution", ["normal", "t"])
@pytest.mark.parametrize("regimes", [2, 3, 4])
def test_known_regimes_are_found(regimes: int, distribution: str) -> None:
    true = market(regimes, 10_000, distribution=distribution)
    fit = RegimeModel(regimes, distribution=distribution).fit(true["return"])
    names = ["low", "normal", "high", "extreme"] if regimes > 2 else ["low", "high"]
    assert list(fit.regimes.index) == names[:regimes]
    loose = 2 if distribution == "t" else 1
    np.testing.assert_allclose(fit.regimes["variance"], VARIANCES[:regimes], rtol=0.1 * loose)
    np.testing.assert_allclose(fit.transitions, MOVES[regimes], atol=0.04 * loose)
    if distribution == "t":
        assert fit.parameters["nu"] == pytest.approx(NU, rel=0.15)
    assert fit.parameters["mu"] == pytest.approx(5e-4, abs=2e-4)
    share = true["regime"].value_counts(normalize=True)[fit.regimes.index]
    np.testing.assert_allclose(fit.regimes["share"], share, atol=0.03 * loose)
    began = true["regime"].ne(true["regime"].shift()).groupby(true["regime"]).sum()
    np.testing.assert_allclose(fit.regimes["began"], began[fit.regimes.index], rtol=0.3 * loose)


@pytest.mark.parametrize("distribution", ["normal", "t"])
def test_the_estimate_is_a_peak(distribution: str, extreme) -> None:
    """No small step in any direction makes the returns more likely."""
    fit = RegimeModel(distribution=distribution).fit(extreme["return"])
    values = extreme["return"].to_numpy()
    generator = np.random.default_rng(0)
    for _ in range(200):
        step = generator.normal(0, 0.05, 6) * (generator.random(6) < 0.5)
        stay = 1 / (1 + np.exp(-step[3:5]) * (1 / np.diag(fit.transitions) - 1))
        moves = np.array([[stay[0], 1 - stay[0]], [1 - stay[1], stay[1]]])
        mean = fit.parameters["mu"] + step[0] * values.std()
        variances = fit.regimes["variance"].to_numpy() * np.exp(step[1:3])
        nu = 2 + (fit.parameters.get("nu", np.inf) - 2) * np.exp(step[5:])
        given = Parameters(np.array([mean]), variances[None], moves[None])
        if distribution == "t":
            given = given._replace(nu=nu)
        found = run_filter(values, given)
        assert found.log_likelihood[0] < fit.diagnostics.log_likelihood + 1e-6


def test_the_peak_is_as_high_as_the_one_of_statsmodels(fit, two) -> None:
    values = two["return"] * 100
    theirs = MarkovRegression(values, 2, switching_trend=False, switching_variance=True)
    theirs.initialize_known(np.full(2, 0.5))
    start = [0.99, 0.03, 0.05, 0.5, 4.0]
    expected = theirs.fit(start, disp=False).llf + len(values) * np.log(100)
    # Their first day does not have equal probabilities, which moves the likelihood a little.
    assert fit.diagnostics.log_likelihood == pytest.approx(expected, abs=0.05)


@pytest.mark.parametrize(("regimes", "distribution"), [(2, "normal"), (3, "normal"), (2, "t")])
def test_later_returns_only_change_the_smoothed_probabilities(
    regimes: int, distribution: str
) -> None:
    returns = market(regimes, distribution=distribution)["return"]
    fit = RegimeModel(regimes, distribution=distribution).fit(returns)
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


@pytest.mark.filterwarnings("ignore::volatilitylab.core.errors.ModelWarning")
@pytest.mark.parametrize(
    ("expanding", "distribution"), [(True, "normal"), (False, "normal"), (False, "t")]
)
def test_known_probabilities_only_use_earlier_returns(
    expanding: bool, distribution: str, two
) -> None:
    returns = two["return"].iloc[:1200]
    model = RegimeModel(distribution=distribution)
    known = partial(model.known_probabilities, train_size=600, expanding=expanding, refit_every=250)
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
        expected = model.fit(window).probabilities.iloc[-1]
        np.testing.assert_allclose(table.iloc[row], expected, rtol=1e-9)
    # Then the parameters stay the same until the next estimation.
    fit = model.fit(returns.iloc[:600])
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


@pytest.mark.parametrize("distribution", ["normal", "t"])
@pytest.mark.parametrize("unit", [1e-4, 100.0])
def test_the_unit_and_the_level_of_the_returns_do_not_matter(
    unit: float, distribution: str, two
) -> None:
    model = RegimeModel(distribution=distribution)
    fit, other = model.fit(two["return"]), model.fit(two["return"] * unit + unit)
    np.testing.assert_allclose(other.probabilities, fit.probabilities, atol=1e-4)
    np.testing.assert_allclose(other.forecast(3).variance / unit**2, fit.forecast(3).variance, 1e-4)
    gap = len(two) * np.log(unit)
    for name, times in (("log_likelihood", 1), ("bic", -2), ("constant_bic", -2)):
        first, second = (getattr(one.diagnostics, name) for one in (fit, other))
        assert second + times * gap == pytest.approx(first, abs=5e-3)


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


@pytest.mark.parametrize("distribution", ["normal", "t"])
def test_a_constant_variance_gives_a_warning(distribution: str) -> None:
    calm = pd.Series(np.random.default_rng(3).normal(0, 0.01, 1000))
    with pytest.warns(ModelWarning, match="constant variance"):
        RegimeModel(distribution=distribution).fit(calm)


def test_the_mean_variance_of_normal_regimes_is_the_one_of_the_returns(extreme) -> None:
    """Student t shocks do not keep this property."""
    returns = extreme["return"]
    for distribution, same in (("normal", True), ("t", False)):
        fit = RegimeModel(distribution=distribution).fit(returns)
        mean = (fit.regimes["share"] * fit.regimes["variance"]).sum()
        around = ((returns - fit.parameters["mu"]) ** 2).mean()
        assert bool(np.isclose(mean, around, rtol=1e-4, atol=0)) is same


def test_other_tails_give_a_student_distribution_the_wrong_variance() -> None:
    """docs/regimes.md quotes these numbers."""
    shocks = stats.laplace.ppf((np.arange(20_000) + 0.5) / 20_000, scale=0.5**0.5)
    assert shocks.var() == pytest.approx(1, abs=0.002)
    nu, _, scale = stats.t.fit(shocks, floc=0)
    assert nu == pytest.approx(3.3, abs=0.05)
    assert scale**2 * nu / (nu - 2) == pytest.approx(1.18, abs=0.005)


def test_a_matched_variance_has_the_level_of_the_returns(likely, matched, unexpected) -> None:
    level = ((unexpected - unexpected.mean()) ** 2).mean()
    assert likely.conditional_variance.mean() / level > 1.1
    assert matched.conditional_variance.mean() / level == pytest.approx(1, abs=0.03)


def test_each_regime_takes_the_variance_of_its_returns(likely, matched, unexpected) -> None:
    squares = (unexpected - likely.parameters["mu"]) ** 2
    weights = likely.smoothed()
    variances = weights.mul(squares, axis=0).sum() / weights.sum()
    np.testing.assert_allclose(matched.regimes["variance"], variances, rtol=1e-9)
    # Together, the regimes then have the variance of the returns, as with normal shocks.
    together = matched.regimes["variance"] @ matched.regimes["share"]
    assert together == pytest.approx(squares.mean(), rel=1e-9)
    for name, factor in (variances / likely.regimes["variance"]).items():
        assert matched.parameters[f"factor[{name}]"] == pytest.approx(factor, rel=1e-9)
        assert f"factor[{name}]" not in likely.parameters


def test_a_matched_variance_leaves_the_probabilities(likely, matched, unexpected) -> None:
    assert matched.diagnostics == likely.diagnostics
    variances = matched.regimes["variance"].to_numpy()
    # On other returns too, the probabilities come from the most likely variances.
    other = unexpected.iloc[1000:2000]
    for before, after in ((likely, matched), (likely.apply(other), matched.apply(other))):
        pd.testing.assert_frame_equal(before.probabilities, after.probabilities)
        pd.testing.assert_frame_equal(before.smoothed(), after.smoothed())
        for name in ("duration", "share", "began"):
            pd.testing.assert_series_equal(before.regimes[name], after.regimes[name])
        next_day = before.probabilities.iloc[-100:] @ before.transitions.to_numpy() @ variances
        np.testing.assert_allclose(after.rolling_forecast(5, 100)[1], next_day, rtol=1e-9)
        known = before.probabilities.iloc[:-1] @ before.transitions.to_numpy() @ variances
        np.testing.assert_allclose(after.conditional_variance.iloc[1:], known, rtol=1e-9)


def test_each_regime_can_have_its_own_shocks() -> None:
    """Calm days with extreme shocks, and volatile days with normal ones."""
    known = simulate_regimes(4000, [1e-4, 6.25e-4], [[0.99, 0.01], [0.04, 0.96]], seed=11)
    generator, high = np.random.default_rng(12), known["regime"] == "high"
    normal, extreme = generator.standard_normal(4000), generator.standard_t(3, 4000) / 3**0.5
    returns = pd.Series(np.where(high, 0.025 * normal, 0.01 * extreme), known.index)
    truth = (returns**2).groupby(known["regime"], observed=True).mean()
    fit = RegimeModel(distribution="t", match_variance=True).fit(returns)
    # Not closer, because the most extreme calm days look like volatile ones.
    for name in ("low", "high"):
        assert fit.regimes["variance"][name] == pytest.approx(truth[name], rel=0.2)
    # A single factor for both regimes could not do it.
    assert fit.parameters["factor[low]"] > 1.5 * fit.parameters["factor[high]"]


def test_regimes_stay_sorted_when_their_variances_change() -> None:
    """The first half looks calmer, but a few days move so much that its variance is higher."""
    moves = np.random.default_rng(1).standard_normal((2, 600)) * [[0.01], [0.02]]
    moves[0, ::50] = 0.2
    returns = pd.Series(moves.ravel())
    fit = RegimeModel(distribution="t", match_variance=True).fit(returns)
    assert fit.regimes["variance"].is_monotonic_increasing
    assert fit.smoothed()["low"].iloc[610:1190].mean() > 0.99
    again = fit.apply(returns)
    pd.testing.assert_frame_equal(again.probabilities, fit.probabilities)


def test_only_student_t_shocks_need_a_matched_variance(unexpected) -> None:
    fit = RegimeModel().fit(unexpected)
    squares = (unexpected - fit.parameters["mu"]) ** 2 / fit.conditional_variance
    assert squares.mean() == pytest.approx(1, abs=0.03)
    with pytest.raises(ModelError, match="normal shocks already"):
        RegimeModel(match_variance=True)


def test_extreme_shocks_are_not_regimes() -> None:
    """With normal shocks, the model takes them for a volatile regime."""
    returns = pd.Series(np.random.default_rng(3).standard_t(4, 2000) * 0.01)
    normal = RegimeModel().fit(returns)
    assert normal.diagnostics.bic < normal.diagnostics.constant_bic - 50
    with pytest.warns(ModelWarning, match="constant variance"):
        student = RegimeModel(distribution="t").fit(returns)
    assert student.diagnostics.bic < normal.diagnostics.bic
    likelihood = stats.t.logpdf(returns, *stats.t.fit(returns)).sum()
    assert student.diagnostics.constant_bic == pytest.approx(
        -2 * likelihood + 3 * np.log(2000), abs=0.01
    )


def test_student_shocks_find_the_number_of_regimes_when_returns_are_extreme(extreme) -> None:
    best = {
        distribution: min(
            (2, 3),
            key=lambda number: (
                RegimeModel(number, distribution=distribution)
                .fit(extreme["return"])
                .diagnostics.bic
            ),
        )
        for distribution in ("normal", "t")
    }
    assert best == {"normal": 3, "t": 2}


def test_both_distributions_agree_on_normal_returns(fit, two) -> None:
    student = RegimeModel(distribution="t").fit(two["return"])
    assert student.parameters["nu"] > 30
    np.testing.assert_allclose(student.probabilities, fit.probabilities, atol=0.05)
    assert student.diagnostics.log_likelihood >= fit.diagnostics.log_likelihood - 0.5
    assert student.diagnostics.bic > fit.diagnostics.bic


def test_shocks_without_a_variance_are_refused() -> None:
    returns = pd.Series(np.random.default_rng(1).standard_t(1.2, 1000) * 0.01)
    with pytest.raises(ConvergenceError, match="no variance"):
        RegimeModel(distribution="t").fit(returns)


@pytest.mark.parametrize("seed", range(3))
def test_returns_without_any_extreme_value_are_accepted(seed: int) -> None:
    """Their estimate has the largest number of degrees of freedom."""
    levels = np.where(market(2, 3000, seed)["regime"] == "high", 0.03, 0.01)
    returns = pd.Series(levels * np.random.default_rng(seed).uniform(-1, 1, 3000))
    fit = RegimeModel(distribution="t").fit(returns)
    assert fit.parameters["nu"] == pytest.approx(500)


@pytest.mark.parametrize("distribution", ["normal", "t"])
def test_returns_that_repeat_one_value_are_refused(distribution: str, two) -> None:
    """Their likelihood is infinite in a regime that never moves."""
    returns = two["return"].where(np.arange(len(two)) % 3 > 0, 0.0)
    with pytest.raises(ConvergenceError, match="hardly moves"):
        RegimeModel(distribution=distribution).fit(returns)


@pytest.mark.parametrize("distribution", ["normal", "t"])
@pytest.mark.parametrize("regimes", [2, 3, 4])
def test_one_extreme_return_does_not_stop_the_estimation(
    regimes: int, distribution: str, two
) -> None:
    returns = two["return"].iloc[:1500].copy()
    returns.iloc[700] = -0.5
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fit = RegimeModel(regimes, distribution=distribution).fit(returns)
    assert np.isfinite(fit.smoothed()).all(axis=None)


@pytest.mark.parametrize("regimes", [1, 5, 2.5, "2", None])
def test_impossible_number_of_regimes(regimes) -> None:
    with pytest.raises(ModelError, match="regimes must be"):
        RegimeModel(regimes)


def test_impossible_mean() -> None:
    with pytest.raises(ModelError, match="mean must be"):
        RegimeModel(mean="median")


def test_impossible_distribution() -> None:
    with pytest.raises(ModelError, match="distribution must be"):
        RegimeModel(distribution="student")


def test_the_name_gives_the_distribution() -> None:
    assert RegimeModel(3, distribution="t").name == "HMM(3)-t"
    assert RegimeModel(mean="zero", distribution="t").name == "HMM(2)-t, zero mean"
    matched = RegimeModel(mean="zero", distribution="t", match_variance=True)
    assert matched.name == "HMM(2)-t, zero mean, matched variance"


def test_more_regimes_need_more_returns(two) -> None:
    with pytest.raises(ModelError, match="at least 400"):
        RegimeModel(4).fit(two["return"].iloc[:399])


def test_regimes_are_compared_with_the_other_models(two) -> None:
    returns = two["return"].iloc[:1600]
    models = [
        GARCHModel(),
        RegimeModel(),
        RegimeModel(distribution="t"),
        RegimeModel(distribution="t", match_variance=True),
    ]
    result = walk_forward(models, returns, horizon=5, train_size=1000, refit_every=250)
    names = ["GARCH(1,1)", "HMM(2)", "HMM(2)-t", "HMM(2)-t, matched variance"]
    assert list(result.variance.columns.unique("model")) == names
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


def test_simulated_shocks_can_be_extreme() -> None:
    normal, extreme = market(2, 50_000), market(2, 50_000, distribution="t")
    pd.testing.assert_series_equal(normal["regime"], extreme["regime"])
    calm = extreme["return"][extreme["regime"] == "low"]
    assert calm.var() == pytest.approx(VARIANCES[0], rel=0.05)
    scale = (VARIANCES[0] * (NU - 2) / NU) ** 0.5
    assert stats.kstest(calm, stats.t(NU, 5e-4, scale).cdf).pvalue > 0.01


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
        ({"nu": 2.0}, "nu must be above 2"),
        ({"nu": np.inf}, "and finite. Leave it out for normal shocks"),
    ],
)
def test_impossible_markets_are_refused(change: dict, message: str) -> None:
    settings = {"size": 10, "variances": [1.0, 2.0], "transitions": MOVES[2]}
    with pytest.raises(ModelError, match=message):
        simulate_regimes(**settings | change)
