import math
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from arch.utility.exceptions import StartingValueWarning

from volatilitylab.core import (
    ConvergenceError,
    FittedVolatilityModel,
    ModelError,
    ModelWarning,
    VarianceForecast,
    VolatilityModel,
)
from volatilitylab.regimes import BreakModel, RegimeModel
from volatilitylab.volatility import (
    EWMA,
    APARCHModel,
    EGARCHModel,
    GARCHModel,
    GJRGARCHModel,
    HistoricalVolatility,
)
from volatilitylab.volatility.garch import (
    _FADING,
    _STARTS,
    LOWEST_POWER,
    _error_growth,
    _most_likely,
    _persistence,
    _Specification,
    _start,
)

MODELS = [
    HistoricalVolatility(),
    EWMA(),
    GARCHModel(),
    GARCHModel(distribution="t", match_variance=True),
    GJRGARCHModel(),
    EGARCHModel(),
    APARCHModel(),
    BreakModel(),
    RegimeModel(),
]


@pytest.fixture(scope="module")
def garch(simulated):
    return GARCHModel().fit(simulated)


@pytest.fixture(scope="module")
def egarch(simulated):
    return EGARCHModel().fit(simulated)


@pytest.fixture(scope="module")
def gjr(asymmetric):
    return GJRGARCHModel().fit(asymmetric)


@pytest.fixture(scope="module")
def aparch(asymmetric):
    return APARCHModel().fit(asymmetric)


def expected_value(function) -> float:
    """Integrate a function of a standard normal shock."""
    z = np.linspace(-10, 10, 200_001)
    return float(np.trapezoid(np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi) * function(z), z))


def test_historical_variance_matches_the_formula(simulated) -> None:
    fit = HistoricalVolatility(21).fit(simulated)
    last = [float(value) for value in simulated.iloc[-21:]]
    mean = math.fsum(last) / 21
    expected = math.fsum((value - mean) ** 2 for value in last) / 20
    assert fit.forecast(3).variance.to_list() == pytest.approx([expected] * 3, rel=1e-12)


def test_a_window_that_is_just_full_gives_a_forecast(simulated) -> None:
    returns = simulated.iloc[:21]
    fit = HistoricalVolatility(21).fit(returns)
    expected = math.fsum((returns - returns.mean()) ** 2) / 20
    assert fit.forecast(2).variance.to_list() == pytest.approx([expected] * 2, rel=1e-12)
    assert fit.conditional_variance.empty


def test_ewma_matches_the_explicit_weighted_sum(simulated) -> None:
    decay, warmup = 0.94, 20
    returns = simulated.iloc[:300]
    squares = [float(value) ** 2 for value in returns]
    later = squares[warmup:]
    expected = decay ** len(later) * math.fsum(squares[:warmup]) / warmup + math.fsum(
        (1 - decay) * decay ** (len(later) - 1 - step) * square for step, square in enumerate(later)
    )
    assert EWMA(decay, warmup).fit(returns).next_variance == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("model", [HistoricalVolatility(), EWMA()], ids=str)
def test_conditional_variance_is_the_forecast_made_the_day_before(model, simulated) -> None:
    returns = simulated.iloc[:200]
    path = model.fit(returns).conditional_variance
    earlier = model.fit(returns.iloc[:150]).forecast(1).variance.iloc[0]
    assert path.loc[returns.index[150]] == pytest.approx(earlier, rel=1e-12)


def test_garch_recovers_known_parameters(garch) -> None:
    assert garch.parameters["alpha[1]"] == pytest.approx(0.08, abs=0.015)
    assert garch.parameters["beta[1]"] == pytest.approx(0.90, abs=0.02)
    assert garch.parameters["omega"] == pytest.approx(2e-6, rel=0.35)
    assert garch.diagnostics.persistence == pytest.approx(0.98, abs=0.01)


def test_garch_forecast_matches_our_recursion(garch, simulated) -> None:
    p = garch.parameters
    path = garch.conditional_variance.to_numpy()
    shocks = simulated.to_numpy() - p["mu"]
    step = p["omega"] + p["alpha[1]"] * shocks[:-1] ** 2 + p["beta[1]"] * path[:-1]
    np.testing.assert_allclose(path[1:], step, rtol=1e-10)

    value = p["omega"] + p["alpha[1]"] * shocks[-1] ** 2 + p["beta[1]"] * path[-1]
    expected = [value]
    for _ in range(9):
        value = p["omega"] + (p["alpha[1]"] + p["beta[1]"]) * value
        expected.append(value)
    np.testing.assert_allclose(garch.forecast(10).variance, expected, rtol=1e-10)


def test_egarch_forecast_matches_our_recursion(egarch, simulated) -> None:
    p = egarch.parameters
    path = egarch.conditional_variance.to_numpy()
    z = (simulated.to_numpy() - p["mu"]) / np.sqrt(path)
    log_next = (
        p["omega"]
        + p["alpha[1]"] * (np.abs(z) - np.sqrt(2 / np.pi))
        + p["gamma[1]"] * z
        + p["beta[1]"] * np.log(path)
    )
    np.testing.assert_allclose(path[1:], np.exp(log_next[:-1]), rtol=1e-10)
    assert egarch.forecast(1).variance.iloc[0] == pytest.approx(np.exp(log_next[-1]), rel=1e-10)


def test_egarch_simulation_is_reproducible(egarch, simulated) -> None:
    first = egarch.forecast(5, seed=7, simulations=2000)
    again = EGARCHModel().fit(simulated).forecast(5, seed=7, simulations=2000)
    other = egarch.forecast(5, seed=8, simulations=2000)
    pd.testing.assert_series_equal(first.variance, again.variance, check_exact=True)
    assert not first.variance.equals(other.variance)
    assert (first.method, first.seed, first.simulations) == ("simulation", 7, 2000)
    assert egarch.forecast(1).method == "analytic"


def test_egarch_simulation_agrees_with_numerical_integration(egarch) -> None:
    p = egarch.parameters
    first = egarch.forecast(1).variance.iloc[0]

    def second(z: np.ndarray) -> np.ndarray:
        shock = p["alpha[1]"] * (np.abs(z) - np.sqrt(2 / np.pi)) + p["gamma[1]"] * z
        return np.exp(p["omega"] + p["beta[1]"] * np.log(first) + shock)

    simulated = egarch.forecast(2, simulations=100_000).variance.iloc[1]
    assert simulated == pytest.approx(expected_value(second), rel=0.005)


def test_gjr_recovers_known_parameters(gjr) -> None:
    assert gjr.parameters["alpha[1]"] == pytest.approx(0.03, abs=0.015)
    assert gjr.parameters["gamma[1]"] == pytest.approx(0.10, abs=0.03)
    assert gjr.parameters["beta[1]"] == pytest.approx(0.90, abs=0.02)
    assert gjr.diagnostics.persistence == pytest.approx(0.98, abs=0.01)


def test_gjr_forecast_matches_our_recursion(gjr, asymmetric) -> None:
    p = gjr.parameters
    path = gjr.conditional_variance.to_numpy()
    shocks = asymmetric.to_numpy() - p["mu"]
    reaction = p["alpha[1]"] + p["gamma[1]"] * (shocks < 0)
    step = p["omega"] + reaction * shocks**2 + p["beta[1]"] * path
    np.testing.assert_allclose(path[1:], step[:-1], rtol=1e-10)

    expected = [step[-1]]
    for _ in range(9):
        persistence = p["alpha[1]"] + p["gamma[1]"] / 2 + p["beta[1]"]
        expected.append(p["omega"] + persistence * expected[-1])
    np.testing.assert_allclose(gjr.forecast(10).variance, expected, rtol=1e-10)


def test_aparch_forecast_matches_our_recursion(aparch, asymmetric) -> None:
    p = aparch.parameters
    delta = p["delta"]
    path = aparch.conditional_variance.to_numpy()
    shocks = asymmetric.to_numpy() - p["mu"]
    power = (
        p["omega"]
        + p["alpha[1]"] * (np.abs(shocks) - p["gamma[1]"] * shocks) ** delta
        + p["beta[1]"] * path ** (delta / 2)
    )
    np.testing.assert_allclose(path[1:], power[:-1] ** (2 / delta), rtol=1e-8)
    assert aparch.forecast(1).variance.iloc[0] == pytest.approx(power[-1] ** (2 / delta), rel=1e-8)


def test_aparch_simulation_agrees_with_numerical_integration(aparch) -> None:
    p = aparch.parameters
    delta = p["delta"]
    first = aparch.forecast(1).variance.iloc[0]

    def reaction(z: np.ndarray) -> np.ndarray:
        return p["alpha[1]"] * (np.abs(z) - p["gamma[1]"] * z) ** delta + p["beta[1]"]

    second = expected_value(
        lambda z: (p["omega"] + reaction(z) * first ** (delta / 2)) ** (2 / delta)
    )
    forecast = aparch.forecast(2, simulations=100_000)
    assert forecast.method == "simulation"
    assert forecast.variance.iloc[1] == pytest.approx(second, rel=0.005)
    assert aparch.diagnostics.persistence == pytest.approx(expected_value(reaction), rel=1e-6)


@pytest.mark.parametrize(
    "model",
    [
        EGARCHModel(3, 1, 2),
        EGARCHModel(1, 2, 0),
        EGARCHModel(distribution="t"),
        APARCHModel(2, 1, 2),
        APARCHModel(1, 0, 3),
        APARCHModel(distribution="t"),
    ],
    ids=str,
)
def test_simulated_variances_agree_with_arch(model, asymmetric) -> None:
    """Our simulation shares its shocks between dates, the one of ``arch`` does not."""
    fit = model.fit(asymmetric.iloc[:2000])
    ours = fit.rolling_forecast(4, 3, seed=1, simulations=100_000)
    generator, degrees = np.random.default_rng(2), fit.parameters.get("nu")
    scale = 1.0 if degrees is None else math.sqrt((degrees - 2) / degrees)

    def shocks(size: tuple[int, int]) -> np.ndarray:
        if degrees is None:
            return generator.standard_normal(size)
        return generator.standard_t(degrees, size) * scale

    options = {"method": "simulation", "simulations": 100_000, "rng": shocks}
    theirs = fit._result.forecast(horizon=4, start=1997, **options).variance
    theirs /= fit._specification.scale**2
    np.testing.assert_allclose(ours, theirs, rtol=0.01)
    np.testing.assert_allclose(ours[1], theirs.iloc[:, 0], rtol=1e-9)


@pytest.mark.parametrize("model", [EGARCHModel(3, 1, 1), APARCHModel(3, 1, 1)], ids=str)
def test_long_memory_leaves_out_the_very_first_dates(model, asymmetric) -> None:
    fit = model.fit(asymmetric.iloc[:300])
    assert len(fit.rolling_forecast(1, 300)) == 300
    assert len(fit.rolling_forecast(2, 298)) == 298
    with pytest.raises(ModelError, match="only 298 dates"):
        fit.rolling_forecast(2, 299)


def test_aparch_persistence_with_student_t_shocks(asymmetric) -> None:
    fit = APARCHModel(distribution="t").fit(asymmetric.iloc[:3000])
    p = fit.parameters
    degrees = p["nu"]
    draws = np.random.default_rng(0).standard_t(degrees, 1_000_000)
    z = draws * np.sqrt((degrees - 2) / degrees)
    reaction = p["alpha[1]"] * (np.abs(z) - p["gamma[1]"] * z) ** p["delta"] + p["beta[1]"]
    assert fit.diagnostics.persistence == pytest.approx(reaction.mean(), rel=0.002)


def test_an_aparch_that_never_reacts_keeps_its_persistence() -> None:
    """With ``alpha = 0``, an infinite moment of the shocks plays no part."""
    raw = {"alpha[1]": 0.0, "beta[1]": 0.94, "delta": 4.0, "nu": 2.5}
    assert _persistence(raw, "aparch") == pytest.approx(0.94)
    assert _persistence(raw | {"alpha[1]": 0.01}, "aparch") == math.inf


@pytest.mark.parametrize("model", [EGARCHModel(), EGARCHModel(2, 1, 1)], ids=str)
@pytest.mark.parametrize("loss", [0.01, 0.05, 0.17])
def test_the_forecast_of_an_extreme_day_stays_the_same_later(model, loss: float, asymmetric):
    """``arch`` limits the variance of the past, but not the one of the next day."""
    calm = asymmetric.iloc[:1000] / 20
    broken = calm.copy()
    broken.iloc[900] = -loss
    for fit in (model.fit(calm), model.fit(broken)):
        then = fit.apply(broken.iloc[:901]).forecast(1).variance.iloc[0]
        for later in (fit.apply(broken), fit.apply(broken.iloc[:950])):
            row = later.rolling_forecast(1, 100).loc[broken.index[900], 1]
            assert row == pytest.approx(then, rel=1e-9)


@pytest.mark.parametrize("model", [GJRGARCHModel(), EGARCHModel(), APARCHModel()], ids=str)
def test_losses_raise_volatility_more_than_gains(model, asymmetric) -> None:
    fit = model.fit(asymmetric)
    after = {}
    for sign in (-1, 1):
        shocked = asymmetric.copy()
        shocked.iloc[-1] = sign * 0.03
        after[sign] = fit.apply(shocked).forecast(1).variance.iloc[0]
    assert after[-1] > 1.1 * after[1]


@pytest.mark.parametrize("model", MODELS, ids=str)
def test_apply_keeps_the_parameters_and_updates_the_state(model, asymmetric) -> None:
    earlier, later = asymmetric.iloc[:1500], asymmetric.iloc[:1501]
    fit = model.fit(earlier)
    applied = fit.apply(later)
    expected = fit.forecast(1).variance.iloc[0]
    assert applied.conditional_variance.iloc[-1] == pytest.approx(expected, rel=1e-12)
    assert applied.forecast(1).origin == later.index[-1]
    assert applied.forecast(1).variance.iloc[0] != expected
    assert fit.forecast(1).origin == earlier.index[-1]
    if hasattr(fit, "parameters"):
        assert applied.parameters == fit.parameters
        assert applied.diagnostics == fit.diagnostics


@pytest.mark.parametrize("model", MODELS, ids=str)
def test_rolling_forecast_matches_one_forecast_per_date(model, asymmetric) -> None:
    returns = asymmetric.iloc[:1000]
    fit = model.fit(returns)
    for horizon in (1, 4):
        table = fit.rolling_forecast(horizon, 3)
        assert list(table.index) == list(returns.index[-3:])
        assert list(table.columns) == list(range(1, horizon + 1))
        for back in range(3):
            earlier = fit.apply(returns.iloc[: 1000 - back]).forecast(horizon).variance
            np.testing.assert_allclose(table.iloc[-1 - back], earlier, rtol=1e-10)


@pytest.mark.parametrize("model", MODELS, ids=str)
@pytest.mark.parametrize("dates", [0, 100_000])
def test_impossible_number_of_dates(model, dates: int, asymmetric) -> None:
    with pytest.raises(ModelError, match="dates"):
        model.fit(asymmetric.iloc[:300]).rolling_forecast(1, dates)


@pytest.mark.parametrize("model", MODELS, ids=str)
def test_apply_on_the_same_returns_changes_nothing(model, asymmetric) -> None:
    returns = asymmetric.iloc[:1000]
    fit = model.fit(returns)
    pd.testing.assert_series_equal(
        fit.apply(returns).forecast(3).variance, fit.forecast(3).variance, rtol=1e-12
    )


@pytest.mark.parametrize(
    ("model", "name"),
    [
        (HistoricalVolatility(10), "HistoricalVolatility(10)"),
        (EWMA(0.97), "EWMA(0.97)"),
        (GARCHModel(2, 1), "GARCH(2,1)"),
        (GARCHModel(distribution="t"), "GARCH(1,1)-t"),
        (GARCHModel(mean="zero", distribution="t"), "GARCH(1,1)-t, zero mean"),
        (GARCHModel(distribution="t", match_variance=True), "GARCH(1,1)-t, matched variance"),
        (GJRGARCHModel(), "GJR-GARCH(1,1,1)"),
        (
            GJRGARCHModel(mean="zero", distribution="t", match_variance=True),
            "GJR-GARCH(1,1,1)-t, zero mean, matched variance",
        ),
        (EGARCHModel(), "EGARCH(1,1,1)"),
        (APARCHModel(), "APARCH(1,1,1)"),
        (APARCHModel(distribution="t", free_power=True), "APARCH(1,1,1)-t, free power"),
        (RegimeModel(), "HMM(2)"),
        (RegimeModel(3, mean="zero"), "HMM(3), zero mean"),
        (BreakModel(), "GARCH(1,1)-t with breaks"),
        (BreakModel(mean="zero"), "GARCH(1,1)-t with breaks, zero mean"),
    ],
)
def test_names_describe_the_configuration(model, name: str, simulated) -> None:
    assert model.name == name
    assert model.fit(simulated.iloc[:300]).forecast(1).model == name


def test_student_t_forecasts_are_reproducible(simulated) -> None:
    fit = EGARCHModel(distribution="t").fit(simulated.iloc[:2000])
    pd.testing.assert_series_equal(fit.forecast(4).variance, fit.forecast(4).variance)


@pytest.mark.parametrize("model", MODELS, ids=str)
def test_every_model_respects_the_contract(model, simulated) -> None:
    returns = simulated.iloc[:1000]
    before = returns.copy()
    returns.attrs["periods_per_year"] = 365
    fit = model.fit(returns)
    forecast = fit.forecast(horizon=3)
    assert isinstance(model, VolatilityModel)
    assert isinstance(fit, FittedVolatilityModel)
    assert forecast.origin == returns.index[-1]
    assert list(forecast.variance.index) == [1, 2, 3]
    assert forecast.annualized_vol() == pytest.approx(math.sqrt(forecast.variance.mean() * 365))
    assert (fit.conditional_variance > 0).all()
    pd.testing.assert_series_equal(returns, before)


@pytest.mark.parametrize("model", MODELS, ids=str)
@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: s.to_list(), "pandas Series"),
        (lambda s: s.iloc[::-1], "sorted"),
        (lambda s: s.mask(s.index == s.index[5]), "missing"),
        (lambda s: s.iloc[:5], "at least"),
        (lambda s: s * 0, "constant"),
    ],
)
def test_unusable_returns_are_refused(model, change, message: str, simulated) -> None:
    with pytest.raises(ModelError, match=message):
        model.fit(change(simulated.iloc[:300]))


@pytest.mark.parametrize("horizon", [0, -1, 1.5, True])
def test_bad_horizon(horizon, garch) -> None:
    with pytest.raises(ModelError, match="horizon"):
        garch.forecast(horizon)


@pytest.mark.parametrize(
    "build",
    [
        lambda: HistoricalVolatility(1),
        lambda: EWMA(1.0),
        lambda: EWMA(0.9, 0),
        lambda: GARCHModel(p=0),
        lambda: EGARCHModel(o=-1),
        lambda: GJRGARCHModel(o=0),
        lambda: GJRGARCHModel(match_variance=True),
        lambda: APARCHModel(p=1, o=2),
    ],
)
def test_bad_configuration(build) -> None:
    with pytest.raises(ModelError):
        build()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"convergence_flag": 9}, "code 9"),
        ({"params": {"omega": math.nan}}, "not finite"),
        ({"loglikelihood": -1e9}, "constant variance"),
        ({"loglikelihood": math.nan}, "constant variance"),
    ],
)
def test_no_usable_estimate_is_an_error(
    change: dict, message: str, monkeypatch: pytest.MonkeyPatch, simulated
) -> None:
    usable = {"convergence_flag": 0, "params": {"omega": 1.0}, "loglikelihood": 0.0}
    starts = []

    def fit(starting_values, **options) -> SimpleNamespace:
        starts.append(starting_values)
        return SimpleNamespace(**usable | change)

    model = SimpleNamespace(fit=fit)
    monkeypatch.setattr("volatilitylab.volatility.garch.arch_model", lambda *a, **k: model)
    with pytest.raises(ConvergenceError, match=message):
        GARCHModel().fit(simulated)
    assert starts[0] is None
    assert len(starts) == 1 + len(_STARTS["garch"]) + 1  # the last resort comes after the others


UNITS = [
    GARCHModel(),
    GARCHModel(distribution="t"),
    GARCHModel(distribution="t", match_variance=True),
    GJRGARCHModel(),
    EGARCHModel(),
    APARCHModel(),
]


@pytest.mark.parametrize("unit", [0.001, 100.0])
@pytest.mark.parametrize("model", UNITS, ids=lambda model: model.name)
def test_the_unit_of_the_returns_does_not_matter(model, unit: float, simulated) -> None:
    """Returns of 0.001% a day, such as those of a short bond, or in percent."""
    if model.distribution == "t":
        simulated = simulated / np.random.default_rng(0).chisquare(5, len(simulated)) ** 0.5
    first, second = model.fit(simulated), model.fit(simulated * unit)
    np.testing.assert_allclose(
        second.forecast(5).variance / unit**2, first.forecast(5).variance, rtol=1e-4
    )
    for name in set(first.parameters) - {"mu", "omega"}:
        assert second.parameters[name] == pytest.approx(first.parameters[name], abs=1e-3)
    likelihoods = [fit.diagnostics.log_likelihood for fit in (first, second)]
    gap = len(simulated) * math.log(unit)
    assert likelihoods[0] == pytest.approx(likelihoods[1] + gap, abs=0.01)


def test_the_likelihood_is_the_one_of_the_decimal_returns(garch, simulated) -> None:
    variance = garch.conditional_variance
    squares = (simulated - garch.parameters["mu"]) ** 2 / variance
    expected = -(np.log(2 * math.pi * variance) + squares).sum() / 2
    assert garch.diagnostics.log_likelihood == pytest.approx(expected, rel=1e-9)


@pytest.fixture(scope="module")
def unexpected() -> list[tuple[pd.Series, np.ndarray]]:
    """GARCH(1,1) paths with Laplace shocks, which no model expects, and the variances to forecast.

    The parameters are those of ``simulated``. The variances have one column per step, up to 21.
    """
    omega, alpha, beta = 2e-6, 0.08, 0.90
    usual, fading = omega / (1 - alpha - beta), (alpha + beta) ** np.arange(21)
    index, paths = pd.date_range("1980-01-01", periods=3000, freq="B"), []
    for seed in range(10):
        rng, variance = np.random.default_rng(seed), usual
        values, following = np.empty(len(index)), np.empty(len(index))
        for step in range(len(index)):
            values[step] = rng.laplace(scale=math.sqrt(variance / 2))
            variance = following[step] = omega + alpha * values[step] ** 2 + beta * variance
        truth = usual + (following[:, None] - usual) * fading
        paths.append((pd.Series(values, index), truth))
    return paths


def test_a_matched_variance_is_right_with_unexpected_shocks(unexpected) -> None:
    """The level is the ratio between the forecasts and the truth, at steps 1 and 21."""

    def level(matched: bool) -> np.ndarray:
        model, gaps = GARCHModel(distribution="t", match_variance=matched), []
        for returns, truth in unexpected:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ModelWarning)
                forecasts = model.fit(returns).rolling_forecast(21, 2500).to_numpy()
            gaps.append(np.log(forecasts / truth[-2500:]).mean(axis=0))
        return np.exp(np.mean(gaps, axis=0))[[0, 20]]

    likely, matched = level(matched=False), level(matched=True)
    assert likely[0] > 1.08
    assert likely[1] > 1.20
    assert matched[0] == pytest.approx(1, abs=0.05)
    assert matched[1] == pytest.approx(1, abs=0.10)


@pytest.mark.parametrize(
    "model",
    [GARCHModel(2, 1, distribution="t"), GJRGARCHModel(mean="zero", distribution="t")],
    ids=str,
)
def test_matching_multiplies_the_variance_by_the_mean_squared_shock(model, unexpected) -> None:
    returns = unexpected[0][0]
    likely, matched = model.fit(returns), replace(model, match_variance=True).fit(returns)
    squares = (returns - likely.parameters.get("mu", 0.0)) ** 2
    factor = float((squares / likely.conditional_variance).mean())
    assert factor < 0.95
    assert matched.parameters["factor"] == pytest.approx(factor, rel=1e-9)
    for name, value in likely.parameters.items():
        grows = name.startswith(("omega", "alpha", "gamma"))
        assert matched.parameters[name] == pytest.approx(value * (factor if grows else 1), rel=1e-9)
    # Both start from the same variance, and this start fades.
    np.testing.assert_allclose(
        matched.conditional_variance.iloc[1000:],
        likely.conditional_variance.iloc[1000:] * factor,
        rtol=1e-6,
    )
    assert matched.diagnostics.persistence < likely.diagnostics.persistence
    assert matched.diagnostics.log_likelihood == likely.diagnostics.log_likelihood


def test_normal_shocks_already_match_the_variance(unexpected) -> None:
    returns, _ = unexpected[0]
    fit = GARCHModel().fit(returns)
    squares = (returns - fit.parameters["mu"]) ** 2 / fit.conditional_variance
    assert squares.mean() == pytest.approx(1, abs=2e-3)
    with pytest.raises(ModelError, match="normal shocks already"):
        GARCHModel(match_variance=True)


@pytest.mark.parametrize("mean", ["constant", "zero"])
@pytest.mark.parametrize("distribution", ["normal", "t"])
@pytest.mark.parametrize(
    ("kind", "lags"),
    [
        ("garch", (1, 0, 0)),
        ("garch", (1, 0, 1)),
        ("garch", (2, 1, 2)),
        ("egarch", (2, 1, 2)),
        ("aparch", (1, 0, 1)),
        ("aparch", (2, 1, 2)),
    ],
)
def test_arch_accepts_every_start(kind, lags, distribution, mean, simulated) -> None:
    specification = _Specification("model", kind, lags, mean, distribution, scale=100.0)
    model = specification.on(simulated.iloc[:100])
    for point in (*_STARTS[kind], _FADING):
        if point[-1] < LOWEST_POWER:
            specification = replace(specification, free_power=True)
            model = specification.on(simulated.iloc[:100])
        start = _start(specification, 0.0, 100, point)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            warnings.simplefilter("error", StartingValueWarning)
            result = model.fit(disp="off", starting_values=start, options={"maxiter": 1})
        assert len(result.params) == len(start)


def ending(*likelihoods: float) -> SimpleNamespace:
    """A model whose searches end one after the other on these log-likelihoods. NaN is unusable."""
    left = list(likelihoods)

    def fit(**options) -> SimpleNamespace:
        value = left.pop(0)
        parameters = pd.Series([0.0, 1.0, 0.1, 0.8], ["mu", "omega", "alpha[1]", "beta[1]"])
        return SimpleNamespace(convergence_flag=0, params=parameters, loglikelihood=value)

    return SimpleNamespace(fit=fit)


@pytest.mark.parametrize(
    ("likelihoods", "expected"),
    [
        # The three searches, then the one that starts beside the best estimate.
        ((10.0, 30.0, 20.0, 30.0), (30.0, 3, 1, True)),
        ((29.95, 30.0, 10.0, 30.0), (29.95, 3, 2, True)),  # as likely: the first one is kept
        ((30.0, 30.0, 30.0, 25.0), (30.0, 3, 3, False)),  # a last search that fails proves nothing
        ((math.nan, 10.0, math.nan, math.nan), (10.0, 1, 1, False)),  # nothing confirms it
        ((10.0, 10.0, 10.0, 12.0, 12.0), (12.0, 4, 1, True)),  # the last search still climbed
        ((10.0, 10.0, 10.0, 12.0, 14.0, 16.0), (16.0, 6, 1, False)),
        ((math.nan, math.nan, math.nan, 10.0, 10.0), (10.0, 1, 1, True)),  # the last resort
    ],
)
def test_the_most_likely_estimate_is_kept(likelihoods, expected) -> None:
    specification = _Specification("model", "garch", (1, 0, 1), "constant", "normal")
    result, *others = _most_likely(ending(*likelihoods), specification, 0.0, 10)
    assert (result.loglikelihood, *others) == expected


def test_an_estimate_that_nothing_confirms_gives_a_warning(
    monkeypatch: pytest.MonkeyPatch, simulated
) -> None:
    monkeypatch.setattr("volatilitylab.volatility.garch.CONFIRMATIONS", 0)
    with pytest.warns(ModelWarning, match="did not confirm"):
        fit = GARCHModel().fit(simulated)
    assert not fit.diagnostics.local_maximum


def moving(seed: int, reaction: tuple[float, float, float], degrees: int) -> pd.Series:
    """Returns of a GJR-GARCH with these alpha, gamma and beta, and Student t shocks."""
    (alpha, gamma, beta), rng = reaction, np.random.default_rng(seed)
    shocks = rng.standard_t(degrees, 1500) * math.sqrt((degrees - 2) / degrees)
    variance, values = 1.0, np.empty(1500)
    for step, shock in enumerate(shocks):
        values[step] = math.sqrt(variance) * shock
        variance = 1 - alpha - gamma / 2 - beta + beta * variance
        variance += (alpha + gamma * (shock < 0)) * values[step] ** 2
    return pd.Series(values[500:] / 100, pd.bdate_range("2015-01-01", periods=1000))


@pytest.mark.parametrize(
    ("model", "seed", "best"),
    [
        (GARCHModel(), 36, 3151.79),
        (GJRGARCHModel(), 58, 3130.06),
        (EGARCHModel(), 13, 3062.14),
        (APARCHModel(), 19, 3021.79),
    ],
    ids=str,
)
def test_the_first_peak_is_not_always_the_estimate(model, seed: int, best: float) -> None:
    """The first search ends 2, 6, 17 and 17 below ``best``, the highest log-likelihood known."""
    fit = model.fit(moving(seed, (0.01, 0.0, 0.985), 5))
    assert fit.diagnostics.log_likelihood == pytest.approx(best, abs=0.1)
    assert fit.diagnostics.agreeing < fit.diagnostics.searches
    assert fit.diagnostics.local_maximum


@pytest.mark.parametrize(
    ("model", "seed", "best"),
    [
        (GARCHModel(), 92, 3231.33),
        (EGARCHModel(), 27, 3364.55),
        (APARCHModel(), 92, 3231.38),
    ],
    ids=str,
)
def test_agreeing_searches_can_miss_a_slow_peak(model, seed: int, best: float) -> None:
    """Without a slow start, three searches agree on an estimate 4 to 8 lower."""
    fit = model.fit(moving(seed, (0.01, 0.0, 0.985), 5))
    assert fit.diagnostics.log_likelihood == pytest.approx(best, abs=0.1)
    assert fit.diagnostics.agreeing == 1


@pytest.mark.parametrize(
    ("model", "seed"),
    [
        (GARCHModel(), 36),
        (GJRGARCHModel(), 58),
        (EGARCHModel(), 13),
        (APARCHModel(), 14),
        (APARCHModel(), 19),
    ],
    ids=str,
)
def test_rounding_does_not_move_the_forecast(model, seed: int) -> None:
    """Another processor changes the last digits. With a power below 1, APARCH moved by 10%."""
    returns = moving(seed, (0.01, 0.0, 0.985), 5)
    forecast = model.fit(returns).forecast(1).variance.iloc[0]
    for draw in range(3):
        noise = np.random.default_rng(draw).normal(scale=1e-14, size=len(returns))
        other = model.fit(returns * (1 + noise)).forecast(1).variance.iloc[0]
        assert other == pytest.approx(forecast, rel=0.01)


def test_the_power_of_aparch_is_one_or_more_unless_it_is_free() -> None:
    """The most likely power is below 1 here, where the likelihood has many peaks."""
    returns = moving(26, (0.01, 0.0, 0.985), 5)
    usual, free = APARCHModel().fit(returns), APARCHModel(free_power=True).fit(returns)
    assert usual.parameters["delta"] == pytest.approx(1)
    assert 0.05 <= free.parameters["delta"] < 0.9
    assert free.diagnostics.log_likelihood > usual.diagnostics.log_likelihood + 0.5
    assert (usual.model, free.model) == ("APARCH(1,1,1)", "APARCH(1,1,1), free power")


def test_a_free_power_above_one_changes_nothing(asymmetric, aparch) -> None:
    fit = APARCHModel(free_power=True).fit(asymmetric)
    assert aparch.parameters["delta"] > 1.1
    assert fit.diagnostics.log_likelihood == pytest.approx(
        aparch.diagnostics.log_likelihood, abs=0.1
    )
    assert fit.forecast(1).variance.iloc[0] == pytest.approx(
        aparch.forecast(1).variance.iloc[0], rel=0.01
    )


def test_a_start_that_arch_refuses_is_not_a_search(
    monkeypatch: pytest.MonkeyPatch, simulated
) -> None:
    """``arch`` then starts from its own point, which would count the same search twice."""
    expected = GARCHModel().fit(simulated).diagnostics
    impossible = (0.60, 0.0, 0.60, 2.0)  # a persistence of 1.2
    monkeypatch.setitem(_STARTS, "garch", (*_STARTS["garch"], impossible))
    assert GARCHModel().fit(simulated).diagnostics == expected


def calm(seed: int, count: int = 1000) -> pd.Series:
    """Returns whose variance never changes, so the likelihood says little about the parameters."""
    values = np.random.default_rng(seed).normal(0, 0.007, count)
    return pd.Series(values, index=pd.bdate_range("2015-01-01", periods=count))


@pytest.mark.parametrize(
    ("model", "seed"), [(EGARCHModel(), 75), (APARCHModel(), 15), (APARCHModel(), 26)], ids=str
)
def test_a_calm_market_has_an_estimate(model, seed: int) -> None:
    variance = model.fit(calm(seed)).forecast(1).variance.iloc[0]
    assert variance == pytest.approx(0.007**2, rel=0.5)


def falling(seed: int, count: int = 1000) -> pd.Series:
    """Returns whose volatility falls steadily for 1000 days, as in US stocks from 1990 to 1994."""
    volatility = np.interp(np.arange(count), [0, 999], [0.012, 0.005])
    values = np.random.default_rng(seed).normal(0, volatility)
    return pd.Series(values, index=pd.bdate_range("2015-01-01", periods=count))


@pytest.mark.parametrize(
    ("returns", "volatility"),
    [
        (calm(7, 1250), 0.007),
        (calm(73, 1250), 0.007),
        (falling(2, 1250), 0.005),
        (falling(4, 1250), 0.005),
    ],
    ids=["calm-7", "calm-73", "falling-2", "falling-4"],
)
def test_egarch_forecasts_do_not_collapse_later(returns: pd.Series, volatility: float) -> None:
    later = EGARCHModel().fit(returns.iloc[:1000]).apply(returns).rolling_forecast(1, 250)[1]
    assert later.between(volatility**2 / 3, volatility**2 * 3).all()


@pytest.mark.parametrize("model", [EGARCHModel(1, 1, 2), APARCHModel(1, 1, 2)], ids=str)
def test_later_returns_never_change_a_past_variance(model) -> None:
    """These models forecast two steps ahead from the variances of the last two days."""
    returns = falling(4, 1020)
    fit = model.fit(returns.iloc[:1000])
    returns.iloc[1000:] *= -5
    forecast = fit.apply(returns).rolling_forecast(3, 21).iloc[0]
    np.testing.assert_allclose(forecast, fit.forecast(3).variance, rtol=1e-12)


@pytest.mark.parametrize("model", [EGARCHModel(), EGARCHModel(2, 1, 2)], ids=str)
def test_egarch_stays_within_its_limits(model: EGARCHModel) -> None:
    fit = model.fit(falling(4))
    size = sum(value for name, value in fit.parameters.items() if name.startswith("alpha"))
    # The most likely parameters are on the two limits, which the search meets within 0.0001.
    assert size == pytest.approx(0, abs=1e-4)
    assert fit.diagnostics.persistence == pytest.approx(1 - 1 / 1000, abs=1e-4)


@pytest.mark.parametrize(
    ("alphas", "gammas", "betas"),
    [
        ((0.15,), (-0.10,), (0.95,)),
        ((-0.06,), (0.01,), (0.995,)),
        ((0.10, 0.05), (-0.10, 0.0), (0.50, 0.40)),
        ((-0.05, 0.02), (0.02, 0.03), (0.60, 0.39)),
    ],
)
def test_error_growth_matches_two_replays_of_an_egarch(alphas, gammas, betas) -> None:
    returns, lags = np.random.default_rng(0).normal(size=40), len(betas)

    def replay(error: float) -> np.ndarray:
        """Log variances when the first ones are wrong by ``error``."""
        logs = [error] * lags
        for now in range(lags, len(returns) + 1):
            past = np.array(logs[now - lags : now][::-1])
            shocks = returns[now - lags : now][::-1] * np.exp(-past / 2)
            logs.append(np.dot(alphas, abs(shocks)) + np.dot(gammas, shocks) + np.dot(betas, past))
        return np.array(logs)

    parameters = {
        f"{name}[{lag}]": value
        for name, values in {"alpha": alphas, "gamma": gammas, "beta": betas}.items()
        for lag, value in enumerate(values, start=1)
    }
    growth = _error_growth(parameters, returns * np.exp(-replay(0.0)[:-1] / 2))
    gap = np.abs(replay(1e-6) - replay(0.0))[-lags:].max() / 1e-6
    assert growth * (len(returns) - lags + 1) == pytest.approx(math.log(gap), rel=1e-3)


def test_high_persistence_warns(monkeypatch: pytest.MonkeyPatch, simulated) -> None:
    result = SimpleNamespace(
        convergence_flag=0,
        params=pd.Series({"omega": 0.01, "alpha[1]": 0.1, "beta[1]": 0.9}),
        loglikelihood=0.0,
    )
    model = SimpleNamespace(fit=lambda **options: result)
    monkeypatch.setattr("volatilitylab.volatility.garch.arch_model", lambda *a, **k: model)
    with pytest.warns(ModelWarning, match="persistence") as caught:
        GARCHModel(mean="zero").fit(simulated)
    assert len(caught) == 1


def test_apply_annualises_with_the_new_returns(simulated) -> None:
    earlier, later = simulated.iloc[:500].copy(), simulated.iloc[:600].copy()
    earlier.attrs["periods_per_year"], later.attrs["periods_per_year"] = 365, 252
    fit = GARCHModel().fit(earlier)
    assert fit.forecast(1).periods_per_year == 365
    assert fit.apply(later).forecast(1).periods_per_year == 252


def test_annualising_unknown_returns_needs_a_factor(garch) -> None:
    forecast = garch.forecast(2)
    with pytest.raises(ModelError, match="periods_per_year"):
        forecast.annualized_vol()
    assert forecast.annualized_vol(252) > 0
    assert "GARCH(1,1) forecast" in str(forecast)


def test_forecast_refuses_invalid_variance() -> None:
    with pytest.raises(ModelError, match="positive"):
        VarianceForecast("m", 0, pd.Series([1.0, 0.0], index=[1, 2]))
