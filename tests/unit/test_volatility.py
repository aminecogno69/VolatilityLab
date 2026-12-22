import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from volatilitylab.core import (
    ConvergenceError,
    FittedVolatilityModel,
    ModelError,
    ModelWarning,
    VarianceForecast,
    VolatilityModel,
)
from volatilitylab.volatility import EWMA, EGARCHModel, GARCHModel, HistoricalVolatility

MODELS = [HistoricalVolatility(), EWMA(), GARCHModel(), EGARCHModel()]


@pytest.fixture(scope="module")
def garch(simulated):
    return GARCHModel().fit(simulated)


@pytest.fixture(scope="module")
def egarch(simulated):
    return EGARCHModel().fit(simulated)


def test_historical_variance_matches_the_formula(simulated) -> None:
    fit = HistoricalVolatility(21).fit(simulated)
    last = [float(value) for value in simulated.iloc[-21:]]
    mean = math.fsum(last) / 21
    expected = math.fsum((value - mean) ** 2 for value in last) / 20
    assert fit.forecast(3).variance.to_list() == pytest.approx([expected] * 3, rel=1e-12)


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
    z = np.linspace(-10, 10, 200_001)
    density = np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi)
    shock = p["alpha[1]"] * (np.abs(z) - np.sqrt(2 / np.pi)) + p["gamma[1]"] * z
    expected = np.trapezoid(density * np.exp(p["omega"] + p["beta[1]"] * np.log(first) + shock), z)
    simulated = egarch.forecast(2, simulations=100_000).variance.iloc[1]
    assert simulated == pytest.approx(expected, rel=0.005)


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
        model.fit(change(simulated.iloc[:200]))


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
    ],
)
def test_bad_configuration(build) -> None:
    with pytest.raises(ModelError):
        build()


def test_non_convergence_is_an_error(monkeypatch: pytest.MonkeyPatch, simulated) -> None:
    failed = SimpleNamespace(convergence_flag=9)
    model = SimpleNamespace(fit=lambda **options: failed)
    monkeypatch.setattr("volatilitylab.volatility.garch.arch_model", lambda *a, **k: model)
    with pytest.raises(ConvergenceError, match="code 9"):
        GARCHModel().fit(simulated)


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


def test_annualising_unknown_returns_needs_a_factor(garch) -> None:
    forecast = garch.forecast(2)
    with pytest.raises(ModelError, match="periods_per_year"):
        forecast.annualized_vol()
    assert forecast.annualized_vol(252) > 0
    assert "GARCH(1,1) forecast" in str(forecast)


def test_forecast_refuses_invalid_variance() -> None:
    with pytest.raises(ModelError, match="positive"):
        VarianceForecast("m", 0, pd.Series([1.0, 0.0], index=[1, 2]))
