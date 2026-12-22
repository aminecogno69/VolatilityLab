import re

import numpy as np
import pandas as pd
import pytest
from arch.univariate import HARX

from volatilitylab.core import (
    FittedVolatilityModel,
    ModelError,
    ModelWarning,
    VolatilityModel,
)
from volatilitylab.forecasting import range_variance, walk_forward
from volatilitylab.volatility import GARCHModel, HARModel

LAGS = (1, 5, 22)


def simulate(size: int, seed: int = 0, noise: float = 8.0) -> tuple[pd.Series, pd.Series]:
    """Returns and their measured variance, whose mean follows a HAR model."""
    rng = np.random.default_rng(seed)
    variance = np.full(size + 22, 1e-4)
    for day in range(22, len(variance)):
        daily, weekly, monthly = (variance[day - lag : day].mean() for lag in LAGS)
        mean = 1e-5 + 0.35 * daily + 0.30 * weekly + 0.25 * monthly
        variance[day] = mean * rng.gamma(noise) / noise
    index = pd.date_range("2000-01-01", periods=size, name="session")
    measure = pd.Series(variance[22:], index=index, name="measure")
    returns = pd.Series(rng.standard_normal(size) * np.sqrt(variance[22:]), index=index)
    return returns, measure


@pytest.fixture(scope="module")
def history() -> tuple[pd.Series, pd.Series]:
    return simulate(1500)


def expected(values: np.ndarray, parameters: dict[str, float], horizon: int) -> list[float]:
    """Replay the model one day at a time, each forecast replacing the unknown variance."""
    path = list(values)
    for _ in range(horizon):
        reactions = [parameters[f"beta[{lag}]"] * sum(path[-lag:]) / lag for lag in LAGS]
        path.append(parameters["const"] + sum(reactions))
    return path[len(values) :]


def test_the_model_keeps_the_common_contract(history) -> None:
    returns, measure = history
    model = HARModel(measure)
    assert isinstance(model, VolatilityModel)
    assert isinstance(model.fit(returns), FittedVolatilityModel)
    assert model.name == "HAR(1,5,22) on measure"
    assert HARModel(measure, lags=(1, 7, 30)).name == "HAR(1,7,30) on measure"


def test_a_forecast_replays_the_formula(history) -> None:
    returns, measure = history
    fit = HARModel(measure).fit(returns)
    scaled = (measure * fit.parameters["scale"]).to_numpy()
    forecast = fit.forecast(10)
    np.testing.assert_allclose(
        forecast.variance, expected(scaled, dict(fit.parameters), 10), rtol=1e-10
    )
    assert (forecast.model, forecast.origin) == (fit.model, returns.index[-1])
    assert forecast.method == "analytic"


def test_parameters_and_forecasts_match_arch(history) -> None:
    returns, measure = history
    fit = HARModel(measure).fit(returns)
    percent = measure * fit.parameters["scale"] * 1e4
    reference = HARX(percent, lags=list(LAGS), rescale=False).fit(disp="off")
    ours = [fit.parameters["const"] * 1e4, *(fit.parameters[f"beta[{lag}]"] for lag in LAGS)]
    np.testing.assert_allclose(ours, reference.params.iloc[:4], rtol=1e-6)
    np.testing.assert_allclose(
        fit.forecast(15).variance * 1e4,
        reference.forecast(horizon=15).mean.iloc[-1],
        rtol=1e-6,
    )
    assert fit.diagnostics.r_squared == pytest.approx(reference.rsquared, rel=1e-6)


def test_known_parameters_are_recovered() -> None:
    returns, measure = simulate(60_000, seed=1)
    fit = HARModel(measure).fit(returns)
    betas = [fit.parameters[f"beta[{lag}]"] for lag in LAGS]
    np.testing.assert_allclose(betas, [0.35, 0.30, 0.25], atol=0.03)
    assert fit.parameters["scale"] == pytest.approx(1, abs=0.03)
    assert fit.diagnostics.persistence == pytest.approx(0.90, abs=0.02)
    assert fit.diagnostics.observations == 60_000 - 22


def test_forecasts_have_the_level_of_the_returns(history) -> None:
    """A measure without the night, or in other units, gives the same forecasts."""
    returns, measure = history
    first = HARModel(measure).fit(returns)
    second = HARModel(measure * 0.6).fit(returns)
    np.testing.assert_allclose(first.forecast(5).variance, second.forecast(5).variance, rtol=1e-9)
    assert second.parameters["scale"] == pytest.approx(first.parameters["scale"] / 0.6)
    assert first.conditional_variance.mean() == pytest.approx((returns**2).mean(), rel=0.05)


def test_rolling_forecasts_match_one_date_at_a_time(history) -> None:
    returns, measure = history
    fit = HARModel(measure).fit(returns.iloc[:1000])
    table = fit.apply(returns).rolling_forecast(horizon=4, dates=30)
    assert list(table.columns) == [1, 2, 3, 4]
    for date in (0, 13, 29):
        known = returns.iloc[: len(returns) - 29 + date]
        assert table.index[date] == known.index[-1]
        np.testing.assert_allclose(table.iloc[date], fit.apply(known).forecast(4).variance)


def test_conditional_variance_only_uses_the_periods_before(history) -> None:
    returns, measure = history
    fit = HARModel(measure).fit(returns)
    variance = fit.conditional_variance
    assert variance.index[0] == returns.index[22]
    assert variance.index[-1] == returns.index[-1]
    before = fit.apply(returns.iloc[:700]).forecast(1).variance.iloc[0]
    assert variance[returns.index[700]] == pytest.approx(before, rel=1e-12)


def test_apply_keeps_the_parameters(history) -> None:
    returns, measure = history
    fit = HARModel(measure).fit(returns.iloc[:1000])
    later = fit.apply(returns)
    assert later.parameters == fit.parameters
    assert later.diagnostics == fit.diagnostics
    assert later.origin == returns.index[-1]


def test_later_values_of_the_measure_never_change_a_forecast(history) -> None:
    returns, measure = history
    changed = measure.copy()
    changed.iloc[1200:] *= np.linspace(3, 9, len(changed) - 1200)
    settings = {"horizon": 5, "train_size": 1000, "expanding": False}
    first, second = (
        walk_forward([HARModel(series)], returns, **settings).variance
        for series in (measure, changed)
    )
    known = returns.index[1199]
    pd.testing.assert_frame_equal(first.loc[:known], second.loc[:known], check_exact=True)
    assert (first.iloc[-1] != second.iloc[-1]).all()


def test_the_measure_improves_on_squared_returns(history) -> None:
    returns, measure = simulate(4000, seed=3)
    models = [GARCHModel(), HARModel(measure)]
    result = walk_forward(models, returns, expanding=False, refit_every=250).evaluate(measure)
    assert result.scores().index[0] == "HAR(1,5,22) on measure"
    assert result.diebold_mariano("HAR(1,5,22) on measure", "GARCH(1,1)").p_value < 0.01


def test_daily_bars_are_enough(sample) -> None:
    model = HARModel(range_variance(sample))
    assert model.name == "HAR(1,5,22) on squared overnight return plus Parkinson range"
    fit = model.fit(sample.returns)
    assert fit.forecast(5).annualized_vol() == pytest.approx(0.2, abs=0.1)
    assert fit.periods_per_year == 252


def test_a_negative_forecast_becomes_the_smallest_known_variance() -> None:
    """A calm day after a storm: the regression alone would give a negative variance."""
    returns, measure = simulate(600, seed=5)
    values = measure.to_numpy().copy()
    values[::2] *= 0.02  # calm and wild days alternate, so the daily coefficient is negative
    measure = pd.Series(values, index=measure.index, name="measure")
    fit = HARModel(measure).fit(returns)
    assert fit.parameters["beta[1]"] < 0
    shocked = measure.copy()
    shocked.iloc[-1] = measure.max() * 50
    later = HARModel(shocked).fit(returns.iloc[:-1]).apply(returns).forecast(1)
    smallest = (measure.iloc[:-1] * fit_scale(returns.iloc[:-1], measure.iloc[:-1])).min()
    assert later.variance.iloc[0] == pytest.approx(smallest)


def fit_scale(returns: pd.Series, measure: pd.Series) -> float:
    return float((returns**2).mean() / measure.mean())


def test_a_persistence_of_one_raises_a_warning() -> None:
    index = pd.date_range("2000-01-01", periods=300)
    growing = pd.Series(1e-4 * np.exp(0.02 * np.arange(300)), index=index, name="measure")
    noise = np.random.default_rng(0).standard_normal(300)
    with pytest.warns(ModelWarning, match="long horizons are unreliable") as caught:
        fit = HARModel(growing).fit(pd.Series(noise * np.sqrt(growing), index=index))
    assert fit.diagnostics.persistence >= 1
    assert caught[0].filename == __file__


@pytest.mark.parametrize("value", [np.nan, 0.0, -1e-4, np.inf])
def test_a_date_without_a_variance_is_refused(history, value: float) -> None:
    returns, measure = history
    broken = measure.copy()
    broken.iloc[[40, 90]] = value
    message = re.escape("measure has no positive value on 2 dates, the first is 2000-02-10")
    with pytest.raises(ModelError, match=message):
        HARModel(broken).fit(returns)
    fit = HARModel(broken).fit(returns.iloc[100:])
    with pytest.raises(ModelError, match=message):
        fit.apply(returns)


def test_a_measure_that_stops_too_early_is_refused(history) -> None:
    returns, measure = history
    with pytest.raises(ModelError, match="on 10 dates"):
        HARModel(measure.iloc[:-10]).fit(returns)


@pytest.mark.parametrize(
    ("measure", "message"),
    [
        (np.ones(5), "pandas Series with a name"),
        (pd.Series([1.0, 2.0]), "pandas Series with a name"),
        (pd.Series([1.0, 2.0], index=[1, 1], name="x"), "two values for the same date"),
    ],
)
def test_unusable_measures_are_refused(measure, message: str) -> None:
    with pytest.raises(ModelError, match=message):
        HARModel(measure)


@pytest.mark.parametrize("lags", [(), (0, 5), (5, 1), (1, 1), (1.5,), (True, 5)])
def test_unusable_lags_are_refused(history, lags: tuple) -> None:
    with pytest.raises(ModelError, match="lags"):
        HARModel(history[1], lags=lags)


def test_too_few_or_constant_values_are_refused(history) -> None:
    returns, measure = history
    model = HARModel(measure)
    with pytest.raises(ModelError, match="at least 122 returns"):
        model.fit(returns.iloc[:121])
    with pytest.raises(ModelError, match="only 10 dates have a forecast"):
        model.fit(returns).apply(returns.iloc[:31]).rolling_forecast(1, 11)
    constant = pd.Series(1e-4, index=measure.index, name="constant")
    with pytest.raises(ModelError, match="constant is constant"):
        HARModel(constant).fit(returns)
