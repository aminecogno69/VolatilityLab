import sys

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from volatilitylab.core import FittedVolatilityModel, ModelError, VolatilityModel
from volatilitylab.forecasting import BoostedModel, squared_returns, walk_forward
from volatilitylab.volatility import (
    EWMA,
    EGARCHModel,
    GARCHModel,
    HARModel,
    HistoricalVolatility,
)

sklearn = pytest.importorskip("sklearn.ensemble")
LAGS = (1, 5, 22)


def market(size: int, seed: int, bend: float = 0.0) -> pd.DataFrame:
    """Returns, their variance, and a noisy measure of it. A loss raises the variance after it.

    With a positive ``bend``, the measure is too low when the market is calm, and too high when it
    is not.
    """
    rng = np.random.default_rng(seed)
    variance, returns, state = np.empty(size), np.empty(size), 0.0
    for day in range(size):
        variance[day] = 1e-4 * np.exp(state)
        shock = rng.standard_normal()
        returns[day] = shock * np.sqrt(variance[day])
        state = 0.9 * state - 0.4 * shock + 0.1 * rng.standard_normal()
    measure = variance * (variance / 1e-4) ** bend * rng.gamma(20, 1 / 20, size)
    index = pd.date_range("2000-01-01", periods=size, name="session")
    return pd.DataFrame({"returns": returns, "variance": variance, "measure": measure}, index)


@pytest.fixture(scope="module")
def measured() -> tuple[pd.Series, pd.Series]:
    """Returns, and a measured variance that jumps after a loss, which a HAR model cannot see."""
    table = market(1500, seed=3)
    return table["returns"], table["measure"]


def true_variance(returns: pd.Series) -> pd.Series:
    """Variance of each day in the ``asymmetric`` path, from the formula that simulated it."""
    omega, alpha, gamma, beta = 2e-6, 0.03, 0.10, 0.90
    values, path = returns.to_numpy(), np.empty(len(returns))
    path[0] = omega / (1 - alpha - gamma / 2 - beta)
    for day in range(1, len(values)):
        reaction = alpha + gamma * (values[day - 1] < 0)
        path[day] = omega + reaction * values[day - 1] ** 2 + beta * path[day - 1]
    return pd.Series(path, index=returns.index, name="true variance")


def slow_forecast(
    returns: pd.Series, measure: pd.Series, base, trees: dict[str, int], horizon: int
) -> list[float]:
    """Forecast from the last date, with every value computed one date at a time."""
    size, table = len(returns), base.rolling_forecast(horizon, len(returns) - 21).to_numpy()
    squares = [float(value) ** 2 for value in returns]
    level = sum(squares) / size
    variance = [float(value) * level / measure.mean() for value in measure]

    def read(date: int, forecast: float) -> list[float]:
        recent = [np.mean(variance[date - lag + 1 : date + 1]) for lag in LAGS]
        moves = [np.sum(returns.iloc[date - lag + 1 : date + 1]) for lag in LAGS]
        return [
            *(np.sqrt(value / forecast) for value in recent),
            *(move / np.sqrt(lag * forecast) for move, lag in zip(moves, LAGS, strict=True)),
            np.sqrt(forecast / level),
        ]

    path = list(table[-1])
    for part, count in trees.items():
        first, last = int(part.split("-")[0]), int(part.split("-")[-1])
        dates = [*range(21, size - last), size - 1]
        forecasts = [np.mean(table[date - 21, first - 1 : last]) for date in dates]
        inputs = [read(date, mean) for date, mean in zip(dates, forecasts, strict=True)]

        def after(values: list[float], dates=dates, first=first, last=last) -> list[float]:
            return [np.mean(values[date + first : date + last + 1]) for date in dates[:-1]]

        if not count:
            continue
        model = sklearn.HistGradientBoostingRegressor(
            loss="gamma",
            learning_rate=0.1,
            max_iter=count,
            max_leaf_nodes=2,
            min_samples_leaf=int(0.05 * len(dates[:-1])),
            early_stopping=False,
        ).fit(inputs[:-1], np.divide(after(variance), forecasts[:-1]))
        corrected = model.predict(inputs) * forecasts
        if measure.name != "squared return":
            corrected = on_a_line(corrected, after(squares))
        path[first - 1 : last] = [
            value * corrected[-1] / forecasts[-1] for value in path[first - 1 : last]
        ]
    return path


def on_a_line(forecasts: np.ndarray, outcomes: list[float]) -> np.ndarray:
    """Straight line in logarithms that minimises QLIKE, found by a general optimiser."""
    logs = np.log(forecasts) - np.log(forecasts[:-1]).mean()
    level = np.mean(outcomes)

    def qlike(line: np.ndarray) -> float:
        exponent = line[0] + line[1] * logs[:-1]
        return float(np.mean(exponent + np.divide(outcomes, level) * np.exp(-exponent)))

    start = [[0.0, 1.0], [0.5, 1.0], [0.0, 1.5]]
    options = {"initial_simplex": start, "xatol": 1e-9, "fatol": 1e-13, "maxiter": 2_000}
    line = minimize(qlike, start[0], method="Nelder-Mead", options=options)
    assert line.success, line.message
    return level * np.exp(line.x[0] + line.x[1] * logs)


def test_the_model_keeps_the_common_contract(measured) -> None:
    returns, measure = measured
    model = BoostedModel(EWMA())
    assert isinstance(model, VolatilityModel)
    assert isinstance(model.fit(returns), FittedVolatilityModel)
    assert model.name == "EWMA(0.94) + trees"
    assert BoostedModel(EWMA(), measure=measure).name == "EWMA(0.94) + trees on measure"
    assert BoostedModel(HARModel(measure)).name == "HAR(1,5,22) on measure + trees"


def test_forecasts_match_a_slow_calculation(measured) -> None:
    returns, measure = measured
    fit = BoostedModel(HARModel(measure), horizon=8).fit(returns)
    trees = dict(fit.diagnostics.trees)
    assert list(trees) == ["1", "2-5", "6-8"]
    assert trees["1"] > 0
    assert fit.diagnostics.observations == 1500 - 22
    forecast = fit.forecast(8)
    expected = slow_forecast(returns, measure, fit.base, trees, 8)
    np.testing.assert_allclose(forecast.variance, expected, rtol=1e-6)
    assert (forecast.model, forecast.origin) == (fit.model, returns.index[-1])
    np.testing.assert_allclose(fit.forecast(3).variance, expected[:3], rtol=1e-6)


def test_squared_returns_are_the_default_measure(measured) -> None:
    returns, _ = measured
    first = BoostedModel(EWMA()).fit(returns)
    second = BoostedModel(EWMA(), measure=squared_returns(returns)).fit(returns)
    assert first.diagnostics.trees["1"] > 0
    pd.testing.assert_series_equal(first.forecast().variance, second.forecast().variance)


def test_the_gain_comes_from_dates_the_trees_did_not_see(measured) -> None:
    """So it is a little smaller than the gain on the dates they were estimated on."""
    returns, _ = measured
    fit = BoostedModel(EWMA()).fit(returns)

    def qlike(model: FittedVolatilityModel) -> float:
        variance = model.rolling_forecast(1, 1479)[1].shift(1).iloc[1:]
        return float((np.log(variance) + returns.iloc[22:] ** 2 / variance).mean())

    inside, gain = qlike(fit.base) - qlike(fit), fit.diagnostics.gain["1"]
    assert 0.5 * inside < gain < inside


def test_the_unit_of_the_measure_does_not_matter(measured) -> None:
    returns, measure = measured
    first = BoostedModel(EWMA(), measure=measure).fit(returns)
    second = BoostedModel(EWMA(), measure=measure * 1e4).fit(returns)
    assert second.diagnostics.gain["1"] == pytest.approx(first.diagnostics.gain["1"])
    pd.testing.assert_series_equal(first.forecast().variance, second.forecast().variance)


def test_a_har_model_lends_its_measure_and_its_lags(measured) -> None:
    returns, measure = measured
    base = HARModel(measure, lags=(1, 7, 30))
    first = BoostedModel(base, horizon=10).fit(returns)
    second = BoostedModel(base, horizon=10, measure=measure, lags=(1, 7, 30)).fit(returns)
    assert list(first.diagnostics.trees) == ["1", "2-7", "8-10"]
    pd.testing.assert_series_equal(first.forecast(10).variance, second.forecast(10).variance)


def test_the_trees_learn_that_losses_raise_volatility(asymmetric) -> None:
    """On prices where a loss raises volatility, they repair half of the error of a GARCH model."""
    known, later = asymmetric.iloc[:4000], asymmetric.iloc[:6000]
    fit = BoostedModel(GARCHModel()).fit(known).apply(later)
    truth = true_variance(later).shift(-1).iloc[-2001:-1]

    def error(model: FittedVolatilityModel) -> float:
        ratio = truth / model.rolling_forecast(1, 2001)[1].iloc[:-1]
        return float((ratio - np.log(ratio) - 1).mean())

    assert error(fit) < 0.6 * error(fit.base)


def test_the_level_follows_the_returns_when_the_measure_bends_it() -> None:
    table = market(8000, seed=5, bend=0.3)
    returns = table["returns"]
    fit = BoostedModel(HARModel(table["measure"])).fit(returns.iloc[:4000]).apply(returns)

    def ratios(model: FittedVolatilityModel) -> pd.Series:
        """Mean of the true variance over its forecast, from the calmest fifth to the wildest."""
        forecast = model.rolling_forecast(1, 4000)[1].iloc[:-1]
        ratio = table["variance"].iloc[-3999:].to_numpy() / forecast
        return ratio.groupby(pd.qcut(forecast, 5, labels=False)).mean()

    # Trees alone would forecast little more than half of the true variance on calm days.
    assert ratios(fit).between(0.93, 1.07).all()


def test_nothing_is_added_to_the_right_model(simulated) -> None:
    returns = simulated.iloc[:4000]
    fit = BoostedModel(GARCHModel(), horizon=5).fit(returns)
    assert fit.diagnostics.trees == {"1": 0, "2-5": 0}
    assert fit.diagnostics.gain == {"1": 0.0, "2-5": 0.0}
    assert (fit.effect("level", at=[0.5, 1, 2]) == 1).all()
    pd.testing.assert_frame_equal(
        fit.rolling_forecast(5, 100), fit.base.rolling_forecast(5, 100), check_exact=True
    )


def test_overlapping_futures_do_not_fool_the_trees() -> None:
    """Two dates that share their future look alike, and would reward trees that learn noise."""
    kept = []
    for seed in range(6):
        noise = np.random.default_rng(seed).standard_normal(1000) * 0.01
        returns = pd.Series(noise, index=pd.date_range("2000-01-01", periods=1000))
        fit = BoostedModel(HistoricalVolatility(250), horizon=60, lags=(60,)).fit(returns)
        kept.append(fit.diagnostics.trees["1-60"])
    assert np.median(kept) <= 2


def test_rolling_forecasts_match_one_date_at_a_time(measured) -> None:
    returns, measure = measured
    fit = BoostedModel(HARModel(measure), horizon=4).fit(returns.iloc[:1000])
    returns = returns.copy()
    returns.attrs["periods_per_year"] = 252
    later = fit.apply(returns)
    assert (later.origin, later.periods_per_year) == (returns.index[-1], 252)
    table = later.rolling_forecast(horizon=4, dates=30)
    assert list(table.columns) == [1, 2, 3, 4]
    for date in (0, 13, 29):
        known = returns.iloc[: len(returns) - 29 + date]
        assert table.index[date] == known.index[-1]
        np.testing.assert_array_equal(table.iloc[date], fit.apply(known).forecast(4).variance)


@pytest.mark.parametrize("base", [EWMA(), HistoricalVolatility(60), GARCHModel()], ids=str)
def test_conditional_variance_only_uses_the_periods_before(measured, base) -> None:
    returns, _ = measured
    fit = BoostedModel(base).fit(returns)
    variance = fit.conditional_variance
    first = max(22, getattr(base, "window", 22))
    assert variance.name == "variance"
    assert variance.index[0] == returns.index[first]
    assert variance.index[-1] == returns.index[-1]
    before = fit.apply(returns.iloc[:700]).forecast()
    assert variance.iloc[700 - first] == pytest.approx(before.variance.iloc[0], rel=1e-9)


def test_a_simulated_forecast_keeps_its_seed(measured) -> None:
    returns, _ = measured
    fit = BoostedModel(EGARCHModel(), horizon=3).fit(returns)
    forecast = fit.forecast(3)
    assert (forecast.method, forecast.seed, forecast.simulations) == ("simulation", 0, 10_000)
    np.testing.assert_allclose(forecast.variance, fit.rolling_forecast(3).iloc[-1])


def test_more_than_ten_thousand_dates_are_all_used(asymmetric) -> None:
    """Beyond that size, scikit-learn would draw a validation sample at random."""
    returns = pd.Series(
        np.tile(asymmetric.to_numpy(), 2)[:10_600], pd.date_range("1980-01-01", periods=10_600)
    )
    fit = BoostedModel(EWMA()).fit(returns)
    trees = dict(fit.diagnostics.trees)
    expected = slow_forecast(returns, squared_returns(returns), fit.base, trees, 1)
    np.testing.assert_allclose(fit.forecast().variance, expected, rtol=1e-9)


def test_the_effects_multiply_into_the_whole_correction(measured) -> None:
    returns, measure = measured
    fit = BoostedModel(HARModel(measure), horizon=5).fit(returns)
    inputs = fit.inputs(step=3)
    assert list(inputs) == [
        *("volatility[1]", "volatility[5]", "volatility[22]"),
        *("return[1]", "return[5]", "return[22]"),
        "level",
    ]
    base = fit.base.rolling_forecast(5, len(inputs))
    variance, last = measure / measure.mean() * (returns**2).mean(), base.loc[returns.index[-1], 2:]
    assert inputs.iloc[-1].to_dict() == pytest.approx(
        {f"volatility[{lag}]": np.sqrt(variance[-lag:].mean() / last.mean()) for lag in LAGS}
        | {f"return[{lag}]": returns[-lag:].sum() / np.sqrt(lag * last.mean()) for lag in LAGS}
        | {"level": np.sqrt(last.mean() / (returns**2).mean())}
    )
    product = np.ones(len(inputs))
    for name in inputs:
        product *= fit.effect(name, step=3, at=inputs[name]).to_numpy()
    correction = (fit.rolling_forecast(5, len(inputs)) / base)[3].to_numpy()
    np.testing.assert_allclose(correction / product, correction[0] / product[0], rtol=1e-9)


def test_an_effect_shows_that_losses_raise_volatility(measured) -> None:
    returns, measure = measured
    fit = BoostedModel(HARModel(measure)).fit(returns)
    effect = fit.effect("return[1]", at=[-2, 0, 2])
    assert (effect.name, effect.index.name) == ("factor", "return[1]")
    assert list(effect.index) == [-2, 0, 2]
    assert effect[-2] > 1.3 * effect[0]
    assert effect[0] > 1.1 * effect[2]
    # Every value of the sample by default, in units of the forecast volatility.
    whole = fit.effect("return[1]")
    assert whole.index.is_monotonic_increasing
    assert (len(whole), whole.index[-1]) == (len(fit.inputs()), fit.inputs()["return[1]"].max())
    assert whole[fit.inputs()["return[1]"].median() :].iloc[0] == pytest.approx(1, abs=0.1)


def test_errors_say_what_to_change(measured) -> None:
    returns, measure = measured
    fit = BoostedModel(EWMA(), horizon=5).fit(returns)
    with pytest.raises(ModelError, match="for horizons up to 5, pass horizon=6 to BoostedModel"):
        fit.forecast(6)
    with pytest.raises(ModelError, match="pass horizon=6 to BoostedModel"):
        fit.effect("level", step=6)
    with pytest.raises(ModelError, match=r"no input named 'return\[3\]', use one of"):
        fit.effect("return[3]")
    with pytest.raises(ModelError, match="only 1479 dates have a forecast"):
        fit.rolling_forecast(1, 1480)
    with pytest.raises(ModelError, match="at least 291 returns are needed, got 290"):
        BoostedModel(EWMA(), horizon=5).fit(returns.iloc[:290])
    with pytest.raises(ModelError, match="has no positive value on 1 dates"):
        BoostedModel(EWMA(), measure=measure.drop(measure.index[700])).fit(returns)
    with pytest.raises(ModelError, match="must be a pandas Series with a name"):
        BoostedModel(EWMA(), measure=measure.rename(None))
    with pytest.raises(ModelError, match="lags must increase"):
        BoostedModel(EWMA(), lags=())
    with pytest.raises(ModelError, match="horizon must be"):
        BoostedModel(EWMA(), horizon=0)


def test_a_missing_extra_says_how_to_install_it(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "sklearn.ensemble", None)
    with pytest.raises(ImportError, match=r"pip install 'volatilitylab\[ml\]'"):
        BoostedModel(EWMA())


def test_the_walk_forward_run_compares_it_with_its_base(measured) -> None:
    returns, measure = measured
    models = [HARModel(measure), BoostedModel(HARModel(measure), horizon=5)]
    runs = walk_forward(models, returns, horizon=5, train_size=1000, refit_every=100)
    for horizon in (1, 5):
        result = runs.evaluate(measure, horizon=horizon)
        test = result.diebold_mariano(models[1].name, models[0].name, loss="qlike")
        assert test.mean_difference < 0
    with pytest.raises(ModelError, match="pass horizon=5 to BoostedModel"):
        walk_forward([BoostedModel(EWMA())], returns, horizon=5, train_size=1000)


def test_a_day_without_a_move_is_accepted(measured) -> None:
    returns, measure = measured
    still = returns.where(np.arange(len(returns)) % 50 != 0, 0.0)
    for model in (BoostedModel(EWMA()), BoostedModel(EWMA(), measure=measure)):
        fit = model.fit(still)
        assert fit.diagnostics.trees["1"] > 0
        assert fit.forecast().annualized_vol(365) == pytest.approx(
            model.fit(returns).forecast().annualized_vol(365), rel=0.1
        )
