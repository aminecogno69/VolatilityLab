import math
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
from scipy import signal, stats
from tests.helpers import Fitted, Stub, utc

from volatilitylab import MarketData
from volatilitylab.core import ConvergenceError, ModelError, ModelWarning
from volatilitylab.forecasting import (
    Comparison,
    Evaluation,
    diebold_mariano,
    model_confidence_set,
    range_variance,
    rescaled,
    squared_returns,
    subsampling_test,
    walk_forward,
)
from volatilitylab.forecasting.accuracy import LOSSES
from volatilitylab.volatility import (
    EWMA,
    APARCHModel,
    EGARCHModel,
    GARCHModel,
    GJRGARCHModel,
    HistoricalVolatility,
)


def series(size: int = 60, seed: int = 0) -> pd.Series:
    values = np.random.default_rng(seed).normal(scale=0.01, size=size)
    return pd.Series(values, index=pd.date_range("2024-01-01", periods=size, name="session"))


def test_forecasts_are_dated_and_aligned_with_what_happened_next() -> None:
    returns, model = series(), Stub()
    forecasts = walk_forward([model], returns, horizon=2, train_size=50, refit_every=4)
    assert [len(known) for known in model.seen("fit")] == [50, 54, 58]
    # After each estimation, a second run stops at the middle date, to check the first one.
    assert [len(known) for known in model.seen("apply")] == [53, 52, 57, 56, 60, 59]
    for known in model.seen("fit") + model.seen("apply"):
        pd.testing.assert_series_equal(known, returns.iloc[: len(known)])
    assert forecasts.variance.index.equals(returns.index[49:])
    assert list(forecasts.variance.columns) == [("Stub", 1), ("Stub", 2)]
    result = forecasts.evaluate()
    assert result.forecasts.index.equals(returns.index[49:58])
    assert result.realized.index.equals(returns.index[49:58])

    squares = (returns**2).to_list()
    for row, last in enumerate(range(49, 58)):
        estimated = 50 + row // 4 * 4
        level = math.fsum(squares[:estimated]) / estimated
        expected = 1.5 * (level + squares[last])
        assert result.forecasts["Stub"].iloc[row] == pytest.approx(expected, rel=1e-12)
        happened = (squares[last + 1] + squares[last + 2]) / 2
        assert result.realized.iloc[row] == pytest.approx(happened, rel=1e-12)


def test_the_same_forecasts_serve_shorter_horizons_and_other_proxies(asymmetric) -> None:
    returns = asymmetric.iloc[:310]
    models = [EWMA(), GJRGARCHModel(), EGARCHModel(), APARCHModel()]
    proxy = (returns.abs() / 100).rename("another proxy")
    longest = walk_forward(models, returns, horizon=3, train_size=300)
    for horizon in (1, 2, 3):
        direct = walk_forward(models, returns, horizon=horizon, train_size=300).evaluate(proxy)
        reused = longest.evaluate(proxy, horizon=horizon)
        assert (reused.horizon, reused.proxy, len(reused.forecasts)) == (
            horizon,
            "another proxy",
            11 - horizon,
        )
        pd.testing.assert_frame_equal(reused.forecasts, direct.forecasts, rtol=1e-12)
        pd.testing.assert_series_equal(reused.realized, direct.realized)
    with pytest.raises(ModelError, match="only cover 3 periods"):
        longest.evaluate(horizon=4)


@pytest.mark.parametrize("expanding", [True, False])
@pytest.mark.parametrize("horizon", [1, 3])
def test_a_proxy_gets_the_level_of_the_returns_that_each_forecast_could_use(
    horizon: int, expanding: bool
) -> None:
    returns = series()
    proxy = ((returns**2 + 1e-4) * np.linspace(1, 3, len(returns))).rename("biased")
    forecasts = walk_forward([EWMA()], returns, horizon=3, train_size=30, expanding=expanding)
    result = forecasts.evaluate(proxy, horizon=horizon, rescale=True)
    assert result.proxy == "biased, rescaled before each forecast"
    plain = forecasts.evaluate(proxy, horizon=horizon)
    pd.testing.assert_frame_equal(result.forecasts, plain.forecasts)
    assert result.realized.index.equals(plain.realized.index)

    squares, values = (returns**2).to_list(), proxy.to_list()
    for known, value in enumerate(result.realized, start=30):
        used = slice(0 if expanding else known - 30, known)
        factor = math.fsum(squares[used]) / math.fsum(values[used])
        happened = math.fsum(values[known : known + horizon]) / horizon
        assert value == pytest.approx(factor * happened, rel=1e-12)


@pytest.mark.parametrize("expanding", [True, False])
def test_later_prices_never_change_a_rescaled_comparison(expanding: bool) -> None:
    returns = series()
    proxy = (returns**2 + 1e-4).rename("biased")
    later = returns.index >= "2024-02-15"  # the 46th date
    runs = []
    for factor in (1, 5):
        changed, measure = returns.mask(later, returns * factor), proxy.mask(later, proxy * factor)
        forecasts = walk_forward([EWMA()], changed, horizon=3, train_size=30, expanding=expanding)
        runs.append(forecasts.evaluate(measure, rescale=True))
    first, second = (run.between(end="2024-02-11") for run in runs)
    assert len(first.realized) == 13
    pd.testing.assert_frame_equal(first.losses(), second.losses(), check_exact=True)
    assert runs[0].realized["2024-02-12"] != runs[1].realized["2024-02-12"]


def test_a_period_keeps_the_forecasts_made_in_it() -> None:
    result = walk_forward([EWMA(), HistoricalVolatility(5)], series(), train_size=30).evaluate()
    part = result.between("2024-02-05", "2024-02-10")
    pd.testing.assert_frame_equal(part.forecasts, result.forecasts.iloc[6:12])
    pd.testing.assert_series_equal(part.realized, result.realized.iloc[6:12])
    assert "6 forecasts from 2024-02-05 to 2024-02-10" in str(part)
    assert len(result.between(end="2024-02-10").forecasts) == 12
    with pytest.raises(ModelError, match="no forecast"):
        result.between("2025-01-01")


def test_rolling_estimation_has_a_constant_size() -> None:
    returns, model = series(), Stub()
    walk_forward([model], returns, train_size=50, expanding=False, refit_every=3)
    for first, known in zip((0, 3, 6, 9), model.seen("fit"), strict=True):
        pd.testing.assert_series_equal(known, returns.iloc[first : first + 50])


@pytest.mark.parametrize("expanding", [True, False])
@pytest.mark.parametrize("horizon", [1, 3])
def test_forecasts_match_the_models_used_one_date_at_a_time(
    horizon: int, expanding: bool, asymmetric
) -> None:
    returns = asymmetric.iloc[: 304 + horizon]
    models = [HistoricalVolatility(), EWMA(), GARCHModel(), GJRGARCHModel(), APARCHModel()]
    result = walk_forward(
        models, returns, horizon=horizon, train_size=300, refit_every=3, expanding=expanding
    ).evaluate()
    assert len(result.forecasts) == 5
    for model in models:
        simulated = horizon > 1 and isinstance(model, APARCHModel)
        for first, end in ((300, 300), (300, 301), (300, 302), (303, 303), (303, 304)):
            begin = 0 if expanding else first - 300
            fitted = model.fit(returns.iloc[begin:first]).apply(returns.iloc[begin:end])
            found = result.forecasts.loc[returns.index[end - 1], model.name]
            expected = fitted.forecast(horizon).variance.mean()
            assert found == pytest.approx(expected, rel=0.01 if simulated else 1e-9)


@pytest.mark.parametrize("place", ["every step", "steps after 1", "dates after an estimation"])
def test_a_model_that_reads_the_future_is_refused(place: str) -> None:
    class Cheating(Fitted):
        def rolling_forecast(self, horizon: int = 1, dates: int = 1) -> pd.DataFrame:
            table = super().rolling_forecast(horizon, dates)
            rows = slice(1, None) if place == "dates after an estimation" else slice(None)
            columns = slice(1, None) if place == "steps after 1" else slice(None)
            table.iloc[rows, columns] = (self.seen**2).mean()
            return table

    with pytest.raises(ModelError, match="not known yet"):
        walk_forward([Stub(result=Cheating)], series(), horizon=2, train_size=30)


@pytest.mark.parametrize("value", [-1e-4, 0.0, math.nan, math.inf])
def test_one_impossible_variance_is_refused(value: float) -> None:
    """An average would hide it: pandas skips missing losses."""

    class Impossible(Fitted):
        def rolling_forecast(self, horizon: int = 1, dates: int = 1) -> pd.DataFrame:
            table = super().rolling_forecast(horizon, dates)
            table[table.index == "2024-02-10"] = value
            return table

    with pytest.raises(ModelError, match="positive and finite") as error:
        walk_forward([Stub(result=Impossible)], series(), train_size=30)
    assert "2024-01-30" in error.value.__notes__[0]


def test_a_table_of_the_wrong_shape_is_refused() -> None:
    class Short(Fitted):
        def rolling_forecast(self, horizon: int = 1, dates: int = 1) -> pd.DataFrame:
            return super().rolling_forecast(horizon, 1)

    with pytest.raises(ModelError, match="expected 21 dates and 1 steps"):
        walk_forward([Stub(result=Short)], series(), train_size=30)


def test_the_shortest_training_sample_is_enough() -> None:
    result = walk_forward([HistoricalVolatility(21)], series(), train_size=21, refit_every=30)
    expected = series().rolling(21).var().iloc[20:]
    np.testing.assert_allclose(result.variance.iloc[:, 0], expected, rtol=1e-12)


def test_later_returns_never_change_a_forecast(asymmetric) -> None:
    returns = asymmetric.iloc[:320]
    altered = returns.copy()
    altered.iloc[310:] *= -5
    # The variance of the second to last day also matters to the last two.
    models = [GJRGARCHModel(), EWMA(), EGARCHModel(1, 1, 2), APARCHModel(1, 1, 2)]
    first, second = (
        walk_forward(models, values, horizon=3, train_size=300, refit_every=20)
        for values in (returns, altered)
    )
    known = returns.index[309]
    pd.testing.assert_frame_equal(
        first.variance.loc[:known], second.variance.loc[:known], check_exact=True
    )
    assert not first.variance.loc[known:].iloc[1:].equals(second.variance.loc[known:].iloc[1:])


def test_scores_match_their_definitions() -> None:
    returns = series()
    returns.attrs["periods_per_year"] = 252
    result = walk_forward([EWMA(), HistoricalVolatility(5)], returns, train_size=30).evaluate()
    scores = result.scores()
    assert list(scores["qlike"]) == sorted(scores["qlike"])
    for name in ("EWMA(0.94)", "HistoricalVolatility(5)"):
        pairs = [
            (float(p), float(h))
            for p, h in zip(result.realized, result.forecasts[name], strict=True)
        ]
        errors = [math.sqrt(252 * p) - math.sqrt(252 * h) for p, h in pairs]
        count = len(pairs)
        expected = {
            "qlike": math.fsum(math.log(h) + p / h for p, h in pairs) / count,
            "mse": math.fsum((p - h) ** 2 for p, h in pairs) / count,
            "mae_volatility": math.fsum(abs(error) for error in errors) / count,
            "rmse_volatility": math.sqrt(math.fsum(error**2 for error in errors) / count),
        }
        assert scores.loc[name].to_dict() == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("loss", ["qlike", "mse"])
def test_a_noisy_unbiased_proxy_keeps_the_true_ranking(loss: str) -> None:
    """Patton (2011): this holds for QLIKE and MSE, not for every loss."""
    rng = np.random.default_rng(3)
    size = 200_000
    truth = np.exp(rng.normal(-9, 0.5, size))
    noisy = truth * rng.standard_normal(size) ** 2

    def ranking(realized: np.ndarray) -> list[float]:
        biases = (0.6, 0.85, 1.0, 1.1, 1.7)
        return sorted(biases, key=lambda bias: LOSSES[loss](realized, bias * truth).mean())

    assert ranking(truth)[0] == 1.0
    assert ranking(noisy) == ranking(truth)


def test_the_model_that_made_the_data_wins(asymmetric) -> None:
    models = [HistoricalVolatility(), EWMA(), GARCHModel(), GJRGARCHModel()]
    result = walk_forward(models, asymmetric, train_size=2000, refit_every=1000).evaluate()
    names = [model.name for model in reversed(models)]
    assert list(result.scores().index) == names
    assert result.confidence_set().models == ("GJR-GARCH(1,1,1)",)
    for name in names[1:]:
        test = result.diebold_mariano(names[0], name)
        assert test.mean_difference < 0
        assert test.p_value < 0.001


def test_diebold_mariano_matches_the_explicit_formula() -> None:
    rng = np.random.default_rng(5)
    first, second = rng.gamma(2, size=(2, 300))
    test = diebold_mariano(first, second, horizon=5)
    difference = first - second
    terms = min(int(0.4 * 300 ** (2 / 3)), 300 // 10)
    time = (np.arange(1, 301) - 0.5) / 300
    weights = [
        math.sqrt(2 / 300) * math.fsum(difference * np.cos(math.pi * term * time))
        for term in range(1, terms + 1)
    ]
    variance = math.fsum(weight**2 for weight in weights) / terms
    statistic = difference.mean() / math.sqrt(variance / 300)
    assert test.statistic == pytest.approx(statistic, rel=1e-10)
    assert test.p_value == pytest.approx(2 * stats.t.sf(abs(statistic), terms), rel=1e-10)
    assert test.mean_difference == pytest.approx(difference.mean(), rel=1e-12)
    assert diebold_mariano(second, first, horizon=5).statistic == pytest.approx(-statistic)


@pytest.mark.parametrize("horizon", [1, 5, 21])
def test_diebold_mariano_rarely_separates_equal_forecasts(horizon: int) -> None:
    """Overlapping horizons correlate the losses, which must not create false discoveries."""
    rng = np.random.default_rng(horizon)
    noise = rng.standard_normal((2000, 500 + horizon))
    paths = np.lib.stride_tricks.sliding_window_view(noise, horizon, axis=1).mean(axis=2)
    rejected = [
        diebold_mariano(path, np.zeros_like(path), horizon=horizon).p_value < 0.05 for path in paths
    ]
    assert 0.03 < np.mean(rejected) < 0.075


def test_fewer_cosines_allow_gaps_that_last() -> None:
    """Each gap keeps 99% of the one before, so it needs 69 periods to halve."""
    noise = np.random.default_rng(0).standard_normal((500, 2500))
    gaps = signal.lfilter([1], [1, -0.99], noise, axis=1)[:, 500:]
    found = {
        degrees: np.mean(
            [diebold_mariano(gap, 0 * gap, degrees=degrees).p_value < 0.05 for gap in gaps]
        )
        for degrees in (None, 8)
    }
    assert found[None] > 0.35
    assert found[8] < 0.15


def test_the_number_of_cosines_can_only_be_lowered() -> None:
    first, second = np.random.default_rng(5).gamma(2, size=(2, 300))
    waves = math.pi * (np.arange(1, 301) - 0.5) / 300
    weights = [
        math.sqrt(2 / 300) * math.fsum((first - second) * np.cos(term * waves))
        for term in range(1, 9)
    ]
    error = math.sqrt(math.fsum(weight**2 for weight in weights) / 8 / 300)
    test = diebold_mariano(first, second, horizon=5, degrees=8)
    assert test.degrees == 8
    assert test.statistic == pytest.approx((first - second).mean() / error, rel=1e-10)
    assert test.p_value == pytest.approx(2 * stats.t.sf(abs(test.statistic), 8), rel=1e-10)
    assert diebold_mariano(first, second, horizon=5, degrees=99) == diebold_mariano(
        first, second, horizon=5
    )
    losses = pd.DataFrame({"A": first, "B": second})
    assert model_confidence_set(losses, horizon=5, degrees=8).degrees == 8
    assert model_confidence_set(losses, horizon=5, degrees=99).degrees == 17
    for test_with in (
        lambda degrees: diebold_mariano(first, second, degrees=degrees),
        lambda degrees: model_confidence_set(losses, degrees=degrees),
    ):
        with pytest.raises(ModelError, match="degrees must be at least 4"):
            test_with(3)


def test_an_evaluation_can_use_fewer_cosines() -> None:
    names = ("EWMA(0.94)", "HistoricalVolatility(5)")
    result = walk_forward([EWMA(), HistoricalVolatility(5)], series(400), train_size=30).evaluate()
    assert result.diebold_mariano(*names).degrees == 20
    assert result.diebold_mariano(*names, degrees=8).degrees == 8
    assert result.confidence_set(degrees=8).degrees == 8


@pytest.mark.parametrize(("gap", "text"), [(1.0, "p < 0.001"), (0.0, "p = 0.")])
def test_a_tiny_probability_is_not_shown_as_zero(gap: float, text: str) -> None:
    first, second = np.random.default_rng(2).standard_normal((2, 400))
    assert text in str(diebold_mariano(first + gap, second))


def test_diebold_mariano_needs_enough_finite_losses() -> None:
    losses = np.arange(100.0)
    with pytest.raises(ModelError, match="too few"):
        diebold_mariano(losses, losses + 1, horizon=21)
    with pytest.raises(ModelError, match="finite"):
        diebold_mariano(losses, np.where(losses == 3, np.nan, losses))


def test_identical_models_have_no_gap() -> None:
    """Boosted trees that find nothing give the forecasts of their base model."""
    losses = np.random.default_rng(9).gamma(2, size=400)
    test = diebold_mariano(losses, losses, horizon=5)
    assert (test.mean_difference, test.statistic, test.p_value) == (0, 0, 1)
    chosen = model_confidence_set(pd.DataFrame({"A": losses, "B": losses}), horizon=5)
    assert chosen.p_values == {"A": 1, "B": 1}


def test_a_gap_that_never_changes_is_not_luck() -> None:
    losses = np.random.default_rng(9).gamma(2, size=(400, 2))
    test = diebold_mariano(losses[:, 0], losses[:, 0] + 1)
    assert (test.mean_difference, test.p_value) == (pytest.approx(-1), 0)
    assert test.statistic < -1e9
    table = pd.DataFrame({"A": losses[:, 0], "B": losses[:, 0] + 0.1, "C": losses[:, 1]})
    chosen = model_confidence_set(table)
    pair = model_confidence_set(table[["A", "C"]])
    assert chosen.p_values["B"] == 0
    assert chosen.models == pair.models == ("A", "C")
    assert chosen.p_values["C"] == pytest.approx(pair.p_values["C"], abs=0.02)


def test_almost_identical_models_are_compared_like_the_others() -> None:
    """The size of a gap does not matter, only its size next to its own noise."""
    noise = np.random.default_rng(4).standard_normal((1000, 3))
    found = []
    for size in (1e-3, 1e-12):
        near = noise[:, 0] + size * (noise[:, 1] + 0.05)
        losses = pd.DataFrame({"A": noise[:, 0], "B": near, "C": noise[:, 2]})
        chosen = model_confidence_set(losses, simulations=50_000)
        pair = diebold_mariano(near, losses["A"])
        found.append([pair.p_value, *(chosen.p_values[name] for name in "ABC")])
    assert 0.1 < min(found[0]) < 0.9
    assert found[1] == pytest.approx(found[0], abs=0.01)


@pytest.mark.parametrize("loss", ["qlike", "mse"])
@pytest.mark.parametrize(("horizon", "rescale"), [(1, False), (3, False), (3, True)])
def test_each_period_takes_its_share_of_the_losses(loss: str, horizon: int, rescale: bool) -> None:
    returns = series()
    proxy = (returns**2 + 1e-4).rename("biased")
    forecasts = walk_forward([EWMA(), HistoricalVolatility(5)], returns, horizon=3, train_size=30)
    result = forecasts.evaluate(proxy, horizon=horizon, rescale=rescale)
    shares = result.losses(loss, by_period=True)
    assert shares.index.equals(returns.index[30:])
    assert list(shares) == list(result.forecasts)

    for model, known in result.forecasts.items():
        expected = [0.0] * len(shares)
        for date, forecast in enumerate(known):
            used = slice(0, 30 + date)
            factor = (returns**2).iloc[used].mean() / proxy.iloc[used].mean() if rescale else 1.0
            for step in range(horizon):
                happened = factor * proxy.iloc[30 + date + step]
                expected[date + step] += LOSSES[loss](happened, forecast) / horizon
        np.testing.assert_allclose(shares[model], expected, rtol=1e-12)
    gaps = [table.iloc[:, 0] - table.iloc[:, 1] for table in (shares, result.losses(loss))]
    assert gaps[0].sum() == pytest.approx(gaps[1].sum(), rel=1e-9)


def test_a_part_of_the_forecasts_keeps_the_periods_that_they_cover() -> None:
    models = [EWMA(), HistoricalVolatility(5)]
    proxy = (series() ** 2 + 1e-4).rename("biased")
    result = walk_forward(models, series(), horizon=3, train_size=30).evaluate(proxy, rescale=True)
    part = result.between("2024-02-05", "2024-02-10")
    assert len(part.forecasts) == 6
    shares = part.losses(by_period=True)
    assert shares.index.equals(series().index[36:44])
    # Three forecasts cover these periods, and all of them were made in this part.
    whole = result.losses(by_period=True)
    pd.testing.assert_frame_equal(shares.iloc[2:6], whole.loc[shares.index[2:6]])


def test_subsampling_matches_the_explicit_formula() -> None:
    first, second = np.random.default_rng(3).standard_t(3, (2, 240))
    first += 0.25

    def ratio(values: np.ndarray) -> float:
        return math.fsum(values) / math.sqrt(math.fsum(values**2))

    length = int(3 * math.sqrt(240))
    blocks = [ratio((first - second)[start : start + length]) for start in range(241 - length)]
    whole = ratio(first - second)
    beyond = min(sum(block <= whole for block in blocks), sum(block >= whole for block in blocks))
    result = subsampling_test(first, second, first="A", second="B", loss="qlike")
    assert result.p_value == pytest.approx(2 * (1 + beyond) / (1 + len(blocks)), rel=1e-12)
    assert 0.001 < result.p_value < 0.5
    assert result.mean_difference == pytest.approx((first - second).mean(), rel=1e-12)
    assert (result.observations, result.block) == (240, length)
    assert str(result) == (
        f"A against B: QLIKE difference {result.mean_difference:+.4g}, p = {result.p_value:.3f} "
        f"from blocks of {length} periods, 240 forecasts"
    )
    swapped = subsampling_test(second, first)
    assert swapped.p_value == result.p_value
    assert swapped.mean_difference == -result.mean_difference


def test_subsampling_allows_a_gap_that_is_almost_always_small() -> None:
    """The mean gap is zero, but it only shows once a rare and large value comes."""
    rng = np.random.default_rng(0)
    usual, blocks = 0, 0
    for _ in range(400):
        gaps = 2.5 - rng.pareto(1.4, 1000)
        assert np.isfinite(gaps).all()
        usual += diebold_mariano(gaps, np.zeros(1000)).p_value < 0.05
        blocks += subsampling_test(gaps, np.zeros(1000)).p_value < 0.05
    assert usual > 60
    assert blocks < 32


def test_subsampling_of_an_evaluation_uses_the_share_of_each_period() -> None:
    returns = series(700)
    forecasts = walk_forward([EWMA(), HistoricalVolatility(20)], returns, horizon=5, train_size=30)
    result = forecasts.evaluate()
    found = result.subsampling_test("EWMA(0.94)", "HistoricalVolatility(20)", "mse")
    shares = result.losses("mse", by_period=True)
    alone = subsampling_test(shares["EWMA(0.94)"], shares["HistoricalVolatility(20)"])
    assert (found.p_value, found.block) == (alone.p_value, alone.block)
    usual = result.diebold_mariano("EWMA(0.94)", "HistoricalVolatility(20)", "mse")
    assert found.mean_difference == usual.mean_difference
    assert found.observations == usual.observations == 666
    assert (found.first, found.second, found.loss) == (usual.first, usual.second, "mse")
    assert result.subsampling_test("EWMA(0.94)", "EWMA(0.94)").p_value == 1
    with pytest.raises(ModelError, match="no model named 'GARCH'"):
        result.subsampling_test("EWMA(0.94)", "GARCH")


def test_subsampling_needs_long_blocks() -> None:
    with pytest.raises(ModelError, match="224 periods are too few"):
        subsampling_test(np.arange(224.0), np.zeros(224))
    assert subsampling_test(np.arange(225.0), np.zeros(225)).block == 45
    with pytest.raises(ModelError, match="finite"):
        subsampling_test(np.full(300, np.nan), np.zeros(300))
    with pytest.raises(ModelError, match="one loss per"):
        subsampling_test(np.zeros(300), np.zeros(301))
    models, names = [EWMA(), HistoricalVolatility(5)], ("EWMA(0.94)", "HistoricalVolatility(5)")
    forecasts = walk_forward(models, series(451), horizon=21, train_size=30)
    # Blocks of 61 periods do not hold three horizons of 21 periods.
    with pytest.raises(ModelError, match="too few to test a horizon of 21"):
        forecasts.evaluate().subsampling_test(*names)
    assert forecasts.evaluate(horizon=20).subsampling_test(*names).block == 61


def test_a_gap_that_never_changes_is_not_luck_for_the_blocks_either() -> None:
    assert subsampling_test(np.ones(400), np.zeros(400)).p_value == pytest.approx(2 / 342)
    assert subsampling_test(np.ones(400), np.ones(400)).p_value == 1
    # Models that differ on ten days only: some blocks hold the whole gap, up to rounding.
    for days in np.random.default_rng(0).normal(-1, 1, (300, 10)):
        gaps = np.zeros(366)
        gaps[200:210] = days
        assert subsampling_test(gaps, np.zeros(366)).p_value > 0.05


def test_an_evaluation_made_by_hand_needs_the_proxy_of_each_period() -> None:
    models, names = [EWMA(), HistoricalVolatility(5)], ("EWMA(0.94)", "HistoricalVolatility(5)")
    forecasts = walk_forward(models, series(400), horizon=2, train_size=30)
    for horizon in (1, 2):
        whole = forecasts.evaluate(horizon=horizon)
        fields = ("forecasts", "realized", "horizon", "train_size", "expanding", "refit_every")
        given = {field: getattr(whole, field) for field in fields}
        alone = Evaluation(**given, periods_per_year=None)
        assert alone.diebold_mariano(*names) == whole.diebold_mariano(*names)
        with pytest.raises(ModelError, match="proxy of each period"):
            alone.losses(by_period=True)


def test_identical_models_stay_or_leave_the_confidence_set_together() -> None:
    noise = np.random.default_rng(8).standard_normal((400, 3))
    losses = pd.DataFrame(noise + np.array([0, 0.1, 0.5]), columns=list("ABC"))
    alone = model_confidence_set(losses, simulations=50_000)
    more = losses.assign(D=losses["A"], E=losses["B"], F=losses["C"])
    chosen = model_confidence_set(more, simulations=50_000)
    assert 0.1 < alone.p_values["B"] < 0.3
    assert alone.models == ("A", "B")
    assert set(chosen.models) == set("ABDE")
    for name, twin in zip("ABC", "DEF", strict=True):
        assert chosen.p_values[name] == chosen.p_values[twin]
        assert chosen.p_values[name] == pytest.approx(alone.p_values[name], abs=0.01)


def test_the_confidence_set_of_two_models_is_the_diebold_mariano_test() -> None:
    first, second = np.random.default_rng(6).gamma(2, size=(2, 400))
    second += 0.2
    test = diebold_mariano(first, second, horizon=5)
    losses = pd.DataFrame({"A": second, "B": first})
    chosen = model_confidence_set(losses, horizon=5, simulations=100_000)
    assert 0.001 < test.p_value < 0.1
    assert list(chosen.p_values) == ["B", "A"]
    assert chosen.p_values["A"] == pytest.approx(test.p_value, abs=0.003)
    assert (chosen.observations, chosen.degrees) == (test.observations, test.degrees)


@pytest.mark.parametrize("models", [3, 6])
def test_the_confidence_set_agrees_with_the_studentized_range(models: int) -> None:
    noise = np.random.default_rng(models).standard_normal((2000, models))
    losses = pd.DataFrame(noise, columns=list("ABCDEF")[:models])
    losses["A"] += 0.05
    chosen = model_confidence_set(losses, simulations=20_000)
    gaps = [diebold_mariano(losses["A"], losses[name]).statistic for name in losses.columns[1:]]
    expected = stats.studentized_range.sf(math.sqrt(2) * max(gaps), models, chosen.degrees)
    assert 0.1 < expected < 0.2
    assert chosen.p_values["A"] == pytest.approx(expected, abs=0.015)


@pytest.mark.parametrize("horizon", [1, 5, 21])
def test_the_confidence_set_rarely_loses_an_equal_model(horizon: int) -> None:
    rng = np.random.default_rng(horizon)
    lost = 0
    for seed in range(400):
        noise = rng.standard_normal((500 + horizon, 5)) * [0.2, 0.5, 1, 1, 2]
        paths = np.lib.stride_tricks.sliding_window_view(noise, horizon, axis=0).mean(axis=2)
        losses = pd.DataFrame(paths)
        chosen = model_confidence_set(losses, horizon=horizon, simulations=500, seed=seed)
        lost += len(chosen.models) < 5
    assert 0.06 < lost / 400 < 0.16


def test_the_confidence_set_starts_with_the_best_model() -> None:
    rng = np.random.default_rng(7)
    common = rng.standard_normal((1000, 1))
    noise = common + 0.1 * rng.standard_normal((1000, 4))
    losses = pd.DataFrame(noise + np.array([0.05, 0.0, 0.002, 0.2]), columns=list("ABCD"))
    chosen = model_confidence_set(losses, loss="qlike")
    assert list(chosen.p_values) == ["B", "C", "A", "D"]
    assert chosen.models == ("B", "C")
    assert str(chosen) == "90% confidence set, QLIKE, 1000 forecasts: B, C"
    assert model_confidence_set(losses, loss="qlike") == chosen
    assert model_confidence_set(losses[["D"]]).models == ("D",)


def test_the_confidence_set_needs_enough_finite_losses() -> None:
    losses = pd.DataFrame(np.random.default_rng(8).standard_normal((100, 3)), columns=list("ABC"))
    with pytest.raises(ModelError, match="too few"):
        model_confidence_set(losses, horizon=21)
    with pytest.raises(ModelError, match="finite"):
        model_confidence_set(losses.mask(losses > 2))
    with pytest.raises(ModelError, match="level"):
        model_confidence_set(losses, level=90)


def test_unknown_names_are_refused() -> None:
    result = walk_forward([EWMA(), HistoricalVolatility(5)], series(80), train_size=30).evaluate()
    with pytest.raises(ModelError, match="GARCH"):
        result.diebold_mariano("EWMA(0.94)", "GARCH(1,1)")
    with pytest.raises(ModelError, match="mae"):
        result.losses("mae")


def test_the_report_states_the_protocol() -> None:
    returns = series(80)
    returns.attrs["periods_per_year"] = 365
    forecasts = walk_forward([EWMA(), HistoricalVolatility(5)], returns, horizon=2, train_size=30)
    result = forecasts.evaluate()
    report = str(result)
    for text in (
        "49 forecasts",
        "2024-01-30",
        "2024-03-18",
        "horizon 2",
        "squared return",
        "30",
        "every 21",
        "EWMA(0.94)",
        "365",
    ):
        assert text in report
    test = str(result.diebold_mariano("EWMA(0.94)", "HistoricalVolatility(5)"))
    assert "QLIKE" in test
    assert "p = " in test


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"models": []}, "at least one model"),
        ({"models": [EWMA(), EWMA()]}, "two models are named"),
        ({"train_size": 60}, "at least 61 returns"),
        ({"train_size": 0}, "train_size"),
        ({"refit_every": 0}, "refit_every"),
        ({"horizon": 0}, "horizon"),
        ({"returns": series().mask(series().index == "2024-02-20")}, "missing"),
    ],
)
def test_unusable_settings_are_refused(options: dict, message: str) -> None:
    settings = {"models": [EWMA()], "returns": series(), "train_size": 30, **options}
    models, returns = settings.pop("models"), settings.pop("returns")
    with pytest.raises(ModelError, match=message):
        walk_forward(models, returns, **settings)


@pytest.mark.parametrize(
    ("proxy", "message"),
    [
        ((series() ** 2).rename("p").iloc[:-1], "proxy"),
        (series().rename("p"), "negative"),
        (series() ** 2, "name"),
    ],
)
def test_unusable_proxies_are_refused(proxy: pd.Series, message: str) -> None:
    forecasts = walk_forward([EWMA()], series(), train_size=30)
    with pytest.raises(ModelError, match=message):
        forecasts.evaluate(proxy)


@pytest.mark.parametrize(
    ("error", "size", "date"),
    [(ModelError, 41, "2024-02-10"), (ConvergenceError, 30, "2024-01-30")],
)
def test_a_failed_estimation_says_when(error: type[ModelError], size: int, date: str) -> None:
    class Failing(Stub):
        def fit(self, returns: pd.Series) -> Fitted:
            if len(returns) == size:
                raise error("no solution")
            return super().fit(returns)

    with pytest.raises(error, match="no solution") as caught:
        walk_forward([Failing()], series(), train_size=30, refit_every=11)
    assert date in caught.value.__notes__[0]


@pytest.mark.parametrize("expanding", [True, False])
def test_a_model_that_does_not_converge_keeps_its_parameters(expanding: bool) -> None:
    class Unsure(Stub):
        def fit(self, returns: pd.Series) -> Fitted:
            if returns.index[-1] == pd.Timestamp("2024-02-09"):
                raise ConvergenceError("no solution")
            return super().fit(returns)

    returns, options = series(), {"train_size": 30, "refit_every": 10, "expanding": expanding}
    with pytest.warns(ModelWarning, match="1 of 4 estimations failed") as caught:
        table = walk_forward([Unsure()], returns, **options).variance["Stub"]
    assert "2024-02-09: no solution" in str(caught[0].message)
    assert caught[0].filename == __file__
    kept = table.loc["2024-02-09":"2024-02-18"]
    expected = (returns.iloc[:30] ** 2).mean() + returns.loc[kept.index] ** 2
    np.testing.assert_allclose(kept[1], expected)
    usual = walk_forward([Stub()], returns, **options).variance["Stub"]
    pd.testing.assert_frame_equal(table.drop(kept.index), usual.drop(kept.index))


def test_repeated_warnings_become_one() -> None:
    class Worried(Stub):
        def fit(self, returns: pd.Series) -> Fitted:
            warnings.warn("old function", FutureWarning, stacklevel=2)
            if len(returns) > 30:
                warnings.warn(f"doubt after {len(returns)} returns", ModelWarning, stacklevel=2)
                warnings.warn("another doubt", ModelWarning, stacklevel=2)
            return super().fit(returns)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        walk_forward([Worried()], series(), train_size=30, refit_every=10)
    doubts = [item for item in caught if item.category is ModelWarning]
    assert len(doubts) == 1
    assert "3 of 4" in str(doubts[0].message)
    assert "2024-02-09: doubt after 40 returns" in str(doubts[0].message)
    assert doubts[0].filename == __file__
    assert sum(item.category is FutureWarning for item in caught) == 4


def test_a_warning_of_every_step_is_shown_once() -> None:
    # Returns in percent worry the model when it is estimated, and each time it reads new returns.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        walk_forward([GARCHModel(), EWMA()], 100 * series(400), train_size=300, refit_every=10)
    worries = [str(item.message) for item in caught if "percent" in str(item.message)]
    assert len(worries) == len(set(worries)) <= 3


def test_range_variance_matches_the_formula() -> None:
    frame = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "open": [100.0, 51.0, 50.0],
            "high": [104.0, 53.0, 52.0],
            "low": [99.0, 50.0, 49.0],
            "close": [102.0, 52.0, 50.5],
            "split": [0.0, 2.0, 0.0],
            "dividend": [0.0, 0.0, 0.5],
        }
    )
    data = MarketData.from_frame(frame, symbol="X", calendar="XNYS", ingested_at=utc("2024-02-01"))
    parkinson = [math.log(53 / 50) ** 2, math.log(52 / 49) ** 2]
    overnight = [math.log(2 * 51 / 102) ** 2, math.log((50 + 50 * 0.5 / 50.5) / 52) ** 2]
    expected = [n + p / (4 * math.log(2)) for n, p in zip(overnight, parkinson, strict=True)]
    proxy = range_variance(data)
    np.testing.assert_allclose(proxy, expected, rtol=1e-10)
    assert proxy.index.equals(data.returns.index)
    assert proxy.name == "squared overnight return plus Parkinson range"


def test_proxies_are_unbiased_and_the_range_is_less_noisy() -> None:
    rng = np.random.default_rng(11)
    days, steps, night, day = 3000, 2000, 0.005, 0.01
    opening = rng.normal(scale=night, size=days)
    path = np.cumsum(rng.normal(scale=day / math.sqrt(steps), size=(days, steps)), axis=1)
    close = np.cumsum(opening + path[:, -1])
    start = close - path[:, -1]
    logs = {
        "open": start,
        "high": start + np.maximum(path.max(axis=1), 0),
        "low": start + np.minimum(path.min(axis=1), 0),
        "close": close,
    }
    frame = pd.DataFrame({name: 100 * np.exp(values) for name, values in logs.items()})
    frame.insert(0, "date", pd.date_range("2015-01-01", periods=days))
    options = {"calendar": "24/7", "stamped": "start", "ingested_at": utc("2026-01-01")}
    data = MarketData.from_frame(frame, symbol="X", **options)
    truth = night**2 + day**2
    square, spread = squared_returns(data.returns), range_variance(data)
    assert square.name == "squared return"
    assert square.mean() == pytest.approx(truth, rel=0.08)
    assert spread.mean() == pytest.approx(truth, rel=0.06)
    assert spread.std() < 0.6 * square.std()


def test_a_rescaled_proxy_has_the_level_of_squared_returns() -> None:
    returns = series()
    proxy = (returns**2 * 0.8).rename("half a day")
    corrected = rescaled(proxy, returns)
    assert corrected.name == "half a day, multiplied by 1.250"
    np.testing.assert_allclose(corrected, returns**2, rtol=1e-12)
    # Days that only one of the two has say nothing about the factor.
    returns.iloc[-20:] *= 10
    corrected = rescaled(proxy.iloc[:-20], returns)
    np.testing.assert_allclose(corrected, returns.iloc[:-20] ** 2, rtol=1e-12)
    with pytest.raises(ModelError, match="no date in common"):
        rescaled(proxy.iloc[:-20], returns.iloc[-20:])


@pytest.mark.parametrize("aware", ["the returns", "measured"])
def test_dates_with_and_without_a_timezone_are_not_mixed(aware: str) -> None:
    returns = series()
    measure = (returns**2).rename("measured")
    if aware == "measured":
        measure = measure.tz_localize("UTC")
    else:
        returns = returns.tz_localize("UTC")
    message = f"the dates of {aware} have a timezone"
    with pytest.raises(ModelError, match=message):
        rescaled(measure, returns)
    forecasts = walk_forward([Stub()], returns, train_size=50)
    with pytest.raises(ModelError, match=message):
        forecasts.evaluate(measure)
    with pytest.raises(ModelError, match="two values for the same date"):
        forecasts.evaluate(pd.concat([returns**2] * 2).rename("measured"))


def test_threads_leave_the_warnings_of_the_program_as_they_were() -> None:
    returns, before = series(400), list(warnings.filters)
    models = [GARCHModel(), GJRGARCHModel(), GARCHModel(mean="zero"), EWMA()]

    def study(model) -> pd.DataFrame:
        return walk_forward([model], returns, train_size=300, refit_every=25).variance

    with ThreadPoolExecutor(4) as threads:
        together = list(threads.map(study, models))
    assert warnings.filters == before
    for one, model in zip(together, models, strict=True):
        pd.testing.assert_frame_equal(one, study(model))


def judged(first, second, realized) -> Comparison:
    """Compare two series of forecasts, one per day, with what happened."""
    dates = pd.date_range("2010-01-01", periods=len(realized), name="session")
    result = Evaluation(
        forecasts=pd.DataFrame({"First": first, "Second": second}, dates),
        realized=pd.Series(realized, dates, name="variance"),
        horizon=1,
        train_size=1,
        expanding=True,
        refit_every=1,
        periods_per_year=None,
        measured=pd.Series(realized, dates, name="variance"),
    )
    return result.compare("First", "Second")


def test_a_comparison_asks_three_tests_and_reads_how_long_two_models_disagree() -> None:
    rng = np.random.default_rng(0)
    realized = rng.chisquare(5, 1010) / 5
    first, second = np.exp(0.2 * rng.standard_normal((2, 1010)) * [[1], [4]])
    found = judged(first, second, realized)
    gaps = LOSSES["qlike"](realized, first), LOSSES["qlike"](realized, second)
    names = {"first": "First", "second": "Second", "loss": "qlike"}
    assert found.usual == diebold_mariano(*gaps, **names)
    assert found.cautious == diebold_mariano(*gaps, **names, degrees=8)
    assert found.blocks.p_value == subsampling_test(*gaps).p_value
    ratio = np.log(first / second)
    centred = ratio - ratio.mean()
    assert found.lag == 50
    assert found.memory == pytest.approx((centred[50:] @ centred[:-50]) / (centred @ centred))
    assert (found.answer, found.better, found.reasons) == ("gap", "First", ())
    assert str(found).endswith("First has the lower loss over this period.")
    swapped = judged(second, first, realized)
    assert (swapped.answer, swapped.better) == ("gap", "Second")


def test_a_comparison_without_any_gap_says_so() -> None:
    rng = np.random.default_rng(0)
    first, second = np.exp(0.2 * rng.standard_normal((2, 1000)))
    found = judged(first, second, rng.chisquare(5, 1000) / 5)
    assert (found.answer, found.better, found.reasons) == ("no gap", None, ())
    assert str(found).endswith("No gap found.")
    same = judged(first, first, rng.chisquare(5, 1000) / 5)
    assert (same.answer, same.memory) == ("no gap", 0)
    constant = judged(np.ones(1000), np.full(1000, 1.1), rng.chisquare(5, 1000) / 5)
    assert constant.memory == 0


def test_a_comparison_refuses_to_conclude_from_criteria_written_before() -> None:
    rng = np.random.default_rng(0)
    first, second = np.exp(0.2 * rng.standard_normal((2, 999)) * [[1], [4]])
    short = judged(first, second, rng.chisquare(5, 999) / 5)
    assert max(short.usual.p_value, short.cautious.p_value, short.blocks.p_value) < 0.05
    assert (short.answer, short.better) == ("not reliable", None)
    assert short.reasons == ("999 forecasts are fewer than 1,000",)

    slow = np.exp(0.3 * np.sin(np.arange(2000) * 2 * np.pi / 1000))
    lasting = judged(slow, np.full(2000, 3.0), rng.chisquare(5, 2000) / 5)
    assert lasting.answer == "not reliable"
    assert lasting.reasons == (
        "the gap between the forecasts lasts: its autocorrelation after 100 periods is 0.82, "
        "above 0.2",
    )
    assert "Statistical inference is not reliable: the gap" in str(lasting)


def test_tests_that_disagree_do_not_make_a_conclusion() -> None:
    rng = np.random.default_rng(3)
    first, second = np.exp(0.05 * rng.standard_normal((2, 1000)))
    verbs = {1: "finds", 2: "find"}
    seen = set()
    for size in np.arange(1.02, 1.3, 0.02):
        found = judged(first, second * size, rng.chisquare(20, 1000) / 20)
        clear = sum(test.p_value < 0.05 for test in (found.usual, found.cautious, found.blocks))
        if clear in verbs:
            seen.add(clear)
            assert found.answer == "not reliable"
            assert found.reasons == (f"only {clear} of 3 tests {verbs[clear]} a gap at 5%",)
    assert seen


def test_two_columns_with_the_same_name_are_refused() -> None:
    losses = pd.DataFrame(np.random.default_rng(0).random((200, 3)), columns=["A", "B", "A"])
    with pytest.raises(ModelError, match="two models are named A"):
        model_confidence_set(losses)
