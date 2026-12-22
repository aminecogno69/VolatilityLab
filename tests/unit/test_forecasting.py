import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from tests.helpers import utc

from volatilitylab import MarketData
from volatilitylab.core import ModelError, ModelWarning, VarianceForecast
from volatilitylab.forecasting import (
    diebold_mariano,
    range_variance,
    squared_returns,
    walk_forward,
)
from volatilitylab.forecasting.accuracy import LOSSES
from volatilitylab.volatility import (
    EWMA,
    APARCHModel,
    GARCHModel,
    GJRGARCHModel,
    HistoricalVolatility,
)


@dataclass(frozen=True)
class Fitted:
    """Fitted stub: step k is k times (mean square seen by ``fit`` + latest square)."""

    level: float
    seen: pd.Series
    calls: list

    def rolling_forecast(self, horizon: int = 1, dates: int = 1) -> pd.DataFrame:
        latest = self.level + self.seen.iloc[-dates:] ** 2
        return pd.DataFrame({step: step * latest for step in range(1, horizon + 1)})

    def forecast(self, horizon: int = 1) -> VarianceForecast:
        values = self.rolling_forecast(horizon).iloc[-1]
        return VarianceForecast("Stub", self.seen.index[-1], values)

    def apply(self, returns: pd.Series) -> "Fitted":
        self.calls.append(("apply", returns))
        return type(self)(self.level, returns, self.calls)


@dataclass(frozen=True)
class Stub:
    name: str = "Stub"
    result: type = Fitted
    calls: list = field(default_factory=list)

    def fit(self, returns: pd.Series) -> Fitted:
        self.calls.append(("fit", returns))
        return self.result(float((returns**2).mean()), returns, self.calls)

    def seen(self, kind: str) -> list[pd.Series]:
        return [returns for name, returns in self.calls if name == kind]


def series(size: int = 60, seed: int = 0) -> pd.Series:
    values = np.random.default_rng(seed).normal(scale=0.01, size=size)
    return pd.Series(values, index=pd.date_range("2024-01-01", periods=size, name="session"))


def test_forecasts_are_dated_and_aligned_with_what_happened_next() -> None:
    returns, model = series(), Stub()
    result = walk_forward([model], returns, horizon=2, train_size=50, refit_every=4)
    assert [len(known) for known in model.seen("fit")] == [50, 54, 58]
    assert [len(known) for known in model.seen("apply")] == [53, 57, 58]
    for known in model.seen("fit") + model.seen("apply"):
        pd.testing.assert_series_equal(known, returns.iloc[: len(known)])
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
    )
    assert len(result.forecasts) == 5
    for model in models:
        simulated = horizon > 1 and isinstance(model, APARCHModel)
        for first, end in ((300, 300), (300, 301), (300, 302), (303, 303), (303, 304)):
            begin = 0 if expanding else first - 300
            fitted = model.fit(returns.iloc[begin:first]).apply(returns.iloc[begin:end])
            found = result.forecasts.loc[returns.index[end - 1], model.name]
            expected = fitted.forecast(horizon).variance.mean()
            assert found == pytest.approx(expected, rel=0.01 if simulated else 1e-9)


def test_a_model_that_reads_the_future_is_refused() -> None:
    class Smoothed(Fitted):
        def rolling_forecast(self, horizon: int = 1, dates: int = 1) -> pd.DataFrame:
            table = super().rolling_forecast(horizon, dates)
            return table * 0 + (self.seen**2).mean()

    with pytest.raises(ModelError, match="not known yet"):
        walk_forward([Stub(result=Smoothed)], series(), train_size=30)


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


def test_the_shortest_training_sample_is_enough() -> None:
    result = walk_forward([HistoricalVolatility(21)], series(), train_size=21, refit_every=30)
    expected = series().rolling(21).var().iloc[20:-1]
    np.testing.assert_allclose(result.forecasts.iloc[:, 0], expected, rtol=1e-12)


def test_later_returns_never_change_a_forecast(asymmetric) -> None:
    returns = asymmetric.iloc[:320]
    altered = returns.copy()
    altered.iloc[310:] *= -5
    models = [GJRGARCHModel(), EWMA()]
    first, second = (
        walk_forward(models, values, train_size=300, refit_every=5) for values in (returns, altered)
    )
    known = returns.index[309]
    pd.testing.assert_frame_equal(
        first.forecasts.loc[:known], second.forecasts.loc[:known], check_exact=True
    )
    assert not first.forecasts.loc[known:].iloc[1:].equals(second.forecasts.loc[known:].iloc[1:])


def test_scores_match_their_definitions() -> None:
    returns = series()
    returns.attrs["periods_per_year"] = 252
    result = walk_forward([EWMA(), HistoricalVolatility(5)], returns, train_size=30)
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
    result = walk_forward(models, asymmetric, train_size=2000, refit_every=1000)
    names = [model.name for model in reversed(models)]
    assert list(result.scores().index) == names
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


@pytest.mark.parametrize(("gap", "text"), [(1.0, "p < 0.001"), (0.0, "p = 0.")])
def test_a_tiny_probability_is_not_shown_as_zero(gap: float, text: str) -> None:
    first, second = np.random.default_rng(2).standard_normal((2, 400))
    assert text in str(diebold_mariano(first + gap, second))


def test_diebold_mariano_needs_enough_different_losses() -> None:
    losses = np.arange(100.0)
    with pytest.raises(ModelError, match="too few"):
        diebold_mariano(losses, losses + 1, horizon=21)
    with pytest.raises(ModelError, match="same losses"):
        diebold_mariano(losses, losses)
    with pytest.raises(ModelError, match="finite"):
        diebold_mariano(losses, np.where(losses == 3, np.nan, losses))


def test_unknown_names_are_refused() -> None:
    result = walk_forward([EWMA(), HistoricalVolatility(5)], series(80), train_size=30)
    with pytest.raises(ModelError, match="GARCH"):
        result.diebold_mariano("EWMA(0.94)", "GARCH(1,1)")
    with pytest.raises(ModelError, match="mae"):
        result.losses("mae")


def test_the_report_states_the_protocol() -> None:
    returns = series(80)
    returns.attrs["periods_per_year"] = 365
    result = walk_forward([EWMA(), HistoricalVolatility(5)], returns, horizon=2, train_size=30)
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
        ({"proxy": (series() ** 2).rename("p").iloc[:-1]}, "proxy"),
        ({"proxy": series().rename("p")}, "negative"),
        ({"proxy": series() ** 2}, "name"),
    ],
)
def test_unusable_settings_are_refused(options: dict, message: str) -> None:
    settings = {"models": [EWMA()], "returns": series(), "train_size": 30, **options}
    models, returns = settings.pop("models"), settings.pop("returns")
    with pytest.raises(ModelError, match=message):
        walk_forward(models, returns, **settings)


def test_a_failed_estimation_says_when() -> None:
    class Failing(Stub):
        def fit(self, returns: pd.Series) -> Fitted:
            if len(returns) > 40:
                raise ModelError("no solution")
            return super().fit(returns)

    with pytest.raises(ModelError, match="no solution") as error:
        walk_forward([Failing()], series(), train_size=30, refit_every=11)
    assert "2024-02-10" in error.value.__notes__[0]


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
    assert "2 of 3" in str(doubts[0].message)
    assert "doubt after 40 returns" in str(doubts[0].message)
    assert doubts[0].filename == __file__
    assert sum(item.category is FutureWarning for item in caught) == 3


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
    data = MarketData.from_frame(frame, symbol="X", calendar="24/7", ingested_at=utc("2026-01-01"))
    truth = night**2 + day**2
    square, spread = squared_returns(data.returns), range_variance(data)
    assert square.name == "squared return"
    assert square.mean() == pytest.approx(truth, rel=0.08)
    assert spread.mean() == pytest.approx(truth, rel=0.06)
    assert spread.std() < 0.6 * square.std()
