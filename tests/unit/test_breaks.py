import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import approx_fprime

from volatilitylab.core import ConvergenceError, ModelError, ModelWarning
from volatilitylab.forecasting import walk_forward
from volatilitylab.regimes import BreakModel, breaks, simulate_breaks
from volatilitylab.volatility import GARCHModel


@pytest.fixture(scope="module")
def market() -> pd.DataFrame:
    """The volatility is three times higher from day 1400 to day 2300."""
    return simulate_breaks(3000, [1e-4, 9e-4, 1e-4], [1400, 2300], nu=6, seed=1)


@pytest.fixture(scope="module")
def fit(market):
    return BreakModel().fit(market["return"])


@pytest.fixture(scope="module")
def calm() -> pd.Series:
    """A GARCH without any break."""
    return simulate_breaks(3000, [1e-4], nu=6, seed=1)["return"]


def test_the_breaks_are_found(market, fit) -> None:
    found = market.index.get_indexer(fit.breaks["date"])
    assert np.abs(found - [1400, 2300]).max() <= 40
    assert (fit.breaks["earliest"] <= market.index[[1400, 2300]]).all()
    assert (fit.breaks["latest"] >= market.index[[1400, 2300]]).all()
    assert (fit.breaks["gain"] > 0).all()
    for column in ("variance", "level"):
        assert fit.periods[column].to_numpy() == pytest.approx([1e-4, 9e-4, 1e-4], rel=0.35)
    assert fit.periods["returns"].sum() == 3000
    assert list(fit.periods["start"][1:]) == list(fit.breaks["date"])


def test_the_persistence_falls_once_the_breaks_are_known(fit) -> None:
    diagnostics = fit.diagnostics
    assert diagnostics.persistence < diagnostics.persistence_without_breaks
    assert diagnostics.bic < diagnostics.bic_without_breaks


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_clusters_of_volatility_are_not_breaks(seed: int) -> None:
    returns = simulate_breaks(2000, [1e-4], alpha=0.06, beta=0.93, seed=seed)["return"]
    fit = BreakModel().fit(returns)
    assert fit.breaks.empty
    assert len(fit.periods) == 1
    assert fit.diagnostics.bic == fit.diagnostics.bic_without_breaks


def test_without_a_break_it_is_a_garch(calm) -> None:
    fit = BreakModel(mean="zero").fit(calm)
    garch = GARCHModel(mean="zero", distribution="t").fit(calm)
    for name in ("alpha", "beta", "nu"):
        same = garch.parameters.get(name, garch.parameters.get(f"{name}[1]"))
        assert fit.parameters[name] == pytest.approx(same, rel=0.02)


def test_the_likelihood_is_the_one_of_a_plain_loop(market, fit) -> None:
    given = fit.parameters
    levels = [given[f"level[{i}]"] for i in fit.periods.index]
    limits = [*fit.breaks["date"], pd.Timestamp.max]
    total, period, ahead = 0.0, 0, 1.0
    scale = (1 - 2 / given["nu"]) ** 0.5
    for date, value in market["return"].items():
        while date >= limits[period]:
            period += 1
        surprise = (value - given["mu"]) / levels[period] ** 0.5
        deviation = ahead**0.5 * scale
        total += stats.t.logpdf(surprise, given["nu"], scale=deviation) - np.log(levels[period]) / 2
        rest = 1 - given["alpha"] - given["beta"]
        ahead = rest + given["alpha"] * surprise**2 + given["beta"] * ahead
    assert fit.diagnostics.log_likelihood == pytest.approx(total, abs=1e-6)


def test_the_slope_matches_finite_differences(market) -> None:
    squares = ((market["return"] / market["return"].std()) ** 2).to_numpy()
    point = breaks._point(0.1, 0.95, 6.0, [0.1, -0.2, 0.4])
    given = breaks._Periods.of(len(squares), (900, 1700))
    expected = approx_fprime(point, lambda x: breaks._objective(x, squares, given)[0], 1e-6)
    assert breaks._objective(point, squares, given)[1] == pytest.approx(expected, abs=1e-6)


def test_the_plan_is_the_best_of_all(calm) -> None:
    squares = (calm.iloc[:90] ** 2 / (calm.iloc[:90] ** 2).mean()).to_numpy()
    search = breaks._Search(squares, minimum=20)
    alone, _, two = search.plan(breaks._point(0.1, 0.9, 6.0, []), maximum=2)
    means = [squares[day : day + 20].mean() for day in range(71)]
    levels = np.linspace(np.log(min(means)), np.log(max(means)), breaks.LEVELS)
    daily = []
    for level in levels:
        shocks = squares / np.exp(level)
        daily.append(
            breaks._likelihood(shocks, breaks._filter(shocks, 0.09, 0.81), 6.0) - level / 2
        )
    daily = np.array(daily)
    assert alone.log_likelihood == pytest.approx(daily.sum(axis=1).max())
    heights = {
        (a, b): sum(part.sum(axis=1).max() for part in np.split(daily, [a, b], axis=1))
        for a in range(20, 51)
        for b in range(a + 20, 71)
    }
    assert two.breaks == max(heights, key=heights.get)
    assert two.log_likelihood == pytest.approx(max(heights.values()))


def test_the_search_climbs_from_every_plan() -> None:
    """Many dynamics advise the same dates, which must not hide better ones."""
    returns = simulate_breaks(800, [1.0, 4.0, 1.0], [266, 400], nu=5, seed=18)["return"]
    search = breaks._Search((returns**2 / (returns**2).mean()).to_numpy(), minimum=100)
    plans = [search.plan(breaks._point(*dynamics, []), 2)[2] for dynamics in breaks.DYNAMICS]
    climbed = [search.climb(plan.breaks, plan.point).log_likelihood for plan in plans]
    assert search.run(2)[2].log_likelihood >= max(climbed) - 1e-6


def test_the_profile_is_the_likelihood_for_each_date(market) -> None:
    squares = (market["return"] ** 2 / (market["return"] ** 2).mean()).to_numpy()
    search = breaks._Search(squares, minimum=125)
    peak = search.climb((1400, 2300), breaks._point(0.1, 0.95, 6.0, [-1.0, 1.0, -1.0]))
    days, heights = search.profile(peak, 0)
    assert (days[0], days[-1]) == (125, 2175)
    for day in (125, 700, 1399, 1400, 1401, 1800, 2175):
        given = breaks._Periods.of(3000, (day, 2300))
        exact = -3000 * breaks._objective(peak.point, squares, given)[0]
        assert heights[day - 125] == pytest.approx(exact, abs=0.1)


def test_the_dates_explain_the_returns_almost_as_well(market) -> None:
    squares = (market["return"] ** 2 / (market["return"] ** 2).mean()).to_numpy()
    search = breaks._Search(squares, minimum=125)
    peak = search.climb((1400, 2300), breaks._point(0.1, 0.95, 6.0, [-1.0, 1.0, -1.0]))
    peak = search.adjust(peak)
    earliest, latest = search.dates(peak, 1)

    def lost(day: int) -> float:
        return 2 * (peak.log_likelihood - search.moved(peak, 1, day).log_likelihood)

    assert earliest <= peak.breaks[1] <= latest
    assert max(lost(earliest), lost(latest)) <= breaks.DATE_LIMIT + 0.05
    outside = [*range(earliest - 40, earliest, 8), *range(latest + 8, latest + 41, 8)]
    assert min(map(lost, outside)) > breaks.DATE_LIMIT - 0.05


def test_each_level_is_the_one_of_its_returns() -> None:
    """Extreme shocks in the calm period only, which one factor for both would not see."""
    generator = np.random.default_rng(1)
    calm, wild = generator.standard_t(3, 1000) / 3**0.5, 2 * generator.standard_normal(1000)
    returns = pd.Series(np.concatenate([calm, wild]) / 100)
    fit = BreakModel().fit(returns)
    shocks = (returns - fit.parameters["mu"]) ** 2 / fit.conditional_variance
    period = np.repeat(fit.periods.index, fit.periods["returns"])
    assert len(fit.periods) == 2
    assert shocks.groupby(period).mean().to_numpy() == pytest.approx(1)


def test_a_period_reports_the_variance_of_its_returns(market, fit) -> None:
    squares = (market["return"] - fit.parameters["mu"]) ** 2
    period = np.repeat(fit.periods.index, fit.periods["returns"])
    expected = squares.groupby(period).mean().to_numpy()
    assert fit.periods["variance"].to_numpy() == pytest.approx(expected)
    given = fit.parameters
    rest = 1 - given["alpha"] - given["beta"]
    for i, level in fit.periods["level"].items():
        factor = given[f"factor[{i}]"]
        long_run = rest / (1 - factor * given["alpha"] - given["beta"])
        assert level == pytest.approx(factor * given[f"level[{i}]"] * long_run)


def test_the_unit_of_the_returns_does_not_matter(market, fit) -> None:
    percent = BreakModel().fit(market["return"] * 100)
    pd.testing.assert_frame_equal(percent.breaks, fit.breaks, rtol=1e-3)
    assert percent.periods["variance"].to_numpy() == pytest.approx(
        fit.periods["variance"].to_numpy() * 1e4, rel=1e-3
    )


def test_the_forecast_goes_back_to_the_last_level(market, fit) -> None:
    given, level = fit.parameters, fit.periods.loc[3, "level"]
    alpha = given["alpha"] * given["factor[3]"]
    last = (market["return"].iloc[-1] - given["mu"]) ** 2
    first = (
        (1 - alpha - given["beta"]) * level
        + alpha * last
        + given["beta"] * fit.conditional_variance.iloc[-1]
    )
    forecast = fit.forecast(2000)
    assert forecast.variance.iloc[0] == pytest.approx(first)
    second = level + (alpha + given["beta"]) * (first - level)
    assert forecast.variance.iloc[1] == pytest.approx(second)
    assert forecast.variance.iloc[-1] == pytest.approx(level, rel=1e-3)
    rolling = fit.rolling_forecast(5, dates=10)
    assert rolling.iloc[-1].to_numpy() == pytest.approx(forecast.variance.iloc[:5].to_numpy())
    assert rolling[1].iloc[:-1].to_numpy() == pytest.approx(
        fit.conditional_variance.iloc[-9:].to_numpy()
    )


@pytest.fixture(scope="module")
def surprising() -> pd.Series:
    """A GARCH without a break, with Laplace shocks: a Student t distribution has the wrong tail."""
    shocks = np.random.default_rng(4).laplace(scale=0.5**0.5, size=3000)
    values, variance = [], 1e-4
    for shock in shocks:
        values.append(variance**0.5 * shock)
        variance = 2e-6 + 0.08 * values[-1] ** 2 + 0.90 * variance
    return pd.Series(values[500:], pd.bdate_range("2010-01-01", periods=2500))


def test_each_step_is_the_mean_of_the_step_before(surprising) -> None:
    """The variance is linear in the last squared shock, so one step can be fed with its mean."""
    fit = BreakModel().fit(surprising)
    assert fit.parameters["factor[1]"] < 0.95
    longer = surprising.copy()
    for step in fit.forecast(5).variance:
        assert fit.apply(longer).forecast(1).variance.iloc[0] == pytest.approx(step)
        longer[longer.index[-1] + pd.offsets.BDay()] = fit.parameters["mu"] + step**0.5


def test_without_a_break_the_forecasts_are_those_of_a_matched_garch(surprising) -> None:
    ours = BreakModel().fit(surprising).forecast(250).variance
    garch = GARCHModel(distribution="t", match_variance=True).fit(surprising)
    assert ours.to_numpy() == pytest.approx(garch.forecast(250).variance.to_numpy(), rel=0.03)


def test_a_variance_that_never_stops_growing_has_no_level() -> None:
    """One extreme day raises the mean of the squared shocks, and so the persistence."""
    broken = simulate_breaks(1000, [1e-4], nu=6, seed=2)["return"]
    broken.iloc[700] = 0.5
    with pytest.warns(ModelWarning, match="long horizons"):
        fit = BreakModel(minimum=500).fit(broken)
    given = fit.parameters
    assert given["factor[1]"] * given["alpha"] + given["beta"] > 1
    assert fit.periods.loc[1, "level"] == np.inf
    assert fit.forecast(500).variance.is_monotonic_increasing


def test_apply_reads_other_returns(market) -> None:
    returns = market["return"]
    fit = BreakModel().fit(returns.iloc[:2200])
    same = fit.apply(returns.iloc[:2200])
    pd.testing.assert_series_equal(same.conditional_variance, fit.conditional_variance)
    longer = fit.apply(returns)
    assert len(fit.breaks) == 1
    pd.testing.assert_series_equal(
        longer.conditional_variance.iloc[:2200], fit.conditional_variance
    )
    assert longer.forecast(3000).variance.iloc[-1] == pytest.approx(
        fit.periods.loc[2, "level"], rel=1e-3
    )
    with pytest.raises(ModelError, match="labels"):
        fit.apply(returns.reset_index(drop=True))


def test_it_can_be_compared_with_the_other_models(market) -> None:
    returns = market["return"].iloc[1000:2600]
    made = walk_forward([GARCHModel(), BreakModel()], returns, train_size=1200, refit_every=100)
    assert list(made.evaluate().forecasts) == ["GARCH(1,1)", "GARCH(1,1)-t with breaks"]


def test_a_period_has_a_minimum_length(market) -> None:
    fit = BreakModel(minimum=1100).fit(market["return"])
    assert fit.periods["returns"].min() >= 1100


def test_the_number_of_breaks_has_a_maximum(market) -> None:
    assert len(BreakModel(maximum=1).fit(market["return"]).breaks) <= 1


def test_the_search_goes_on_while_more_breaks_are_better() -> None:
    """The first search advises one break here, and the best number is not close to it."""
    dates = [300 * i for i in range(1, 12)]
    crowded = simulate_breaks(3600, [1e-4, 16e-4] * 6, dates, nu=6, seed=1)["return"]
    assert len(BreakModel().fit(crowded).breaks) == 8


def test_an_index_without_dates_works(market, fit) -> None:
    numbers = BreakModel().fit(market["return"].reset_index(drop=True))
    assert list(market.index[numbers.breaks["date"]]) == list(fit.breaks["date"])


def test_one_extreme_day_is_not_a_break(calm) -> None:
    crash = calm.copy()
    crash.iloc[1500] = -0.25
    assert BreakModel().fit(crash).breaks.empty


def test_a_period_that_never_moves_is_refused(calm) -> None:
    stuck = calm.copy()
    stuck.iloc[1000:1500] = 0.0
    with pytest.raises(ConvergenceError, match="never moves"):
        BreakModel(mean="zero").fit(stuck)


def test_a_search_that_stops_too_early_is_refused(calm, monkeypatch) -> None:
    monkeypatch.setattr(breaks, "EVALUATIONS", 3)
    with pytest.raises(ConvergenceError, match="did not end"):
        BreakModel().fit(calm)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"maximum": 0}, "maximum"),
        ({"minimum": 10}, "minimum"),
        ({"mean": "median"}, "mean"),
    ],
)
def test_wrong_settings_are_refused(settings, message: str) -> None:
    with pytest.raises(ModelError, match=message):
        BreakModel(**settings)


def test_two_periods_need_enough_returns(calm) -> None:
    with pytest.raises(ModelError, match="at least 250 returns"):
        BreakModel().fit(calm.iloc[:249])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        BreakModel().fit(calm.iloc[:250])


def test_the_simulated_market_has_the_levels_asked_for() -> None:
    data = simulate_breaks(40_000, [1e-4, 9e-4], [20_000], seed=4)
    halves = data["return"].iloc[:20_000].var(), data["return"].iloc[20_000:].var()
    assert halves == pytest.approx([1e-4, 9e-4], rel=0.1)
    assert (data["level"].iloc[[0, 19_999, 20_000]] == [1e-4, 1e-4, 9e-4]).all()
    shocks = data["return"] / data["variance"] ** 0.5
    assert shocks.std() == pytest.approx(1, abs=0.02)
    pd.testing.assert_frame_equal(data, simulate_breaks(40_000, [1e-4, 9e-4], [20_000], seed=4))


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"variances": [1e-4, 4e-4]}, "one variance more"),
        ({"variances": [0.0]}, "positive"),
        ({"variances": [1.0, 2.0], "breaks": [0]}, "between"),
        ({"variances": [1.0, 2.0, 1.0], "breaks": [60, 50]}, "increasing"),
        ({"variances": [1.0], "alpha": 0.5, "beta": 0.5}, "below 1"),
        ({"variances": [1.0], "nu": 2.0}, "nu"),
    ],
)
def test_an_impossible_market_is_refused(arguments, message: str) -> None:
    with pytest.raises(ModelError, match=message):
        simulate_breaks(100, **arguments)
