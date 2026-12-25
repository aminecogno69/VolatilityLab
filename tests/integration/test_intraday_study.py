"""The multi-asset study on invented markets, with small samples."""

import hashlib
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.optimize

from volatilitylab.core import DataError, ModelError
from volatilitylab.forecasting import diebold_mariano
from volatilitylab.volatility import EWMA

FOLDER = Path(__file__).parents[2] / "experiments/volatility_forecasting"
PROTOCOL = FOLDER / "intraday_protocol.md"


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.syspath_prepend(FOLDER)
    import intraday_study

    text = PROTOCOL.read_text()
    small = {"TRAIN_SIZE": 250, "SMALLEST_SAMPLE": 150, "SLOWEST": 10, "FEWEST_DATES": 150}
    for name, value in small.items():
        monkeypatch.setattr(intraday_study, name, value)
        text = re.sub(rf"^(\| `{name}` \|) \S+ \|", rf"\1 {value} |", text, flags=re.MULTILINE)
    # The same protocol, with the settings of the small samples.
    monkeypatch.setattr(intraday_study, "PROTOCOL", tmp_path / "protocol.md")
    (tmp_path / "protocol.md").write_text(text)
    return intraday_study


@pytest.fixture
def make(study):
    import intraday_synthetic as synthetic

    def build(sessions: int = 500, seed: int = 0, world: str = "latent", **faults) -> pd.DataFrame:
        asset = synthetic.Asset("AA", 395, 0.01, "2018-01-01", sessions)
        table = synthetic.simulate(asset, seed, world=world, faults=synthetic.Faults(**faults))
        table.index = pd.DatetimeIndex(table["date"], name="session")
        return table.drop(columns=["date", "symbol"])

    return build


def test_the_protocol_gives_the_settings_of_the_code(monkeypatch) -> None:
    monkeypatch.syspath_prepend(FOLDER)
    import intraday_quality as quality
    import intraday_study as study

    study.check_settings(PROTOCOL.read_text())
    for module, name in ((study, "LEVEL"), (quality, "GRIDS"), (quality, "HALF_PRICE")):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, 0.5)
            with pytest.raises(DataError, match=name):
                study.check_settings(PROTOCOL.read_text())


def test_every_threshold_of_the_quality_checks_is_locked(monkeypatch) -> None:
    monkeypatch.syspath_prepend(FOLDER)
    import intraday_quality as quality
    import intraday_study as study

    numbers = {n for n, v in vars(quality).items() if n.isupper() and isinstance(v, int | float)}
    assert numbers <= set(study.settings())


def test_futures_are_not_one_class(study) -> None:
    assert study.asset_class("stocks", "C") == "Equities"
    assert study.asset_class("futures", "C") == "Commodity futures"
    assert study.asset_class("futures", "ES") == "Equity index future"
    with pytest.raises(DataError, match="no class for the future 'ZB'"):
        study.asset_class("futures", "ZB")


def test_the_daily_model_and_the_intraday_model_only_differ_by_their_input(study, make) -> None:
    named = {model.name: model for model in study.models(make())}
    daily, intraday = named[study.DAILY_HAR], named[study.INTRADAY]
    assert daily.lags == intraday.lags
    assert (daily.measure > 0).all()


def once(study, table: pd.DataFrame) -> list:
    """The versions of a table that no proof ever changes."""
    return [study.Version(table.index[0], table)]


def scores(study, table: pd.DataFrame, calendar=None):
    """Scores of a table without any exclusion."""
    calendar = table.index if calendar is None else calendar
    return study.score(study.forecast(once(study, table)), table, table, calendar)


def test_forecasts_never_read_later_sessions(study, make) -> None:
    table = make(420, crises=[405])
    known = study.forecast(once(study, table.iloc[:400])).variance
    whole = study.forecast(once(study, table)).variance
    shared = known.index.intersection(whole.index)
    assert len(shared) == 151
    # An estimation date is counted from the first forecast, so it does not move either.
    np.testing.assert_allclose(known.loc[shared], whole.loc[shared], rtol=1e-6)


@pytest.mark.parametrize("kind", ["stocks", "forex", "futures"])
def test_a_session_is_only_read_from_its_own_origin(study, make, kind) -> None:
    found = []
    for faults in ({}, {"crises": [380]}):  # the same prices until session 380
        table = make(420, **faults)
        asset = study.Asset("AA", kind, table, study.quality.check(table, 79))
        made = study.forecast(asset.versions(study.MAIN))
        found.append((made.variance, made.level.drop(columns=[study.SQUARED, study.UNSCALED])))
    day = table.index[380]
    for quiet, crisis in zip(*found, strict=True):
        assert quiet.index.equals(crisis.index)
        earlier = quiet.index < day
        assert earlier.sum() == 380 - study.TRAIN_SIZE + 1
        pd.testing.assert_frame_equal(quiet[earlier], crisis[earlier], check_exact=True)
        assert (quiet.loc[day] != crisis.loc[day]).all()


def test_a_target_never_reads_later_sessions_for_its_scale(study, make) -> None:
    table = make(420)
    later = table.copy()
    later.iloc[405:, later.columns.get_loc("rv5_ss")] *= 50
    one, two = (scores(study, frame).losses("rv5_ss", 5, "qlike") for frame in (table, later))
    before = one.index[one.index < table.index[399]]
    pd.testing.assert_frame_equal(one.loc[before], two.loc[before])


def test_the_scores_are_those_of_the_library(study, make) -> None:
    from volatilitylab.forecasting import walk_forward

    table = make()
    found = scores(study, table)
    known = walk_forward(
        study.models(table),
        study.session_returns(table),
        horizon=21,
        train_size=250,
        expanding=False,
        refit_every=21,
    )
    for target, horizon in (("rv5_ss", 5), ("bv5", 21), (study.SQUARED, 1)):
        proxy = None if target == study.SQUARED else table[target]
        expected = known.evaluate(proxy, horizon=horizon, rescale=proxy is not None)
        pd.testing.assert_frame_equal(
            found.losses(target, horizon, "qlike"),
            expected.losses("qlike"),
            check_names=False,
            check_freq=False,
        )


def test_a_forecast_over_a_long_closure_is_not_scored(study, make) -> None:
    table = make(500, missing=list(range(400, 410)))
    found = scores(study, table)
    for horizon in (1, 5):
        scored = found.forecasts[horizon].index
        origins = table.index[table.index < "2019-07-15"][-horizon:]
        assert not scored.isin(origins).any()
        assert table.index[380] in scored


def test_a_horizon_always_counts_the_sessions_of_the_original_calendar(study, make) -> None:
    whole = make()
    days = whole.index
    found = scores(study, whole.drop(index=days[[300, 350]]), days)
    for horizon in (1, 5, 21):
        scored = found.forecasts[horizon].index
        possible = days[249 : 500 - horizon]
        covering = [days[n] for d in (300, 350) for n in range(d - horizon, d)]
        # Nothing is scored over a lost session, and nothing is forecast from one.
        lost = set(covering) | set(days[[300, 350]])
        assert set(scored) == set(possible) - lost
        # The target of the origins that remain is the one of the calendar.
        origin = 310
        target = whole["rv5_ss"].iloc[origin + 1 : origin + 1 + horizon].mean()
        level = found.level.loc[days[origin], "rv5_ss"]
        value = found.forecasts[horizon].loc[days[origin], study.GARCH]
        loss = found.losses("rv5_ss", horizon, "qlike").loc[days[origin], study.GARCH]
        assert loss == pytest.approx(np.log(value) + target * level / value)


def test_the_squared_error_does_not_depend_on_the_level_of_the_asset(study, make) -> None:
    table = make()
    louder = table.copy()
    prices = [f"{name}_price" for name in ("open", "high", "low", "close")]
    louder[prices] = 100 * (table[prices] / 100) ** 3
    louder[["rv5_ss", "rv5", "bv5", "pr"]] *= 9
    one, two = (scores(study, frame).losses("rv5_ss", 1, "mse") for frame in (table, louder))
    np.testing.assert_allclose(one.mean(), two.mean(), rtol=1e-2)


def test_a_class_is_the_mean_of_its_assets_on_each_date(study) -> None:
    days = pd.date_range("2020-01-01", periods=4)
    gaps = {
        "A": pd.Series([1.0, 2.0, 3.0], days[:3]),
        "B": pd.Series([3.0, 4.0], days[1:3]),
        "C": pd.Series([5.0, 5.0], days[2:]),
    }
    # One asset of three is not enough on the first and the last date.
    expected = pd.Series([2.5, 4.0], days[1:3])
    found = study.class_mean(pd.concat(gaps, axis=1))
    pd.testing.assert_series_equal(found, expected, check_freq=False)


def test_a_class_without_each_asset(study) -> None:
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.standard_normal((300, 5)), columns=list("abcde"))
    table = table.where(rng.random(table.shape) > 0.4)
    slow = [study.class_mean(table.drop(columns=name)).mean() for name in table]
    np.testing.assert_allclose(study.without_each(table), slow)
    assert np.isnan(study.without_each(table * np.nan)).all()


def test_the_simulation_feeds_the_study_as_the_archives_do(study) -> None:
    import intraday_false_alarms as alarms

    setting = ("Real gain of 0.025", 0.5, True)
    name = "Exchange rates"
    market = alarms.markets(name, setting, 0)[0]
    found = {}
    for asset in range(5):
        found[str(asset)] = {}
        for scenario in study.ANALYSES:
            measures = {t: one[:, asset] for t, one in market.measures[scenario].items()}
            measures = pd.DataFrame(measures, market.days)
            forecasts = {}
            for horizon, one in market.forecasts[scenario].items():
                kept = market.kept[scenario][horizon][:, asset] > 0
                table = {model: values[:, asset] for model, values in one.items()}
                table = pd.DataFrame(table, market.days[: len(market.days) - horizon])
                forecasts[horizon] = table[kept]
            level = pd.DataFrame(1.0, market.days, measures.columns)
            found[str(asset)][scenario] = study.Scores(forecasts, level, measures, 1.0)
    panel = study.Panel(found)
    pd.testing.assert_frame_equal(
        study.results(name, panel, study.ANALYSES).drop(columns="assets_better"),
        study.results(name, market, study.ANALYSES).drop(columns="assets_better"),
    )
    for analysis in study.ANALYSES:
        one, two = (
            study.robustness(name, each, market.days[0], analysis, diagnostics=False)
            for each in (panel, market)
        )
        pd.testing.assert_frame_equal(one, two.assign(check=one["check"]))


def test_the_former_answers_do_not_read_the_comparison_at_the_same_level(study) -> None:
    import intraday_false_alarms as alarms

    setting = ("Real gain of 0.050", 0.5, False)
    markets = {name: alarms.markets(name, setting, 0)[0] for name in study.CLASSES}
    common = max(one.days[0] for one in markets.values())
    tables, checks = [], []
    for name, one in markets.items():
        table = study.results(name, one, primary=(study.MAIN,))
        tables += [table, table.assign(scenario=study.FILTERED)]
        near = study.robustness(name, one, common, study.MAIN, diagnostics=False)
        checks += [near, near.assign(scenario=study.FILTERED)]
    table, near = pd.concat(tables), pd.concat(checks)
    expected = study.verdicts(table, near)["conclusion"]
    assert (expected == study.ROBUST).any()
    refused = table.assign(level=0)
    assert study.ROBUST not in set(study.verdicts(refused, near)["conclusion"])
    pd.testing.assert_series_equal(alarms.former(refused, near)["conclusion"], expected)


def test_a_shared_error_leaves_the_ratio_of_two_forecasts_alone(study, monkeypatch) -> None:
    import intraday_common_errors as shared
    import intraday_false_alarms as alarms

    for ratio, common, halving, _ in shared.LINES:
        case = shared.case(ratio, common, halving)
        (low, _), (garch, worse), (high, _) = case.errors
        variance = common**2 + shared.OWN**2
        assert np.exp(low - high) == pytest.approx(ratio)
        best = shared.excess(low, variance)
        assert shared.excess(high, variance) == pytest.approx(best)
        assert shared.excess(garch, common**2 + worse**2) > best + 0.01
    line = shared.LINES[1]
    name = shared.NAMES[line]
    found = []
    for size in (line[1], 0.0):
        monkeypatch.setitem(alarms.CASES, name, replace(alarms.CASES[name], common=size))
        forecasts = alarms.markets("Exchange rates", (name, line[3], False), 0)[0].forecasts
        table = forecasts[study.MAIN][5]
        found.append([np.log(table[model]) for model in (study.INTRADAY, study.REFERENCES[1])])
    (one, two), (alone, other) = found
    np.testing.assert_allclose(one - two, alone - other, atol=1e-12)
    slow = (one - alone).mean(axis=1)
    assert np.abs(slow).max() > 0.1
    assert np.corrcoef(slow[1:], slow[:-1])[0, 1] > 0.98


def test_the_usual_models_of_the_simulation_only_read_the_past(study, monkeypatch) -> None:
    import intraday_false_alarms as alarms

    monkeypatch.setattr(alarms, "blends", lambda horizon: (0.0, 0.0))
    market = alarms.markets("Exchange rates", (alarms.MODELLED, 0.5, False), 0)[3]
    squares = market.measures[study.MAIN][study.SQUARED]
    for horizon, forecasts in market.forecasts[study.MAIN].items():
        assert all(len(one) == len(squares) - horizon for one in forecasts.values())
        for origin in (1000, 1500, len(squares) - horizon - 1):
            known = squares[: origin + 1]
            har = 0.3 * known[-1] + 0.4 * known[-5:].mean(axis=0) + 0.3 * known[-22:].mean(axis=0)
            np.testing.assert_allclose(forecasts[study.REFERENCES[1]][origin], har)
            usual = known[-1000:].mean(axis=0)
            variance = usual
            for day in known[-600:]:  # the older ones do not matter any more
                variance = 0.02 * usual + 0.08 * day + 0.90 * variance
            later = [usual + 0.98**step * (variance - usual) for step in range(horizon)]
            found = forecasts[study.REFERENCES[0]][origin]
            np.testing.assert_allclose(found, np.mean(later, axis=0), rtol=1e-9)


def test_the_test_of_a_class_is_the_one_of_the_library(study, monkeypatch) -> None:
    monkeypatch.setattr(study, "SLOWEST", 63)
    gap = pd.Series(np.random.default_rng(0).standard_normal(1000) - 0.2)
    found = study.compare(gap, 5, gap)
    assert found.level_difference is None
    assert study.compare(gap, 5, gap, level=gap + 0.1).level_difference == pytest.approx(
        gap.mean() + 0.1
    )
    expected = diebold_mariano(gap, np.zeros(1000), horizon=63)
    assert (found.difference, found.p_value) == (expected.mean_difference, expected.p_value)
    assert found.low < found.difference < found.high
    assert (found.high < 0) == (found.p_value < 0.05 and found.difference < 0)
    assert found.second == -1
    assert study.compare(gap, 5).second is None


def test_losses_by_target_day_match_a_slow_count(study) -> None:
    rng = np.random.default_rng(0)
    for horizon in (1, 5, 21):
        measure = rng.chisquare(1, 200)
        # Origins at both ends of the calendar, with holes of every size between them.
        place = np.flatnonzero(rng.random(200 - horizon) < 0.4)
        place = np.unique([0, *place, 199 - horizon])
        logs, inverses = rng.standard_normal((2, len(place)))
        found = study.by_day(place, logs, inverses, measure, horizon)
        slow = np.full(200, np.nan)
        for day in range(200):
            covering = [n for n, p in enumerate(place) if p < day <= p + horizon]
            if covering:
                slow[day] = sum(logs[n] + measure[day] * inverses[n] for n in covering) / horizon
        np.testing.assert_allclose(found, slow, atol=1e-12)
        origins = [
            logs[n] + inverses[n] * measure[p + 1 : p + 1 + horizon].mean()
            for n, p in enumerate(place)
        ]
        assert np.nansum(found) == pytest.approx(sum(origins), abs=1e-10)


def invented(study, rng, days: pd.DatetimeIndex, first: int, lost: float):
    """Scores of an asset that starts late, and lacks sessions at random."""
    own = days[first:]
    measures = pd.DataFrame({"rv5_ss": rng.chisquare(1, len(own))}, own)
    measures[rng.random(len(own)) < lost] = np.nan
    forecasts = {}
    for horizon in study.HORIZONS:
        whole = np.lib.stride_tricks.sliding_window_view(measures["rv5_ss"], horizon)
        origins = own[: len(own) - horizon][~np.isnan(whole[1:]).any(axis=1)]
        values = np.exp(rng.normal(0, 0.3, (len(origins), 2)))
        forecasts[horizon] = pd.DataFrame(values, origins, [study.INTRADAY, study.GARCH])
    level = pd.DataFrame({"rv5_ss": np.exp(rng.normal(0, 0.2, len(own)))}, own)
    return study.Scores(forecasts, level, measures, 1.0)


@pytest.mark.parametrize("seed", range(5))
def test_the_sum_of_a_class_is_the_same_by_origin_and_by_target_day(study, seed: int) -> None:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-01", periods=400)
    found = {
        str(n): {study.MAIN: invented(study, rng, days, first, lost)}
        for n, (first, lost) in enumerate([(0, 0.0), (30, 0.02), (200, 0.01), (0, 0.05)])
    }
    for horizon in study.HORIZONS:
        key = (study.MAIN, "rv5_ss", horizon)
        table = study.gaps(found, *key, "qlike", study.INTRADAY, study.GARCH)
        assert table.isna().any().any()
        origins = study.class_mean(table)
        by_day = study.class_by_day(found, *key, study.INTRADAY, study.GARCH)
        assert not by_day.isna().any()
        assert by_day.sum() == pytest.approx(origins.sum(), abs=1e-9)
        # One session ahead without a hole, they are the same gaps, one session apart.
    alone = {"0": found["0"]}
    table = study.gaps(alone, study.MAIN, "rv5_ss", 1, "qlike", study.INTRADAY, study.GARCH)
    by_day = study.class_by_day(alone, study.MAIN, "rv5_ss", 1, study.INTRADAY, study.GARCH)
    np.testing.assert_allclose(by_day, study.class_mean(table), atol=1e-9)


def test_subsampling_compares_the_sample_with_its_blocks(study) -> None:
    gap = np.random.default_rng(1).standard_t(3, 900) - 0.1
    ratio = gap.sum() / np.sqrt((gap**2).sum())
    size = 90  # 3 times the root of 900
    blocks = [gap[i : i + size] for i in range(900 - size + 1)]
    ratios = sorted(block.sum() / np.sqrt((block**2).sum()) for block in blocks)
    low, high = np.quantile(ratios, [0.025, 0.975])
    assert study.subsampling(gap) == int(ratio > high) - int(ratio < low)
    assert study.subsampling(gap - 1) == -1
    assert study.subsampling(gap + 1) == 1
    assert study.subsampling(np.zeros(900)) == 0


def test_holm_controls_the_whole_family(study) -> None:
    # Computed by hand: 0.01 * 4, then 0.02 * 3, then 0.04 * 2 (raised), then 0.5
    found = study.holm({"a": 0.02, "b": 0.5, "c": 0.01, "d": 0.04})
    assert found == pytest.approx({"c": 0.04, "a": 0.06, "d": 0.08, "b": 0.5})
    assert study.holm({"a": 0.03, "b": 0.03}) == pytest.approx({"a": 0.06, "b": 0.06})


def test_a_claim_needs_both_references(study) -> None:
    gains = study.Comparison(-0.1, -0.2, 0.0, 0.01, -1, 500)
    unclear = study.Comparison(-0.1, -0.3, 0.1, 0.40, 0, 500)
    losses = study.Comparison(0.1, 0.0, 0.2, 0.01, 1, 500)
    assert study.joint(gains, gains) == (-1, 0.01)
    assert study.joint(gains, unclear) == (-1, 0.40)
    assert study.joint(gains, losses) == (0, 1.0)
    assert study.joint(losses, losses) == (1, 0.01)


def test_a_failing_secondary_model_does_not_remove_the_asset(study, make, monkeypatch) -> None:
    class Failing(EWMA):
        name = "Failing"

        def fit(self, returns):
            raise ModelError("no estimate")

    usual = study.models
    monkeypatch.setattr(study, "models", lambda *args: [*usual(*args), Failing()])
    problems: list[str] = []
    forecasts = study.forecast(once(study, make()), problems=problems)
    assert "Failing" not in forecasts.variance.columns.unique("model")
    assert problems == ["Failing: no estimate"]
    monkeypatch.setattr(study, "REFERENCES", ("Failing",))
    with pytest.raises(ModelError, match="no estimate"):
        study.forecast(once(study, make()))


def test_whole_days_need_confirmed_splits(study, make) -> None:
    table = make(splits={300: 4.0})
    day = table.index[300]
    with pytest.raises(DataError, match="confirm"):
        study.whole_days(table, {})
    whole = study.whole_days(table, {day: 4.0})
    returns = np.log(whole["close_price"] / whole["open_price"])
    assert abs(returns.loc[day]) < 0.1
    expected = np.log(table["close_price"]).diff()
    np.testing.assert_allclose(returns.drop(day), expected.drop(day).iloc[1:])
    night = np.log(table["open_price"] / table["close_price"].shift(1)).iloc[5]
    assert whole["rv5_ss"].iloc[4] == pytest.approx(table["rv5_ss"].iloc[5] + night**2)


@pytest.fixture
def private(study, tmp_path: Path, monkeypatch) -> Path:
    """Invented archives of a few small assets, with faults."""
    import intraday_synthetic as synthetic

    def small(prefix: str, count: int) -> list:
        return [synthetic.Asset(f"{prefix}{n}", 395, 0.01, "2018-01-01", 460) for n in range(count)]

    futures = [synthetic.Asset(name, 395, 0.01, "2018-01-01", 460) for name in ("ES", "CL", "NG")]
    monkeypatch.setattr(synthetic, "STOCKS", small("S", 2))
    monkeypatch.setattr(synthetic, "FOREX", small("F", 2))
    monkeypatch.setattr(synthetic, "FUTURES", futures)
    monkeypatch.setattr(
        synthetic, "FAULTS", {"S0": synthetic.Faults(splits={50: 2.0}, sampled_ticks=[350])}
    )
    synthetic.write(tmp_path / "archives")
    return tmp_path


@pytest.fixture
def asset(study, make):
    """An asset with a wrong minute, whose place is given."""
    import intraday_quality as quality

    def build(table: pd.DataFrame | None = None, reviewed=None, **faults):
        table = make(**faults) if table is None else table
        return study.Asset("AA", "forex", table, quality.check(table, 79), reviewed or {})

    return build


def test_a_suspect_day_stays_in_the_main_analysis_and_leaves_the_second(study, make, asset) -> None:
    clean = make()
    day, key = clean.index[350], ("rv5_ss", 1, "qlike")
    known = scores(study, clean.drop(index=day), clean.index).losses(*key)
    touched = study.analyse(asset(sampled_ticks=[350])).scores
    pd.testing.assert_frame_equal(touched[study.FILTERED].losses(*key), known)
    assert touched[study.MAIN].losses(*key).abs().max().max() > 10 * known.abs().max().max()


def test_an_impossible_day_leaves_both_analyses(study, make, asset) -> None:
    table = make()
    day = table.index[350]
    table.loc[day, "rv5_ss"] = -1.0
    one = asset(table)
    assert one.left_out(study.MAIN) == one.left_out(study.FILTERED) == {day}


def test_a_possible_zero_stays_in_both_analyses(study, make, asset) -> None:
    table = make()
    day = table.index[350]
    price = table.loc[day, "open_price"]
    table.loc[day, [f"{name}_price" for name in ("high", "low", "close")]] = price
    table.loc[day, [name for name in table.columns if not name.endswith("price")]] = 0.0
    answer = study.analyse(asset(table))
    assert answer.problems == []
    for scenario in study.ANALYSES:
        scores = answer.scores[scenario]
        assert scores.measures.loc[day, "rv5_ss"] == 0
        # The target is zero, so the QLIKE is the logarithm of the forecast.
        origin = table.index[349]
        expected = np.log(scores.forecasts[1].loc[origin])
        found = scores.losses("rv5_ss", 1, "qlike").loc[origin]
        pd.testing.assert_series_equal(found, expected, check_names=False)


def test_a_target_far_from_the_returns_needs_its_factor(study, make) -> None:
    table = make()
    assert study.UNSCALED in study.forecast(once(study, table)).level
    louder = table.assign(rv5_ss=2 * table["rv5_ss"])
    assert study.UNSCALED not in study.forecast(once(study, louder)).level


def panel_of(study, main_gap: float, others: dict[str, float], ratio=0.0):
    """Invented gaps of a class: one value by default, others by scenario, target or model.

    ``ratio`` is the logarithm of the ratio between the forecasts of two models.
    """

    class Fixed(study.Panel):
        def models(self, scenario, target):
            return {study.INTRADAY, *study.REFERENCES, *study.OTHER_INPUTS}

        def gaps(self, scenario, target, horizon, loss, first, second):
            gap = main_gap
            for name in (scenario, target, loss, first):
                gap = others.get(name, gap)
            noise = np.random.default_rng(0).normal(0, 0.01, (600, 2))
            days = pd.bdate_range("2018-01-01", periods=600)
            if loss == study.LOGS:
                return pd.DataFrame(np.broadcast_to(ratio, 600), days).assign(B=ratio)
            return pd.DataFrame(gap + noise, days, ["A", "B"]) if gap else pd.DataFrame()

        def by_day(self, scenario, target, horizon, first, second):
            return study.class_mean(self.gaps(scenario, target, horizon, "qlike", first, second))

    return Fixed({})


@pytest.mark.parametrize(
    ("others", "expected", "named"),
    [
        ({}, "improves, robust", None),
        ({"rv5": 0.1}, "improves, fragile", ("checks", "target rv5")),
        ({"mse": 0.1}, "improves, fragile", ("checks", "squared error")),
        ({"whole days": 0}, "improves, fragile", ("checks", "whole days")),  # no data
        ({"rv5_ss, not rescaled": 0.1}, "improves, robust", ("diagnostics", "not rescaled")),
        ({"main, growing window": 0.1}, "improves, robust", ("diagnostics", "growing window")),
        ({"main, growing window": 0}, "improves, robust", ("diagnostics", "growing window")),
    ],
)
def test_only_the_deciding_checks_change_a_conclusion(study, others, expected, named) -> None:
    panel, name = panel_of(study, -0.1, others), study.CLASSES[0]
    table = study.results(name, panel, study.ANALYSES)
    checks = [study.robustness(name, panel, None, one) for one in study.ANALYSES]
    found = study.verdicts(table, pd.concat(checks)).iloc[0]
    assert (found["class"], found["horizon"]) == (name, 1)
    assert found["conclusion"] == expected
    for kind in ("checks", "diagnostics"):
        text = found[f"with_{kind}_opposed"]
        assert named[1] in text if named and named[0] == kind else text == ""


def lasting(remains: float, seed: int = 0) -> np.ndarray:
    """A series that forgets a constant share of its past every day."""
    new = np.random.default_rng(seed).standard_normal(600)
    found = new.copy()
    for day in range(1, 600):
        found[day] = remains * found[day - 1] + np.sqrt(1 - remains**2) * new[day]
    return found


def answer(study, panel, control: int | None = None, level: int | None = None) -> dict:
    """Answer of the main analysis for stocks at one session."""
    name = study.CLASSES[0]
    table = study.results(name, panel, study.ANALYSES)
    if control is not None:
        table["second"] = control
    if level is not None:
        table["level"] = level
    checks = study.robustness(name, panel, None, study.MAIN)
    return study.answers(table, checks, study.MAIN)[name, 1]


@pytest.mark.parametrize("gap", [-0.1, 0.1])  # a gain, then a loss
def test_an_answer_needs_an_inference_that_can_be_trusted(study, monkeypatch, gap) -> None:
    clear = {-0.1: "improves, robust", 0.1: "worse"}[gap]
    sign = int(np.sign(gap))
    usual = panel_of(study, gap, {}, lasting(0.5))
    assert (answer(study, usual)["answer"], answer(study, usual)["doubts"]) == (clear, "")
    # One model stays above the other one for 300 sessions, then below, whatever the gap.
    for size in (gap, 0.0001):
        found = answer(study, panel_of(study, size, {}, np.repeat([-0.3, 0.3], 300)))
        assert found["answer"] == "inference not reliable"
        assert found["doubts"] == "the forecasts stay apart for too long"
    # The control test finds nothing, or the reverse.
    for control in (0, -sign):
        found = answer(study, usual, control)
        assert found["answer"] == "inference not reliable"
        assert found["doubts"] == "the control test does not confirm the gap"
    # The gap only comes from a constant distance between the two forecasts, or the reverse.
    for level in (0, -sign):
        found = answer(study, usual, level=level)
        assert found["answer"] == "inference not reliable"
        assert found["doubts"] == "the gap needs a constant distance between the forecasts"
    monkeypatch.setattr(study, "FEWEST_DATES", 601)
    assert answer(study, usual)["doubts"] == "too few dates"


def test_a_silent_control_test_says_nothing_about_a_gap_that_is_not_clear(study) -> None:
    found = answer(study, panel_of(study, 0.00001, {}, lasting(0.5)), 0)
    assert (found["answer"], found["doubts"]) == ("not established", "")
    found = answer(study, panel_of(study, 0.00001, {}, lasting(0.5)), level=1)
    assert (found["answer"], found["doubts"]) == ("not established", "")


def test_the_memory_of_a_ratio_does_not_read_its_level_or_its_sign(study) -> None:
    ratio = pd.DataFrame({"A": lasting(0.99, 3), "B": 2 * lasting(0.9, 4)})
    ratio.loc[100:150, "A"] = np.nan  # a hole
    lag = 600 // study.MEMORY_LAG
    total = size = 0.0
    for name in ratio:
        centred = ratio[name] - ratio[name].mean()
        size += (centred**2).sum()
        for day in range(600 - lag):
            product = centred[day] * centred[day + lag]
            total += 0 if np.isnan(product) else product
    found = study.memory(ratio)
    assert found == pytest.approx(total / size)
    assert study.memory(5 - ratio) == pytest.approx(found)
    assert study.memory(ratio * 0 + 1) == 0
    assert study.memory(ratio[:5]) == 0


def test_two_assets_that_cancel_each_other_still_have_a_memory(study) -> None:
    slow = np.repeat([-0.3, 0.3], 300)
    assert study.memory(pd.DataFrame({"A": slow, "B": -slow})) > study.LASTING


def test_a_gap_at_the_same_level_does_not_read_the_level_of_the_first_model(study) -> None:
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2018-01-01", periods=400)
    found = {
        str(n): {study.MAIN: invented(study, rng, days, first, 0.02)}
        for n, first in enumerate((0, 150))
    }
    pair = (study.INTRADAY, study.GARCH)
    for horizon in study.HORIZONS:
        key = (study.MAIN, "rv5_ss", horizon)
        gap = study.gaps(found, *key, study.SAME_LEVEL, *pair)
        usual = study.gaps(found, *key, "qlike", *pair)
        for symbol, scenarios in found.items():
            scores = scenarios[study.MAIN]
            forecasts = scores.forecasts[horizon]
            one, two = forecasts[pair[0]], forecasts[pair[1]]
            own = scores.measures.index
            ahead = np.array(
                [
                    scores.measures["rv5_ss"].iloc[place + 1 : place + 1 + horizon].mean()
                    for place in own.get_indexer(forecasts.index)
                ]
            )
            target = ahead * scores.level.loc[forecasts.index, "rv5_ss"]
            moved = one * (two.prod() ** (1 / len(two)) / one.prod() ** (1 / len(one)))
            expected = np.log(moved / two) + target / moved - target / two
            np.testing.assert_allclose(gap[symbol].dropna(), expected)
            forecasts[study.INTRADAY] *= {"0": 0.5, "1": 1.3}[symbol]
            scores._values.clear()
        pd.testing.assert_frame_equal(study.gaps(found, *key, study.SAME_LEVEL, *pair), gap)
        assert not np.allclose(study.gaps(found, *key, "qlike", *pair), usual, equal_nan=True)


def test_the_result_at_the_same_level_is_the_one_of_the_main_test(study) -> None:
    gap = pd.Series(np.random.default_rng(0).standard_normal(1000) - 0.2)
    for level, expected in ((gap, -1), (-gap, 1), (gap - gap.mean() + 1e-6, 0)):
        assert study.compare(gap, 5, level=level).level == expected
    assert study.compare(gap, 5).level is None


def test_the_logarithms_of_the_forecasts_come_from_the_scored_origins(study, asset) -> None:
    scores = study.analyse(asset()).scores[study.MAIN]
    found = study.gaps(
        {"AA": {study.MAIN: scores}}, study.MAIN, "rv5_ss", 5, study.LOGS, *study.REFERENCES
    )
    forecasts = scores.forecasts[5]
    expected = np.log(forecasts[study.REFERENCES[0]] / forecasts[study.REFERENCES[1]])
    pd.testing.assert_series_equal(found["AA"], expected, check_names=False)


def test_an_error_has_three_periods(study, make, asset) -> None:
    import intraday_quality as quality

    clean, table = make(), make(sampled_ticks=[350])
    days = table.index
    day, proof, fix = days[[350, 365, 385]]
    review = quality.Review(
        "error",
        "exchange notice",
        proof.tz_localize("UTC"),
        clean.loc[day, quality.CORRECTED],
        fix.tz_localize("UTC"),
    )
    one = asset(table, {day: review})
    versions = one.versions(study.MAIN)
    assert [version.since for version in versions] == [days[0], proof, fix]
    found = study.forecast(versions)
    as_published, left_out, corrected = (
        study.forecast(once(study, frame)) for frame in (table, table.drop(index=day), clean)
    )
    periods = (
        (days[(days >= days[249]) & (days < proof)], as_published),
        (days[(days >= proof) & (days < fix)], left_out),
        (days[days >= fix], corrected),
    )
    for origins, expected in periods:
        pd.testing.assert_frame_equal(found.variance.loc[origins], expected.variance.loc[origins])
        pd.testing.assert_frame_equal(found.level.loc[origins], expected.level.loc[origins])
    # The target takes the corrected value, for every forecast that covers the day.
    answer = study.analyse(one).scores[study.MAIN]
    assert answer.measures.loc[day, "rv5_ss"] == clean.loc[day, "rv5_ss"]
    assert days[349] in answer.forecasts[1].index


def test_a_target_that_cannot_be_rebuilt_has_no_score(study, make, asset) -> None:
    import intraday_quality as quality

    table = make(sampled_ticks=[350])
    days = table.index
    late = quality.Review("error", "exchange notice", pd.Timestamp("2026-01-05"))
    found = study.analyse(asset(table, {days[350]: late})).scores[study.MAIN]
    usual = study.analyse(asset(table)).scores[study.MAIN]
    for horizon in (1, 5, 21):
        one, two = (each.losses("rv5_ss", horizon, "qlike") for each in (found, usual))
        assert set(two.index) - set(one.index) == set(days[350 - horizon : 350])
        # No forecast and no other score moves.
        pd.testing.assert_frame_equal(one, two.loc[one.index])


def test_a_confirmed_event_comes_back_in_the_second_analysis(study, make, asset) -> None:
    import intraday_quality as quality

    table = make(sampled_ticks=[350])
    days = table.index
    known = days[370].tz_localize("UTC")
    one = asset(table, {days[350]: quality.Review("event", "newspaper", known)})
    assert days[350] not in one.known(study.FILTERED, days[369]).index
    assert days[350] in one.known(study.FILTERED, days[370]).index
    assert [version.since for version in one.versions(study.MAIN)] == [days[0]]
    # The target is real, so its forecasts have a score.
    assert days[349] in study.analyse(one).scores[study.FILTERED].forecasts[21].index


def test_a_proof_never_saves_an_impossible_row(study, make, asset) -> None:
    import intraday_quality as quality

    table = make()
    day = table.index[350]
    table.loc[day, "rv5"] = -1.0
    one = asset(table, {day: quality.Review("event", "newspaper", day)})
    for scenario in study.ANALYSES:
        assert day not in one.known(scenario).index


def test_a_neutral_value_only_reads_the_past(study, make) -> None:
    table = make()
    days = set(table.index[[300, 302]])
    measure = table["rv5_ss"]
    found = study.neutral(measure, days)
    usual = [n for n in range(278, 302) if n != 300]
    assert found.iloc[300] == measure.iloc[278:300].median()
    assert found.iloc[302] == measure.iloc[usual[-22:]].median()
    pd.testing.assert_series_equal(
        found.drop(list(days)), measure.drop(list(days)), check_exact=True
    )
    later = measure.copy()
    later.iloc[303:] *= 9
    pd.testing.assert_series_equal(study.neutral(later, days).iloc[:303], found.iloc[:303])


def test_the_impact_of_a_wrong_price_is_split_by_place(study, make, asset) -> None:
    table = make(sampled_ticks=[350])
    one = asset(table)
    answer = study.analyse(one)
    found = answer.impact.set_index(["horizon", "reference", "place"])
    assert set(found.index.unique("place")) == set(study.PLACES)
    # Read from the losses, not from the code of the impact.
    losses = answer.scores[study.MAIN].losses("rv5_ss", 5, "qlike")
    gap = (losses[study.INTRADAY] - losses[study.GARCH]).mean()
    row = found.loc[(5, study.GARCH)]
    np.testing.assert_allclose(row["gap"], gap)
    # With every place neutral, it is the study of a table that holds the neutral values.
    calm = table.assign(rv5_ss=study.neutral(table["rv5_ss"], {table.index[350]}))
    losses = scores(study, calm).losses("rv5_ss", 5, "qlike")
    expected = (losses[study.INTRADAY] - losses[study.GARCH]).mean()
    assert row.loc["everywhere", "neutral_gap"] == pytest.approx(expected)
    # 250 first sessions, 500 in all, so 246 origins at 5 sessions. Position 350 is the target of 5.
    # It is an input of 22 origins, and stays in the scale of the 145 origins from 350 to 494.
    assert row.loc["targets", "forecasts"] == pytest.approx(5 / 246)
    assert row.loc["inputs", "forecasts"] == pytest.approx(22 / 246)
    assert row.loc["scale of the target", "forecasts"] == pytest.approx(145 / 246)
    # Estimations are at 249, 270, ..., 354: the first that reads position 350 is at 354.
    assert row.loc["estimation", "forecasts"] == pytest.approx(141 / 246)


def test_a_clean_asset_has_no_impact(study, asset) -> None:
    assert study.analyse(asset()).impact.empty


def test_only_the_estimation_changes_with_a_model_that_reads_two_series(study, make) -> None:
    table = make()
    returns, raw = study.session_returns(table), table["rv5_ss"]
    other = raw * np.linspace(1, 3, len(raw))
    fitted = study.TwoSeriesHAR(other, raw).fit(returns)
    known = study.PositiveHAR(other).fit(returns)
    assert dict(fitted.parameters) == dict(known.parameters)
    expected = known.parameters["const"] + known.parameters["scale"] * sum(
        known.parameters[f"beta[{lag}]"] * raw.iloc[-lag:].mean() for lag in (1, 5, 22)
    )
    assert fitted.forecast(1).variance.iloc[0] == pytest.approx(expected)


def side(study, answer: str, first=(-0.1, -0.2, 0.0), second=(-0.1, -0.2, 0.0)) -> dict:
    """An answer of one analysis, with its two gaps and their intervals."""
    test = [study.Comparison(*gap, 0.01, -1, 500, 0.0) for gap in (first, second)]
    return {"answer": answer, "tests": test}


ANSWERS = (
    "inference not reliable",
    "not established",
    "worse",
    "improves, fragile",
    "improves, robust",
)


@pytest.mark.parametrize("main", [None, *ANSWERS])
@pytest.mark.parametrize("filtered", [None, *ANSWERS])
def test_every_pair_of_answers_has_one_conclusion(study, main, filtered) -> None:
    pair = {main, filtered}
    gains = {"improves, fragile", "improves, robust"}
    # Each rule as the protocol words it, without the order of the code.
    rules = {
        "not enough data": None in pair,
        "inference not reliable": None not in pair and "inference not reliable" in pair,
        "not established": pair == {"not established"},
        "fragile, depends on the suspect days": not pair & {None, "inference not reliable"}
        and len({answer.split(",")[0] for answer in pair}) == 2,
        "worse": pair == {"worse"},
        "improves, fragile": pair <= gains and "improves, fragile" in pair,
        "improves, robust": pair == {"improves, robust"},
    }
    assert tuple(rules) == study.CONCLUSIONS
    assert sum(rules.values()) == 1
    sides = [None if answer is None else side(study, answer) for answer in (main, filtered)]
    assert rules[study.conclusion(*sides)]


def negative_day() -> tuple[pd.Series, pd.Series]:
    """Returns whose HAR on squares expects a negative variance after the last, extreme day."""
    rng = np.random.default_rng(0)
    returns = pd.Series(
        0.01 * rng.standard_normal(300), pd.bdate_range("2020-01-01", periods=300), name="return"
    )
    returns.iloc[50::25] = 0.05  # each large day is followed by a quiet one
    returns.iloc[51::25] = 0.0001
    later = pd.concat([returns, pd.Series([0.3], [returns.index[-1] + pd.offsets.BDay()])])
    return returns, later


def test_the_weights_of_every_har_are_positive_so_no_forecast_is_negative(study) -> None:
    returns, later = negative_day()
    squares = study.readable(later**2).rename("squared return")
    usual = study.HARModel(squares).fit(returns)
    fitted = study.PositiveHAR(squares).fit(returns)
    floor = usual.parameters["floor"]
    assert usual.apply(later).forecast(1).variance.iloc[0] == floor  # the defect
    names = ("const", "beta[1]", "beta[5]", "beta[22]")
    assert min(usual.parameters[name] for name in names) < 0
    assert min(fitted.parameters[name] for name in names) == 0
    assert fitted.apply(later).forecast(1).variance.iloc[0] > 0.1 * (returns**2).mean()
    # The solution of another algorithm, on the same regression.
    values = squares.loc[returns.index].to_numpy() / float((returns**2).mean())
    past = [[1, *(values[t - lag : t].mean() for lag in (1, 5, 22))] for t in range(22, 300)]
    expected = scipy.optimize.lsq_linear(past, values[22:], (0, np.inf), tol=1e-14).x
    ours = np.array([fitted.parameters[name] for name in names])
    ours[0] /= (returns**2).mean()
    np.testing.assert_allclose(ours, expected, atol=1e-6)
    assert fitted.diagnostics.persistence == pytest.approx(expected[1:].sum())
    assert 0 <= fitted.diagnostics.r_squared <= usual.diagnostics.r_squared
    assert fitted.model == usual.model
    assert fitted.parameters["scale"] == usual.parameters["scale"]


def test_a_har_whose_weights_are_already_positive_does_not_change(study, make) -> None:
    table = make()
    returns = study.session_returns(table)
    measure = study.readable(table["rv5_ss"])
    usual, fitted = (one(measure).fit(returns) for one in (study.HARModel, study.PositiveHAR))
    assert min(usual.parameters.values()) >= 0
    for name, value in usual.parameters.items():
        assert fitted.parameters[name] == pytest.approx(value, rel=1e-9)
    assert fitted.diagnostics.r_squared == pytest.approx(usual.diagnostics.r_squared)
    pd.testing.assert_frame_equal(fitted.rolling_forecast(21, 9), usual.rolling_forecast(21, 9))


def test_every_har_of_the_study_has_positive_weights(study, make) -> None:
    table = make()
    models = [one for one in study.models(table) if one.name.startswith("HAR")]
    assert len(models) == 5
    assert all(isinstance(one, study.PositiveHAR) for one in models)
    two = study.TwoSeriesHAR(table["rv5_ss"], table["rv5"]).fit(study.session_returns(table))
    alone = study.PositiveHAR(study.readable(table["rv5_ss"])).fit(study.session_returns(table))
    assert dict(two.parameters) == dict(alone.parameters)


def test_a_gap_that_moves_a_lot_is_fragile_even_with_the_same_answer(study) -> None:
    usual = side(study, "improves, robust")
    moved = side(study, "improves, robust", second=(-0.3, -0.35, -0.25))
    for pair in ((usual, moved), (moved, usual)):
        assert study.conclusion(*pair) == "fragile, depends on the suspect days"


def digest(study) -> str:
    return hashlib.sha256(study.PROTOCOL.read_bytes()).hexdigest()


def frozen(study) -> list[str]:
    """The options that fix the protocol and the library of a run."""
    return ["--protocol", digest(study), "--library", study.library()]


def test_the_protocol_names_its_former_versions_and_they_did_not_change() -> None:
    text = PROTOCOL.read_text()
    for day, digest in (
        ("2026-12-24", "2aec457db947eb6778038b75ae17a66311612d05dbfe96d5a27d806f949cb711"),
        ("2026-12-25", "9f42c246df2a6f2155863af07eeebeb4f919499b2c75ce073ce23ee7d0944523"),
    ):
        old = FOLDER / f"intraday_protocol_{day}.md"
        assert hashlib.sha256(old.read_bytes()).hexdigest() == digest
        assert old.name in text
        assert digest in text


def test_every_version_of_the_protocol_has_the_sha_256_of_the_rehearsal_page() -> None:
    lines = (FOLDER / "intraday_rehearsal.md").read_text().splitlines()
    names = {"**Frozen, the one to use**": PROTOCOL.name}
    names |= {f"({path.name})": path.name for path in FOLDER.glob("intraday_protocol_*.md")}
    assert len(names) == 3
    for text, name in names.items():
        rows = [line for line in lines if line.startswith("|") and text in line]
        assert len(rows) == 1
        assert hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() in rows[0]


def test_the_study_runs_from_the_archives_to_the_report(study, private: Path, capsys) -> None:
    folder, output = private / "archives", private / "output"
    arguments = ["run", str(folder), "--output", str(output), *frozen(study)]
    study.main([*arguments, "--jobs", "1"])
    assert "7 of 7 assets" in capsys.readouterr().out
    results = pd.read_csv(output / "results.csv")
    assert set(results["class"]) == {
        "Equities",
        "Exchange rates",
        "Commodity futures",
        "Equity index future",
    }
    assert set(results["horizon"]) == {1, 5, 21}
    assert set(results["target"]) == set(study.TARGETS)
    assert set(results["loss"]) == {"qlike", "mse"}
    verdicts = pd.read_csv(output / "verdicts.csv")
    assert len(verdicts) == 9  # three classes, three horizons: the single future is not a class
    report = (output / "report.md").read_text()
    assert digest(study) in report
    assert study.library() in report
    assert "Equity index future" in report
    assert "## Suspect days, kept and left out" in report
    assert "## Where the suspect days act" in report
    # The performance of the forecasts and the control at the same level have their own tables.
    performance, control = report.split("## Equities")[1].split("**Control at the same level")[:2]
    assert "| Gap " in performance
    assert "ame level" not in performance
    assert "It is not a performance" in control
    control = control.split("Robustness:")[0]
    main = results[
        (results["class"] == "Equities")
        & (results["target"] == "rv5_ss")
        & (results["loss"] == "qlike")
        & (results["model"] == study.INTRADAY)
        & results["scenario"].isin(study.ANALYSES)
    ]
    assert len(main)
    for row in main.itertuples():
        assert f"{row.difference:+.4f}" in performance
        assert f"{row.difference:+.4f}" in control
        assert f"{row.level_difference:+.4f}" in control
    checks = pd.read_csv(output / "robustness.csv")
    assert set(checks["scenario"]) == {study.MAIN, study.FILTERED}
    assert set(pd.read_csv(output / "impact.csv")["symbol"]) == {"S0"}
    # Results that exist are never replaced.
    before = (output / "results.csv").read_bytes()
    with pytest.raises(SystemExit, match="already"):
        study.main([*arguments, "--jobs", "1"])
    assert (output / "results.csv").read_bytes() == before


def test_every_exclusion_is_written_with_its_reason(study, private: Path) -> None:
    folder, output = private / "archives", private / "output"
    tables = study.load(folder, folder / "SHA256SUMS")[0]
    one, other = (tables["Exchange rates"][n].table.index[[300, 320]] for n in (0, 1))
    reviews = private / "reviews.csv"
    reviews.write_text(
        "symbol,session,verdict,source,known_at\n"
        f"F0,{one[0]:%F},error,exchange notice,{one[0]:%F}\n"
        f"F1,{other[1]:%F},error,later notice,2026-01-05\n"
    )
    study.main(["check", str(folder), "--output", str(output), "--reviews", str(reviews)])
    found = pd.read_csv(output / "exclusions.csv").set_index(["scenario", "symbol"])
    assert not found.isna().any().any()
    assert (study.MAIN, "S0") not in found.index
    suspect = found.loc[(study.FILTERED, "S0")]
    assert suspect["nature"] == "uncertain"  # a trade has no empty side
    assert suspect["decided_by"] == "rule"
    assert "reversed_spike = " in suspect["reason"]
    assert "a few returns that cancel out" in suspect["reason"]
    proved = found.loc[(study.MAIN, "F0")]
    assert (proved["decided_by"], proved["reason"]) == ("person", "exchange notice")
    assert proved["action"] == "left out of inputs, estimations and targets"
    assert pd.Timestamp(proved["from"]) == one[0] + pd.Timedelta(days=1)
    assert found.loc[(study.MAIN, "F1"), "from"] == "2026-01-06"
    unscored = pd.read_csv(output / "unscored.csv")
    unscored = unscored[(unscored["symbol"] == "F1") & (unscored["scenario"] == study.MAIN)]
    assert set(unscored["reason"]) == {"covers a session left out"}
    assert (unscored["horizon"] == 5).sum() == 5
    flags = pd.read_csv(output / "flags.csv")
    assert set(flags.loc[flags["verdict"] == "suspect", "nature"]) == {"uncertain"}


def test_the_models_wait_for_the_frozen_protocol(study, private: Path) -> None:
    arguments = ["run", str(private / "archives"), "--output", str(private / "output")]
    with pytest.raises(SystemExit, match="protocol"):
        study.main([*arguments, "--protocol", "0" * 64, "--library", study.library()])
    assert not (private / "output").exists()


def test_the_models_wait_for_the_library_of_the_study(study, private: Path) -> None:
    arguments = ["run", str(private / "archives"), "--output", str(private / "output")]
    with pytest.raises(SystemExit, match="library"):
        study.main([*arguments, "--protocol", digest(study), "--library", "0" * 64])
    assert not (private / "output").exists()


def test_the_library_is_known_by_all_its_files(study, tmp_path: Path) -> None:
    (tmp_path / "inner").mkdir()
    for name, text in (("inner/two.py", "2"), ("one.py", "1"), ("notes.txt", "not code")):
        (tmp_path / name).write_text(text)
    listing = "".join(
        f"{hashlib.sha256(text.encode()).hexdigest()}  {name}\n"
        for name, text in (("inner/two.py", "2"), ("one.py", "1"))
    )
    first = study.library(tmp_path)
    assert first == hashlib.sha256(listing.encode()).hexdigest()  # what shasum gives, see the doc
    (tmp_path / "inner/two.py").write_text("3")
    assert study.library(tmp_path) != first


def test_a_threshold_changed_after_the_protocol_stops_everything(
    study, private: Path, monkeypatch
) -> None:
    import intraday_quality as quality

    monkeypatch.setattr(quality, "GRIDS", 4.0)
    for command in (["check"], ["run", *frozen(study)]):
        with pytest.raises(SystemExit, match="GRIDS"):
            study.main([*command, str(private / "archives"), "--output", str(private / "output")])
    assert not (private / "output").exists()


def test_the_checks_run_without_any_model(study, private: Path, monkeypatch) -> None:
    monkeypatch.setattr(study, "walk_forward", lambda *_, **__: pytest.fail("a model ran"))
    study.main(["check", str(private / "archives"), "--output", str(private / "output")])
    flags = pd.read_csv(private / "output/flags.csv")
    assert {"split", "suspect"} <= set(flags["verdict"])
    assert (private / "output/quality.md").exists()


def test_a_changed_archive_stops_everything(study, private: Path) -> None:
    path = next((private / "archives").glob("*forex*.zip"))
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(SystemExit, match="changed"):
        study.main(["check", str(private / "archives"), "--output", str(private / "output")])
