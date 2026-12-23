"""The multi-asset study on invented markets, with small samples."""

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volatilitylab.core import DataError, ModelError
from volatilitylab.forecasting import diebold_mariano
from volatilitylab.volatility import EWMA

FOLDER = Path(__file__).parents[2] / "experiments/volatility_forecasting"
PROTOCOL = FOLDER / "intraday_protocol.md"


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(FOLDER)
    import intraday_study

    monkeypatch.setattr(intraday_study, "TRAIN_SIZE", 250)
    monkeypatch.setattr(intraday_study, "SMALLEST_SAMPLE", 150)
    monkeypatch.setattr(intraday_study, "SLOWEST", 10)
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

    written = dict(
        re.findall(r"^\| `([A-Z_]+)` \| ([^|]+?) \|", PROTOCOL.read_text(), re.MULTILINE)
    )
    expected = {
        "TRAIN_SIZE": study.TRAIN_SIZE,
        "REFIT_EVERY": study.REFIT_EVERY,
        "HORIZONS": ", ".join(map(str, study.HORIZONS)),
        "SMALLEST_SAMPLE": study.SMALLEST_SAMPLE,
        "LEVEL": study.LEVEL,
        "SLOWEST": study.SLOWEST,
        "BLOCK": study.BLOCK,
        **{
            name: getattr(quality, name)
            for name in ("FEW_RETURNS", "RETURNED", "GRIDS", "RANGE", "KERNEL", "VOLATILE")
        },
        "NIGHT": quality.NIGHT,
        "SPLIT_ERROR": quality.SPLIT_ERROR,
    }
    assert written == {name: str(value) for name, value in expected.items()}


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


def test_forecasts_never_read_later_sessions(study, make) -> None:
    table = make(420, crises=[405])
    known = study.forecast(table.iloc[:400]).variance
    whole = study.forecast(table).variance
    shared = known.index.intersection(whole.index)
    assert len(shared) == 151
    # An estimation date is counted from the first forecast, so it does not move either.
    np.testing.assert_allclose(known.loc[shared], whole.loc[shared], rtol=1e-6)


def test_a_target_never_reads_later_sessions_for_its_scale(study, make) -> None:
    table = make(420)
    later = table.copy()
    later.iloc[405:, later.columns.get_loc("rv5_ss")] *= 50
    one, two = (
        study.losses(study.forecast(frame), frame, "rv5_ss", 5, "qlike") for frame in (table, later)
    )
    before = one.index[one.index < table.index[399]]
    pd.testing.assert_frame_equal(one.loc[before], two.loc[before])


def test_a_forecast_over_a_long_closure_is_not_scored(study, make) -> None:
    table = make(500, missing=list(range(400, 410)))
    forecasts = study.forecast(table)
    for horizon in (1, 5):
        scored = study.losses(forecasts, table, "rv5_ss", horizon, "qlike").index
        origins = table.index[table.index < "2019-07-15"][-horizon:]
        assert not scored.isin(origins).any()
        assert table.index[380] in scored


def test_the_squared_error_does_not_depend_on_the_level_of_the_asset(study, make) -> None:
    table = make()
    louder = table.copy()
    prices = [f"{name}_price" for name in ("open", "high", "low", "close")]
    louder[prices] = 100 * (table[prices] / 100) ** 3
    louder[["rv5_ss", "rv5", "bv5", "pr"]] *= 9
    one, two = (
        study.losses(study.forecast(frame), frame, "rv5_ss", 1, "mse") for frame in (table, louder)
    )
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
    pd.testing.assert_series_equal(study.class_mean(gaps), expected, check_freq=False)


def test_the_test_of_a_class_is_the_one_of_the_library(study, monkeypatch) -> None:
    monkeypatch.setattr(study, "SLOWEST", 63)
    gap = pd.Series(np.random.default_rng(0).standard_normal(1000) - 0.2)
    found = study.compare(gap, 5, gap)
    expected = diebold_mariano(gap, np.zeros(1000), horizon=63)
    assert (found.difference, found.p_value) == (expected.mean_difference, expected.p_value)
    assert found.low < found.difference < found.high
    assert (found.high < 0) == (found.p_value < 0.05 and found.difference < 0)
    assert found.second == -1
    assert study.compare(gap, 5).second is None


def test_losses_by_target_day_have_the_same_sum(study, make) -> None:
    table = make(500, missing=list(range(400, 410)))
    forecasts = study.forecast(table)
    for target, horizon in (("rv5_ss", 5), ("squared return", 21), ("bv5", 1)):
        origins = study.losses(forecasts, table, target, horizon, "qlike")
        days = study.losses_by_day(forecasts, table, target, horizon)
        np.testing.assert_allclose(days.sum(), origins.sum())
        assert days.index[0] == table.index[250]
        assert len(days) > len(origins) - 1
    # One session ahead, both are the same losses, one session apart.
    np.testing.assert_allclose(days, origins)


def test_overlap_disappears_by_target_day(study) -> None:
    rng = np.random.default_rng(0)
    first, second = np.exp(rng.normal(0, 0.1, (2, 3000)))
    measure = rng.chisquare(1, 3020)
    one, two = (study.by_day(np.log(f), 1 / f, measure, 21) for f in (first, second))
    gap = one - two
    slow = np.array(
        [
            sum(
                np.log(first[t] / second[t]) + measure[s] * (1 / first[t] - 1 / second[t])
                for t in range(max(0, s - 20), min(s, 2999) + 1)
            )
            / 21
            for s in range(3020)
        ]
    )
    np.testing.assert_allclose(gap, slow, atol=1e-12)
    windows = np.lib.stride_tricks.sliding_window_view(measure, 21).mean(axis=1)
    origins = np.log(first / second) + windows * (1 / first - 1 / second)
    assert origins.sum() == pytest.approx(gap.sum())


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
    forecasts = study.forecast(make(), problems=problems)
    assert "Failing" not in forecasts.variance.columns.unique("model")
    assert problems == ["Failing: no estimate"]
    monkeypatch.setattr(study, "REFERENCES", ("Failing",))
    with pytest.raises(ModelError, match="no estimate"):
        study.forecast(make())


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


def test_a_wrong_price_only_enters_the_check_that_keeps_it(study, make) -> None:
    import intraday_quality as quality

    def found(table: pd.DataFrame) -> dict:
        return study.analyse(study.Asset("AA", "forex", table, quality.check(table, 79)))[0]

    clean, touched = make(), make(sampled_ticks=[350])
    day, key = clean.index[350], ("rv5_ss", 1, "qlike")
    known = found(clean.drop(index=day))[study.MAIN, *key]
    tables = found(touched)
    pd.testing.assert_frame_equal(tables[study.MAIN, *key], known)
    assert tables[study.ALL_DAYS, *key].abs().max().max() > 10 * known.abs().max().max()


def digest() -> str:
    return hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()


def test_the_study_runs_from_the_archives_to_the_report(study, private: Path) -> None:
    folder, output = private / "archives", private / "output"
    arguments = ["run", str(folder), "--output", str(output), "--protocol", digest(), "--jobs", "1"]
    study.main(arguments)
    results = pd.read_csv(output / "results.csv")
    assert set(results["class"]) == {
        "Equities",
        "Exchange rates",
        "Commodity futures",
        "Equity index future",
    }
    assert set(results["horizon"]) == {1, 5, 21}
    assert set(results["target"]) == {"rv5_ss", "rv5", "bv5", "squared return"}
    assert set(results["loss"]) == {"qlike", "mse"}
    verdicts = pd.read_csv(output / "verdicts.csv")
    assert len(verdicts) == 9  # three classes, three horizons: the single future is not a class
    report = (output / "report.md").read_text()
    assert digest() in report
    assert "Equity index future" in report
    left_out = pd.read_csv(output / "left_out.csv")
    assert set(left_out["symbol"]) == {"S0"}
    assert set(left_out["scenario"]) == {study.MAIN}


def test_the_models_wait_for_the_frozen_protocol(study, private: Path) -> None:
    arguments = ["run", str(private / "archives"), "--output", str(private / "output")]
    with pytest.raises(SystemExit, match="protocol"):
        study.main([*arguments, "--protocol", "0" * 64])
    assert not (private / "output/results.csv").exists()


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
