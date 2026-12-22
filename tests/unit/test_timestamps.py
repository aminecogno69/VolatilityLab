import pandas as pd
import pytest
from tests.helpers import utc

from volatilitylab.core import TimestampError
from volatilitylab.core.timestamps import check_range, ensure_utc, parse_epoch

MOMENT = utc("2025-01-01")
FACTOR = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}


def epoch(unit: str) -> pd.Series:
    return pd.Series([int(MOMENT.timestamp()) * FACTOR[unit]])


@pytest.mark.parametrize("unit", FACTOR)
def test_right_unit_is_exact(unit: str) -> None:
    assert parse_epoch(epoch(unit), unit).iloc[0] == MOMENT


@pytest.mark.parametrize("actual", FACTOR)
@pytest.mark.parametrize("declared", FACTOR)
def test_every_wrong_unit_is_refused(actual: str, declared: str) -> None:
    if actual == declared:
        return
    with pytest.raises(TimestampError, match=f"look like '{actual}'"):
        parse_epoch(epoch(actual), declared)


def test_one_bad_value_in_the_middle_is_refused() -> None:
    good = int(MOMENT.timestamp()) * 1000
    with pytest.raises(TimestampError, match="1 timestamps"):
        parse_epoch(pd.Series([good, good * 1000, good]), "ms")


def test_whole_floats_are_accepted_and_fractions_refused() -> None:
    assert parse_epoch(pd.Series([1735689600.0]), "s").iloc[0] == MOMENT
    with pytest.raises(TimestampError, match="whole numbers"):
        parse_epoch(pd.Series([1735689600.5]), "s")


def test_missing_unknown_and_imprecise_values_are_refused() -> None:
    with pytest.raises(TimestampError, match="missing"):
        parse_epoch(pd.Series([1735689600.0, None]), "s")
    with pytest.raises(TimestampError, match="unknown epoch unit"):
        parse_epoch(epoch("s"), "minutes")
    with pytest.raises(TimestampError, match="precision"):
        parse_epoch(pd.Series([1735689600e9]), "ns")


def test_older_epochs_need_an_explicit_floor() -> None:
    old = pd.Series([int(utc("1965-06-01").timestamp())])
    with pytest.raises(TimestampError):
        parse_epoch(old, "s")
    assert parse_epoch(old, "s", earliest=utc("1960-01-01")).iloc[0] == utc("1965-06-01")


def test_future_and_missing_dates_are_refused() -> None:
    with pytest.raises(TimestampError, match="outside"):
        check_range(pd.Series([utc("2200-01-01")]))
    with pytest.raises(TimestampError, match="missing"):
        check_range(pd.Series([pd.NaT]).dt.tz_localize("UTC"))


def test_naive_moments_are_refused() -> None:
    with pytest.raises(TimestampError, match="timezone-aware"):
        ensure_utc("2024-01-01")
    with pytest.raises(TimestampError, match="missing"):
        ensure_utc(pd.NaT)
