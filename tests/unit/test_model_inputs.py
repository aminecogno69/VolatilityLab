"""What every model accepts, refuses, and can send to another process."""

import copy
import pickle
import warnings
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from volatilitylab.core import ModelError, ModelWarning
from volatilitylab.forecasting import BoostedModel, range_variance, walk_forward
from volatilitylab.market_data import load_sample
from volatilitylab.regimes import BreakModel, RegimeModel
from volatilitylab.volatility import (
    EWMA,
    APARCHModel,
    EGARCHModel,
    GARCHModel,
    GJRGARCHModel,
    HARModel,
    HistoricalVolatility,
)

DATA = load_sample()
RETURNS = DATA.returns
MODELS = [
    HistoricalVolatility(),
    EWMA(),
    GARCHModel(distribution="t", match_variance=True),
    EGARCHModel(),
    HARModel(range_variance(DATA)),
    BreakModel(),
    RegimeModel(),
    BoostedModel(EWMA(), horizon=5),
]


@pytest.mark.parametrize("model", MODELS, ids=lambda model: model.name)
def test_an_estimated_model_can_go_to_another_process(model) -> None:
    fit = model.fit(RETURNS)
    expected = fit.forecast(5).variance
    for other in (pickle.loads(pickle.dumps(fit)), copy.deepcopy(fit)):
        pd.testing.assert_series_equal(other.forecast(5).variance, expected)
        parameters = getattr(other, "parameters", None)
        assert parameters is None or isinstance(parameters, MappingProxyType)


def test_a_confidence_set_can_go_to_another_process() -> None:
    result = walk_forward([EWMA(), HistoricalVolatility()], RETURNS, refit_every=500).evaluate()
    found = result.confidence_set()
    assert pickle.loads(pickle.dumps(found)) == found


@pytest.mark.parametrize(
    "model", [GARCHModel, GJRGARCHModel, EGARCHModel, APARCHModel, RegimeModel]
)
def test_an_unknown_option_is_refused(model) -> None:
    """``arch`` knows more of them, but the simulations and the names of the models do not."""
    with pytest.raises(ModelError, match="distribution must be 'normal' or 't', got 'skewt'"):
        model(distribution="skewt")
    with pytest.raises(ModelError, match="mean must be 'constant' or 'zero', got 'AR'"):
        model(mean="AR")


def test_whole_numbers_of_numpy_are_accepted() -> None:
    result = walk_forward([EWMA()], RETURNS, horizon=np.int64(2), train_size=np.int32(2000))
    assert result.horizon == 2
    assert isinstance(result.horizon, int)
    for refused in (0, 2.0, True, np.True_, "2"):
        with pytest.raises(ModelError, match="horizon must be a positive integer"):
            walk_forward([EWMA()], RETURNS, horizon=refused)
    with pytest.raises(ModelError, match="window must be a positive integer"):
        HistoricalVolatility(21.0)
    with pytest.raises(ModelError, match="warmup must be a positive integer"):
        EWMA(warmup=20.5)


def test_percentages_and_prices_are_reported() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        EWMA().fit(RETURNS * 10)
    for wrong in (RETURNS * 100, DATA.bars["close"]):
        with pytest.warns(ModelWarning, match="not percentages or prices") as caught:
            EWMA().fit(wrong)
        assert caught[0].filename == __file__
