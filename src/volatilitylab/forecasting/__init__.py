"""Out-of-sample comparison of volatility models."""

from volatilitylab.forecasting.accuracy import (
    Comparison,
    DieboldMariano,
    ModelConfidenceSet,
    SubsamplingTest,
    diebold_mariano,
    model_confidence_set,
    qlike,
    squared_error,
    subsampling_test,
)
from volatilitylab.forecasting.boosting import BoostedDiagnostics, BoostedFit, BoostedModel
from volatilitylab.forecasting.evaluation import Evaluation, RollingForecasts, walk_forward
from volatilitylab.forecasting.proxies import (
    range_variance,
    realized_variance,
    rescaled,
    squared_returns,
)

__all__ = [
    "BoostedDiagnostics",
    "BoostedFit",
    "BoostedModel",
    "Comparison",
    "DieboldMariano",
    "Evaluation",
    "ModelConfidenceSet",
    "RollingForecasts",
    "SubsamplingTest",
    "diebold_mariano",
    "model_confidence_set",
    "qlike",
    "range_variance",
    "realized_variance",
    "rescaled",
    "squared_error",
    "squared_returns",
    "subsampling_test",
    "walk_forward",
]
