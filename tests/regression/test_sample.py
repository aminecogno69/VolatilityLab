"""Reference values on the synthetic sample, to catch unintended changes.

The tolerance leaves room for small differences between optimiser versions. Correctness is
checked against independent calculations in ``tests/unit``.
"""

import pytest

from volatilitylab.volatility import EWMA, EGARCHModel, GARCHModel, HistoricalVolatility


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (HistoricalVolatility(), 0.2357092543),
        (EWMA(), 0.2157361496),
        (GARCHModel(), 0.2059207142),
        (EGARCHModel(), 0.1939966903),
    ],
    ids=str,
)
def test_reference_volatility(model, expected: float, sample) -> None:
    assert sample.quality.ok
    forecast = model.fit(sample.returns).forecast(1)
    assert forecast.annualized_vol() == pytest.approx(expected, rel=1e-3)
