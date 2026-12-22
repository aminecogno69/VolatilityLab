# Changelog

The API can change between minor versions until 1.0.

## 0.2.0 (unreleased)

- GJR-GARCH and APARCH models.
- `walk_forward` makes the forecasts of several models out of sample. `evaluate` compares them with a
  named proxy, with QLIKE and MSE scores, a Diebold-Mariano test and a model confidence set.
- A GARCH benchmark on seven assets from open sources. The script and the results are in
  `experiments/volatility_forecasting`, and the documentation explains them.
- EGARCH forecasts beyond one step use other random draws. With the same seed, they differ slightly
  from version 0.1.0.
- `EGARCHModel.fit` leaves out parameters whose variance would collapse or explode on later returns.
  When volatility was calm or fell slowly, version 0.1.0 could return them.
- When a search fails, the GARCH models start again from another point.
- Every model has a `name`, and every fit has `apply` and `rolling_forecast`. Custom models need them
  too.

## 0.1.0 (2026-12-22)

First release.

- Daily market data from CSV, Parquet, pandas or Yahoo Finance, with availability times, provenance,
  quality checks and splits and dividends stored apart from prices.
- Snapshots identified by the hash of their content.
- Historical volatility, EWMA, GARCH and EGARCH models with one forecast contract.
- A synthetic sample to try everything without downloading data.
