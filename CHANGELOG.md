# Changelog

The API can change between minor versions until 1.0.

## 0.2.0 (unreleased)

- GJR-GARCH and APARCH models.
- `walk_forward` compares models out of sample, with QLIKE and MSE scores, a named proxy and a
  Diebold-Mariano test.
- Every model has a `name`, and every fit has `apply` and `rolling_forecast`. Custom models need them
  too.

## 0.1.0

First release.

- Daily market data from CSV, Parquet, pandas or Yahoo Finance, with availability times, provenance,
  quality checks and splits and dividends stored apart from prices.
- Snapshots identified by the hash of their content.
- Historical volatility, EWMA, GARCH and EGARCH models with one forecast contract.
- A synthetic sample to try everything without downloading data.
