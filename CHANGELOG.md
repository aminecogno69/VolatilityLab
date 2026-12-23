# Changelog

The API can change between minor versions until 1.0.

## 0.3.0 (unreleased)

- `IntradayData` reads intraday prices from CSV, Parquet or pandas, cuts them into the sessions of a
  calendar, and reports the sessions that are incomplete or doubtful.
- `realized_variance` measures the variance of each session from these prices.
- `RealizedMeasures` reads daily variances that were measured elsewhere, from your own files.
- `HARModel` forecasts volatility from a measured variance, such as a realized variance or a daily
  range.
- `BoostedModel` corrects the forecasts of another model with decision trees, and `effect` shows what
  they learned. It needs the new extra `volatilitylab[ml]`.
- `RegimeModel` finds calm and volatile regimes with a hidden Markov model, and forecasts the variance.
  `known_probabilities` gives the probability of each regime as it could be known on each date.
- `simulate_regimes` invents a market whose regimes are known. A new page of the documentation uses it to
  show when `RegimeModel` finds the right regimes, and when it does not.
- `write_dashboard` puts a study in one HTML page that works offline: forecasts, scores, regimes,
  assumptions and limits. It also explores the scores of a benchmark. `python -m volatilitylab.dashboard`
  writes a demonstration.
- The GARCH benchmark no longer has bitcoin, because the source of its prices excludes commercial use.
  The results of the other assets do not change.

## 0.2.0 (2026-12-22)

- GJR-GARCH and APARCH models.
- `walk_forward` makes the forecasts of several models out of sample. `evaluate` compares them with a
  named proxy, with QLIKE and MSE scores, a Diebold-Mariano test and a model confidence set.
- A GARCH benchmark on seven assets from open sources. The script and the results are in
  `experiments/volatility_forecasting`, and the documentation explains them.
- `EGARCHModel.fit` leaves out parameters whose variance would collapse or explode. After a calm period
  or a slow fall of volatility, version 0.1.0 could forecast a volatility of zero, or many times too
  high.
- EGARCH forecasts beyond one step use other random draws. With the same seed, they differ slightly
  from version 0.1.0.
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
