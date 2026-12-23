# Changelog

The API can change between minor versions until 1.0.

## 0.3.0 (unreleased)

- A benchmark of GARCH, HAR and boosted trees on the 5-minute prices of bitcoin. The results are in
  `benchmarks/bitcoin`, under their own licence, CC BY-SA 4.0.
- `IntradayData` reads intraday prices from CSV, Parquet or pandas, cuts them into the sessions of a
  calendar, and reports the sessions that are incomplete or doubtful.
- `realized_variance` measures the variance of each session from these prices.
- `RealizedMeasures` reads daily variances that were measured elsewhere, from your own files.
- `BreakModel` finds the dates when the volatility took a new level, with the precision of each date. A
  new page of the documentation shows how often it is right, on markets invented with `simulate_breaks`.
- `RegimeModel` finds calm and volatile regimes with a hidden Markov model, and forecasts the variance.
  `known_probabilities` gives the probability of each regime as it could be known on each date.
  `distribution="t"` gives it Student t shocks, so that an extreme day is not taken for a regime.
  `match_variance=True` then takes the variance of each regime from its own returns.
- `simulate_regimes` invents a market whose regimes are known. A new page of the documentation uses it to
  show when `RegimeModel` finds the right regimes, and when it does not.
- `write_dashboard` puts a study in one HTML page that works offline: forecasts, scores, regimes,
  assumptions and limits. `rescale=True` gives a measure, such as the variance of 5-minute prices, the
  level of the squared returns, with past data only. The page also explores the scores of a benchmark.
  `python -m volatilitylab.dashboard` writes a demonstration.
- `HARModel` forecasts volatility from a measured variance, such as a realized variance or a daily
  range.
- `evaluate(proxy, rescale=True)` gives a proxy the level of the squared returns, and only uses the
  returns known before each forecast. `rescaled` uses one factor for every date.
- The accuracy tests give an answer when two models are almost the same. A gap that never changes is
  clear, and a tiny one no longer makes the confidence set drop the better model.
- The Diebold-Mariano test and the confidence set accept models that make the same forecasts, such as
  boosted trees that find nothing to correct. The documentation gives the kernel, the bandwidth and
  the small sample correction of the test, and how often it finds a gap that does not exist.
- `result.compare(first, second)` asks three tests whether the gap between two models can be luck. It
  answers a gap, no gap, or that statistical inference is not reliable, from criteria that are written
  in the documentation. A new page shows how often the tests are wrong on invented markets, and what
  no criterion can see.
- The GARCH benchmark also asks these three tests, and `benchmark_changes.py` compares two of its runs.
- `subsampling_test` is a second test of accuracy, for extreme returns. `degrees=8` gives fewer false gaps
  with the Diebold-Mariano test and the confidence set when gaps last. The usual Diebold-Mariano test does
  not change. The p-values of the confidence set can move a little, for example from 0.007 to 0.008.
- `model_confidence_set` refuses two columns with the same name, instead of dropping one of them.
- `losses(loss, by_period=True)` shares the loss of each forecast between the periods that it covers.
- `BoostedModel` corrects the forecasts of another model with decision trees, and `effect` shows what
  they learned. It needs the new extra `volatilitylab[ml]`.
- EGARCH and APARCH with several lags no longer use the mean of later returns when `rolling_forecast`
  looks beyond one step. `walk_forward` now refuses a model that does so, at every step.
- The GARCH models no longer depend on the unit of the returns. Their estimates were often wrong on a
  market that moves by 0.02% a day or less.
- `diagnostics.log_likelihood` of a GARCH fit is now the log-likelihood of the decimal returns. It was
  the one of the returns in percent.
- `match_variance=True`, for GARCH and GJR-GARCH with Student t shocks, takes the level of the variance
  from the returns. Without it, this level can be wrong when the true shocks have another distribution.
- The GARCH benchmark no longer has bitcoin, because the source of its prices excludes commercial use.
  The results of the other assets do not change.
- Daily bars of futures that are dated by the time when their session opens, the evening before, get
  the right session. Until now, they had the one before, so `as_of` showed them up to 23 hours too
  early.
- `MarketData` takes `stamped`, which tells whether each date is the start or the end of its session.
  Dates at midnight give a warning without it on a market that never closes, because they could be both.
  A date without a time names its day.
- Daily bars that start inside a session of `24/7` or `24/5`, such as at 17:00 in New York, are refused.
  They end in the next session, and `as_of` showed them up to 21 hours too early. Date them by their
  end instead, with `stamped="end"`.
- The last bar of an intraday file is left out when it spans the close and the file also has prices of
  the night. The variance of the last session could contain a move that came after it.
- Every estimated model can be pickled and copied, so it can come back from another process.
- The models refuse a mean or a distribution that they do not document. `arch` accepted some of them,
  such as `skewt`, but the simulated forecasts and the name of the model were then wrong.
- Whole numbers of NumPy are accepted for a horizon or a window. A warning tells when the returns look
  like percentages or prices.
- The Python examples of the documentation need no download, and the CI runs them and checks their output.
- `revise` no longer changes the past: a session that only a later import has is unknown before it. It
  refuses data that were revised themselves, instead of dropping their first version.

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
