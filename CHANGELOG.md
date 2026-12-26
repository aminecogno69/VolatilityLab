# Changelog

The API can change between minor versions until 1.0.

## 0.3.1 (not released yet)

This version corrects what the dashboard says about a gap. No model, forecast, score, test or published
result changes.

### Corrected

- The dashboard no longer colours a gap because of one p-value. In 0.3.0, it called a model "Clearly better"
  or "Clearly worse" as soon as the usual test gave p < 5%, even when `compare` said that inference was not
  reliable. A cell now has a colour only when `compare` finds a gap. Each cell also says the answer in words,
  with the reason when there is none. Cells of the MSE, which `compare` does not read, have no colour.
  In the published GARCH benchmark, this removes the colour of 131 of 289 QLIKE cells and of 164 MSE cells.
- The dashboard no longer says that luck alone would make about 5% of the comparisons look clear. This share
  can be much higher.
- Several sentences of the page said more than the tests do: on the gains over time, on the confidence set and
  on the sign of a gap.

Pages written by 0.3.0 keep their colours: write them again. The
[documentation](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/dashboard.md#correction-to-version-030)
gives the details.

### Changed

- `score_table` has four more columns at the end: `cautious_p_value`, `blocks_p_value`, `memory` and
  `answer`. The others keep their names, order, types and values. Code that counts columns from the end must
  change.
- `write_dashboard` reads these columns in `results`. It refuses an `answer` that is unknown or that
  contradicts the other values of its row, an infinite `difference`, and an MSE of 0 for
  a reference.

## 0.3.0 (December 2026)

This version is about the evaluation of volatility forecasts: better measures, more models, and tests
that say when they cannot answer.

### New

- `IntradayData` reads intraday prices from CSV, Parquet or pandas, cuts them into the sessions of a
  calendar, and reports the sessions that are incomplete or doubtful. `realized_variance` measures the
  variance of each session from these prices.
- `RealizedMeasures` reads daily variances that were measured elsewhere, from your own files.
- `HARModel` forecasts volatility from a measured variance, such as a realized variance or a daily
  range.
- `BoostedModel` corrects the forecasts of another model with decision trees, and `effect` shows what
  they learned. It needs the new extra `volatilitylab[ml]`.
- `RegimeModel` finds calm and volatile regimes with a hidden Markov model, and forecasts the variance.
  `known_probabilities` gives the probability of each regime as it could be known on each date.
  `distribution="t"` gives it Student t shocks, so that an extreme day is not taken for a regime.
- `BreakModel` finds the dates when the volatility took a new level, with the precision of each date.
- `simulate_regimes` and `simulate_breaks` invent markets whose regimes and breaks are known. The
  documentation uses them to show how often these two models are right, and when they fail.
- `match_variance=True`, for GARCH, GJR-GARCH and regimes with Student t shocks, takes the level of the
  variance from the returns. Without it, this level can be wrong when the true shocks have another
  distribution.
- `result.compare(first, second)` asks three tests whether the gap between two models can be luck. It
  answers a gap, no gap, or that statistical inference is not reliable, from criteria that are written
  in the documentation. A new page shows how often the tests are wrong on invented markets, and what
  no criterion can see.
- `subsampling_test` is a second test of accuracy, for extreme returns. `degrees=8` gives fewer false
  gaps with the Diebold-Mariano test and the confidence set when gaps last. The usual Diebold-Mariano
  test does not change.
- `evaluate(proxy, rescale=True)` gives a proxy the level of the squared returns, and only uses the
  returns known before each forecast. `rescaled` uses one factor for every date.
- `losses(loss, by_period=True)` shares the loss of each forecast between the periods that it covers.
- `write_dashboard` puts a study in one HTML page that works offline: forecasts, scores, regimes,
  assumptions and limits. It also explores the scores of a benchmark.
  `python -m volatilitylab.dashboard` writes a demonstration.
- `MarketData` takes `stamped`, which tells whether each date is the start or the end of its session.
- A benchmark of GARCH, HAR and boosted trees on the 5-minute prices of bitcoin. The results are in
  `benchmarks/bitcoin`, under their own licence, CC BY-SA 4.0, and are not in the package.
- The GARCH benchmark also asks the three tests of `compare`, and `benchmark_changes.py` compares two of
  its runs.
- Every estimated model can be pickled and copied, so it can come back from another process.
- The Python examples of the documentation need no download, and the CI runs them and checks their
  output.
- `CITATION.cff` gives the reference to cite, and GitHub shows it in APA and BibTeX.

### Corrected

- EGARCH and APARCH with several lags no longer use the mean of later returns when `rolling_forecast`
  looks beyond one step. `walk_forward` now refuses a model that does so, at every step.
- The GARCH models no longer depend on the unit of the returns. Their estimates were often wrong on a
  market that moves by 0.02% a day or less.
- The GARCH models search from several points and keep the most likely estimate found. Until now they
  kept the first usable one, which could be far from the best: in one window of the GARCH benchmark, the
  log-likelihood of an APARCH was 396 too low. `diagnostics` now says how many searches converged, how
  many agree, and whether a last search came back to the estimate. Nothing proves that it is the global
  maximum. After an extreme day, the estimate can still be poor: the page about the models says how to
  see it.
- The published results of the GARCH benchmark come from these new estimates. GJR-GARCH keeps the same
  gains on stocks. On Japanese stocks, one session ahead, EGARCH loses its gain and APARCH gets one.
- The estimate of an APARCH depended on rounding, and so on the processor, when its power was below 1.
  The power is now 1 or more by default. `APARCHModel(free_power=True)` gives back the powers of 0.2.0,
  from 0.05 to 4.
- The forecasts of an EGARCH after an extreme day no longer change when later returns are known. `arch`
  limits a variance once it belongs to the past, but not the next one.
- `adjusted_close` keeps the move of the price over a session whose close is missing or zero. Until now,
  this move was lost, and with it the level of every price before.
- Studies that run in several threads no longer change how Python shows warnings after them. The estimates
  of the GARCH models now take turns, so use several processes to go faster.
- The markets that their calendar only knows from a later year, such as Tokyo from 1997, can be used.
- `SnapshotStore.save` repairs a snapshot that has lost a file or holds a damaged one, and `load` names
  the missing file.
- Clear errors replace those of pandas when a measure has a timezone and the returns have none, or when it
  has two values for one date. `rescaled` only uses the dates that both have.
- The confidence set takes ten to twenty times less memory, for the same p-values.
- Daily bars of futures that are dated by the time when their session opens, the evening before, get
  the right session. Until now, they had the one before, so `as_of` showed them up to 23 hours too
  early.
- `revise` no longer changes the past: a session that only a later import has is unknown before it. It
  refuses data that were revised themselves, instead of dropping their first version.
- The accuracy tests give an answer when two models are the same or almost the same. A gap that never
  changes is clear, and a tiny one no longer makes the confidence set drop the better model.

### When you upgrade

No public name of 0.1 or 0.2 is gone, and their snapshots can still be read. A few results and refusals
change:

- The estimates of the GARCH models can change, because the optimiser works in another unit and searches
  from several points. Most of them hardly move, and a few change a lot. The forecasts are not better on
  average. An estimation takes about four times longer, and five times for an APARCH.
- An APARCH whose most likely power is below 1 now has a power of 1, and a lower likelihood. Use
  `APARCHModel(free_power=True)` for the powers that 0.2.0 allowed.
- `diagnostics.log_likelihood` of a GARCH fit is now the log-likelihood of the decimal returns. It was
  the one of the returns in percent.
- On the calendars `24/7` and `24/5`, daily bars dated at midnight give a warning without `stamped`,
  because the date could be the start or the end of the day. A date without a time names its day, and
  gives no warning. Daily bars that start inside a session, such as at 17:00 in New York, are refused:
  `as_of` showed them up to 21 hours too early. Date them by their end instead, with `stamped="end"`.
- The models refuse a mean or a distribution that they do not document, such as `skewt`. `arch` accepted
  some of them, but the simulated forecasts and the name of the model were then wrong.
- The p-values of the confidence set can move a little, for example from 0.007 to 0.008.
- `model_confidence_set` refuses two columns with the same name, instead of dropping one of them.
- A warning tells when the returns look like percentages or prices. `walk_forward` shows the first warning
  of the estimations of a model, with the number of estimations that gave one.
- Models and evaluations pickled by 0.2.0 fail or lack values in 0.3.0: make them again. Snapshots keep
  working.
- The GARCH benchmark no longer has bitcoin, because the source of its prices excludes commercial use.
  Removing it changes no score and no p-value of the other assets.
- The new estimates of the GARCH models do change results of this benchmark. For the six assets that
  remain, 18 of the 1,800 comparisons with GARCH(1,1) have another conclusion at 5% than in 0.2.0, and 7
  of them are on the whole period.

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
