# Comparing models

`walk_forward` asks every model for forecasts at the same dates, with only the returns known at each
date. `evaluate` then compares them with what happened.

```python
from volatilitylab.forecasting import range_variance, walk_forward
from volatilitylab.market_data import load_sample
from volatilitylab.volatility import EWMA, GARCHModel

data = load_sample()
forecasts = walk_forward([EWMA(), GARCHModel()], data.returns, horizon=5)
result = forecasts.evaluate()
print(result)
print(result.diebold_mariano("GARCH(1,1)", "EWMA(0.94)"))
print(result.confidence_set())
```

The report gives the dates, the horizon, the proxy and the estimation settings with the scores. Quote
them with any number you publish.

Making the forecasts is slow, and comparing them is fast. The same forecasts also serve other proxies,
shorter horizons and shorter periods:

```python
next_day = forecasts.evaluate(range_variance(data), horizon=1)
print(next_day.between("2020-01-01", "2020-12-31"))
```

## Protocol

1. The first forecast is made after `train_size` returns, 1000 by default.
2. Parameters are estimated every `refit_every` periods, 21 by default, on every past return. With
   `expanding=False`, only the last `train_size` returns are used.
3. Between two estimations, the parameters stay the same and the models read each new return. They
   also stay the same when an estimation does not converge, and a warning says how often it happened.
4. Each forecast is the mean variance over the next `horizon` periods. It is dated by the last return
   it could use.

At each estimation, the first forecast is made with and without the later returns. A model that gives
two different answers is refused, and so is a model that gives a negative or missing variance. A
warning that comes back at many estimations is shown once per model, with a count.

`forecasts.variance` holds the variance of each model at each date and step. `result.forecasts` and
`result.realized` hold the values behind the scores.

## The proxy

Nobody observes the variance of a day. A proxy measures it after the fact, and every report names the
one used:

- `squared_returns(returns)` is the default. It is unbiased when the mean return is negligible, but
  very noisy.
- `range_variance(data)` adds the squared overnight return to the Parkinson variance of the session,
  `log(high / low)² / (4 * log(2))`. It is much less noisy, but too low when trades are rare because
  the true high and low [are not seen](https://core.ac.uk/download/19185188.pdf).
- `realized_variance(intraday)` sums the squared returns over each five minutes of the session. It is
  the least noisy of the three, and hard to beat with
  [more complex measures](https://econpapers.repec.org/RePEc:eee:econom:v:187:y:2015:i:1:p:293-311). It
  leaves out the night, and it is too high when trades are rare. To check your data, compare its mean
  for several values of `step`: it should stay about the same.
- Any other named series works.

`rescaled(proxy, returns)` multiplies a proxy so that its mean equals the mean squared return, as
[Hansen and Lunde (2005)](https://econpapers.repec.org/RePEc:jae:japmet:v:20:y:2005:i:7:p:873-889) do.
Without it, a proxy that is always too low favours the models that are too low. The factor uses every
date, and the report shows it.

## The scores

`qlike` is `log(forecast) + proxy / forecast` and `mse` is the squared error on the variance. Lower is
better. With an unbiased proxy, however noisy, both still rank models correctly on average
([Patton, 2011](https://scholars.duke.edu/publication/792433)). `qlike` punishes a forecast that is
too low more than one that is too high. `mse` depends mostly on the most volatile periods.

`mae_volatility` and `rmse_volatility` are errors on annualised volatility. They are easy to read, but
a noisy proxy distorts them, so do not rank models with them.

## The tests

A small gap can be luck. `result.diebold_mariano(first, second)` tests whether two models have the
same expected loss. A negative difference favours the first one. The losses of overlapping horizons
are correlated, so the test uses the variance estimator recommended by
[Lazarus, Lewis, Stock and Watson (2018)](https://scholar.harvard.edu/sites/scholar.harvard.edu/files/stock/files/lazarus_lewis_stock_watson_har_inference_recommendations_for_practice_jbes_2018.pdf),
with fewer terms for long horizons. On 500 simulated losses or more, without any real gap, it finds
one at the 5% level in 5% to 6% of cases, for horizons up to 21 periods.

`result.confidence_set()` compares all the models at once. It is the model confidence set of
[Hansen, Lunde and Nason (2011)](https://reinhardhansen.github.io/papers/2011HansenLundeNason-MCS-Econometrica.pdf):
while the largest gap is too large to be luck, the worse model leaves. The set that remains contains
the best model with a probability of 90%. A large set means that the data cannot separate the models.
Models that make the same forecasts have a p-value of 1 against each other, and they stay or leave
together.

The original method uses a bootstrap, which excludes good models too often when horizons overlap. This
one uses the same variance estimator as the Diebold-Mariano test. On 500 simulated losses or more,
with models that are all equally good, it excludes at least one of them in 8% to 15% of cases. The aim
is 10%.

## Limits

- **Models that contain each other.** GARCH is a special case of GJR-GARCH, and the usual tests are
  [too cautious](https://fraser.stlouisfed.org/docs/publications/frbsl_wp/2011-025.pdf) for such a
  pair. With `expanding=False`, the estimation sample keeps the same size and the tests compare the
  models as they are used, estimation errors included
  ([Giacomini and White, 2006](https://econometricsociety.org/publications/econometrica/2006/11/01/tests-conditional-predictive-ability)).
- **Many comparisons.** Among twenty pairs without any real gap, one is expected below 5%. The
  confidence set allows for the number of its models, so it can keep a model that is significantly
  worse than another one. It does not allow for several assets or horizons.
- **Revised prices.** The returns come from the latest version of each bar. If a source corrected a
  price later, the models see the corrected one.
- **Speed.** Most of the time goes to the estimations, and to the simulations of EGARCH and APARCH
  beyond one step. A larger `refit_every` makes fewer estimations.
- A better forecast is not a profit. Nothing here includes costs or positions.

## The GARCH benchmark

The [GARCH benchmark](garch-benchmark.md) follows this protocol with six models, on the stocks of four
regions, the euro, the yen and bitcoin. To run
[its script](https://github.com/aminecogno69/VolatilityLab/blob/main/experiments/volatility_forecasting/garch_benchmark.py)
from a clone of the repository:

```bash
uv run experiments/volatility_forecasting/garch_benchmark.py
```

It writes a report with its limits and a table of every score, and keeps the files that it downloads.
They come from the
[library of Kenneth R. French](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html),
the [European Central Bank](https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html)
and [Coin Metrics](https://github.com/coinmetrics/data). You can publish statistics about them if you
name the source, but Coin Metrics excludes commercial use. They have no high and no low, so squared
returns are the only measure of what happened. The files for Europe, Japan and Asia-Pacific also have
a return for the days without any open exchange, which the script adds to the next session.

Add Yahoo symbols, such as `SPY GLD`, for prices that also have a high and a low. This needs
`--extra yahoo` after `uv run`, and [the terms of Yahoo](data.md#yahoo-finance) apply. Add `sample` to
try the script offline, on synthetic prices.

## The bitcoin benchmark

The [bitcoin benchmark](https://github.com/aminecogno69/VolatilityLab/blob/main/benchmarks/bitcoin/README.md)
compares GARCH(1,1) with HAR models and boosted trees that read daily returns, daily ranges or
5-minute prices. Its page is outside this site and outside the package, because its data has another
licence, CC BY-SA 4.0.
