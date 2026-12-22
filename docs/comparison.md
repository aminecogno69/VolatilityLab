# Comparing models

`walk_forward` asks every model for forecasts at the same dates, with only the returns known at each
date, then compares the forecasts with what happened.

```python
from volatilitylab.forecasting import walk_forward
from volatilitylab.market_data import load_sample
from volatilitylab.volatility import EWMA, GARCHModel

result = walk_forward([EWMA(), GARCHModel()], load_sample().returns, horizon=5)
print(result)
print(result.diebold_mariano("GARCH(1,1)", "EWMA(0.94)"))
```

The report gives the dates, the horizon, the proxy and the estimation settings with the scores. Quote
them with any number you publish.

## Protocol

1. The first forecast is made after `train_size` returns, 1000 by default.
2. Parameters are estimated every `refit_every` periods, 21 by default, on every past return. With
   `expanding=False`, only the last `train_size` returns are used.
3. Between two estimations, the parameters stay the same and the models read each new return.
4. Each forecast is the mean variance over the next `horizon` periods. It is dated by the last return
   it could use.

At each estimation, the first forecast is made with and without the later returns. A model that gives
two different answers is refused, and so is a model that gives a negative or missing variance. A
warning that comes back at many estimations is shown once per model, with a count.

`result.forecasts` and `result.realized` hold every value behind the scores.

## The proxy

Nobody observes the variance of a day. A proxy measures it after the fact, and every report names the
one used:

- `squared_returns(returns)` is the default. It is unbiased when the mean return is negligible, but
  very noisy.
- `range_variance(data)` adds the squared overnight return to the Parkinson variance of the session,
  `log(high / low)² / (4 * log(2))`. It is much less noisy, but too low when trades are rare because
  the true high and low [are not seen](https://core.ac.uk/download/19185188.pdf).
- Any other named series works, for example a variance computed from intraday prices.

## The scores

`qlike` is `log(forecast) + proxy / forecast` and `mse` is the squared error on the variance. Lower is
better. With an unbiased proxy, however noisy, both still rank models correctly on average
([Patton, 2011](https://scholars.duke.edu/publication/792433)). `qlike` punishes a forecast that is
too low more than one that is too high. `mse` depends mostly on the most volatile periods.

`mae_volatility` and `rmse_volatility` are errors on annualised volatility. They are easy to read, but
a noisy proxy distorts them, so do not rank models with them.

## The test

A small gap can be luck. `result.diebold_mariano(first, second)` tests whether two models have the
same expected loss. A negative difference favours the first one. The losses of overlapping horizons
are correlated, so the test uses the variance estimator recommended by
[Lazarus, Lewis, Stock and Watson (2018)](https://scholar.harvard.edu/sites/scholar.harvard.edu/files/stock/files/lazarus_lewis_stock_watson_har_inference_recommendations_for_practice_jbes_2018.pdf),
with fewer terms for long horizons. On 500 simulated losses or more, without any real gap, it finds
one at the 5% level in 5% to 6% of cases, for horizons up to 21 periods.

## Limits

- **Models that contain each other.** GARCH is a special case of GJR-GARCH, and the usual test is
  [too cautious](https://fraser.stlouisfed.org/docs/publications/frbsl_wp/2011-025.pdf) for such a
  pair. With `expanding=False`, the estimation sample keeps the same size and the test compares the
  two models as they are used, estimation errors included
  ([Giacomini and White, 2006](https://econometricsociety.org/publications/econometrica/2006/11/01/tests-conditional-predictive-ability)).
- **Many comparisons.** Among twenty pairs without any real gap, one is expected below 5%.
- **Revised prices.** The returns come from the latest version of each bar. If a source corrected a
  price later, the models see the corrected one.
- **Speed.** EGARCH and APARCH are simulated beyond one step, which takes most of the time.
- A better forecast is not a profit. Nothing here includes costs or positions.
