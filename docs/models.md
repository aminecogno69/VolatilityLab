# Volatility models

Every model follows the same steps: `model.fit(returns)` gives an immutable result, and
`result.forecast(horizon)` gives a `VarianceForecast`.

## Conventions

- Returns are decimal log returns: 0.01 is about 1%.
- `variance` is the variance of each future period, starting at step 1.
- `annualized_vol()` is `sqrt(mean variance * periods per year)`: 252 for exchanges, 365 for `24/7`.
  Returns that do not come from `MarketData` need `annualized_vol(252)`.
- Missing or constant returns are refused.

## Historical volatility

`HistoricalVolatility(window=21)` uses the sample variance of the last returns, with divisor
`window - 1`. The forecast is flat.

## EWMA

`EWMA(decay=0.94)` applies `variance[t+1] = decay * variance[t] + (1 - decay) * return[t]²`. It starts
from the mean square of the first 20 returns, so no later return affects the start. The forecast is
flat.

## GARCH

`GARCHModel(p=1, q=1)` applies `variance[t] = omega + alpha * shock[t-1]² + beta * variance[t-1]`.
Forecasts are analytic. Persistence is `alpha + beta`.

## GJR-GARCH

`GJRGARCHModel(p=1, o=1, q=1)` adds `gamma * shock[t-1]²` to the GARCH variance, only after a loss. A
positive `gamma` means that losses raise volatility more. Forecasts are analytic. Persistence is
`alpha + gamma / 2 + beta`, because half of the shocks are losses.

## EGARCH

`EGARCHModel(p=1, o=1, q=1)` models the logarithm of the variance, so a loss and a gain can have
different effects. A negative `gamma` means that losses raise volatility more. One step is analytic.
Longer horizons are simulated with 10,000 paths, and the forecast records its seed. Persistence is
`beta`.

## APARCH

`APARCHModel(p=1, o=1, q=1)` estimates the power `delta` instead of fixing it at 2:

```text
volatility[t]^delta = omega + alpha * (|shock[t-1]| - gamma * shock[t-1])^delta
                            + beta * volatility[t-1]^delta
```

A positive `gamma` means that losses raise volatility more. With `delta = 2` the model is a GJR-GARCH,
and with `gamma = 0` as well it is a GARCH. As for EGARCH, one step is analytic and longer horizons
are simulated. Persistence is the mean of `alpha * (|z| - gamma * z)^delta + beta`, where `z` is a
shock of variance 1.

## HAR

`HARModel(measure, lags=(1, 5, 22))` reads a variance that was measured each day, instead of the
returns. It is the regression of
[Corsi (2009)](https://econpapers.repec.org/RePEc:oup:jfinec:v:7:y:2009:i:2:p:174-196) on the means of
the last day, week and month:

```text
variance[t] = const + beta[1]  * variance[t-1]
                    + beta[5]  * mean of the last 5 variances
                    + beta[22] * mean of the last 22 variances
```

The measure is a named series with one value per date. With intraday prices, use
`realized_variance(intraday)`, and the model is the one known as HAR-RV. Without them,
`range_variance(data)` reads the high and the low of each day:

```python
from volatilitylab.forecasting import range_variance, walk_forward
from volatilitylab.market_data import load_sample
from volatilitylab.volatility import GARCHModel, HARModel

data = load_sample()
models = [GARCHModel(), HARModel(range_variance(data))]
print(walk_forward(models, data.returns, refit_every=63).evaluate())
```

- The lags fit an exchange, open five days a week. For a market that never closes, a week and a month
  are `lags=(1, 7, 30)`.
- The measure is multiplied by a constant, so that its mean equals the mean squared return of the
  estimation sample. A realized variance leaves out the night, and the forecasts of the other models
  include it.
- The parameters are estimated by least squares. Each step beyond the first reads the forecasts of the
  steps before it, and persistence is the sum of the `beta`.
- A regression can go below zero, so no forecast is lower than the smallest variance of the estimation
  sample.
- A date without a positive measure is refused, for example when the exchange stopped for a day. Keep
  the other dates with `returns[variance.reindex(returns.index) > 0]`.

## Estimation

The four GARCH models are estimated by maximum likelihood with the
[arch](https://github.com/bashtage/arch) library, with normal or Student t shocks. A persistence of 1
or more raises a `ModelWarning`.

The most likely EGARCH is not always usable. When volatility is calm or falls slowly, an error on a
past variance can grow instead of fading, and the variance then collapses or explodes on later
returns ([Wintenberger, 2013](https://arxiv.org/abs/1211.3292)). The search therefore keeps to
parameters where:

- `alpha` is 0 or more, so that a larger shock does not lower the variance;
- `beta` is at most `1 - 1 / n` with `n` returns, because a sample cannot show a longer memory than
  its own length.

With several lags, these limits apply to the sums.

In a calm market the returns also say little about the parameters, and any search can end on a bad
answer. An estimate is refused when:

- the search stopped before it converged;
- a constant variance is more likely;
- the errors of an EGARCH still grow.

The search then starts again from another point. If the second estimate is refused too, `fit` raises
`ConvergenceError`. On 400 simulated markets of 1,000 days, most of them calm, this happened to one
APARCH fit and to no other.

Keep normal shocks for an EGARCH beyond one step. With Student t shocks its returns
[have no moments](https://www.eco.uc3m.es/temp/Harvey.pdf), so the variance to forecast is infinite.
The simulation still gives a number, only because it never draws the most extreme shocks.

`conditional_variance` of a GARCH fit uses parameters estimated on the whole sample, so it says
nothing about the quality of the forecasts. [Comparing models](comparison.md) does.

## Reusing a fit

`result.apply(returns)` reads other returns with the parameters already estimated, for example when a
new day is known. `result.rolling_forecast(horizon, dates)` gives the forecasts made at each of the
last `dates` dates, one per row, and each row only uses the returns up to its date. When the
forecasts are simulated, every date uses the same shocks, so two rows only differ by what was known.

## Checks

The tests recompute historical volatility and EWMA from their definitions, replay the recursion of
each GARCH model independently, recover known GARCH and GJR-GARCH parameters from simulations, and
compare the simulated EGARCH and APARCH variances with numerical integrals and with the simulations of
`arch`. They also compare the HAR estimates with those of `arch`.
