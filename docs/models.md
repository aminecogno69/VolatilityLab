# Volatility models

Every model follows the same steps: `model.fit(returns)` gives an immutable result, and
`result.forecast(horizon)` gives a `VarianceForecast`.

## Conventions

- Returns are decimal log returns: 0.01 is about 1%.
- `variance` is the variance of each future period, starting at step 1.
- `annualized_vol()` is `sqrt(mean variance * periods per year)`: 252 for exchanges, 365 for `24/7`.
  Returns that do not come from `MarketData` need `annualized_vol(252)`.
- Missing or constant returns are refused.
- `HARModel`, `RegimeModel`, `BreakModel` and `BoostedModel` are new in version 0.3.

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

## Regimes

`RegimeModel(regimes=2)`, in `volatilitylab.regimes`, is a hidden Markov model: the market moves between
a few regimes that nobody sees, and each one has its own variance. The forecast is the mean of these
variances, weighted by the probability of each regime. [Volatility regimes](regimes.md) explains the
model, its probabilities and its limits.

## Breaks

`BreakModel()`, in `volatilitylab.regimes`, is a GARCH(1,1) with Student t shocks whose long-run variance
takes a new level at a few dates. It finds these dates. [Volatility breaks](breaks.md) shows how often it
is right, and when its forecasts are better.

## Boosted trees

`BoostedModel(base, horizon=1)` corrects the forecasts of another model with machine learning. It
needs scikit-learn: `pip install "volatilitylab[ml]"`.

Each forecast of the base model is multiplied by a factor. Small decision trees learn it, one after
the other: each tree asks one question about what was known that day, such as "is the return of the
last week below -1?", and applies a tenth of the correction that it finds. They read:

| Input | Meaning |
| --- | --- |
| `volatility[k]` | Measured volatility of the last `k` days, divided by the forecast volatility |
| `return[k]` | Return of the last `k` days, in units of the forecast volatility over `k` days |
| `level` | Forecast volatility, divided by the volatility of the estimation sample |

In this simulated market, a loss raises volatility more than a gain. A GARCH model cannot see it, but
the trees find it:

```python
import numpy as np
import pandas as pd

from volatilitylab.forecasting import BoostedModel
from volatilitylab.volatility import GARCHModel

rng = np.random.default_rng(1)
values, variance = [], 1e-4
for _ in range(4000):
    values.append(rng.standard_normal() * variance**0.5)
    variance = 2e-6 + (0.03 + 0.10 * (values[-1] < 0)) * values[-1] ** 2 + 0.90 * variance
returns = pd.Series(values, pd.date_range("2010-01-01", periods=4000))

fit = BoostedModel(GARCHModel()).fit(returns)
print(fit.diagnostics.trees)
print(fit.effect("return[5]", at=[-2, -1, 0, 1, 2]).round(2))
```

`effect` gives the factor for some values of one input, the others being equal. After a week of losses
the forecast is raised, and after a week of gains it is lowered:

```text
{'1': 23}
return[5]
-2.0    1.09
-1.0    1.00
 0.0    1.00
 1.0    0.90
 2.0    0.83
Name: factor, dtype: float64
```

- **Number of trees.** It is the one that does best on dates left out of the estimation. The sample is
  cut into five blocks, and each block is forecast by trees that saw neither its dates nor those whose
  future overlaps with it. When no tree helps, the forecasts are exactly those of the base model.
- **Horizon.** The next day, the rest of the week and the rest of the month have their own trees. Give
  the longest horizon that you need when you create the model.
- **Measure.** The trees learn to forecast squared returns. A less noisy measure, such as
  `measure=realized_variance(intraday)`, teaches them more. A `HARModel` lends its own measure and
  lags.
- **Level.** A measure can miss more of the variance on calm days than on others. So a line, estimated
  on the squared returns, brings the forecasts back to their level after the trees.

A model with the right formula does better. On 12 markets simulated like this one, the trees removed
23% of the error of the GARCH model after 1,000 days of estimation and 53% after 4,000 days. The
GJR-GARCH model removed 71% and 95%.

Real markets have no known formula, and studies disagree.
[Christensen, Siggaard and Veliyev (2023)](https://arxiv.org/abs/2601.13014) find that machine learning
beats HAR on the stocks of the Dow Jones index. [Branco, Rubesam and Zevallos
(2024)](https://ideas.repec.org/a/eee/empfin/v78y2024ics0927539824000598.html) find no general gain
from nonlinear models on ten stock indices.
[Audrino and Bühlmann (2009)](https://stat.ethz.ch/Manuscripts/buhlmann/splinevola-jrssb.pdf), who boost
a GARCH model in a similar way, measure gains of 1% to 6% on the S&P 500 and on US Treasury bonds. So
compare the model with its base, with [`walk_forward`](comparison.md), before you use it. One
estimation takes about a second.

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
`arch`. They also compare the HAR estimates with those of `arch`, and the boosted forecasts with a slow
calculation that builds every input one date at a time.
