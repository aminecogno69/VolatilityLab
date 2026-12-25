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

### The power of an APARCH

By default, `delta` is between 1 and 4. `APARCHModel(free_power=True)` allows any power from 0.05 to 4, as
the `arch` library does. The authors of the model
([Ding, Granger and Engle, 1993](https://doi.org/10.1016/0927-5398%2893%2990006-D)) also allow a power
below 1.

| | `APARCHModel()` | `APARCHModel(free_power=True)` |
| --- | --- | --- |
| Power | 1 to 4 | 0.05 to 4 |
| Name in the tables | `APARCH(1,1,1)` | `APARCH(1,1,1), free power` |
| Two computers | the same estimate, almost always | can differ when the power is below 1 |
| Use it for | forecasts that others can reproduce | research on the power itself, and comparisons with `arch` |

Below 1, `|shock|^delta` has an infinite slope where the mean equals a return. The likelihood then has a
peak at almost every return, and rounding decides which one the search finds. We estimated both models on
105 invented samples, with one, two and four threads and the instructions of three kinds of processor. The
forecast of the next day changed by more than 1% on 16 samples with a free power, and on none with the
default.

The limit has a cost: when the most likely power is below 1, the estimate has `delta = 1` and a lower
likelihood. Read `parameters["delta"]`: at 1, the limit was reached, and the free power says how much it
matters on your returns. When the free power is above 1, both models usually give the same estimate.

## Student t shocks

`distribution="t"` gives any of these models shocks that follow a Student t distribution, where extreme
days are more frequent. One such day then changes the estimates less. The estimate `nu` is the number
of degrees of freedom: the lower it is, the more extreme the shocks.

The most likely parameters then depend on the tail of this distribution. When the true shocks have
another one, the variance can be too high or too low at every date, and more returns do not correct it
([Fan, Qi and Xiu, 2014](https://econpapers.repec.org/RePEc:taf:jnlbes:v:32:y:2014:i:2:p:178-191)).

`GARCHModel(distribution="t", match_variance=True)` takes the level from the returns instead. It
multiplies `omega` and `alpha` by the mean of the squared shocks of the estimation, which should be 1,
and reports this mean as `parameters["factor"]`. Almost no other factor gives a lower QLIKE on these
returns, one day ahead: the best one can differ slightly, because the first variance stays the same. With
normal shocks, the most likely parameters already have a mean of 1. `GJRGARCHModel` has the same option,
which also multiplies `gamma`. The factor also changes the persistence, which is `alpha + beta` for a
GARCH. After one very rare jump, it can reach 1, and the forecasts then grow with the horizon. A
`ModelWarning` says so. EGARCH and APARCH do not have it, because their simulations need the right
distribution too.

```python
import numpy as np
import pandas as pd

from volatilitylab.volatility import GARCHModel

rng = np.random.default_rng(1)
invented = pd.Series(
    rng.laplace(scale=0.01 / 2**0.5, size=3000), pd.date_range("2015-01-01", periods=3000)
)
print(f"volatility of the returns: {invented.std():.4f}")
for model in (GARCHModel(distribution="t"), GARCHModel(distribution="t", match_variance=True)):
    fit = model.fit(invented)
    print(f"{fit.parameters.get('factor', 1.0):.2f} {(fit.conditional_variance.mean() ** 0.5):.4f}")
```

```text
volatility of the returns: 0.0099
1.00 0.0105
0.88 0.0099
```

`uv run experiments/volatility_forecasting/unexpected_shocks.py` compares, in about seven minutes, the
three versions of a GARCH(1,1) on invented markets, where the best possible forecast is known. Each number is
the QLIKE lost against this forecast one day ahead, and its standard error, over 200 markets. The models are
estimated on 1,000 or 3,000 returns. Jumps are normal shocks, five times larger on 2% of the days. Rare jumps
are fifteen times larger, on one day in 1,000.

| True shocks          | Returns | Normal          | Student t       | Student t, matched |
| -------------------- | ------- | --------------- | --------------- | ------------------ |
| Normal               | 1,000   | 0.0046 ± 0.0004 | 0.0046 ± 0.0004 | 0.0046 ± 0.0004    |
| Normal               | 3,000   | 0.0010 ± 0.0001 | 0.0010 ± 0.0001 | 0.0010 ± 0.0001    |
| Student t, 5 degrees | 1,000   | 0.0102 ± 0.0009 | 0.0072 ± 0.0006 | 0.0076 ± 0.0006    |
| Student t, 5 degrees | 3,000   | 0.0037 ± 0.0004 | 0.0024 ± 0.0002 | 0.0026 ± 0.0002    |
| Student t, 3 degrees | 1,000   | 0.0458 ± 0.0099 | 0.0143 ± 0.0010 | 0.0191 ± 0.0016    |
| Student t, 3 degrees | 3,000   | 0.0220 ± 0.0032 | 0.0060 ± 0.0004 | 0.0133 ± 0.0020    |
| Laplace              | 1,000   | 0.0101 ± 0.0013 | 0.0176 ± 0.0012 | 0.0079 ± 0.0007    |
| Laplace              | 3,000   | 0.0027 ± 0.0002 | 0.0131 ± 0.0007 | 0.0024 ± 0.0002    |
| Jumps                | 1,000   | 0.0314 ± 0.0050 | 0.0173 ± 0.0012 | 0.0143 ± 0.0012    |
| Jumps                | 3,000   | 0.0090 ± 0.0010 | 0.0116 ± 0.0006 | 0.0038 ± 0.0003    |
| Rare jumps           | 1,000   | 0.0342 ± 0.0030 | 0.0200 ± 0.0011 | 0.0267 ± 0.0022    |
| Rare jumps           | 3,000   | 0.0224 ± 0.0018 | 0.0150 ± 0.0005 | 0.0162 ± 0.0016    |
| Larger losses        | 1,000   | 0.0076 ± 0.0008 | 0.0066 ± 0.0006 | 0.0065 ± 0.0006    |
| Larger losses        | 3,000   | 0.0021 ± 0.0002 | 0.0019 ± 0.0001 | 0.0019 ± 0.0001    |

- **When the true shocks are not those of a Student t, matching the variance often helps a lot.** After
  1,000 returns with Laplace shocks, the forecasts of `GARCH(1,1)-t` are 15% too high one day ahead and
  26% too high over 21 days. With jumps, they are 11% and 18% too low. With a matched variance, all of
  them are within 2% of the truth.
- **When the tail is the right one, it costs something.** With 5 degrees of freedom the loss hardly
  changes. With 3 it can more than double, because a few extreme days then decide the mean of the
  squared shocks.
- **Rare jumps also make it cost more than it gives**, for the same reason. After 1,000 returns, the
  loss goes from 0.0200 to 0.0267 one day ahead, and from 0.050 to 0.071 over 21 days, although the
  mean of the forecasts comes closer to the truth: 6% too low instead of 14% one day ahead, and 9% instead of
  23% over 21 days. Read `parameters["factor"]`: far from 1, it may come from one day.
- **With a matched variance, Student t shocks never do worse than normal ones here**, one day ahead. Over
  21 days there is one exception, with 3 degrees of freedom and 3,000 returns: 0.039 against 0.036, which is
  less than the noise.

Real shocks never follow one of these distributions exactly, so compare the versions on your own returns
with [`walk_forward`](comparison.md).

The table was made with `OPENBLAS_NUM_THREADS=1`. With four threads, only the row with 3 degrees of freedom
and 3,000 returns moves, by less than one standard error. It comes from one market with normal shocks, where
one return is 37 standard deviations away: the searches stop before the end, and rounding decides where. `fit`
then warns that nothing confirms the estimate. See [Several searches](#several-searches).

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

```text
1515 forecasts from 2018-12-21 to 2024-12-30, horizon 1
Proxy: squared return
Estimation: every 63 periods, on all past returns, at least 1000
Volatility errors: annualised with 252 periods

                                                               qlike       mse mae_volatility rmse_volatility
GARCH(1,1)                                                   -8.3778 1.915e-08         0.0793          0.0967
HAR(1,5,22) on squared overnight return plus Parkinson range -8.3665 1.931e-08         0.0804          0.0976
```

- The lags fit an exchange, open five days a week. For a market that never closes, a week and a month
  are `lags=(1, 7, 30)`.
- The measure is multiplied by a constant, so that its mean equals the mean squared return of the
  estimation sample. A realized variance leaves out the night, and the forecasts of the other models
  include it.
- The parameters are estimated by least squares. Each step beyond the first reads the forecasts of the
  steps before it, and persistence is the sum of the `beta`.
- A regression can go below zero, so no forecast is lower than the smallest variance of the estimation
  sample. This protects little when the measure is almost zero on some days, as a squared return can be.
  A forecast can then be almost zero too, and the QLIKE of that single day can decide a whole comparison.
  Look at the lowest forecasts before you read a score.
- A date without a positive measure is refused, for example when the exchange stopped for a day. Keep
  the other dates with `returns[variance.reindex(returns.index) > 0]`.

## Regimes

`RegimeModel(regimes=2)`, in `volatilitylab.regimes`, is a hidden Markov model: the market moves between
a few regimes that nobody sees, and each one has its own variance. The forecast is the mean of these
variances, weighted by the probability of each regime. `distribution="t"` gives it Student t shocks, for
markets with extreme days. [Volatility regimes](regimes.md) explains the model, its probabilities and its
limits.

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

A model with the right formula does better. `uv run experiments/volatility_forecasting/known_trees.py`
invents 200 markets like this one in two or three minutes. It gives the QLIKE that each model loses against
the best possible forecast of the next day, with its standard error, and the share of the loss of the GARCH
model that the two others remove:

| Returns | GARCH           | GARCH + trees   | GJR-GARCH       | Removed by trees | Removed by GJR-GARCH |
| ------- | --------------- | --------------- | --------------- | ---------------- | -------------------- |
| 1,000   | 0.0165 ± 0.0004 | 0.0146 ± 0.0005 | 0.0055 ± 0.0004 | 11% ± 2          | 67% ± 2              |
| 4,000   | 0.0128 ± 0.0001 | 0.0067 ± 0.0001 | 0.0012 ± 0.0001 | 48% ± 1          | 91% ± 1              |

So the trees need many returns. After 1,000 of them, they learn little.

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

`fit` first divides the returns by their standard deviation, so their unit does not matter, and a very
calm market is no harder than another one. `diagnostics.log_likelihood` is the log-likelihood of the
decimal returns.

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

When every search is refused, `fit` raises `ConvergenceError`. This is rare, and more frequent on short
or calm samples.

### Several searches

The likelihood can have several peaks, above all when volatility hardly moves. One search can then end on
a low one, and the next estimate of a rolling window on a high one. So `fit` searches from the start that
`arch` proposes, then from two other points, or three for an APARCH and four when its power is free. It
keeps the estimate with the highest likelihood on the returns that you gave to `fit`. Nothing else
chooses: neither later returns nor the quality of a forecast. Between log-likelihoods closer than 0.1,
the first search wins, so that rounding does not choose. A last search then starts beside this estimate,
and goes on if it finds better.

`diagnostics` tells apart three things that are easy to confuse:

- **The search converged.** `searches` counts those that did, with a usable estimate.
- **The estimate is a local maximum.** `local_maximum` is true when the last search, which starts beside the
  estimate, comes back to it. This is a numerical check, not a proof.
- **It is the best estimate found.** `agreeing` counts the searches that ended within 0.1 of it. When
  only one did, the other searches ended lower, and one more could end higher.

**None of them proves that the estimate is the global maximum**, not even when every search agrees. We
compared it with the best of about ten searches, on invented markets of 1,000 returns where the true
variance is known:

| Model                     | One search too low | `fit` too low | Largest gap, one search | Largest gap, `fit` | Time of `fit` |
| ------------------------- | ------------------ | ------------- | ----------------------- | ------------------ | ------------- |
| GARCH(1,1)                | 1.8%               | 0.0%          | 4.1                     | 0.3                | 4 times       |
| GARCH(1,1)-t              | 0.7%               | 0.4%          | 4.9                     | 1.3                | 4 times       |
| GJR-GARCH(1,1,1)          | 3.9%               | 0.4%          | 26.7                    | 1.9                | 4 times       |
| EGARCH(1,1,1)             | 4.6%               | 0.7%          | 14.1                    | 1.1                | 4 times       |
| APARCH(1,1,1)             | 5.0%               | 0.7%          | 27.6                    | 2.2                | 5 times       |
| APARCH(1,1,1), free power | 11.4%              | 2.5%          | 27.6                    | 4.8                | 7 times       |

An estimate is too low when its log-likelihood is more than 1 below the best one found. Each line comes
from 280 samples, and the time is a multiple of the time of one search.

- **More likely is not more accurate.** On these markets, the forecasts of `fit` are not closer to the
  true variance than those of a single search. The QLIKE lost goes from 0.0185 to 0.0199 with an APARCH,
  from 0.0264 to 0.0277 with an EGARCH, and changes by 0.0004 or less with the GARCH and the GJR-GARCH.
  `fit` follows the likelihood because it defines the estimate, not because it forecasts better.
- **The peak that is easiest to miss is a slow one**, where `alpha` is almost 0 and `beta` almost 1. The
  variance then hardly reacts to the returns, and only drifts from its first value to its long-run level. It
  can be the most likely estimate when volatility rose or fell during the whole sample. Read `alpha`: near
  0, the model follows a trend, and a shock changes its forecasts very little.
- **What remains here comes from markets that hardly react or change slowly.** Of these 1,680 estimates, 13
  are too low, and 7 of them have a free power. None comes from the markets that react like stocks. These
  markets have no extreme day, which is [another difficulty](#one-extreme-day).
- **It takes more time**: about four times longer, and five to seven times for an APARCH. A larger
  `refit_every` makes fewer estimations.
- **Another computer can still give another estimate.** We estimated the five models on 105 samples each,
  with one, two and four threads and the instructions of three kinds of processor. One of the 525 forecasts
  of the next day changed by more than 1%. It changed by 14%, with a GARCH(1,1) on returns whose variance
  is constant.

### One extreme day

One loss far beyond the others makes the likelihood harder to climb. A GARCH(1,1) is a GJR-GARCH whose
`gamma` is 0, so the most likely GJR-GARCH is never less likely than the most likely GARCH(1,1). We put one extreme
loss in each of the 280 samples of the table above, on a random day. The estimate of the GJR-GARCH is then too low
when its log-likelihood is more than 1 below the one of the GARCH(1,1):

| Loss, in standard deviations | Too low | Largest gap | Too low, with `local_maximum` | No estimate |
| ---------------------------- | ------- | ----------- | ----------------------------- | ----------- |
| 10                           | 1       | 4.5         | 1                             | 0           |
| 15                           | 17      | 24.2        | 17                            | 0           |
| 20                           | 27      | 61.1        | 19                            | 2           |
| 30                           | 54      | 96.9        | 33                            | 11          |
| 50                           | 104     | 162.7       | 32                            | 19          |

Such days are rare, but they exist: a fall of 20% in a market that usually moves by 1% a day. So `searches`,
`agreeing` and `local_maximum` can all look good while the estimate is far from the best one. **When the sample has
a day beyond about ten standard deviations, estimate the simpler model too, and compare
`diagnostics.log_likelihood`.** If the richer model is below, its estimate is wrong. Keep the day all the same:
it happened, and dropping it would hide a risk.

`uv run experiments/volatility_forecasting/likelihood_peaks.py` prints the results of this section and of the
one before in about four minutes on four cores.

### Limits

Keep normal shocks for an EGARCH beyond one step. With Student t shocks its returns
[have no moments](https://www.eco.uc3m.es/temp/Harvey.pdf), so the variance to forecast is infinite.
The simulation still gives a number, only because it never draws the most extreme shocks.

An EGARCH reacts to the exponential of a shock. So its forecast after an extreme day can be absurdly high,
and nothing limits it. Look at the forecasts that follow the largest returns before you use them.

With every model, Student t shocks assume a tail. When the true one is different, the variance can be at
[the wrong level](regimes.md#limits). So compare both kinds of shocks with `walk_forward`.

`conditional_variance` of a GARCH fit uses parameters estimated on the whole sample, so it says
nothing about the quality of the forecasts. [Comparing models](comparison.md) does.

## Reusing a fit

`result.apply(returns)` reads other returns with the parameters already estimated, for example when a
new day is known. `result.rolling_forecast(horizon, dates)` gives the forecasts made at each of the
last `dates` dates, one per row, and each row only uses the returns up to its date. When the
forecasts are simulated, every date uses the same shocks, so two rows only differ by what was known.

The first 74 dates of a GARCH model are an exception. Its variance starts from a weighted mean of the first
75 squared returns, once their mean is removed, where each one weighs 6% less than the one before. So these
rows depend on a few later returns. `walk_forward` never uses them.

## Checks

The tests recompute historical volatility and EWMA from their definitions, replay the recursion of
each GARCH model independently, recover known GARCH and GJR-GARCH parameters from simulations, and
compare the simulated EGARCH and APARCH variances with numerical integrals and with the simulations of
`arch`. They also compare the HAR estimates with those of `arch`, and the boosted forecasts with a slow
calculation that builds every input one date at a time.
