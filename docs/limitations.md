# Scientific limits

VolatilityLab is alpha software. **Nobody outside the project has validated its results.** Its tests compare many
calculations with independent ones, which can show an error but never prove that there is none.

This page brings together the limits that can change a conclusion. Each page has the others.

## When `compare` can be wrong

`result.compare` asks three tests, and refuses to answer when it sees a reason to. Its criteria can show that an
inference is not reliable. **They never prove that it is.**

On invented markets where two usual models are equally good in the long run, this is the share of false gaps among the
answers of `compare`:

| Market | With 1,000 forecasts | With 4,000 forecasts |
| --- | --- | --- |
| The level of volatility changes every two years or so | 50.6% | 30.7% |
| One level | 21.9% | 13.2% |
| Two speeds, one fast and one slow | 8.9% | 4.2% |

With the worst pair of models, it is up to 75%. The tests are made to be wrong in 5% of cases.
[Statistical tests](accuracy-tests.md#usual-models) gives the method and every number. An answer is weak in these
situations:

- **The level of volatility changed a few times in the sample.** The better model depends on how many changes there were,
  and no test can say whether this number is usual.
- **One model stays above the other for months.** The sample then holds far fewer independent gaps than forecasts.
- **Both models share an error that lasts.** `compare` reads the ratio between the two forecasts, and a shared error is
  not in it. With a precise measure and an error that halves in 139 days, 48.7% of its answers are false gaps with 1,000
  forecasts, one day ahead. See [Errors that both models share](accuracy-tests.md#errors-that-both-models-share).
- **The measure is precise.** A realized variance has little noise, so gaps that last are visible, and the tests find
  more false ones.
- **Returns are extreme and one model is too low.** The usual test, `diebold_mariano`, then finds a false gap in 15% to
  26% of cases, and more forecasts do not help. `subsampling_test` holds better, but finds almost no gap with the
  squared error.
- **Several pairs, assets or horizons were tried.** Three tests for one pair do not correct for many pairs. Apply a
  correction such as Holm's, and give the number of comparisons.

What helps is more evidence and not another test: the same gap in other periods, on other assets, and with both
losses.

## What a better score does not say

- **It is not a profit.** There is no position, no cost and no price impact here.
- **It is not a cause.** A model can forecast better without describing how the market works.
- **It is about one period.** The best model of a decade can be the worst of the next one.
- **It depends on the proxy.** Nobody observes the variance, and [a biased proxy](comparison.md#the-proxy) can favour
  the worse model.
- **No gap found is not equality.** A cautious test misses real gaps: with one of three standard errors, the three tests
  together find it in 58% of cases.

## Estimation

- **A likelihood can have several peaks.** `fit` searches from several points and keeps the best estimate found. Nothing
  proves that it is the best one that exists. `diagnostics` tells apart
  [three facts](models.md#several-searches) that are easy to confuse.
- **One extreme loss can spoil an estimate while the diagnostics look good.** A GJR-GARCH can then end less likely than
  the GARCH(1,1) that it contains, which a complete search would never allow. When the sample has a day beyond about ten
  standard deviations, [compare the likelihoods of both](models.md#one-extreme-day).
- **More likely is not more accurate.** Better searches gave more likely parameters, not better forecasts on average.
- **The parameters are taken as exact.** The forecasts have no interval, and do not show how uncertain the parameters
  are. This matters most with 1,000 returns or fewer.
- **The distribution of the shocks is an assumption.** With Student t shocks and another true tail, the variance can be at
  [the wrong level](models.md#student-t-shocks) at every date.
- **An estimate can depend on the computer**, rarely with the default models, and more often with
  [`APARCHModel(free_power=True)`](models.md#the-power-of-an-aparch).

## Models

| Model | Main limit |
| --- | --- |
| EWMA, historical volatility | The forecast is the same at every horizon |
| GARCH | A loss and a gain of the same size have the same effect |
| EGARCH, APARCH | Simulated beyond one step. An EGARCH needs normal shocks there |
| HAR | As good as its measure, which leaves out the night when it comes from intraday prices |
| Boosted trees | Need several thousand returns, and can add nothing |
| Regimes | [Finds regimes](regimes.md#does-it-find-the-number-of-regimes) in markets that have none |
| Breaks | [Takes slow moves for breaks](breaks.md#does-it-see-breaks-that-do-not-exist), and misses small ones |

A regime or a break is a way to sum up the past. Neither proves that something happened on that day.

Every model here forecasts the variance of **one** asset. There is no covariance, no correlation, no interval around a
forecast and no full distribution.

## Data

- **Availability is assumed**, one hour after the close by default. The import cannot know when a source corrected an old
  value, so point-in-time data is only complete from your own first import.
- **Free sources leave out assets that disappeared.** A study on today's stocks has survivorship bias.
- **The study chooses its assets with hindsight**, and so do our benchmarks.
- **Some readers were only tried on invented files**, such as the one for [VOLARE](data.md#realized-measures).

## How this project was checked

- The formulas are compared with independent calculations, with simulations whose answer is known, and with the `arch`
  library.
- `walk_forward` makes some forecasts twice, to catch a model that reads the future. It cannot catch
  [every way to do so](custom-models.md#a-model-that-cheats).
- No econometrician outside the project has reviewed the code or the results yet.

A counter-example is the most useful contribution: [open an issue](https://github.com/aminecogno69/VolatilityLab/issues)
with the smallest one that you can find.
