# FAQ

## Choosing a model

### Which model should I start with?

GARCH(1,1). It is hard to beat, quick to estimate and well understood, so it is the reference of every comparison here.
Then add GJR-GARCH for stocks, where losses often raise volatility more than gains, and `HARModel` if you have a daily
high and low or intraday prices. Compare them on your own returns with
[`walk_forward`](quickstart.md#4-compare-models-out-of-sample).

### How many returns do I need?

At least 1,000 to estimate a GARCH with some confidence, which is four years of an exchange, and at least 1,000 more
forecasts before `compare` accepts to answer. Boosted trees [need several thousand](machine-learning.md#how-many-returns-it-needs).

### Should I use every past return, or a window?

`expanding=True`, the default, uses every past return. It gives more precise parameters if the market stays the same.
`expanding=False` keeps the last `train_size` returns, forgets old periods, and suits the tests better when one model
[contains another](comparison.md#limits). Run both: a conclusion that needs one of them is fragile.

### Can I use returns in percent, or hourly returns?

- **Percent:** no. Divide them by 100. A `ModelWarning` tells you when returns look like percentages or prices.
- **Other periods:** yes. Every number is then per period, and `annualized_vol` needs the number of periods in a year.
  The models know nothing about the time of day, whose volatility follows a pattern.

## Reading the results

### `compare` says that inference is not reliable. What now?

Read `answer.reasons`. If there are too few forecasts, use a longer history. If the gap lasts too long or if the tests
disagree, more forecasts of the same asset may not be enough: look at other assets and other periods. Do not keep only the
test that finds a gap. "These data cannot tell" is a result, and you can publish it.

### The p-value is 0.03, and `compare` still refuses. Why?

`compare` asks for three tests, because each one is wrong in some situation. [Statistical tests](accuracy-tests.md) shows
where. A p-value just below 5% is weak evidence with volatility.

### QLIKE is negative. Is it a bug?

No. It contains the logarithm of a small variance. Only the gap between two models means something.

### QLIKE and MSE do not agree. Which one is right?

Both. MSE depends mostly on a few very volatile days, and QLIKE on every day. Publish the two.

### GARCH(1,1) wins on the sample. Is this a result?

No. The sample was simulated from a GARCH(1,1). It shows how the library works.

### Can I trade on these forecasts?

Nothing here says so. There is no cost, no position and no backtest yet, and a better forecast is not a profit. This is not
investment advice.

## Errors and warnings

### `ConvergenceError`

No search gave a usable estimate. It happens on short or very calm samples, or when many returns are the same. Use more
returns, or a simpler model. In `walk_forward`, the model keeps its previous parameters, and a warning counts how often.

### `ModelWarning`

The model gives an answer that needs attention, and the message says why. Two are frequent:

- **A persistence of 1 or more:** there is no long-run variance to go back to, so long forecasts grow or stay high.
- **The last search did not confirm the estimate:** the likelihood can have several peaks, and a better one may exist. See [Several searches](models.md#several-searches).

### `DataQualityWarning`

The prices look wrong somewhere. Print `data.quality`, and look up the code in [Quality](data.md#quality). Nothing was
corrected.

### `AssumptionWarning`

You did not say something that the library needed, so it assumed it. The message names the argument to pass, and
`data.provenance.assumptions` keeps the list.

### `TimestampError`

A date is missing, has no time zone, or falls outside a plausible range. The usual cause is a wrong `timestamp_unit`:
milliseconds read as seconds, for example.

### "A rolling forecast uses returns that were not known yet"

Your own model gives another answer when the later returns are removed. See
[A model that cheats](custom-models.md#a-model-that-cheats).

### It is slow. What can I do?

Most of the time goes to the estimations. A larger `refit_every` makes fewer of them. EGARCH and APARCH also simulate their
forecasts beyond one step. Make the forecasts once with the longest horizon, then
[evaluate them several times](comparison.md): this part is fast. The estimations of GARCH models take turns when a program
has several threads, so use several processes to go faster.

## Data

### Is there any market data in the package?

No, only a synthetic sample. Bring your own files, or use the [benchmark scripts](benchmarks.md), which download from open
sources.

### May I publish results based on Yahoo Finance prices?

Read [its terms](data.md#yahoo-finance) first: they restrict it. Our published benchmarks do not use them.

### Should the prices be adjusted for splits and dividends?

No. Give the prices as traded, with splits and dividends in their own columns. An adjusted price changes each time that a new
dividend is paid, so it is not what was known at the time. See [Splits and dividends](data.md#splits-and-dividends).

## Project

### Is it ready for production?

No. It is alpha software for research. The API can change between minor versions until 1.0, and nobody outside the project has
validated the results.

### Why not use `arch` directly?

You can: VolatilityLab uses [arch](https://github.com/bashtage/arch) to estimate its GARCH models, and it is an excellent
library. VolatilityLab adds what comes around the estimation: dates of availability, the same protocol for every kind of model,
several searches, and tests that can say that they do not know.

### How do I cite it?

See [Citation](references.md#cite-volatilitylab). Name the version, because the forecasts can change from one to the next.

### How do I report a problem?

[Open an issue](https://github.com/aminecogno69/VolatilityLab/issues) with the version, the smallest example that shows it, and
invented data if yours cannot be shared. For a vulnerability, follow
[SECURITY.md](https://github.com/aminecogno69/VolatilityLab/blob/main/SECURITY.md).
