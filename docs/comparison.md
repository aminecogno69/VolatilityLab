# Evaluating forecasts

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
print(result.compare("GARCH(1,1)", "EWMA(0.94)"))
print(result.confidence_set())
```

```text
1511 forecasts from 2018-12-21 to 2024-12-23, horizon 5
Proxy: squared return
Estimation: every 21 periods, on all past returns, at least 1000
Volatility errors: annualised with 252 periods

             qlike       mse mae_volatility rmse_volatility
GARCH(1,1) -8.3702 5.154e-09         0.0412          0.0530
EWMA(0.94) -8.3556 5.282e-09         0.0410          0.0533
GARCH(1,1) against EWMA(0.94): QLIKE difference -0.01458, t = -1.84, p = 0.072, 1511 forecasts
With 8 degrees: p = 0.025. From blocks of 116 periods: p = 0.041
Statistical inference is not reliable: only 2 of 3 tests find a gap at 5%.
90% confidence set, QLIKE, 1511 forecasts: GARCH(1,1)
```

`compare` asks three tests whether the gap between two models can be luck. Its answer is a gap, no gap, or
that statistical inference is not reliable, and it says why. [Statistical tests](accuracy-tests.md)
explains its criteria.

The report gives the dates, the horizon, the proxy and the estimation settings with the scores. Quote
them with any number you publish.

Making the forecasts is slow, and comparing them is fast. The same forecasts also serve other proxies,
shorter horizons and shorter periods:

```python
next_day = forecasts.evaluate(range_variance(data), horizon=1)
print(next_day.between("2020-01-01", "2020-12-31"))
```

```text
253 forecasts from 2020-01-02 to 2020-12-31, horizon 1
Proxy: squared overnight return plus Parkinson range
Estimation: every 21 periods, on all past returns, at least 1000
Volatility errors: annualised with 252 periods

             qlike       mse mae_volatility rmse_volatility
GARCH(1,1) -8.1400 1.647e-08         0.0627          0.0793
EWMA(0.94) -8.1286 1.675e-08         0.0634          0.0800
```

## Protocol

1. The first forecast is made after `train_size` returns, 1000 by default.
2. Parameters are estimated every `refit_every` periods, 21 by default, on every past return. With
   `expanding=False`, only the last `train_size` returns are used.
3. Between two estimations, the parameters stay the same and the models read each new return. They
   also stay the same when an estimation does not converge, and a warning says how often it happened.
4. Each forecast is the mean variance over the next `horizon` periods. It is dated by the last return
   it could use.

Between two estimations, the forecasts of the first and of the middle dates are made with and without
the later returns. A model that gives two different answers is refused, and so is a model that gives a
negative or missing variance. When the estimations of a model give warnings, only the first one is shown, with
the number of estimations that gave one.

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

A proxy that is always too low favours the models that are too low. `evaluate(proxy, rescale=True)`
gives it the level of the squared returns. Each forecast has its own factor: the mean squared return
divided by the mean of the proxy, over the last `train_size` returns known at that date, or over every
past return if `expanding`. A later price never changes the score of an earlier forecast.

```python
half = 0.5 * range_variance(data).rename("half of the daily range")
for rescale in (False, True):
    scored = forecasts.evaluate(half, horizon=1, rescale=rescale)
    print(f"{scored.forecasts['GARCH(1,1)'].mean() / scored.realized.mean():.2f}")
```

```text
2.13
1.03
```

This factor comes from squared returns, so it is noisy too. `HARModel` multiplies its forecasts by
almost the same one. The comparison then hides a part of its error on the level, and favours it a
little, mostly when returns are extreme. So look at squared returns first: they need no factor.

`rescaled(proxy, returns)` uses one factor for every date instead, as
[Hansen and Lunde (2005)](https://econpapers.repec.org/RePEc:jae:japmet:v:20:y:2005:i:7:p:873-889) do.
This factor also depends on the returns that come after a forecast, so it can favour a model when the
bias of the proxy changes over the years. Keep it for the description of a whole sample.

## The scores

`qlike` is `log(forecast) + proxy / forecast` and `mse` is the squared error on the variance. Lower is
better. With an unbiased proxy, however noisy, both still rank models correctly on average
([Patton, 2011](https://scholars.duke.edu/publication/792433)). `qlike` punishes a forecast that is
too low more than one that is too high. `mse` depends mostly on the most volatile periods.

`mae_volatility` and `rmse_volatility` are errors on annualised volatility. They are easy to read, but
a noisy proxy distorts them, so do not rank models with them.

## The tests

A small gap can be luck. `result.diebold_mariano(first, second)` tests whether two models have the
same expected loss. A negative difference favours the first one.

Overlapping horizons make the losses correlated: two forecasts of the next 21 days, made one day apart,
share 20 of these days. The variance of the mean gap must allow for it, and there are many ways to do
so. This test follows
[Lazarus, Lewis, Stock and Watson (2018)](https://scholar.harvard.edu/sites/scholar.harvard.edu/files/stock/files/lazarus_lewis_stock_watson_har_inference_recommendations_for_practice_jbes_2018.pdf):

- **Kernel:** equal-weighted cosines. The long-run variance of the gap is the mean square of its `B`
  slowest cosine waves, so it is never negative.
- **Bandwidth:** for `n` forecasts, `B` is the smaller of `0.4 * n ** (2 / 3)` and `n / (2 * horizon)`,
  rounded down. The first rule is theirs. The second one is ours: it only keeps waves of at least four
  horizons, because the overlap flattens the shorter ones.
- **Correction for small samples:** the p-value comes from a Student t distribution with `B` degrees of
  freedom, which allows for the noise of this variance. The correction of
  [Harvey, Leybourne and Newbold (1997)](https://econpapers.repec.org/RePEc:eee:intfor:v:13:y:1997:i:2:p:281-291)
  was made for another variance, so it is not used.

`degrees` gives `B`. With 2,000 forecasts, it is 63 for the next day and 47 for the next 21 days.

[`false_alarms.py`](https://github.com/aminecogno69/VolatilityLab/blob/main/experiments/volatility_forecasting/false_alarms.py)
invents markets where two forecasters are equally good, and counts how often a test at the 5% level
still finds a gap. The columns give the number of forecasts and the horizon:

| Shocks, forecasters                 | 365, 1 day | 365, 5 days | 365, 21 days | 2,000, 1 day | 2,000, 5 days | 2,000, 21 days |
| ----------------------------------- | ---------- | ----------- | ------------ | ------------ | ------------- | -------------- |
| Normal, errors of the same size     | 4.8%       | 4.7%        | 4.3%         | 5.3%         | 5.0%          | 5.1%           |
| Normal, one noisy, one 27% too low  | 5.1%       | 5.8%        | 7.0%         | 4.8%         | 5.2%          | 6.0%           |
| Extreme, errors of the same size    | 4.2%       | 4.2%        | 4.7%         | 3.4%         | 4.0%          | 3.4%           |
| Extreme, one noisy, one 27% too low | 14.9%      | 18.9%       | 26.6%        | 14.3%        | 17.0%         | 24.9%          |

With normal shocks, the test stays close to 5% here. In the first line, a more common choice, the
Bartlett kernel with `horizon - 1` lags and a normal distribution, finds a gap in 7% to 12% of cases.
But the test has two weak points. [Statistical tests](accuracy-tests.md) compares it with six others, and
gives a rule for the gaps that matter. `result.compare(first, second)` applies this rule.

**Extreme returns.** The test needs losses with a finite variance. Here, the extreme shocks follow a
Student t distribution with 3.2 degrees of freedom, close to the daily returns of bitcoin, and squared
returns then have no finite variance. When one model is noisy and the other one is too low, the test
finds a gap far too often, and more forecasts do not help. So with such returns, a p-value just below
5% is weak evidence. A correction for many comparisons does not solve this: in the last line, the
p-value is even below 5% / 30 in 2% to 10% of cases, instead of 0.2%.
[Frederiksen, Matsui and Pedersen (2026)](https://arxiv.org/abs/2605.16866) explain why, and propose a
test that compares the whole sample with each of its short blocks. The script has it as `subsampling`.
In the last line, it finds a gap in 3% to 4% of cases for the next day, but in more than 25% for the next
21 days: its blocks must be much longer than the horizon. `result.subsampling_test(first, second)` changes
it for this reason, and finds a gap there in 4% to 9% of cases.

**Errors that last.** In this table, the error of a forecaster halves in 7 days. When it lasts longer,
the gaps between the losses last longer too, and the sample holds fewer independent ones than the test
believes. With normal shocks and errors of the same size:

| The errors halve in | 365, 1 day | 365, 5 days | 365, 21 days | 2,000, 1 day | 2,000, 5 days | 2,000, 21 days |
| ------------------- | ---------- | ----------- | ------------ | ------------ | ------------- | -------------- |
| 7 days              | 4.8%       | 4.7%        | 4.3%         | 5.3%         | 5.0%          | 5.1%           |
| 23 days             | 7.4%       | 6.2%        | 4.8%         | 7.4%         | 6.3%          | 5.3%           |
| 69 days             | 14.9%      | 13.4%       | 7.6%         | 15.5%        | 13.2%         | 8.8%           |

So when the forecasts of two models stay apart for months, a p-value just below 5% is weak evidence
too. The autocorrelation of the logarithm of their ratio shows how long they do. With a precise measure,
such as a realized variance, less noise hides these gaps, and the test is wrong much more often.
`degrees=8` corrects a part of it, in `diebold_mariano` and in `confidence_set`, but not when the gaps last
for a large part of the sample.

`result.confidence_set()` compares all the models at once. It is the model confidence set of
[Hansen, Lunde and Nason (2011)](https://reinhardhansen.github.io/papers/2011HansenLundeNason-MCS-Econometrica.pdf):
while the largest gap is too large to be luck, the worse model leaves. The set that remains contains
the best model with a probability of 90%. A large set means that the data cannot separate the models.
Models that make the same forecasts have a p-value of 1 against each other, and they stay or leave
together.

The original method uses a bootstrap, which excludes good models too often when horizons overlap. This
one uses the same variance as the Diebold-Mariano test. With three pairs such as those above, so six
forecasters that are equally good, the script counts how often it excludes at least one of them. The
aim is 10%:

| Shocks, forecasters                 | 365, 1 day | 365, 5 days | 365, 21 days | 2,000, 1 day | 2,000, 5 days | 2,000, 21 days |
| ----------------------------------- | ---------- | ----------- | ------------ | ------------ | ------------- | -------------- |
| Normal, errors of the same size     | 9.6%       | 9.1%        | 8.4%         | 8.8%         | 10.4%         | 8.6%           |
| Normal, one noisy, one 27% too low  | 9.7%       | 10.5%       | 11.6%        | 11.9%        | 13.2%         | 13.7%          |
| Extreme, errors of the same size    | 8.8%       | 12.1%       | 9.8%         | 8.0%         | 8.2%          | 7.3%           |
| Extreme, one noisy, one 27% too low | 27.5%      | 31.5%       | 34.8%        | 26.0%        | 31.7%         | 38.5%          |

## Limits

- **Models that contain each other.** GARCH is a special case of GJR-GARCH, and the usual tests are
  [too cautious](https://fraser.stlouisfed.org/docs/publications/frbsl_wp/2011-025.pdf) for such a
  pair. With `expanding=False`, the estimation sample keeps the same size and the tests compare the
  models as they are used, estimation errors included
  ([Giacomini and White, 2006](https://econometricsociety.org/publications/econometrica/2006/11/01/tests-conditional-predictive-ability)).
- **Many comparisons.** Among twenty pairs without any real gap, one is expected below 5%. The
  confidence set allows for the number of its models, so it can keep a model that is significantly
  worse than another one. It does not allow for several assets or horizons.
- **Other periods.** Every test describes the period studied. A gap that holds in one period can disappear
  or change its sign in another one.
- **Revised prices.** The returns come from the latest version of each bar. If a source corrected a
  price later, the models see the corrected one.
- **Speed.** Most of the time goes to the estimations, and to the simulations of EGARCH and APARCH
  beyond one step. A larger `refit_every` makes fewer estimations.
- A better forecast is not a profit. Nothing here includes costs or positions.

## The GARCH benchmark

The [GARCH benchmark](garch-benchmark.md) follows this protocol with six models, on the stocks of four
regions, the euro and the yen. To run
[its script](https://github.com/aminecogno69/VolatilityLab/blob/main/experiments/volatility_forecasting/garch_benchmark.py)
from a clone of the repository:

```bash
uv run experiments/volatility_forecasting/garch_benchmark.py
```

It writes a report with its limits and a table of every score, and keeps the files that it downloads.
They come from the
[library of Kenneth R. French](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
and the [European Central Bank](https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html).
You can publish statistics about them if you name the source. They have no high and no low, so squared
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
