# Statistical tests: which one to trust

`diebold_mariano` tells whether the gap between two models can be luck. Like every such test, it makes
assumptions, and volatility breaks some of them. This page measures how often it is wrong on invented
markets, compares it with other tests, and says what to do.

## In short

No test is right in every situation. When a gap matters, ask three of them at once:

```python
from volatilitylab.forecasting import walk_forward
from volatilitylab.market_data import load_sample
from volatilitylab.volatility import EWMA, GARCHModel, HistoricalVolatility

models = [GARCHModel(), EWMA(), HistoricalVolatility()]
result = walk_forward(models, load_sample().returns, refit_every=63).evaluate()
print(result.compare("GARCH(1,1)", "EWMA(0.94)"))
answer = result.compare("GARCH(1,1)", "HistoricalVolatility(21)")
print(answer)
```

```text
GARCH(1,1) against EWMA(0.94): QLIKE difference -0.01129, t = -1.82, p = 0.074, 1515 forecasts
With 8 degrees: p = 0.027. From blocks of 116 periods: p = 0.049
Statistical inference is not reliable: only 2 of 3 tests find a gap at 5%.
GARCH(1,1) against HistoricalVolatility(21): QLIKE difference -0.02978, t = -3.15, p = 0.003, 1515 forecasts
With 8 degrees: p = 0.017. From blocks of 116 periods: p = 0.001
GARCH(1,1) has the lower loss over this period.
```

`answer.answer` is `"gap"`, `"no gap"` or `"not reliable"`, and `answer.reasons` says why. **Statistical
inference is not reliable when:**

1. there are fewer than 1,000 forecasts;
2. the gap between the two forecasts lasts too long: the autocorrelation of the logarithm of their ratio, at
   a lag of one twentieth of the dates, is above 0.2;
3. one of the three tests finds a gap at 5% and another one does not.

**These criteria can show that an inference is not reliable. They never prove that it is.** A gap describes
the period studied. Take invented markets whose volatility gets a new level every two years, and usual models
that are equally good in the long run. When `compare` gives an answer there, it is a false gap in 31% to 51%
of cases, and in up to 75% for the worst pair. Nothing in the sample can show it, because the sample holds too
few of these changes. Errors that last also escape the second criterion when
[both models share them](#errors-that-both-models-share). So before you say that a model is better in general, look for the same gap in other
periods and on other assets.

This caution has a cost. With a real gap of three standard errors, the usual test finds it in 85% of cases,
and the three together in 58%.

## What can go wrong

- **Extreme returns.** QLIKE divides the measured variance by the forecast. A model that is too low pays a
  huge loss on a few extreme days, and gains a little on all the others. If the sample has too few of
  these days, the low model looks better than it is. The daily squared returns of bitcoin have no finite
  variance, so more forecasts do not help, and no better estimate of the variance does either.
- **Gaps that last.** When a model is too high for months, its losses are too high for months too. The
  sample then holds fewer independent gaps than its number of forecasts.
- **A precise measure.** The noise of a squared return hides the gaps that last. A realized variance has
  much less noise, so they appear, and the usual test is wrong much more often. The measure is better, but
  the test becomes harder.
- **Rare events.** A model can be a little better on most days and much worse after a rare change. A sample
  with too few of these changes prefers it.

There is no perfect answer. Without any assumption on the tails, no test of a mean has both the right
level and a real chance to find a gap: this is the result of Bahadur and Savage (1956), explained by
[Bertanha and Moreira (2020)](https://arxiv.org/abs/1612.02024). When the gaps last almost as long as the
sample, the usual corrections fail as well
([Müller, 2014](https://collaborate.princeton.edu/en/publications/hac-corrections-for-strongly-autocorrelated-time-series/)).

## The tests

| Name            | What it does                                                                               |
| --------------- | ------------------------------------------------------------------------------------------ |
| Cosines         | `diebold_mariano`, described in [Evaluating forecasts](comparison.md#the-tests)            |
| 8 cosines       | `diebold_mariano(..., degrees=8)`: only the eight slowest waves measure the noise            |
| Subsampling     | `subsampling_test`: the whole sample against each of its blocks, without any variance       |
| Bartlett        | the usual kernel, `1.3 * n ** 0.5` lags, critical value of Kiefer and Vogelsang (2005)       |
| 8 groups        | a Student t test on the means of eight long groups                                          |
| Self-normalized | the partial sums measure the noise, so there is no bandwidth to choose                       |
| Bootstrap       | the t statistic of the block means, on 399 samples drawn by blocks                          |

The groups are those of
[Ibragimov and Müller (2010)](https://collaborate.princeton.edu/en/publications/t-statistic-based-correlation-and-heterogeneity-robust-inference/),
and the self-normalized statistic is the one of
[Lobato (2001)](https://ideas.repec.org/r/bes/jnlasa/v96y2001mseptemberp1066-1076.html), which
[Shao (2010)](https://econpapers.repec.org/RePEc:bla:jorssb:v:72:y:2010:i:3:p:343-366) extends.

`subsampling_test` is the test of
[Frederiksen, Matsui and Pedersen (2026)](https://arxiv.org/abs/2605.16866), with two changes of ours:

- **One loss per day.** Each forecast shares its loss between the days that it covers. With QLIKE and the
  squared error, the sum of the gaps stays exactly the same, but the overlap of the horizons disappears.
  [Britten-Jones, Neuberger and Nolte (2011)](https://doi.org/10.1111/j.1468-5957.2011.02244.x) do the same with
  regressions. Without this change, the test finds a false gap in more than 25% of cases for 21 days, with
  extreme returns and a model that is too low.
- **Longer blocks.** They have `3 * n ** 0.5` days instead of half of that, for the reasons given
  [below](#the-length-of-the-blocks).

It needs at least 225 periods, and at least the square of the horizon. For 21 days, this is 441 periods, so 421
forecasts. With fewer of them, `subsampling_test` and `compare` raise a `ModelError`.

## False gaps

[`accuracy_tests.py`](https://github.com/aminecogno69/VolatilityLab/blob/main/experiments/volatility_forecasting/accuracy_tests.py)
invents 4,000 markets per situation, where two forecasters have the same expected loss, and counts how
often each test finds a gap. The aim is 5%. "All three" are the first three tests, when they agree. The
variance follows a GARCH(1,1), the errors of the forecasters halve in 7 days, and the measure is the
squared return, unless the table says otherwise. A model "too low" is 27% too low, and the other one is
noisy. Extreme returns follow a Student t distribution with 3.2 degrees of freedom. A precise measure uses
78 returns a day, and an extreme day is extreme for all of them.

With 2,000 forecasts of the next day:

| Situation                                           | Cosines | 8 cosines | Subsampling | Bartlett | 8 groups | Self-normalized | Bootstrap | All three |
| --------------------------------------------------- | ------- | --------- | ----------- | -------- | -------- | --------------- | --------- | --------- |
| Ordinary                                            | 5.3%    | 5.0%      | 3.0%        | 5.2%     | 4.6%     | 5.5%            | 6.2%      | 1.8%      |
| One model too low                                   | 4.9%    | 5.0%      | 3.5%        | 5.1%     | 4.8%     | 5.3%            | 5.1%      | 1.9%      |
| Extreme returns                                     | 3.5%    | 3.0%      | 1.2%        | 3.2%     | 3.7%     | 3.8%            | 8.6%      | 0.4%      |
| Extreme returns, one model too low                  | 14.8%   | 12.3%     | 2.9%        | 14.3%    | 12.0%    | 11.1%           | 12.7%     | 1.0%      |
| Errors halve in 69 days                             | 15.1%   | 4.7%      | 4.5%        | 11.6%    | 5.0%     | 5.0%            | 18.6%     | 1.4%      |
| Errors halve in 23 days, precise measure            | 11.7%   | 4.5%      | 12.0%       | 9.0%     | 5.2%     | 5.4%            | 17.2%     | 3.4%      |
| Errors halve in 69 days, precise measure            | 28.1%   | 4.8%      | 22.8%       | 18.8%    | 5.6%     | 5.3%            | 32.0%     | 4.7%      |
| Squared error, one model too low                    | 7.4%    | 8.9%      | 3.2%        | 7.5%     | 8.2%     | 7.7%            | 16.3%     | 1.2%      |
| One model too low, 69 days, precise measure         | 35.2%   | 9.4%      | 27.8%       | 26.3%    | 9.8%     | 8.8%            | 36.1%     | 9.2%      |
| Extreme returns, one model too low, precise measure | 13.4%   | 12.1%     | 2.9%        | 13.5%    | 11.2%    | 10.4%           | 12.3%     | 1.0%      |

With 2,000 forecasts of the next 21 days:

| Situation                                           | Cosines | 8 cosines | Subsampling | Bartlett | 8 groups | Self-normalized | Bootstrap | All three |
| --------------------------------------------------- | ------- | --------- | ----------- | -------- | -------- | --------------- | --------- | --------- |
| Ordinary                                            | 5.1%    | 4.3%      | 3.6%        | 5.4%     | 4.3%     | 4.5%            | 8.6%      | 1.6%      |
| One model too low                                   | 6.7%    | 6.3%      | 4.7%        | 7.5%     | 6.1%     | 6.7%            | 8.8%      | 1.6%      |
| Extreme returns                                     | 3.4%    | 3.1%      | 0.4%        | 4.0%     | 3.2%     | 3.5%            | 11.1%     | 0.1%      |
| Extreme returns, one model too low                  | 25.7%   | 22.1%     | 4.2%        | 26.2%    | 22.1%    | 19.5%           | 21.6%     | 2.5%      |
| Errors halve in 69 days                             | 8.7%    | 4.2%      | 3.5%        | 8.9%     | 4.5%     | 4.7%            | 14.2%     | 1.1%      |
| Errors halve in 23 days, precise measure            | 6.9%    | 5.0%      | 8.2%        | 7.3%     | 4.8%     | 5.0%            | 11.0%     | 3.5%      |
| Errors halve in 69 days, precise measure            | 15.4%   | 4.9%      | 14.1%       | 14.5%    | 5.5%     | 5.3%            | 21.1%     | 3.8%      |
| Squared error, one model too low                    | 10.6%   | 12.2%     | 4.9%        | 11.5%    | 12.5%    | 10.9%           | 19.4%     | 2.1%      |
| One model too low, 69 days, precise measure         | 15.7%   | 6.4%      | 16.9%       | 15.1%    | 6.7%     | 6.8%            | 20.4%     | 5.5%      |
| Extreme returns, one model too low, precise measure | 24.9%   | 21.8%     | 4.4%        | 25.8%    | 20.9%    | 19.9%           | 21.7%     | 3.5%      |

- No test stays close to 5% on every line. All of them but subsampling fail with extreme returns and a
  model that is too low, and subsampling fails with a precise measure and errors that last.
- `degrees=8` corrects most of the second problem. The self-normalized test does as well, but finds fewer
  real gaps.
- Except with extreme returns and a model that is too low, the bootstrap finds more false gaps than the
  usual test.

When the three tests must agree, by number of forecasts and horizon:

| Situation                                           | 500, 1 day | 1,000, 1 day | 2,000, 1 day | 4,000, 1 day | 500, 21 days | 1,000, 21 days | 2,000, 21 days | 4,000, 21 days |
| --------------------------------------------------- | ---------- | ------------ | ------------ | ------------ | ------------ | -------------- | -------------- | -------------- |
| Ordinary                                            | 1.2%       | 1.3%         | 1.8%         | 1.9%         | 1.5%         | 1.5%           | 1.6%           | 1.8%           |
| One model too low                                   | 1.9%       | 1.4%         | 1.9%         | 2.0%         | 2.1%         | 1.8%           | 1.6%           | 1.3%           |
| Extreme returns                                     | 0.2%       | 0.3%         | 0.4%         | 0.5%         | 0.2%         | 0.2%           | 0.1%           | 0.2%           |
| Extreme returns, one model too low                  | 1.7%       | 1.1%         | 1.0%         | 0.7%         | 6.6%         | 4.7%           | 2.5%           | 1.8%           |
| Errors halve in 69 days                             | 2.8%       | 2.2%         | 1.4%         | 1.6%         | 2.2%         | 1.2%           | 1.1%           | 1.2%           |
| Errors halve in 23 days, precise measure            | 5.0%       | 4.2%         | 3.4%         | 3.5%         | 3.4%         | 3.1%           | 3.5%           | 3.2%           |
| Errors halve in 69 days, precise measure            | 12.4%      | 5.9%         | 4.7%         | 4.2%         | 7.5%         | 5.0%           | 3.8%           | 3.3%           |
| Squared error, one model too low                    | 1.3%       | 0.9%         | 1.2%         | 1.1%         | 2.1%         | 2.2%           | 2.1%           | 1.7%           |
| One model too low, 69 days, precise measure         | 22.5%      | 12.9%        | 9.2%         | 6.2%         | 9.1%         | 6.6%           | 5.5%           | 4.2%           |
| Extreme returns, one model too low, precise measure | 1.8%       | 1.5%         | 1.0%         | 0.9%         | 7.6%         | 5.7%           | 3.5%           | 2.4%           |

Extreme returns do not fool the three tests together, except a little with 500 forecasts of 21 days. Errors
that last do.

## Gaps that last

[`lasting_gaps.py`](https://github.com/aminecogno69/VolatilityLab/blob/main/experiments/volatility_forecasting/lasting_gaps.py)
looks for the limit of the three tests. The measure is precise, one model is too low, and the errors halve in
a week to a year. The variance of each day can also contain a surprise that no forecast knows. "Normal" has none, the logarithm
of a moderate one has a standard deviation of 0.5, and an extreme one gives the extreme returns above. This is
how often the three tests agree on a gap that does not exist, over 2,000 markets:

| Surprises, errors halve in | 500, 1 day | 1,000, 1 day | 2,000, 1 day | 4,000, 1 day | 500, 21 days | 1,000, 21 days | 2,000, 21 days | 4,000, 21 days |
| -------------------------- | ---------- | ------------ | ------------ | ------------ | ------------ | -------------- | -------------- | -------------- |
| Normal, 7 days             | 4.0%       | 3.5%         | 2.5%         | 3.0%         | 4.1%         | 3.3%           | 3.1%           | 2.4%           |
| Normal, 23 days            | 9.6%       | 6.7%         | 5.0%         | 4.0%         | 3.8%         | 3.1%           | 3.0%           | 3.6%           |
| Normal, 69 days            | 21.8%      | 13.2%        | 8.3%         | 6.5%         | 8.4%         | 6.6%           | 4.9%           | 4.3%           |
| Normal, 139 days           | 36.5%      | 24.6%        | 13.2%        | 10.4%        | 14.0%        | 11.3%          | 7.8%           | 6.8%           |
| Normal, 231 days           | 46.5%      | 32.6%        | 20.9%        | 11.3%        | 22.2%        | 18.6%          | 13.9%          | 9.2%           |
| Moderate, 7 days           | 2.8%       | 2.6%         | 2.2%         | 2.9%         | 3.6%         | 3.1%           | 2.1%           | 2.1%           |
| Moderate, 23 days          | 5.1%       | 3.2%         | 3.2%         | 3.2%         | 3.9%         | 3.0%           | 2.7%           | 2.9%           |
| Moderate, 69 days          | 15.7%      | 9.8%         | 7.7%         | 5.1%         | 4.6%         | 3.8%           | 3.8%           | 3.1%           |
| Moderate, 139 days         | 26.2%      | 17.9%        | 11.9%        | 8.1%         | 10.3%        | 8.1%           | 5.5%           | 5.1%           |
| Moderate, 231 days         | 34.4%      | 26.9%        | 16.6%        | 12.0%        | 13.8%        | 11.6%          | 10.2%          | 7.5%           |
| Extreme, 7 days            | 2.1%       | 1.8%         | 1.3%         | 0.9%         | 6.7%         | 4.8%           | 3.6%           | 2.2%           |
| Extreme, 23 days           | 1.1%       | 1.1%         | 1.5%         | 0.9%         | 4.8%         | 4.0%           | 2.7%           | 2.1%           |
| Extreme, 69 days           | 1.7%       | 1.4%         | 0.8%         | 1.4%         | 4.4%         | 3.6%           | 2.1%           | 1.7%           |
| Extreme, 139 days          | 3.1%       | 1.9%         | 1.5%         | 1.9%         | 4.3%         | 3.1%           | 2.4%           | 1.2%           |
| Extreme, 231 days          | 3.5%       | 3.6%         | 2.7%         | 2.1%         | 4.0%         | 3.2%           | 2.1%           | 1.7%           |

When the errors of the models last for months, the three tests are wrong together. More forecasts help, but
slowly: to come back close to 5%, the sample must hold about sixty times the time that the errors need to
halve. Large surprises hide the problem, as the noise of squared returns does.

The second criterion sees it in the forecasts themselves, and refuses to conclude. With 1,000 forecasts, the
criteria refuse 33% to 36% of the cases where errors halve in 23 days, and 90% at 69 days. With 4,000 forecasts,
they refuse at most 1% and 19%.

An answer is still weak when they let such a case pass. This is the share of false gaps among the markets where
`compare` gives an answer, with a dash when it answers for fewer than 2% of them:

| Surprises, errors halve in | 1,000, 1 day | 2,000, 1 day | 4,000, 1 day | 1,000, 21 days | 2,000, 21 days | 4,000, 21 days |
| -------------------------- | ------------ | ------------ | ------------ | -------------- | -------------- | -------------- |
| Normal, 7 days             | 3.9%         | 2.7%         | 3.2%         | 3.6%           | 3.3%           | 2.5%           |
| Normal, 23 days            | 9.4%         | 5.8%         | 4.4%         | 3.4%           | 3.4%           | 3.9%           |
| Normal, 69 days            | 47.3%        | 18.3%        | 9.3%         | 18.7%          | 7.0%           | 5.4%           |
| Normal, 139 days           | 75.8%        | 50.0%        | 25.8%        | 34.1%          | 24.6%          | 14.5%          |
| Normal, 231 days           | -            | 75.0%        | 43.0%        | -              | 38.8%          | 26.9%          |
| Moderate, 7 days           | 2.8%         | 2.3%         | 3.1%         | 3.4%           | 2.3%           | 2.3%           |
| Moderate, 23 days          | 4.5%         | 3.6%         | 3.6%         | 3.5%           | 2.8%           | 3.1%           |
| Moderate, 69 days          | 29.0%        | 17.6%        | 6.8%         | 8.1%           | 4.9%           | 3.6%           |
| Moderate, 139 days         | 55.1%        | 48.5%        | 20.2%        | 22.2%          | 20.1%          | 7.6%           |
| Moderate, 231 days         | -            | 67.2%        | 44.8%        | -              | 36.1%          | 21.9%          |
| Extreme, 7 days            | 2.2%         | 1.5%         | 1.1%         | 6.1%           | 4.7%           | 2.9%           |
| Extreme, 23 days           | 1.3%         | 1.8%         | 1.1%         | 5.0%           | 3.5%           | 2.8%           |
| Extreme, 69 days           | 2.9%         | 0.6%         | 1.4%         | 3.2%           | 1.8%           | 2.0%           |
| Extreme, 139 days          | 3.1%         | 1.2%         | 1.3%         | 5.9%           | 1.3%           | 1.3%           |
| Extreme, 231 days          | -            | 8.1%         | 2.4%         | 2.4%           | 0.0%           | 3.4%           |

Counted over all the markets, the false gaps are at most 6.6%, but only because there are few answers. With errors
that last for months, do not trust an answer from one sample, even a long one.

### Errors that both models share

The second criterion looks at the ratio between the two forecasts. **An error that both models share is not in
this ratio, so the criterion cannot see it.** Two GARCH models, for example, are both too low for months after
the level of volatility has moved. During that time, the higher of the two looks better, even if it is worse the
rest of the time.

The same script gives the two forecasters one common error, whose logarithm has a standard deviation of 0.35. One
is about 25% lower than the other, and both have the same expected loss. The criteria refuse at most 1.2% of the
cases as soon as there are 1,000 forecasts, whatever the time that the common error lasts. This is the share of
false gaps among the markets where `compare` gives an answer:

| Measure, shared error halves in | 1,000, 1 day | 2,000, 1 day | 4,000, 1 day | 1,000, 21 days | 2,000, 21 days | 4,000, 21 days |
| ------------------------------- | ------------ | ------------ | ------------ | -------------- | -------------- | -------------- |
| Precise, 7 days                 | 4.5%         | 3.2%         | 2.9%         | 4.5%           | 2.9%           | 2.4%           |
| Precise, 23 days                | 8.9%         | 6.8%         | 5.2%         | 8.9%           | 5.4%           | 4.9%           |
| Precise, 69 days                | 26.9%        | 16.9%        | 10.9%        | 22.3%          | 14.4%          | 8.2%           |
| Precise, 139 days               | 48.7%        | 31.8%        | 19.4%        | 39.3%          | 24.0%          | 15.5%          |
| Precise, 231 days               | 61.4%        | 47.0%        | 31.9%        | 50.1%          | 37.2%          | 27.4%          |
| Squared return, 7 days          | 1.9%         | 1.3%         | 1.2%         | 1.8%           | 1.6%           | 1.6%           |
| Squared return, 23 days         | 2.7%         | 2.5%         | 1.5%         | 3.2%           | 1.9%           | 2.2%           |
| Squared return, 69 days         | 13.7%        | 8.0%         | 5.6%         | 8.1%           | 5.5%           | 3.3%           |
| Squared return, 139 days        | 28.7%        | 21.9%        | 10.0%        | 17.4%          | 12.4%          | 8.5%           |
| Squared return, 231 days        | 40.5%        | 33.2%        | 25.6%        | 29.4%          | 24.7%          | 19.4%          |

`compare` answers often here, for 52% to 93% of the markets, so many false gaps get through. We did not add a
criterion against it. The common error is not known, and the noise of the measure hides its trace in the losses.
The remedy is the same as above: look for the same gap in other periods and on other assets.

### Usual models

Real models do not disagree on one time scale. The same script compares a GARCH(1,1) with EWMA(0.94),
EWMA(0.97), the means of the last 63 and 250 days, and a HAR model that reads the precise measure. The
better model of each pair is made worse, on 1,000 markets together, until both have the same expected loss: it
becomes too low, too high, or closer to the usual level of the market. The horizons are 1 and 21 days, and the
surprises are moderate. Each line covers 21 to 23 pairs, and the worst one is the pair with the most false gaps.
The first columns count the markets where the three tests agree on a false gap. The last ones give the share of
false gaps among the markets where `compare` gives an answer, for all the pairs together and for the worst one:

| Market, forecasts           | Three tests, mean | Three tests, worst | Answered | Among the answers, all  | Among the answers, worst |
| --------------------------- | ----------------- | ------------------ | -------- | ----------------------- | ------------------------ |
| One level, 1,000            | 11.7%             | 26.7%              | 37.2%    | 21.9%                   | 51.3%                    |
| One level, 2,000            | 12.0%             | 28.0%              | 58.0%    | 18.2%                   | 37.4%                    |
| One level, 4,000            | 10.2%             | 22.8%              | 75.8%    | 13.2%                   | 30.1%                    |
| Two speeds, 1,000           | 5.4%              | 8.1%               | 37.9%    | 8.9%                    | 36.7%                    |
| Two speeds, 2,000           | 3.9%              | 7.2%               | 46.1%    | 6.3%                    | 24.7%                    |
| Two speeds, 4,000           | 3.3%              | 6.7%               | 69.9%    | 4.2%                    | 13.7%                    |
| A level that changes, 1,000 | 21.1%             | 45.0%              | 26.4%    | 50.6%                   | 74.8%                    |
| A level that changes, 2,000 | 19.5%             | 37.8%              | 35.5%    | 44.5%                   | 74.1%                    |
| A level that changes, 4,000 | 15.8%             | 27.0%              | 48.3%    | 30.7%                   | 57.2%                    |

- With two speeds, the answers are close to what the tests promise when there are many forecasts. With one level, 13% to
  22% of the answers are false gaps.
- When the level changes every two years or so, a third to a half of the answers are false gaps. GARCH, for example, is
  worse than HAR after a change of level, and better the rest of the time. So the answer depends on the number
  of changes in the sample, and nothing in the forecasts says whether this number is usual. **No criterion
  can see what the sample does not hold.**
- Over all the markets where the level changes, 13% to 16% end with a false gap. The share among the answers is
  higher because `compare` only answers for a quarter to a half of them.
- These pairs have no gap at all in the long run. With a real gap, more answers are right, so these numbers do not say
  how often a gap found on real prices is false.

We tried other criteria, such as the autocorrelation of the gaps between the losses. The noise of the measure
hides it. We did not add tests until the numbers looked right: a rule tuned on these markets
would fail on others.

## The length of the blocks

The left part gives the false gaps of `subsampling_test` for blocks of 1.5, 3 and 4.5 times `n ** 0.5` days,
and the right part gives the real ones, as in the last table of the next section:

| Situation                                        | False, 1.5 | False, 3 | False, 4.5 | Real, 1.5 | Real, 3 | Real, 4.5 |
| ------------------------------------------------ | ---------- | -------- | ---------- | --------- | ------- | --------- |
| Ordinary, 500, 21 days                           | 4.0%       | 4.7%     | 4.6%       | 37.2%     | 28.0%   | 27.4%     |
| One model too low, 500, 21 days                  | 7.9%       | 5.3%     | 4.8%       | 34.9%     | 37.5%   | 37.1%     |
| Extreme returns, 500, 21 days                    | 1.1%       | 0.9%     | 1.4%       | 42.5%     | 32.5%   | 26.6%     |
| Extreme returns, one model too low, 500, 21 days | 12.0%      | 8.0%     | 6.9%       | 20.6%     | 20.3%   | 21.0%     |
| Errors halve in 69 days, 500, 21 days            | 8.9%       | 6.6%     | 5.9%       | 37.8%     | 26.4%   | 23.7%     |
| Ordinary, 2,000, 1 day                           | 3.0%       | 3.0%     | 3.0%       | 40.6%     | 40.2%   | 39.3%     |
| One model too low, 2,000, 1 day                  | 3.8%       | 3.5%     | 3.1%       | 41.0%     | 40.9%   | 38.3%     |
| Extreme returns, 2,000, 1 day                    | 0.2%       | 1.2%     | 2.4%       | 36.9%     | 31.6%   | 26.4%     |
| Extreme returns, one model too low, 2,000, 1 day | 3.0%       | 2.9%     | 3.0%       | 37.5%     | 38.4%   | 36.8%     |
| Errors halve in 69 days, 2,000, 1 day            | 6.5%       | 4.5%     | 4.2%       | 33.1%     | 33.1%   | 32.9%     |

Short blocks find more false gaps, up to 12%. Long ones find slightly fewer, but miss more real gaps when
there are few forecasts. Three is a compromise, not a rule from a theory.

## Real gaps

A cautious test misses more real gaps. In the ordinary situation, with 2,000 forecasts of the next day,
each column gives the size of the gap in standard errors:

| Test        | 1     | 2     | 3     | 4     | 5     |
| ----------- | ----- | ----- | ----- | ----- | ----- |
| Cosines     | 17.4% | 52.8% | 84.8% | 96.8% | 99.6% |
| 8 cosines   | 15.1% | 44.5% | 76.2% | 93.4% | 98.6% |
| Subsampling | 10.4% | 31.4% | 60.6% | 82.5% | 93.5% |
| All three   | 7.8%  | 27.7% | 58.3% | 81.7% | 93.2% |

The next table makes the comparison fair: each test is first adjusted to find a false gap in exactly 5% of
cases, then it looks for a gap of two standard errors.

| Situation                                                       | Cosines | 8 cosines | Subsampling | Bartlett | 8 groups | Self-normalized | Bootstrap | All three |
| --------------------------------------------------------------- | ------- | --------- | ----------- | -------- | -------- | --------------- | --------- | --------- |
| Ordinary                                                        | 51.8%   | 44.4%     | 40.2%       | 51.8%    | 45.5%    | 35.8%           | 47.8%     | 40.4%     |
| One model too low, and worse                                    | 51.2%   | 42.6%     | 53.3%       | 49.5%    | 41.5%    | 35.5%           | 48.3%     | 53.4%     |
| One model too low, but better                                   | 52.7%   | 44.3%     | 28.4%       | 51.2%    | 43.0%    | 36.4%           | 46.7%     | 28.6%     |
| Extreme returns                                                 | 66.1%   | 61.3%     | 31.6%       | 66.3%    | 59.0%    | 51.4%           | 56.4%     | 31.5%     |
| Extreme returns, one model too low, and worse                   | 11.8%   | 12.7%     | 59.4%       | 11.7%    | 11.2%    | 14.2%           | 34.2%     | 60.9%     |
| Extreme returns, one model too low, but better                  | 51.7%   | 47.1%     | 17.5%       | 51.5%    | 44.9%    | 43.2%           | 37.5%     | 18.2%     |
| Errors halve in 69 days                                         | 55.4%   | 52.9%     | 33.1%       | 56.7%    | 51.3%    | 44.5%           | 45.8%     | 35.8%     |
| Errors halve in 23 days, precise measure                        | 57.6%   | 51.7%     | 53.4%       | 57.0%    | 49.1%    | 42.7%           | 47.2%     | 53.5%     |
| Errors halve in 69 days, precise measure                        | 57.3%   | 52.6%     | 53.6%       | 57.7%    | 51.5%    | 44.0%           | 47.5%     | 52.9%     |
| Squared error, one model too low, and worse                     | 48.2%   | 44.3%     | 3.0%        | 48.3%    | 44.4%    | 39.1%           | 40.5%     | 3.2%      |
| Squared error, one model too low, but better                    | 61.7%   | 59.4%     | 6.2%        | 61.8%    | 59.2%    | 54.5%           | 53.0%     | 6.6%      |
| One model too low, 69 days, precise measure, and worse          | 52.2%   | 48.4%     | 51.7%       | 51.4%    | 46.9%    | 41.3%           | 40.3%     | 48.6%     |
| One model too low, 69 days, precise measure, but better         | 40.7%   | 33.6%     | 47.2%       | 39.3%    | 33.1%    | 29.0%           | 52.6%     | 34.0%     |
| Extreme returns, one model too low, precise measure, and worse  | 16.3%   | 16.9%     | 60.8%       | 16.2%    | 16.0%    | 15.8%           | 35.8%     | 61.8%     |
| Extreme returns, one model too low, precise measure, but better | 54.1%   | 50.7%     | 19.1%       | 54.5%    | 49.7%    | 44.0%           | 39.6%     | 19.9%     |

With extreme returns, the usual test does not only find false gaps. It also misses the real one when the
model that is too low is worse: 12% of cases, against 59% for subsampling. For 21 days, it is less than 1%
against 48%.

## The confidence set

`result.confidence_set(degrees=8)` uses eight cosines too. When all the forecasters are equally good, the 90%
confidence set should lose one of them in 10% of cases:

| Situation, test                                               | 500, 1 day | 500, 21 days | 2,000, 1 day | 2,000, 21 days |
| ------------------------------------------------------------- | ---------- | ------------ | ------------ | -------------- |
| Ordinary, 6 models, cosines                                   | 9.8%       | 8.5%         | 11.3%        | 8.4%           |
| Ordinary, 6 models, 8 cosines                                 | 11.3%      | 8.9%         | 11.6%        | 11.5%          |
| Ordinary, 20 models, cosines                                  | 9.3%       | 8.8%         | 8.4%         | 8.2%           |
| Ordinary, 20 models, 8 cosines                                | 12.3%      | 9.5%         | 14.1%        | 12.2%          |
| Extreme returns, one model too low, 6 models, cosines         | 28.9%      | 37.6%        | 26.6%        | 38.8%          |
| Extreme returns, one model too low, 6 models, 8 cosines       | 26.2%      | 37.4%        | 22.1%        | 33.3%          |
| Errors halve in 69 days, precise measure, 6 models, cosines   | 85.1%      | 23.8%        | 74.7%        | 37.4%          |
| Errors halve in 69 days, precise measure, 6 models, 8 cosines | 28.2%      | 16.4%        | 10.7%        | 9.5%           |

For the next day, with a precise measure and errors that last, the usual set loses a good model in 75% to
85% of cases. Use `degrees=8` there, and many forecasts. With 20 models, eight cosines lose one a little too
often, in up to 14% of cases. Nothing here corrects the set for extreme returns:
check its answer with `subsampling_test`, two models at a time.

## Limits

- These are invented markets. On a real one, nobody knows the true expected losses, so nobody can measure
  the false gaps.
- We chose the length of the blocks and the three tests with the first eight situations of the first table. The
  last two and the gaps that last were added afterwards, to look for cases where the rule fails, and it does.
- We chose the thresholds of the criteria on markets like those of the first two tables of
  [Gaps that last](#gaps-that-last). They are round numbers, not the result of a theory.
- When the expected loss is not finite, no test helps. This is the case of the squared error with returns as
  extreme as those above.
- Three tests per pair do not replace a correction for many pairs.

## Run it yourself

```bash
git clone https://github.com/aminecogno69/VolatilityLab
cd VolatilityLab
uv run experiments/volatility_forecasting/accuracy_tests.py
uv run experiments/volatility_forecasting/lasting_gaps.py
```

Each one takes a few minutes and downloads nothing. They also print the tables for 500 forecasts, the power
for 21 days, and the results for two models whose errors have the same size.
