# Which test of accuracy to trust

`diebold_mariano` tells whether the gap between two models can be luck. Like every such test, it makes
assumptions, and volatility breaks some of them. This page measures how often it is wrong on invented
markets, compares it with other tests, and says what to do.

## In short

No test is right in every situation. When a gap matters, ask three of them:

```python
usual = result.diebold_mariano("GJR-GARCH(1,1,1)", "GARCH(1,1)")
fewer = result.diebold_mariano("GJR-GARCH(1,1,1)", "GARCH(1,1)", degrees=8)
blocks = result.subsampling_test("GJR-GARCH(1,1,1)", "GARCH(1,1)")
solid = max(usual.p_value, fewer.p_value, blocks.p_value) < 0.05
```

- `degrees=8` allows gaps that last for months.
- `subsampling_test` allows extreme returns.
- When the three agree, a false gap is rarer: 6% of cases or less from 1,000 forecasts, in eight of the
  ten situations below. In the two hardest ones, it can still reach 17%.
- This caution has a cost. With a real gap of three standard errors, the usual test finds it in 85% of
  cases, and the three together in 58%.
- Use this rule with QLIKE. With the squared error, `subsampling_test` finds almost nothing, even when the
  gap is real.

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

There is no perfect answer. Without any assumption on the tails, no test of a mean has both the right
level and a real chance to find a gap: this is the result of Bahadur and Savage (1956), explained by
[Bertanha and Moreira (2020)](https://arxiv.org/abs/1612.02024).

## The tests

| Name            | What it does                                                                               |
| --------------- | ------------------------------------------------------------------------------------------ |
| Cosines         | `diebold_mariano`, described in [Comparing models](comparison.md#the-tests)                 |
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
  [Britten-Jones, Neuberger and Nolte (2011)](https://wrap.warwick.ac.uk/2935/) do the same with
  regressions. Without this change, the test finds a false gap in more than 25% of cases for 21 days, with
  extreme returns and a model that is too low.
- **Longer blocks.** They have `3 * n ** 0.5` days instead of half of that, for the reasons given
  [below](#the-length-of-the-blocks).

It needs at least 225 forecasts, and at least the square of the horizon: 441 for 21 days.

## False gaps

[`accuracy_tests.py`](https://github.com/aminecogno69/VolatilityLab/blob/main/experiments/volatility_forecasting/accuracy_tests.py)
invents 4,000 markets per situation, where two forecasters have the same expected loss, and counts how
often each test finds a gap. The aim is 5%. "All three" are the first three tests, when they agree. The
variance follows a GARCH(1,1), the errors of the forecasters halve in 7 days, and the measure is the
squared return, unless the table says otherwise. A model "too low" is 27% too low, and the other one is
noisy. Extreme returns follow a Student t distribution with 3.2 degrees of freedom, and a precise measure
uses 78 returns a day.

With 2,000 forecasts of the next day:

| Situation                                           | Cosines | 8 cosines | Subsampling | Bartlett | 8 groups | Self-normalized | Bootstrap | All three |
| --------------------------------------------------- | ------- | --------- | ----------- | -------- | -------- | --------------- | --------- | --------- |
| Ordinary                                            | 5.3%    | 5.0%      | 3.0%        | 5.2%     | 4.6%     | 5.5%            | 6.2%      | 1.8%      |
| One model too low                                   | 4.9%    | 5.0%      | 3.5%        | 5.1%     | 4.8%     | 5.3%            | 5.1%      | 1.9%      |
| Extreme returns                                     | 3.5%    | 3.0%      | 1.2%        | 3.2%     | 3.7%     | 3.8%            | 8.6%      | 0.4%      |
| Extreme returns, one model too low                  | 14.8%   | 12.3%     | 2.9%        | 14.3%    | 12.0%    | 11.1%           | 12.7%     | 1.0%      |
| Errors halve in 69 days                             | 15.1%   | 4.7%      | 4.5%        | 11.6%    | 5.0%     | 5.0%            | 18.6%     | 1.4%      |
| Errors halve in 23 days, precise measure            | 11.3%   | 4.7%      | 12.0%       | 8.9%     | 4.9%     | 5.1%            | 16.5%     | 3.7%      |
| Errors halve in 69 days, precise measure            | 29.5%   | 5.2%      | 24.3%       | 19.7%    | 6.4%     | 5.7%            | 34.8%     | 5.1%      |
| Squared error, one model too low                    | 7.4%    | 8.9%      | 3.2%        | 7.5%     | 8.2%     | 7.7%            | 16.3%     | 1.2%      |
| One model too low, 69 days, precise measure         | 34.8%   | 9.7%      | 27.3%       | 26.1%    | 10.0%    | 8.6%            | 36.1%     | 9.6%      |
| Extreme returns, one model too low, precise measure | 6.6%    | 5.1%      | 5.5%        | 6.4%     | 5.6%     | 5.4%            | 7.8%      | 2.5%      |

With 2,000 forecasts of the next 21 days:

| Situation                                           | Cosines | 8 cosines | Subsampling | Bartlett | 8 groups | Self-normalized | Bootstrap | All three |
| --------------------------------------------------- | ------- | --------- | ----------- | -------- | -------- | --------------- | --------- | --------- |
| Ordinary                                            | 5.1%    | 4.3%      | 3.6%        | 5.4%     | 4.3%     | 4.5%            | 8.6%      | 1.6%      |
| One model too low                                   | 6.7%    | 6.3%      | 4.7%        | 7.5%     | 6.1%     | 6.7%            | 8.8%      | 1.6%      |
| Extreme returns                                     | 3.4%    | 3.1%      | 0.4%        | 4.0%     | 3.2%     | 3.5%            | 11.1%     | 0.1%      |
| Extreme returns, one model too low                  | 25.7%   | 22.1%     | 4.2%        | 26.2%    | 22.1%    | 19.5%           | 21.6%     | 2.5%      |
| Errors halve in 69 days                             | 8.7%    | 4.2%      | 3.5%        | 8.9%     | 4.5%     | 4.7%            | 14.2%     | 1.1%      |
| Errors halve in 23 days, precise measure            | 7.1%    | 5.1%      | 8.6%        | 7.4%     | 4.9%     | 5.3%            | 11.5%     | 3.4%      |
| Errors halve in 69 days, precise measure            | 15.4%   | 5.3%      | 13.6%       | 14.1%    | 5.7%     | 5.1%            | 20.7%     | 4.2%      |
| Squared error, one model too low                    | 10.6%   | 12.2%     | 4.9%        | 11.5%    | 12.5%    | 10.9%           | 19.4%     | 2.1%      |
| One model too low, 69 days, precise measure         | 15.5%   | 6.6%      | 17.3%       | 14.6%    | 6.7%     | 6.5%            | 20.9%     | 5.7%      |
| Extreme returns, one model too low, precise measure | 23.7%   | 20.1%     | 15.8%       | 24.3%    | 20.1%    | 18.4%           | 20.3%     | 13.5%     |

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
| Errors halve in 23 days, precise measure            | 5.1%       | 3.9%         | 3.7%         | 3.5%         | 3.4%         | 2.9%           | 3.4%           | 2.8%           |
| Errors halve in 69 days, precise measure            | 12.6%      | 5.9%         | 5.1%         | 4.7%         | 7.8%         | 4.5%           | 4.2%           | 3.6%           |
| Squared error, one model too low                    | 1.3%       | 0.9%         | 1.2%         | 1.1%         | 2.1%         | 2.2%           | 2.1%           | 1.7%           |
| One model too low, 69 days, precise measure         | 21.9%      | 12.2%        | 9.6%         | 6.6%         | 9.1%         | 5.7%           | 5.7%           | 4.6%           |
| Extreme returns, one model too low, precise measure | 4.4%       | 3.2%         | 2.5%         | 2.5%         | 17.4%        | 16.8%          | 13.5%          | 9.9%           |

With 500 forecasts, or for 21 days with extreme returns and a precise measure, even three tests that agree
are not a proof.

### The length of the blocks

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
| Errors halve in 23 days, precise measure                        | 56.4%   | 48.5%     | 51.5%       | 55.6%    | 47.8%    | 41.3%           | 45.6%     | 50.2%     |
| Errors halve in 69 days, precise measure                        | 58.6%   | 54.7%     | 55.2%       | 58.1%    | 51.5%    | 44.0%           | 49.8%     | 54.8%     |
| Squared error, one model too low, and worse                     | 48.2%   | 44.3%     | 3.0%        | 48.3%    | 44.4%    | 39.1%           | 40.5%     | 3.2%      |
| Squared error, one model too low, but better                    | 61.7%   | 59.4%     | 6.2%        | 61.8%    | 59.2%    | 54.5%           | 53.0%     | 6.6%      |
| One model too low, 69 days, precise measure, and worse          | 51.1%   | 48.0%     | 49.7%       | 50.1%    | 46.5%    | 42.0%           | 38.6%     | 48.0%     |
| One model too low, 69 days, precise measure, but better         | 39.9%   | 34.2%     | 45.1%       | 37.0%    | 31.6%    | 29.3%           | 50.5%     | 34.2%     |
| Extreme returns, one model too low, precise measure, and worse  | 51.9%   | 44.5%     | 38.0%       | 52.4%    | 43.2%    | 38.3%           | 39.0%     | 41.5%     |
| Extreme returns, one model too low, precise measure, but better | 46.5%   | 39.5%     | 49.4%       | 46.6%    | 37.6%    | 34.2%           | 46.9%     | 49.9%     |

With extreme returns, the usual test does not only find false gaps. It also misses the real one when the
model that is too low is worse: 12% of cases, against 59% for subsampling. For 21 days, it is less than 1%
against 48%.

## The confidence set

`result.confidence_set(degrees=8)` uses eight cosines too. With six forecasters that are equally good, the
90% confidence set should lose one of them in 10% of cases:

| Situation, test                                     | 500, 1 day | 500, 21 days | 2,000, 1 day | 2,000, 21 days |
| --------------------------------------------------- | ---------- | ------------ | ------------ | -------------- |
| Ordinary, cosines                                   | 9.8%       | 8.5%         | 11.3%        | 8.4%           |
| Ordinary, 8 cosines                                 | 11.3%      | 8.9%         | 11.6%        | 11.5%          |
| Extreme returns, one model too low, cosines         | 28.9%      | 37.6%        | 26.6%        | 38.8%          |
| Extreme returns, one model too low, 8 cosines       | 26.2%      | 37.4%        | 22.1%        | 33.3%          |
| Errors halve in 69 days, precise measure, cosines   | 84.2%      | 27.3%        | 72.4%        | 38.1%          |
| Errors halve in 69 days, precise measure, 8 cosines | 25.2%      | 19.2%        | 8.3%         | 10.3%          |

For the next day, with a precise measure and errors that last, the usual set loses a good model in 72% to 84%
of cases, so use `degrees=8` there, and many forecasts. Nothing here corrects the set for extreme returns: check its answer with `subsampling_test`, two
models at a time.

## Limits

- These are invented markets. On a real one, nobody knows the true expected losses, so nobody can measure
  the false gaps.
- We chose the length of the blocks and the three tests with the first eight situations. The last two were
  added afterwards, to look for cases where the rule fails, and it does. Others may exist.
- The numbers depend on how long the errors of the models last, and nobody knows it for a real model. The
  autocorrelation of the logarithm of the ratio between two forecasts shows how long they stay apart.
- When the expected loss is not finite, no test helps. This is the case of the squared error with returns as
  extreme as those above.
- Three tests per pair do not replace a correction for many pairs.

## Run it yourself

```bash
git clone https://github.com/aminecogno69/VolatilityLab
cd VolatilityLab
uv run experiments/volatility_forecasting/accuracy_tests.py
```

It takes a few minutes and downloads nothing. It also prints the tables for 500 forecasts, and the
power for 21 days.
