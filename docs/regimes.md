# Volatility regimes

A market can be calm for months, then volatile for weeks. `RegimeModel` is a hidden Markov model of
these changes, after [Hamilton (1989)](https://econpapers.repec.org/RePEc:ecm:emetrp:v:57:y:1989:i:2:p:357-84).
Each day the market is in one of 2, 3 or 4 regimes. Nobody sees which one, and each regime has its own
variance. The model gives a probability to each regime, and forecasts the variance like the
[other models](models.md).

The regimes of a real market are never known. This example invents one, to compare the answer with the
truth:

```python
from volatilitylab.regimes import RegimeModel, simulate_regimes

market = simulate_regimes(
    2000, variances=[0.5e-4, 4e-4], transitions=[[0.99, 0.01], [0.04, 0.96]], seed=1
)
returns = market["return"]

fit = RegimeModel(2).fit(returns)
print(fit.regimes.round(6))
print(fit.transitions.round(3))
print(f"{fit.forecast(5).annualized_vol(252):.1%}")
```

```text
        variance   duration     share      began
regime                                          
low     0.000050  94.069380  0.718111  16.239658
high    0.000386  34.726561  0.281889  16.252360
to      low   high
from              
low   0.989  0.011
high  0.029  0.971
12.8%
```

The calm regime lasts 94 days on average, and the volatile one 35. They began about 16 times each, so
the durations are not precise: the true ones are 100 and 25 days.

## Which probability to use

| Call | What it uses |
| --- | --- |
| `RegimeModel(2).known_probabilities(returns)` | Only what was known on each date. The parameters are estimated again every 21 days |
| `fit.probabilities` | The returns up to each date, with parameters estimated on the whole sample |
| `fit.smoothed()` | Every return, later ones included |

**Only the first one shows what could be known at the time.** The last one is the best description of the
past, and it always looks better. A chart of the regimes should say which one it draws.

```python
known = RegimeModel(2).known_probabilities(returns, refit_every=63)
right = (known["high"] > 0.5) == (market["regime"].loc[known.index] == "high")
print(f"{right.mean():.1%} of the days")
```

This prints `93.6% of the days`.

## Forecasts

- `fit.forecast(horizon)` gives the variance of each future period, whatever the regime will be.
- `fit.forecast_by_regime(horizon)` gives it for each regime the market could be in today.
- `fit.forecast_probabilities(horizon)` gives the probability of each regime in each future period.
- `fit.apply(later_returns)` reads other returns without a new estimation.

`walk_forward` compares the model with the others, on returns that it did not see:

```python
from volatilitylab.forecasting import walk_forward
from volatilitylab.volatility import GARCHModel

result = walk_forward([GARCHModel(), RegimeModel(2)], returns, refit_every=63).evaluate()
print(result.scores())
print(result.diebold_mariano("HMM(2)", "GARCH(1,1)"))
```

The last line is:

```text
HMM(2) against GARCH(1,1): QLIKE difference -0.01748, t = -1.00, p = 0.323, 1000 forecasts
```

The model that made this market comes first. Yet the gap could be luck: squared returns are so noisy
that 1,000 forecasts cannot tell the two models apart.

## The model

```text
return[t] = mu + sqrt(variance[regime[t]]) * z[t]
probability that regime[t+1] is j, when regime[t] is i = p[i,j]
```

- The shocks `z` are normal with variance 1. The mean is the same in every regime, and
  `RegimeModel(mean="zero")` leaves it out.
- The transitions `p` never change. A regime lasts `1 / (1 - p[i,i])` days on average, and the chance
  that it ends does not depend on how long it has lasted.
- On the first day, every regime has the same probability.
- The regimes are sorted from the calmest to the most volatile, and named `low` and `high`, then
  `normal` and `extreme` with 3 and 4 regimes. These names only compare the regimes of one sample: the
  `high` of a calm decade can be below the `low` of another one.
- `persistence` is the share of the gap with the long-run variance that remains one day later. It is the
  second largest eigenvalue of the transitions.

## Test on markets whose regimes are known

`experiments/regimes/known_regimes.py` invents markets, and compares the answers with the truth. Every
line of the tables is a mean of 40 markets. These are not results on real prices.

### Does it name the right regime?

The calm regime lasts 100 days on average and the volatile one 25. The model is estimated on the first
returns, and judged on the next 1,000 days. A day is right when the most likely regime is the true one.

| Volatility | Returns | Filtered | Smoothed | True parameters | Always low | Noticed | After    |
| ---------- | ------- | -------- | -------- | --------------- | ---------- | ------- | -------- |
| 1.5 times  | 1,000   | 80%      | 84%      | 86%             | 79%        | 71%     | 5.7 days |
| 1.5 times  | 4,000   | 86%      | 90%      | 87%             | 80%        | 66%     | 7.9 days |
| 2 times    | 1,000   | 91%      | 95%      | 92%             | 79%        | 83%     | 2.8 days |
| 2 times    | 4,000   | 92%      | 95%      | 92%             | 80%        | 82%     | 3.4 days |
| 3 times    | 1,000   | 95%      | 98%      | 95%             | 79%        | 91%     | 1.3 days |
| 3 times    | 4,000   | 95%      | 98%      | 95%             | 80%        | 91%     | 1.2 days |

- Always answering `low` is right on 80% of the days. **When volatility is only 1.5 times higher, 1,000
  returns are not enough**: the model does no better.
- When volatility doubles, a volatile spell is noticed after about 3 days. One in six is never noticed,
  mostly those that last a few days.
- Even the true parameters are wrong on 5% to 14% of the days. Without later returns, nobody can do
  better.
- Later returns correct 3 to 4 more days out of 100. This is how much hindsight flatters a chart.

### Does it find the number of regimes?

`fit.diagnostics.bic` compares numbers of regimes on the same returns, the lower the better, and
`constant_bic` is the one of a constant variance. This table gives the number that wins, on 2,000
returns:

| Market                    | 1    | 2    | 3   | 4  |
| ------------------------- | ---- | ---- | --- | -- |
| Constant                  | 100% | 0%   | 0%  | 0% |
| 2 regimes                 | 0%   | 100% | 0%  | 0% |
| 2 regimes, extreme shocks | 0%   | 15%  | 82% | 2% |
| 3 regimes                 | 0%   | 2%   | 98% | 0% |
| GARCH(1,1)                | 0%   | 72%  | 28% | 0% |

- The BIC is right when the market follows the model.
- **It is wrong when shocks are extreme.** Here they follow a Student t distribution with 5 degrees of
  freedom. One of the three regimes then lasts less than two days: it gathers the large returns of calm
  days, and is not a state of the market. Always look at `duration`.
- **It finds regimes in a GARCH market, which has none.** So the BIC never proves that regimes exist.

### Are the forecasts good?

The table gives the QLIKE that each model loses against the best possible forecast, which knows the true
market. Zero is perfect. The models are estimated on the last 1,000 returns, and `±` is the standard error
of the mean. The last column counts the markets, out of 40, where the model beats GARCH(1,1) one day ahead.

With 2 regimes:

| Model                      | 1 day           | 5 days          | 21 days         | Beats GARCH(1,1) |
| -------------------------- | --------------- | --------------- | --------------- | ---------------- |
| HistoricalVolatility(1000) | 0.2465 ± 0.0096 | 0.2060 ± 0.0086 | 0.1113 ± 0.0055 | 0                |
| EWMA(0.94)                 | 0.0803 ± 0.0030 | 0.0815 ± 0.0029 | 0.1081 ± 0.0044 | 0                |
| GARCH(1,1)                 | 0.0320 ± 0.0017 | 0.0292 ± 0.0017 | 0.0267 ± 0.0023 |                  |
| HMM(2)                     | 0.0047 ± 0.0005 | 0.0056 ± 0.0007 | 0.0095 ± 0.0012 | 40               |
| HMM(3)                     | 0.0082 ± 0.0008 | 0.0090 ± 0.0008 | 0.0127 ± 0.0012 | 40               |

With 3 regimes:

| Model                      | 1 day           | 5 days          | 21 days         | Beats GARCH(1,1) |
| -------------------------- | --------------- | --------------- | --------------- | ---------------- |
| HistoricalVolatility(1000) | 0.3473 ± 0.0182 | 0.3169 ± 0.0168 | 0.2280 ± 0.0129 | 0                |
| EWMA(0.94)                 | 0.0512 ± 0.0024 | 0.0537 ± 0.0024 | 0.0773 ± 0.0042 | 2                |
| GARCH(1,1)                 | 0.0278 ± 0.0018 | 0.0293 ± 0.0021 | 0.0364 ± 0.0032 |                  |
| HMM(2)                     | 0.0788 ± 0.0062 | 0.0730 ± 0.0058 | 0.0598 ± 0.0049 | 3                |
| HMM(3)                     | 0.0162 ± 0.0027 | 0.0171 ± 0.0026 | 0.0210 ± 0.0024 | 34               |

With a GARCH(1,1), which has no regime:

| Model                      | 1 day           | 5 days          | 21 days         | Beats GARCH(1,1) |
| -------------------------- | --------------- | --------------- | --------------- | ---------------- |
| HistoricalVolatility(1000) | 0.1423 ± 0.0147 | 0.1323 ± 0.0141 | 0.1014 ± 0.0119 | 0                |
| EWMA(0.94)                 | 0.0138 ± 0.0012 | 0.0172 ± 0.0016 | 0.0333 ± 0.0034 | 2                |
| GARCH(1,1)                 | 0.0043 ± 0.0008 | 0.0051 ± 0.0010 | 0.0083 ± 0.0018 |                  |
| HMM(2)                     | 0.0489 ± 0.0113 | 0.0471 ± 0.0111 | 0.0422 ± 0.0104 | 0                |
| HMM(3)                     | 0.0414 ± 0.0111 | 0.0405 ± 0.0110 | 0.0382 ± 0.0106 | 0                |

- With the right number of regimes, the model beats GARCH(1,1) in 40 and 34 markets out of 40.
- With too few regimes, or on a market without regimes, it is much worse than GARCH(1,1).
- In its worst market, GARCH(1,1) loses 0.032 one day ahead, `HMM(3)` 0.041 and `HMM(2)` 0.079. It is
  the safest of the three, and remains the reference to beat.

## How the parameters are found

The likelihood has several peaks. The search starts from 9 points, makes 10 steps of the algorithm of
Baum and Welch from each, then climbs from the 5 best with the exact slope of the likelihood. An estimate
is refused with a `ConvergenceError` when the slope is not zero at the end, or when one regime hardly
moves, which happens when many returns are the same.

To test it, 40 other random starts look for a higher peak in each of 40 samples:

| Market    | Model  | Misses the highest peak | Largest loss |
| --------- | ------ | ----------------------- | ------------ |
| 2 regimes | HMM(2) | 0%                      | 0.0          |
| 2 regimes | HMM(3) | 35%                     | 2.5          |
| 2 regimes | HMM(4) | 50%                     | 3.9          |
| 3 regimes | HMM(2) | 0%                      | 0.0          |
| 3 regimes | HMM(3) | 0%                      | 0.0          |
| 3 regimes | HMM(4) | 22%                     | 1.1          |

With as many regimes as the market, or fewer, no higher peak was found. With more, the likelihood has many
peaks of almost the same height, and the search often stops at a lower one. The loss is too small to
change the BIC: on 1,000 returns, a third regime must add 17 to the log-likelihood to be chosen.

`fit` warns with a `ModelWarning` when a constant variance explains the returns as well.

## Limits

- **Regimes are a description, not a cause.** A good fit does not show that a market really switches
  between a few states.
- **No test of the number of regimes.** The usual theory of the likelihood ratio does not hold here, because
  some parameters mean nothing when a regime does not exist
  ([Garcia, 1998](https://econpapers.repec.org/RePEc:ier:iecrev:v:39:y:1998:i:3:p:763-88)). Criteria
  such as the BIC work
  [when regimes differ enough and last long enough](https://econpapers.repec.org/RePEc:bla:jtsera:v:24:y:2003:i:2:p:237-252),
  and choose [too many regimes](https://arxiv.org/pdf/1701.08673) when the returns do not follow the
  model.
- **Normal shocks.** An extreme day looks like a volatile regime that lasts one day. Regimes with Student t
  shocks [resist better and last longer](https://econpapers.repec.org/RePEc:taf:quantf:v:11:y:2010:i:3:p:459-475).
  They are not available yet.
- **Constant parameters.** On daily returns of the S&P 500, the estimates of such a model
  [change from one period to the next](https://econpapers.repec.org/RePEc:jae:japmet:v:13:y:1998:i:3:p:217-244).
- **No uncertainty on the parameters.** The probabilities are computed as if the estimates were the true
  values, so they look more certain than they are.
- **No asymmetry.** A loss and a gain of the same size have the same effect.

At least 100 returns are needed for each regime, and many more to see a regime begin several times: `began`
counts how often it did.
