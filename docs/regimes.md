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

```text
93.6% of the days
```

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

```text
               qlike           mse  mae_volatility  rmse_volatility
HMM(2)     -8.211421  1.072825e-07        0.006055         0.008137
GARCH(1,1) -8.193944  1.137132e-07        0.006269         0.008407
HMM(2) against GARCH(1,1): QLIKE difference -0.01748, t = -1.00, p = 0.323, 1000 forecasts
```

The model that made this market comes first. Yet the gap could be luck: squared returns are so noisy
that 1,000 forecasts cannot tell the two models apart.

## The model

```text
return[t] = mu + sqrt(variance[regime[t]]) * z[t]
probability that regime[t+1] is j, when regime[t] is i = p[i,j]
```

- The shocks `z` have a variance of 1, and they are normal. `RegimeModel(distribution="t")` gives them a
  Student t distribution instead: extreme shocks are then possible in every regime. The estimate `nu` is
  its number of degrees of freedom, the same in every regime. The lower it is, the more extreme the shocks.
  `match_variance=True` then takes the variance of each regime from its returns: see the
  [limits](#limits).
- The mean is the same in every regime, and `RegimeModel(mean="zero")` leaves it out.
- The transitions `p` never change. A regime lasts `1 / (1 - p[i,i])` days on average, and the chance
  that it ends does not depend on how long it has lasted.
- On the first day, every regime has the same probability.
- The regimes are sorted from the calmest to the most volatile, and named `low` and `high`, then
  `normal` and `extreme` with 3 and 4 regimes. These names only compare the regimes of one sample: the
  `high` of a calm decade can be below the `low` of another one.
- `persistence` is the share of the gap with the long-run variance that remains one day later. It is the
  second largest eigenvalue of the transitions.

## Test on markets whose regimes are known

`uv run experiments/regimes/known_regimes.py` invents markets, and compares the answers with the truth. It
takes about 25 minutes on four cores and downloads nothing. Every line of the tables is a mean of 40 markets.
These are not results on real prices.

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

Real markets also have extreme days while they are calm. Here, volatility doubles in the volatile regime,
and the shocks follow a Student t distribution with 5 degrees of freedom. `HMM(2)` expects normal shocks,
and `HMM(2)-t` is `RegimeModel(2, distribution="t")`. The last column gives how long the volatile regime
lasts for each model. The truth is 25 days.

| Model    | Returns | Filtered | Smoothed | True parameters | Always low | Noticed | After    | Lasts   |
| -------- | ------- | -------- | -------- | --------------- | ---------- | ------- | -------- | ------- |
| HMM(2)   | 1,000   | 83%      | 86%      | 90%             | 79%        | 86%     | 2.4 days | 3 days  |
| HMM(2)-t | 1,000   | 87%      | 91%      | 90%             | 79%        | 77%     | 5.3 days | 20 days |
| HMM(2)   | 4,000   | 84%      | 88%      | 90%             | 80%        | 84%     | 2.2 days | 4 days  |
| HMM(2)-t | 4,000   | 89%      | 94%      | 90%             | 80%        | 76%     | 5.8 days | 25 days |

```python
extreme = simulate_regimes(
    4000, variances=[1e-4, 4e-4], transitions=[[0.99, 0.01], [0.04, 0.96]], nu=5, seed=1
)
for model in (RegimeModel(2), RegimeModel(2, distribution="t")):
    lasts = model.fit(extreme["return"]).regimes["duration"]["high"]
    print(f"{model.name}: the volatile regime lasts {lasts:.1f} days")
```

```text
HMM(2): the volatile regime lasts 5.7 days
HMM(2)-t: the volatile regime lasts 35.2 days
```

- **With normal shocks, the model takes each large return for a volatile spell** that ends after 3 or 4
  days. It names the right regime on 4 more days out of 100 than the answer `low`.
- With Student t shocks, it finds how long the regimes last, and is almost as good as the true
  parameters. It also takes longer to notice a volatile spell, because one large return is no longer
  enough.

### Does it find the number of regimes?

`fit.diagnostics.bic` compares numbers of regimes on the same returns, the lower the better, and
`constant_bic` is the one of a constant variance. This table gives the number that wins, on 2,000
returns. In the markets with 2 regimes, the volatility of the volatile one is 2.5 times higher. With 3
regimes, it doubles from each one to the next, and they last 100, 50 and 20 days on average. `Lower BIC` counts the markets where this kind of shocks has the lower BIC of the two, and
`Shortest` is how long the shortest regime lasts:

| Market                    | Model | 1    | 2    | 3   | 4   | Lower BIC | Shortest  |
| ------------------------- | ----- | ---- | ---- | --- | --- | --------- | --------- |
| Constant                  | HMM   | 100% | 0%   | 0%  | 0%  | 100%      |           |
| Constant                  | HMM-t | 100% | 0%   | 0%  | 0%  | 0%        |           |
| Constant, extreme shocks  | HMM   | 0%   | 95%  | 5%  | 0%  | 0%        | 1.2 days  |
| Constant, extreme shocks  | HMM-t | 100% | 0%   | 0%  | 0%  | 100%      |           |
| Constant, Laplace shocks  | HMM   | 0%   | 82%  | 18% | 0%  | 8%        | 1.7 days  |
| Constant, Laplace shocks  | HMM-t | 10%  | 90%  | 0%  | 0%  | 92%       | 1.4 days  |
| 2 regimes                 | HMM   | 0%   | 100% | 0%  | 0%  | 100%      | 24.5 days |
| 2 regimes                 | HMM-t | 0%   | 100% | 0%  | 0%  | 0%        | 24.7 days |
| 2 regimes, extreme shocks | HMM   | 0%   | 12%  | 78% | 10% | 0%        | 1.3 days  |
| 2 regimes, extreme shocks | HMM-t | 0%   | 100% | 0%  | 0%  | 100%      | 22.7 days |
| 2 regimes, Laplace shocks | HMM   | 0%   | 0%   | 82% | 18% | 0%        | 1.6 days  |
| 2 regimes, Laplace shocks | HMM-t | 0%   | 85%  | 15% | 0%  | 100%      | 24.0 days |
| 3 regimes                 | HMM   | 0%   | 2%   | 98% | 0%  | 98%       | 21.1 days |
| 3 regimes                 | HMM-t | 0%   | 5%   | 95% | 0%  | 2%        | 22.0 days |
| GARCH(1,1)                | HMM   | 0%   | 72%  | 28% | 0%  | 100%      | 52.9 days |
| GARCH(1,1)                | HMM-t | 0%   | 72%  | 28% | 0%  | 0%        | 53.2 days |

- The BIC is right when the market follows the model, and it recognises the kind of shocks.
- **It finds false regimes when the shocks are more extreme than the model expects.** With normal shocks,
  the model finds 2 regimes in a market whose variance never changes, and 3 where there are 2. Student t
  shocks correct this when the market has them. With Laplace shocks, which no model expects, the model
  still finds 2 regimes in 90% of the markets that have none.
- These false regimes last one or two days, and the true ones 20 days or more. They gather the large returns
  of calm days, and are not a state of the market. So always look at `duration`.
- **It also finds regimes in a GARCH market, which has none,** and they last. So the BIC never proves that
  regimes exist.

### Are the forecasts good?

These markets are those of the previous table. The tables give the QLIKE that each model loses against the best
possible forecast, which knows the true market. Zero is perfect. The models are estimated on the last 1,000 returns, and `±` is the standard error
of the mean. `Level` is the mean of the forecasts one day ahead, over the mean of the best ones: above 1, the
model announces too much variance. The last column counts the markets, out of 40, where the model beats
GARCH(1,1) one day ahead.

With 2 regimes:

| Model                      | 1 day           | 5 days          | 21 days         | Level | Beats GARCH(1,1) |
| -------------------------- | --------------- | --------------- | --------------- | ----- | ---------------- |
| HistoricalVolatility(1000) | 0.2465 ± 0.0096 | 0.2060 ± 0.0086 | 0.1113 ± 0.0055 | 0.98  | 0                |
| EWMA(0.94)                 | 0.0803 ± 0.0030 | 0.0815 ± 0.0029 | 0.1081 ± 0.0044 | 1.01  | 0                |
| GARCH(1,1)                 | 0.0320 ± 0.0017 | 0.0292 ± 0.0017 | 0.0267 ± 0.0023 | 0.99  |                  |
| GARCH(1,1)-t               | 0.0331 ± 0.0018 | 0.0312 ± 0.0020 | 0.0305 ± 0.0027 | 0.98  | 15               |
| HMM(2)                     | 0.0047 ± 0.0005 | 0.0056 ± 0.0007 | 0.0095 ± 0.0012 | 1.00  | 40               |
| HMM(3)                     | 0.0082 ± 0.0008 | 0.0090 ± 0.0008 | 0.0127 ± 0.0012 | 1.00  | 40               |
| HMM(2)-t                   | 0.0047 ± 0.0005 | 0.0056 ± 0.0007 | 0.0094 ± 0.0012 | 1.00  | 40               |
| HMM(3)-t                   | 0.0085 ± 0.0008 | 0.0093 ± 0.0009 | 0.0130 ± 0.0013 | 1.00  | 40               |
| HMM(2)-t, matched variance | 0.0047 ± 0.0005 | 0.0056 ± 0.0007 | 0.0094 ± 0.0012 | 1.00  | 40               |
| HMM(3)-t, matched variance | 0.0085 ± 0.0008 | 0.0093 ± 0.0009 | 0.0130 ± 0.0013 | 1.00  | 40               |

With 2 regimes and extreme shocks:

| Model                      | 1 day           | 5 days          | 21 days         | Level | Beats GARCH(1,1) |
| -------------------------- | --------------- | --------------- | --------------- | ----- | ---------------- |
| HistoricalVolatility(1000) | 0.2218 ± 0.0085 | 0.1855 ± 0.0076 | 0.1006 ± 0.0050 | 0.99  | 0                |
| EWMA(0.94)                 | 0.1086 ± 0.0058 | 0.1175 ± 0.0064 | 0.1644 ± 0.0096 | 1.06  | 3                |
| GARCH(1,1)                 | 0.0530 ± 0.0055 | 0.0503 ± 0.0055 | 0.0489 ± 0.0066 | 1.05  |                  |
| GARCH(1,1)-t               | 0.0534 ± 0.0046 | 0.0550 ± 0.0057 | 0.0618 ± 0.0115 | 1.08  | 18               |
| HMM(2)                     | 0.0579 ± 0.0052 | 0.0621 ± 0.0065 | 0.0580 ± 0.0058 | 0.97  | 17               |
| HMM(3)                     | 0.0319 ± 0.0035 | 0.0303 ± 0.0038 | 0.0286 ± 0.0041 | 0.99  | 32               |
| HMM(2)-t                   | 0.0106 ± 0.0015 | 0.0116 ± 0.0017 | 0.0150 ± 0.0023 | 1.00  | 40               |
| HMM(3)-t                   | 0.0167 ± 0.0019 | 0.0172 ± 0.0021 | 0.0198 ± 0.0026 | 0.99  | 39               |
| HMM(2)-t, matched variance | 0.0115 ± 0.0014 | 0.0123 ± 0.0016 | 0.0156 ± 0.0020 | 0.99  | 40               |
| HMM(3)-t, matched variance | 0.0170 ± 0.0018 | 0.0174 ± 0.0020 | 0.0198 ± 0.0024 | 0.99  | 39               |

With 2 regimes and Laplace shocks, which no model expects:

| Model                      | 1 day           | 5 days          | 21 days         | Level | Beats GARCH(1,1) |
| -------------------------- | --------------- | --------------- | --------------- | ----- | ---------------- |
| HistoricalVolatility(1000) | 0.2071 ± 0.0085 | 0.1732 ± 0.0075 | 0.0934 ± 0.0048 | 0.98  | 0                |
| EWMA(0.94)                 | 0.0915 ± 0.0046 | 0.1013 ± 0.0053 | 0.1487 ± 0.0083 | 1.00  | 3                |
| GARCH(1,1)                 | 0.0432 ± 0.0035 | 0.0400 ± 0.0035 | 0.0353 ± 0.0041 | 0.99  |                  |
| GARCH(1,1)-t               | 0.0858 ± 0.0078 | 0.1119 ± 0.0112 | 0.2042 ± 0.0230 | 1.35  | 5                |
| HMM(2)                     | 0.1112 ± 0.0080 | 0.1133 ± 0.0089 | 0.0805 ± 0.0061 | 0.95  | 0                |
| HMM(3)                     | 0.0540 ± 0.0056 | 0.0494 ± 0.0061 | 0.0405 ± 0.0053 | 0.95  | 15               |
| HMM(2)-t                   | 0.0342 ± 0.0056 | 0.0345 ± 0.0058 | 0.0318 ± 0.0043 | 1.15  | 27               |
| HMM(3)-t                   | 0.0221 ± 0.0024 | 0.0212 ± 0.0026 | 0.0201 ± 0.0028 | 0.99  | 35               |
| HMM(2)-t, matched variance | 0.0253 ± 0.0059 | 0.0253 ± 0.0061 | 0.0221 ± 0.0042 | 0.96  | 37               |
| HMM(3)-t, matched variance | 0.0221 ± 0.0025 | 0.0212 ± 0.0027 | 0.0201 ± 0.0029 | 0.97  | 35               |

With 2 regimes, when only the shocks of the calm one are extreme:

| Model                      | 1 day           | 5 days          | 21 days         | Level | Beats GARCH(1,1) |
| -------------------------- | --------------- | --------------- | --------------- | ----- | ---------------- |
| HistoricalVolatility(1000) | 0.2431 ± 0.0092 | 0.2031 ± 0.0082 | 0.1098 ± 0.0053 | 0.98  | 0                |
| EWMA(0.94)                 | 0.0993 ± 0.0031 | 0.1050 ± 0.0037 | 0.1450 ± 0.0068 | 1.01  | 0                |
| GARCH(1,1)                 | 0.0389 ± 0.0020 | 0.0361 ± 0.0020 | 0.0334 ± 0.0024 | 0.99  |                  |
| GARCH(1,1)-t               | 0.0396 ± 0.0017 | 0.0389 ± 0.0020 | 0.0455 ± 0.0045 | 1.05  | 18               |
| HMM(2)                     | 0.0335 ± 0.0034 | 0.0346 ± 0.0043 | 0.0378 ± 0.0045 | 1.00  | 26               |
| HMM(3)                     | 0.0119 ± 0.0015 | 0.0118 ± 0.0019 | 0.0147 ± 0.0022 | 1.00  | 38               |
| HMM(2)-t                   | 0.0101 ± 0.0010 | 0.0100 ± 0.0010 | 0.0129 ± 0.0016 | 1.08  | 40               |
| HMM(3)-t                   | 0.0122 ± 0.0015 | 0.0121 ± 0.0015 | 0.0149 ± 0.0018 | 1.05  | 39               |
| HMM(2)-t, matched variance | 0.0077 ± 0.0008 | 0.0080 ± 0.0007 | 0.0114 ± 0.0011 | 1.01  | 40               |
| HMM(3)-t, matched variance | 0.0111 ± 0.0012 | 0.0111 ± 0.0012 | 0.0143 ± 0.0015 | 1.02  | 39               |

With 3 regimes:

| Model                      | 1 day           | 5 days          | 21 days         | Level | Beats GARCH(1,1) |
| -------------------------- | --------------- | --------------- | --------------- | ----- | ---------------- |
| HistoricalVolatility(1000) | 0.3473 ± 0.0182 | 0.3169 ± 0.0168 | 0.2280 ± 0.0129 | 0.99  | 0                |
| EWMA(0.94)                 | 0.0512 ± 0.0024 | 0.0537 ± 0.0024 | 0.0773 ± 0.0042 | 1.02  | 2                |
| GARCH(1,1)                 | 0.0278 ± 0.0018 | 0.0293 ± 0.0021 | 0.0364 ± 0.0032 | 1.04  |                  |
| GARCH(1,1)-t               | 0.0275 ± 0.0018 | 0.0293 ± 0.0021 | 0.0375 ± 0.0035 | 1.03  | 23               |
| HMM(2)                     | 0.0788 ± 0.0062 | 0.0730 ± 0.0058 | 0.0598 ± 0.0049 | 0.97  | 3                |
| HMM(3)                     | 0.0162 ± 0.0027 | 0.0171 ± 0.0026 | 0.0210 ± 0.0024 | 0.99  | 34               |
| HMM(2)-t                   | 0.0827 ± 0.0072 | 0.0746 ± 0.0065 | 0.0555 ± 0.0046 | 0.95  | 3                |
| HMM(3)-t                   | 0.0188 ± 0.0038 | 0.0190 ± 0.0034 | 0.0217 ± 0.0027 | 0.99  | 34               |
| HMM(2)-t, matched variance | 0.0806 ± 0.0069 | 0.0726 ± 0.0061 | 0.0539 ± 0.0044 | 0.97  | 3                |
| HMM(3)-t, matched variance | 0.0184 ± 0.0036 | 0.0187 ± 0.0033 | 0.0214 ± 0.0026 | 0.99  | 34               |

With a GARCH(1,1), which has no regime:

| Model                      | 1 day           | 5 days          | 21 days         | Level | Beats GARCH(1,1) |
| -------------------------- | --------------- | --------------- | --------------- | ----- | ---------------- |
| HistoricalVolatility(1000) | 0.1423 ± 0.0147 | 0.1323 ± 0.0141 | 0.1014 ± 0.0119 | 0.97  | 0                |
| EWMA(0.94)                 | 0.0138 ± 0.0012 | 0.0172 ± 0.0016 | 0.0333 ± 0.0034 | 0.99  | 2                |
| GARCH(1,1)                 | 0.0043 ± 0.0008 | 0.0051 ± 0.0010 | 0.0083 ± 0.0018 | 0.98  |                  |
| GARCH(1,1)-t               | 0.0043 ± 0.0008 | 0.0051 ± 0.0010 | 0.0083 ± 0.0018 | 0.98  | 17               |
| HMM(2)                     | 0.0489 ± 0.0113 | 0.0471 ± 0.0111 | 0.0422 ± 0.0104 | 0.95  | 0                |
| HMM(3)                     | 0.0414 ± 0.0111 | 0.0405 ± 0.0110 | 0.0382 ± 0.0106 | 0.98  | 0                |
| HMM(2)-t                   | 0.0500 ± 0.0112 | 0.0482 ± 0.0110 | 0.0431 ± 0.0103 | 0.95  | 0                |
| HMM(3)-t                   | 0.0428 ± 0.0116 | 0.0419 ± 0.0116 | 0.0394 ± 0.0110 | 0.98  | 0                |
| HMM(2)-t, matched variance | 0.0500 ± 0.0112 | 0.0482 ± 0.0111 | 0.0431 ± 0.0104 | 0.94  | 0                |
| HMM(3)-t, matched variance | 0.0428 ± 0.0116 | 0.0420 ± 0.0116 | 0.0395 ± 0.0110 | 0.98  | 0                |

- With the right shocks and the right number of regimes, the model beats GARCH(1,1) in 40, 40 and 34
  markets out of 40.
- **When shocks are extreme, the model must expect them.** `HMM(2)` is then no better than GARCH(1,1),
  while `HMM(2)-t` loses five times less.
- **When shocks follow a distribution that no model expects, most of this gain is lost.** With Laplace
  shocks, `HMM(2)-t` loses three times more than with the shocks it expects, and beats GARCH(1,1) in 27
  markets out of 40. Its forecasts are 15% too high on average, and those of a GARCH(1,1) with Student t
  shocks 35%: see the [limits](#limits). Real shocks never follow the distribution of a model exactly.
- **A matched variance corrects part of it.** With Laplace shocks, `HMM(2)-t` then loses 0.025 instead of
  0.034, and beats GARCH(1,1) in 37 markets. It does not help `HMM(3)-t`, whose level was already
  right. When only the calm regime has extreme shocks, `HMM(2)-t` loses 0.008 instead of 0.010. When the
  shocks are those that the model expects, it costs a little: 0.0115 instead of 0.0106.
- When shocks are normal, Student t shocks cost little: nothing with 2 regimes, and 0.019 instead of 0.016
  with 3.
- With too few regimes, or on a market without regimes, the model is much worse than GARCH(1,1).
- No model is good everywhere. In its worst market, GARCH(1,1) loses 0.053 one day ahead, `HMM(3)-t`
  0.043 and `HMM(2)-t` 0.083. Nobody knows which one a real market looks like, so compare the models with
  `walk_forward`. GARCH(1,1) remains the reference to beat.

## How the parameters are found

The likelihood has several peaks. The search starts from 9 points, makes 10 steps of the algorithm of
Baum and Welch from each, then climbs from the 5 best with the exact slope of the likelihood. `nu` only
moves during the climb. An estimate is refused with a `ConvergenceError` when the slope is not zero at the
end, when one regime hardly moves, which happens when many returns are the same, or when `nu` is so low
that the shocks have no variance.

To test it, 40 other random starts look for a higher peak in each of 40 samples:

| Market                    | Model    | Misses the highest peak | Largest loss |
| ------------------------- | -------- | ----------------------- | ------------ |
| 2 regimes                 | HMM(2)   | 0%                      | 0.0          |
| 2 regimes                 | HMM(3)   | 35%                     | 2.5          |
| 2 regimes                 | HMM(4)   | 50%                     | 3.9          |
| 3 regimes                 | HMM(2)   | 0%                      | 0.0          |
| 3 regimes                 | HMM(3)   | 0%                      | 0.0          |
| 3 regimes                 | HMM(4)   | 22%                     | 1.1          |
| 2 regimes, extreme shocks | HMM(2)-t | 0%                      | 0.0          |
| 2 regimes, extreme shocks | HMM(3)-t | 35%                     | 2.2          |
| 2 regimes, extreme shocks | HMM(4)-t | 72%                     | 6.7          |

With as many regimes as the market, or fewer, no higher peak was found. With more, the likelihood has many
peaks of almost the same height, and the search often stops at a lower one. The loss is too small to
change the BIC: on 1,000 returns, a third regime must add 17 to the log-likelihood to be chosen, and a
fourth one 24.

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
- **The same shocks in every regime.** With Student t shocks, regimes
  [resist extreme days and last longer](https://econpapers.repec.org/RePEc:taf:quantf:v:11:y:2010:i:3:p:459-475).
  But a market could be more extreme in one regime than in another, and here `nu` is the same in all.
  `match_variance=True` then corrects the variances, but not the probabilities.
- **Student t shocks can set the variance at the wrong level.** With normal shocks, the variances of the
  regimes, weighted by their shares, are the variance of the returns. With Student t shocks, they depend on
  the tail that the model assumes, and the estimate is
  [wrong when the true tail is another one](https://econpapers.repec.org/RePEc:taf:jnlbes:v:32:y:2014:i:2:p:178-191).
  For Laplace shocks with a variance of 1, the most likely Student t distribution has a variance of 1.18.
  So better regimes do not always mean better forecasts. `GARCHModel(distribution="t")` has the same limit:
  with Laplace shocks, it loses twice as much as GARCH(1,1). `match_variance=True` gives each regime
  the variance of its own returns instead: every return of the estimation counts as much as it is likely to
  come from this regime. `parameters["factor[low]"]` is what multiplied the variance of the regime `low`.
  The probabilities of the regimes do not change.
- **Constant parameters.** On daily returns of the S&P 500, the estimates of such a model
  [change from one period to the next](https://econpapers.repec.org/RePEc:jae:japmet:v:13:y:1998:i:3:p:217-244).
- **No uncertainty on the parameters.** The probabilities are computed as if the estimates were the true
  values, so they look more certain than they are.
- **No asymmetry.** A loss and a gain of the same size have the same effect.

At least 100 returns are needed for each regime, and many more to see a regime begin several times: `began`
counts how often it did.
