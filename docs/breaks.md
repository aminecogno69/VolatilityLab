# Volatility breaks

The volatility of a market can change for good, after a crisis, a new rule or the arrival of other
traders. `BreakModel` is a GARCH(1,1) whose long-run variance takes a new level at a few dates. It finds
these dates in past returns, and tells how precise they are.

A GARCH that ignores a break looks more persistent than it is ([Lamoureux and Lastrapes,
1990](https://econpapers.repec.org/RePEc:bes:jnlbes:v:8:y:1990:i:2:p:225-34)). It takes a lasting change
for shocks that hardly fade.

The breaks of a real market are never known. This example invents one whose volatility doubles on
2004-10-18, to compare the answer with the truth:

```python
from volatilitylab.regimes import BreakModel, simulate_breaks

market = simulate_breaks(2500, variances=[1e-4, 4e-4], breaks=[1250], nu=5, seed=1)
returns = market["return"]

fit = BreakModel().fit(returns)
print(fit.breaks.round({"gain": 1}))
print(fit.periods.round({"variance": 6, "level": 6}))
print(f"{fit.diagnostics.persistence_without_breaks:.3f} without the break")
print(f"{fit.diagnostics.persistence:.3f} with it")
```

```text
            date   earliest     latest  gain
break                                       
1     2004-10-06 2004-09-01 2005-01-26  23.7
            start        end  returns  variance     level
period                                                   
1      2000-01-03 2004-10-05     1242  0.000080  0.000092
2      2004-10-06 2009-07-31     1258  0.000596  0.000526
0.994 without the break
0.975 with it
```

- `date` is the first day of the new level. Any date from `earliest` to `latest` explains the returns
  almost as well, so never quote `date` alone.
- `gain` tells how much the BIC would rise without this break, the other breaks keeping their dates. With
  several breaks, it can be high for each of them although all of them together bring little. So first look at
  the total gain, `diagnostics.bic_without_breaks - diagnostics.bic`. Under 5, the breaks are
  [doubtful](#does-it-see-breaks-that-do-not-exist).
- `variance` is the variance of the returns of the period, and `level` the one that the forecasts go back
  to. The true levels are 0.0001 and 0.0004, and the true persistence is 0.98.

## Break or regime?

| | [`RegimeModel`](regimes.md) | `BreakModel` |
| --- | --- | --- |
| A level | comes back again and again | never comes back |
| It lasts | days or weeks | at least 125 returns, often years |
| Until the next change | the variance is constant | the variance follows a GARCH |
| Use it to | forecast a market that switches | describe a long history, or forecast after a lasting change |

## Hindsight

`fit.breaks` uses every return, later ones included. **A chart of these breaks does not show what could
be known at the time.** A break is only visible once `minimum` returns have followed it, 125 by default.

`walk_forward` compares the forecasts of this model with the others, and only gives it past returns:

```python
from volatilitylab.forecasting import walk_forward
from volatilitylab.volatility import GARCHModel

result = walk_forward([GARCHModel(), BreakModel()], returns, refit_every=63).evaluate()
print(result.diebold_mariano("GARCH(1,1)-t with breaks", "GARCH(1,1)"))
```

```text
GARCH(1,1)-t with breaks against GARCH(1,1): QLIKE difference -0.01845, t = -0.92, p = 0.364, 1500 forecasts
```

A negative difference means that `BreakModel` loses less. With `p = 0.364`, it could be luck.

## The model

```text
return[t] = mu + sqrt(level[t] * h[t]) * z[t]
h[t+1] = 1 - alpha - beta + (alpha * z[t]² + beta) * h[t]
```

- `level` is the long-run variance of the period between two breaks, and `h` moves around 1. Everything
  else stays the same in every period.
- The shocks `z` follow a Student t distribution with variance 1, so an extreme day is not a break.
- `mu` is the mean of the returns. It is not estimated with the rest, so the most volatile periods decide it.
  When the volatility changes a lot, for example tenfold, `BreakModel(mean="zero")` is safer.
- **The factor.** A Student t distribution with the wrong tail puts the level too high or too low. So a
  `factor` for each period multiplies its variances, and its squared shocks then have a mean of 1.
- **Several days ahead, this is an approximation.** Shocks with another mean also change the persistence,
  from `alpha + beta` to `factor * alpha + beta`. The forecasts keep `alpha + beta`. We tried the other one
  on invented markets: one period measures its factor so badly that some forecasts then grew without end. The
  cost is a long forecast that goes to a wrong level when the shocks do not follow a Student t distribution.

## How the breaks are found

- **Search.** Dynamic programming, as in [Bai and Perron
  (2003)](https://econpapers.repec.org/RePEc:jae:japmet:v:18:y:2003:i:1:p:1-22), reads every date and
  gives the best breaks for each number of breaks. It is approximate, because a GARCH remembers the
  previous period. So each break is then moved to the date with the highest likelihood, and the levels,
  `alpha`, `beta` and `nu` are estimated again.
- **Number of breaks.** The one with the lowest BIC, after [Yao
  (1988)](https://econpapers.repec.org/RePEc:eee:stapro:v:6:y:1988:i:3:p:181-189). A break costs two
  parameters: its date and its new level. If the answer has `maximum` breaks, 8 by default, there may be
  more: raise it.
- **Precision of a date.** `earliest` and `latest` are the first and the last date whose likelihood is
  close to the highest one. The limit comes from [Eo and Morley
  (2015)](https://econpapers.repec.org/RePEc:wly:quante:v:6:y:2015:i:2:p:463-497), for a confidence of
  95%. The other breaks keep their dates.

An estimate takes about a second for ten years of daily returns. The search is approximate, so it can
miss the best dates, mostly when there are few returns.

## Test on markets whose breaks are known

`experiments/regimes/known_breaks.py` invents markets, and compares the answers with the truth. These
are not results on real prices.

### Does it see breaks that do not exist?

The table gives the share of 200 markets without any break where each method sees one. The first three
methods are tests of the squared returns, made to be wrong 5% of the time.

| Market                     | Returns | Inclán and Tiao | Sansó and others | Shao and Zhang | BreakModel | Gain above 5 |
| -------------------------- | ------- | --------------- | ---------------- | -------------- | ---------- | ------------ |
| Constant                   | 1,000   | 4%              | 4%               | 7%             | 0%         | 0%           |
| Constant                   | 2,500   | 5%              | 5%               | 6%             | 0%         | 0%           |
| Constant, extreme shocks   | 1,000   | 52%             | 6%               | 8%             | 0%         | 0%           |
| Constant, extreme shocks   | 2,500   | 47%             | 4%               | 4%             | 0%         | 0%           |
| GARCH(1,1)                 | 1,000   | 94%             | 43%              | 13%            | 7%         | 1%           |
| GARCH(1,1)                 | 2,500   | 100%            | 41%              | 10%            | 4%         | 0%           |
| GARCH(1,1), extreme shocks | 1,000   | 99%             | 41%              | 21%            | 4%         | 2%           |
| GARCH(1,1), extreme shocks | 2,500   | 100%            | 26%              | 8%             | 1%         | 0%           |
| GARCH(1,1), slower         | 1,000   | 96%             | 76%              | 33%            | 16%        | 2%           |
| GARCH(1,1), slower         | 2,500   | 100%            | 78%              | 20%            | 7%         | 2%           |
| 2 regimes                  | 1,000   | 93%             | 26%              | 8%             | 6%         | 1%           |
| 2 regimes                  | 2,500   | 98%             | 18%              | 7%             | 2%         | 0%           |
| Slow moves                 | 1,000   | 98%             | 56%              | 28%            | 30%        | 10%          |
| Slow moves                 | 2,500   | 100%            | 64%              | 22%            | 46%        | 28%          |

Extreme shocks follow a Student t distribution with 5 degrees of freedom. The persistence of the GARCH
is 0.98, and 0.995 for the slower one. `2 regimes` goes back and forth between two levels, as in
[Volatility regimes](regimes.md).

- **The usual tests take the clusters of a GARCH for breaks.** The one of [Inclán and Tiao
  (1994)](https://doi.org/10.1080/01621459.1994.10476824) expects independent normal returns. The one of
  [Sansó, Aragó and Carrion](https://ideas.repec.org/p/ubi/deawps/5.html) allows for clusters, but not
  for clusters that last this long.
- With a constant volatility and normal returns, the three tests are wrong about as often as they should
  be.
- **`BreakModel` is wrong in 1% to 16% of the GARCH markets**, most often with few returns and a slow
  volatility.
- The last column counts the markets where the breaks improve the BIC by more than 5. This gain is
  `fit.diagnostics.bic_without_breaks - fit.diagnostics.bic`. It happens in at most 2% of the GARCH
  markets, so a smaller gain means a doubtful break.
- **Slow moves look like breaks.** In the last market nothing changes for good. The logarithm of its
  variance is the sum of three parts, which lose half of their value in 5, 25 and 250 days. With 2,500
  returns, the model sees a break in 46% of these markets, and the gain is above 5 in 28% of them.

Real markets often have such slow moves. So **a break found on real prices sums up the past. It does not
prove that something changed that day.**

### Does it find the true breaks?

Each line comes from 200 markets of 2,500 returns, which follow a GARCH(1,1) with extreme shocks. The
last three columns only count the markets with the right number of breaks. `Inside` is the share of the
true dates between `earliest` and `latest`, and `Width` the days between the two. `Width` and `Date off
by` are medians. In the lines that do not add up to 100%, the other markets have one break instead of
two.

| Volatility                    | No break | Right number | Too many | Gain above 5 | Date off by | Inside | Width    |
| ----------------------------- | -------- | ------------ | -------- | ------------ | ----------- | ------ | -------- |
| 1.5 times, halfway            | 36%      | 58%          | 6%       | 39%          | 79 days     | 86%    | 464 days |
| 2 times, halfway              | 0%       | 96%          | 4%       | 92%          | 11 days     | 90%    | 196 days |
| 3 times, halfway              | 0%       | 95%          | 5%       | 100%         | 2 days      | 96%    | 34 days  |
| 2 times, since the last fifth | 16%      | 81%          | 3%       | 42%          | 12 days     | 88%    | 154 days |
| 2 times, for one fifth        | 68%      | 28%          | 2%       | 12%          | 17 days     | 84%    | 100 days |
| 3 times, for one fifth        | 8%       | 88%          | 2%       | 70%          | 2 days      | 94%    | 34 days  |

- A volatility that doubles for good halfway is always seen. When only 500 returns follow the break, it
  is missed in 16% of the markets.
- **Smaller and shorter breaks are often missed**: one rise of 50% out of three, and two doublings out
  of three when they only last 500 days. A GARCH explains them almost as well.
- The true date is between `earliest` and `latest` 84% to 96% of the time, instead of 95%. The interval
  is right when the volatility triples, and a little too short for smaller breaks.
- The date is only precise for large breaks. The interval covers 34 days when the volatility triples,
  and 100 to 200 days when it doubles.

### Are the forecasts better?

The table gives the QLIKE that each model loses against the best possible forecast, which knows the true
market but not its future breaks. Zero is perfect. There are 500 forecasts in each of 100 markets, and
`±` is the standard error of the mean. The volatility doubles or halves 250 days before the first
forecast, or doubles 100 days after it.

One day ahead:

| Model                    | Estimated on | No break        | Doubled before  | Halved before   | Doubles after   |
| ------------------------ | ------------ | --------------- | --------------- | --------------- | --------------- |
| GARCH(1,1)               | last 1,000   | 0.0103 ± 0.0009 | 0.0263 ± 0.0016 | 0.0185 ± 0.0020 | 0.0556 ± 0.0030 |
| GARCH(1,1)-t             | last 1,000   | 0.0071 ± 0.0006 | 0.0225 ± 0.0014 | 0.0142 ± 0.0012 | 0.0488 ± 0.0026 |
| GARCH(1,1)               | every return | 0.0083 ± 0.0007 | 0.0282 ± 0.0016 | 0.0203 ± 0.0022 | 0.0574 ± 0.0031 |
| GARCH(1,1)-t             | every return | 0.0057 ± 0.0005 | 0.0253 ± 0.0015 | 0.0160 ± 0.0014 | 0.0514 ± 0.0027 |
| GARCH(1,1)-t with breaks | every return | 0.0084 ± 0.0010 | 0.0188 ± 0.0016 | 0.0187 ± 0.0017 | 0.0505 ± 0.0026 |

21 days ahead:

| Model                    | Estimated on | No break        | Doubled before  | Halved before   | Doubles after   |
| ------------------------ | ------------ | --------------- | --------------- | --------------- | --------------- |
| GARCH(1,1)               | last 1,000   | 0.0181 ± 0.0014 | 0.0504 ± 0.0029 | 0.0394 ± 0.0038 | 0.1141 ± 0.0073 |
| GARCH(1,1)-t             | last 1,000   | 0.0147 ± 0.0012 | 0.0470 ± 0.0028 | 0.0360 ± 0.0032 | 0.1009 ± 0.0062 |
| GARCH(1,1)               | every return | 0.0147 ± 0.0014 | 0.0567 ± 0.0032 | 0.0430 ± 0.0040 | 0.1195 ± 0.0077 |
| GARCH(1,1)-t             | every return | 0.0123 ± 0.0012 | 0.0541 ± 0.0032 | 0.0406 ± 0.0034 | 0.1077 ± 0.0067 |
| GARCH(1,1)-t with breaks | every return | 0.0161 ± 0.0020 | 0.0372 ± 0.0031 | 0.0356 ± 0.0032 | 0.1026 ± 0.0059 |

63 days ahead:

| Model                    | Estimated on | No break        | Doubled before  | Halved before   | Doubles after   |
| ------------------------ | ------------ | --------------- | --------------- | --------------- | --------------- |
| GARCH(1,1)               | last 1,000   | 0.0355 ± 0.0031 | 0.0903 ± 0.0058 | 0.0807 ± 0.0067 | 0.2264 ± 0.0159 |
| GARCH(1,1)-t             | last 1,000   | 0.0317 ± 0.0029 | 0.0843 ± 0.0052 | 0.0863 ± 0.0070 | 0.2003 ± 0.0137 |
| GARCH(1,1)               | every return | 0.0289 ± 0.0029 | 0.1018 ± 0.0066 | 0.0895 ± 0.0072 | 0.2406 ± 0.0173 |
| GARCH(1,1)-t             | every return | 0.0269 ± 0.0027 | 0.0978 ± 0.0064 | 0.0993 ± 0.0077 | 0.2176 ± 0.0153 |
| GARCH(1,1)-t with breaks | every return | 0.0302 ± 0.0037 | 0.0683 ± 0.0061 | 0.0673 ± 0.0061 | 0.2017 ± 0.0120 |

The next table is about `Slow moves`, the market whose volatility never takes a new level. Its best
possible forecast knows the three parts of the volatility on each day.

| Model                    | Estimated on | 1 day           | 21 days         | 63 days         |
| ------------------------ | ------------ | --------------- | --------------- | --------------- |
| GARCH(1,1)               | last 1,000   | 0.1308 ± 0.0029 | 0.0806 ± 0.0030 | 0.0714 ± 0.0039 |
| GARCH(1,1)-t             | last 1,000   | 0.1304 ± 0.0028 | 0.0807 ± 0.0029 | 0.0719 ± 0.0039 |
| GARCH(1,1)               | every return | 0.1303 ± 0.0028 | 0.0797 ± 0.0029 | 0.0697 ± 0.0039 |
| GARCH(1,1)-t             | every return | 0.1300 ± 0.0027 | 0.0804 ± 0.0029 | 0.0714 ± 0.0039 |
| GARCH(1,1)-t with breaks | every return | 0.1351 ± 0.0034 | 0.0933 ± 0.0047 | 0.0917 ± 0.0070 |

Here are the markets, out of 100, where `BreakModel` loses less than each other model, 63 days ahead:

| Model        | Estimated on | No break | Doubled before | Halved before | Doubles after | Slow moves |
| ------------ | ------------ | -------- | -------------- | ------------- | ------------- | ---------- |
| GARCH(1,1)   | last 1,000   | 71       | 69             | 56            | 57            | 37         |
| GARCH(1,1)-t | last 1,000   | 66       | 69             | 58            | 45            | 41         |
| GARCH(1,1)   | every return | 63       | 77             | 64            | 64            | 36         |
| GARCH(1,1)-t | every return | 60       | 78             | 67            | 50            | 50         |

- **After a past break, the forecasts are better.** Over 63 days, `BreakModel` loses 17% to 33% less
  than the other models on average, but it does not win everywhere: in 56 to 78 markets out of 100. One
  day ahead, it is only clearly better when the volatility has doubled.
- Keeping only the last 1,000 returns also helps a GARCH after a break, but less.
- **When the volatility only moves slowly, the forecasts are worse.** `BreakModel` takes some passing
  moves for lasting ones, and loses 28% to 32% more than the other models over 63 days.
- **Without any break, it costs a little**: 0.0161 instead of 0.0123 over 21 days, against the same
  GARCH estimated on every return.
- **Nobody sees a break coming.** When the volatility doubles after the first forecasts, every model
  loses 2 to 3 times more over 63 days than after a past break.

One sudden change that lasts is the best case for this model, and slow moves are a bad one. Real prices
can have both. So compare these forecasts with those of a GARCH before you use them.

## Limits

- **Small breaks are missed.** So `BreakModel` never proves that the volatility did not change.
- **Slow moves give breaks too**, and then worse forecasts than those of a GARCH. They are hard to tell
  apart: [Granger and Hyung (1999)](https://escholarship.org/uc/item/4d60t4jh) show that a few breaks
  can look like a very long memory, and the first table above shows the reverse.
- **A level is hard to measure when the persistence is close to 1.** The variance hardly goes back to
  it, so the returns say little about it, and long forecasts drift towards a wrong one. Compare `level`
  and `variance` in `fit.periods` before you trust them.
- **Only the level changes.** A break of `alpha` or `beta` is not looked for, and can look like a break
  of the level.
- **No forecast of the next break.** The model expects the last level to stay forever.
- **The parameters look too certain.** The forecasts and the dates are computed as if the number of
  breaks was known.
- **No asymmetry.** A loss and a gain of the same size have the same effect.
