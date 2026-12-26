# GARCH benchmark

Does a more complex model forecast daily volatility better than GARCH(1,1)? On stocks, GJR-GARCH
does, for the next few sessions. On the euro and the yen, no model does.

![Gap of three models with GARCH(1,1) on six assets, with 95% intervals. The gaps below zero whose interval
excludes zero are all on stocks.](assets/garch-benchmark.png)

Here, a model beats another one when the gap is significant at 5%. With the QLIKE score:

- **One session ahead, on stocks,** GJR-GARCH beats GARCH(1,1) in 7 of 8 comparisons. There are four
  regions, and models estimated either on the last 1,000 returns or on every past return. The
  exception is Europe with the last 1,000 returns.
- **Further ahead, the gain fades:** 5 of 8 comparisons at five sessions, and 0 of 8 at 21.
- **On the euro and the yen,** no model beats GARCH(1,1) at any horizon.
- **The two simple averages,** EWMA and historical volatility, never beat it, even on stocks.

With the squared error (MSE), GJR-GARCH wins 3 of 8 comparisons one session ahead. That score depends
mostly on the few most volatile periods, so it separates the models less well.

These counts come from the usual test alone. Of the 12 gains of GJR-GARCH with QLIKE, 8 also pass
[two more cautious tests](#which-gaps-can-be-trusted).

The gains are modest. The largest one in the figure is 0.035. A perfect forecast would lose as much
if its volatility were always 15% too high.

[Hansen and Lunde (2005)](https://econpapers.repec.org/RePEc:jae:japmet:v:20:y:2005:i:7:p:873-889)
compared 330 models and found the same split: nothing beat GARCH(1,1) on an exchange rate, while
models that react more to losses did on the IBM stock.

## One session ahead

Gap of QLIKE with GARCH(1,1), for models estimated on the last 1,000 returns. Negative is better, and
bold gaps are significant at 5%.

| Asset               | GJR-GARCH  | EGARCH | APARCH     | EWMA       | Historical |
| ------------------- | ---------- | ------ | ---------- | ---------- | ---------- |
| US stocks           | **-0.031** | -0.016 | **-0.035** | **+0.034** | **+0.085** |
| European stocks     | -0.010     | -0.000 | -0.009     | +0.013     | **+0.063** |
| Japanese stocks     | **-0.014** | +0.005 | **-0.017** | **+0.033** | **+0.076** |
| Asia-Pacific stocks | **-0.014** | -0.001 | **-0.015** | **+0.019** | **+0.075** |
| Euro                | +0.002     | +0.005 | +0.005     | +0.007     | **+0.055** |
| Yen                 | -0.002     | +0.013 | +0.001     | -0.031     | +0.019     |

## By horizon

Each number counts the comparisons where a model is significantly better (+) or worse (-) than
GARCH(1,1), at 1, 5 and 21 sessions. On stocks, each cell covers 8 comparisons:

| Model      | QLIKE, 1 | QLIKE, 5 | QLIKE, 21 | MSE, 1 | MSE, 5 | MSE, 21 |
| ---------- | -------- | -------- | --------- | ------ | ------ | ------- |
| GJR-GARCH  | +7       | +5       | 0         | +3     | +1     | +1      |
| EGARCH     | +4       | +3       | 0         | +1     | 0      | +1      |
| APARCH     | +7       | +4       | 0         | +4     | +5     | +2      |
| EWMA       | -7       | -8       | -5        | -3     | -3     | -1      |
| Historical | -8       | -8       | -8        | -6     | -6     | -4      |

On the euro and the yen, each cell covers 4 comparisons:

| Model      | QLIKE, 1 | QLIKE, 5 | QLIKE, 21 | MSE, 1 | MSE, 5 | MSE, 21 |
| ---------- | -------- | -------- | --------- | ------ | ------ | ------- |
| GJR-GARCH  | 0        | 0        | 0         | 0      | 0      | 0       |
| EGARCH     | 0        | 0        | 0         | 0      | 0      | 0       |
| APARCH     | 0        | 0        | -1        | 0      | 0      | 0       |
| EWMA       | -1       | -1       | -1        | -1     | -1     | -1      |
| Historical | -3       | -3       | -3        | -4     | -3     | -2      |

## Which gaps can be trusted?

The usual test finds false gaps when returns are extreme, or when the forecasts of two models stay
apart for months. Here, a gap only counts when the three tests of `compare` agree and no criterion
says that inference is not reliable. [Which test to trust](accuracy-tests.md) explains them.

Each cell gives the gaps with GARCH(1,1) that remain, out of those that the usual test finds with
QLIKE on the six assets:

| Model      | Gap  | 1 session | 5 sessions | 21 sessions |
| ---------- | ---- | --------- | ---------- | ----------- |
| GJR-GARCH  | gain | 5 of 7    | 3 of 5     | 0 of 0      |
| EGARCH     | gain | 3 of 4    | 2 of 3     | 0 of 0      |
| APARCH     | gain | 4 of 7    | 3 of 4     | 0 of 0      |
| APARCH     | loss | 0 of 0    | 0 of 0     | 0 of 1      |
| EWMA       | loss | 7 of 8    | 6 of 9     | 3 of 6      |
| Historical | loss | 11 of 11  | 11 of 11   | 11 of 11    |

The gains that remain are on the stocks of the US, Japan and Asia-Pacific. In Europe, no gain passes
the three tests. The other gaps are not proved false: the data cannot tell.

## Could it be luck?

- Without any real gap, one test in twenty is still significant, and [often more](accuracy-tests.md) when returns
  are extreme and one model is too low, or when gaps last. After
  [Holm's correction](https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method) for the 180 QLIKE
  comparisons, 9 gains remain, all of them on stocks, one session ahead.
- The comparisons are not separate proofs. The two estimations use the same returns, and stock markets
  often move together.
- The gain of GJR-GARCH on stocks is stable. One session ahead, its QLIKE is the lower one in 29 of 32
  cases when the years are split into four periods.
- A larger gap can still be luck. On the yen, EWMA is ahead by 0.031 with the last 1,000 returns, but
  the p-value is 0.303, and GARCH(1,1) is ahead with every past return.

The [report](https://github.com/aminecogno69/VolatilityLab/blob/main/experiments/volatility_forecasting/published/report.md)
also gives the p-values, the results of each period, and the set of models that could be the best one
for each asset.

## One estimate can decide

On Japanese stocks, one session ahead and with the last 1,000 returns, APARCH now beats GARCH(1,1) and
EGARCH no longer does. It was the other way round in the
[results of version 0.2.0](https://github.com/aminecogno69/VolatilityLab/blob/v0.2.0/docs/garch-benchmark.md).
Most of both changes comes from one estimate, made on 22 July 2024, two weeks before the crash of
5 August 2024:

- **EGARCH:** several searches found slightly more likely parameters. For the day of the crash, they
  forecast a volatility of 1.1%, instead of 1.9%.
- **APARCH:** a power of at least 1 gives less likely parameters. They forecast 1.9%, instead of 1.2%.

So a more likely estimate is not always a better forecast, and a few days can decide a comparison over
25 years. All of these days stay in the results. As a check only, without the five dates that moved
most for each model, both beat GARCH(1,1) in both versions.

## Protocol

- **Models:** GARCH(1,1), GJR-GARCH(1,1,1), EGARCH(1,1,1), APARCH(1,1,1), EWMA with a decay of 0.94,
  and the historical volatility of the last 21 sessions. [Econometric models](models.md) gives their
  formulas.
- **Forecasts:** mean variance of the next 1, 5 and 21 sessions, made every session with only the
  returns known that day.
- **Estimation:** every 21 sessions, with a constant mean and normal shocks. It changed after earlier runs
  on these assets, but no score of this page chose any of the changes. The
  [limits of EGARCH](models.md#estimation) were chosen because it had no usable estimate for US stocks from
  1990 to 1994. The returns are now divided by their standard deviation, because the estimates depended on
  their unit. The parameters are now [searched several times](models.md#several-searches), because one
  search could stop at a poor estimate. The [power of APARCH](models.md#the-power-of-an-aparch) is now at
  least 1.
- **What happened** is measured with squared returns, because these sources have no high and no low.
- **Tests:** Diebold-Mariano against GARCH(1,1), as described in [Evaluating forecasts](comparison.md), then
  the three tests of `compare`.
- **Costs:** none, because nothing is traded. This is not a trading performance.
- **Software:** volatilitylab 0.3.0. The report gives the other versions.

## Data

| Asset               | First forecast | Last forecast | Forecasts |
| ------------------- | -------------- | ------------- | --------- |
| US stocks           | 1994-06-14     | 2025-12-30    | 7,941     |
| European stocks     | 1994-05-23     | 2025-12-30    | 8,111     |
| Japanese stocks     | 2001-01-26     | 2025-12-29    | 6,107     |
| Asia-Pacific stocks | 1994-05-13     | 2025-12-30    | 8,164     |
| Euro                | 2002-11-27     | 2025-12-30    | 5,912     |
| Yen                 | 2002-11-27     | 2025-12-30    | 5,912     |

- **Stocks:** daily return of all the stocks of each region, weighted by value, with dividends and in
  US dollars, from the
  [data library of Kenneth R. French](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
  Asia-Pacific excludes Japan.
- **Euro and yen,** in US dollars. Source: ECB statistics,
  [euro reference rates](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html).

No market data is distributed here, only statistics about it.

Until version 0.2.0, this page also had bitcoin, where no model beat GARCH(1,1) with QLIKE. It was
removed because its source, Coin Metrics, excludes commercial use, while the licence of VolatilityLab
allows it. Bitcoin now has
[its own benchmark](https://github.com/aminecogno69/VolatilityLab/blob/main/benchmarks/bitcoin/README.md),
on other prices.

## Limits

- Volatility is never observed, and squared returns are a noisy measure of it: a real gap can go
  unnoticed.
- Europe and Asia-Pacific mix several exchanges. When only some of them are open, the return mixes new
  and old prices. The dollar also adds currency moves to the stocks outside the US.
- The models see the latest version of each return, even if it was corrected later.
- The assets were chosen today. Markets that disappeared are not represented.
- Forecasts of 21 sessions overlap: 1,000 of them hold fewer than 50 independent ones.
- Other settings, such as Student t shocks or another window, can change the ranking.
- Nothing proves that an estimate is the best one possible, even after several searches. A more likely
  estimate does not always forecast better.
- Nobody outside the project has validated these results.

## Run it yourself

From a clone of the repository:

```bash
uv run experiments/volatility_forecasting/garch_benchmark.py
```

It downloads the files, runs for about 15 minutes on a recent laptop, and writes the same report and
table. The files are updated regularly, so small differences are normal. The report gives the SHA-256 of
the ones used here, and the published
[results.csv](https://github.com/aminecogno69/VolatilityLab/blob/main/experiments/volatility_forecasting/published/results.csv)
holds every score. `garch_benchmark_page.py`, in the same folder, draws the figure and prints the
tables from it.

To see what changed between these results and yours, score by score and conclusion by conclusion:

```bash
uv run experiments/volatility_forecasting/benchmark_changes.py garch-benchmark/results.csv
```
