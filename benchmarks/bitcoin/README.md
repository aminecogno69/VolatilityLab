# Bitcoin benchmark

Do 5-minute prices or machine learning forecast the volatility of bitcoin better than GARCH(1,1)?
Since September 2020, 5-minute prices do, for the next few days. Boosted trees add little to them.
Before that date, no model has a clear gain with QLIKE, the main score here.

![Gap of five models with GARCH(1,1) at three horizons, with 95% intervals. The models that read
5-minute prices are better the next day, and HAR-RV also over the next 5 days.](figure.png)

Here, a gap is clear when it is significant at 5%. With QLIKE, and squared returns to measure what
happened:

- **HAR-RV,** which reads 5-minute prices, beats GARCH(1,1) since September 2020: by 0.046 the next day
  and by 0.025 over the next 5 days. Over the next 21 days, its gain is not clear.
- **The high and the low of each day** already give more than half of that gain: 0.029 and 0.014. HAR-RV
  is still clearly better than this simpler model, at the three horizons.
- **Boosted trees** find almost nothing to correct in GARCH(1,1) when they only read daily returns. They
  bring no clear gain to HAR-RV either.
- **From November 2015 to September 2020,** no model has a clear gain. The gaps are also measured less
  precisely, so a real one could go unnoticed.

The gains are modest. A perfect forecast would lose as much as 0.046 if its volatility were always 17%
too high.

## The gaps

Gap of QLIKE with GARCH(1,1), for models estimated on the last 1,000 returns. Negative is better, and
bold gaps are significant at 5%.

The 2,256 forecasts since September 2020:

| Model                            | Next day   | Next 5 days | Next 21 days |
| -------------------------------- | ---------- | ----------- | ------------ |
| GARCH + trees                    | +0.001     | +0.001      | +0.000       |
| HAR on daily range               | **-0.029** | **-0.014**  | -0.000       |
| HAR-RV                           | **-0.046** | **-0.025**  | -0.005       |
| GARCH + trees on 5-minute prices | **-0.030** | -0.005      | -0.002       |
| HAR-RV + trees                   | **-0.040** | -0.012      | +0.001       |

The 1,764 forecasts before:

| Model                            | Next day | Next 5 days | Next 21 days |
| -------------------------------- | -------- | ----------- | ------------ |
| GARCH + trees                    | -0.001   | -0.000      | -0.006       |
| HAR on daily range               | +0.034   | +0.033      | -0.021       |
| HAR-RV                           | +0.040   | +0.042      | -0.019       |
| GARCH + trees on 5-minute prices | +0.049   | +0.083      | +0.095       |
| HAR-RV + trees                   | +0.029   | +0.031      | -0.016       |

## Do the trees improve HAR-RV?

Gap of QLIKE between HAR-RV with trees and HAR-RV alone:

| Forecasts            | Measured with     | Next day   | Next 5 days | Next 21 days |
| -------------------- | ----------------- | ---------- | ----------- | ------------ |
| Since September 2020 | Squared returns   | +0.006     | +0.013      | +0.006       |
| Since September 2020 | 5-minute variance | **-0.016** | -0.007      | +0.001       |
| Before               | Squared returns   | -0.011     | -0.011      | +0.003       |
| Before               | 5-minute variance | **-0.038** | **-0.055**  | -0.029       |

The answer depends on the measure. Squared returns are right on average, but so noisy that they can
miss a small gain. The 5-minute variance is less noisy, but it is too high when trades are rare, and a
model that reads it can learn that error too. With QLIKE, the trees only have clear gains with the
second one.

## Could it be luck?

- Without any real gap, one test in twenty is still significant. After
  [Holm's correction](https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method) for the 30
  comparisons with GARCH(1,1) above, 2 gains remain: those of HAR-RV since September 2020, for the next
  day and for the next 5 days.
- The gain of HAR-RV is stable since then. For the next day, its QLIKE is the lower one in each year
  from 2021 to 2026. From 2016 to 2020, it is in 2 years of 5.
- When the models are estimated on every past return, HAR-RV beats GARCH(1,1) at the three horizons
  since September 2020, by 0.071, 0.042 and 0.040. It still has no clear gain before.
- The squared error (MSE) depends mostly on the few most volatile days, and it gives another picture.
  With models estimated on the last 1,000 returns, HAR-RV has no clear gain since September 2020.
  Before, it has none for the next day, but its error is 7% lower over the next 5 days and 21% lower
  over the next 21. Over 21 days, the four other models also have a clear gain before September 2020,
  from 10% for GARCH + trees to 22% for HAR-RV + trees. [GARCH(1,1) itself](#limits) explains a part
  of it.

The [report](report.md) gives every p-value, the results of each year, and the set of models that could
be the best one.

## Protocol

- **Models:** [Volatility models](../../docs/models.md) gives their formulas. GARCH(1,1) has a constant
  mean and normal shocks. HAR has lags of 1, 5 and 22 days. HAR on daily range reads the open, the
  high, the low and the close of each day, and HAR-RV the sum of the squared 5-minute returns.
- **Trees:** boosted decision trees multiply the forecast of a model by a factor. When they find nothing
  to correct, the forecast stays the same.
- **Forecasts:** mean variance of the next 1, 5 and 21 days, made every day at midnight UTC with only
  the prices known at that time.
- **Estimation:** every 21 days.
- **What happened** is measured with squared returns, and with the 5-minute variance multiplied by a
  constant so that both have the same mean.
- **Tests:** Diebold-Mariano, as described in [Comparing models](../../docs/comparison.md).
- **Costs:** none, because nothing is traded. This is not a trading performance.
- **Software:** the report gives the versions.

## Data and licence

- Price of bitcoin in US dollars on Bitstamp, every minute from March 2013 to November 2026, in the
  version `bitstamp-btcusd-1m-2026-11` of
  [ff137/bitstamp-btcusd-minute-data](https://github.com/ff137/bitstamp-btcusd-minute-data).
- Until 7 January 2025: "Zielak (mczielinski), Bitcoin Historical Data, Kaggle", under CC BY-SA 4.0.
- After that date: "Bitstamp BTC/USD minute data, github.com/ff137/bitstamp-btcusd-minute-data", under
  CC BY 4.0.

Everything in this folder is derived from these prices, and is under the
[CC BY-SA 4.0](LICENSE.md) licence. The code of VolatilityLab is under Apache-2.0. No price is
distributed here, only statistics about them.

## Limits

- The library was developed with the prices of this exchange at hand, until 21 December 2026. HAR works
  on the variance and not on its logarithm, and the trees end with a line that corrects their level,
  partly because of what they gave here. Only later prices can give a fully independent test.
- This is one asset on one exchange. It says nothing about the others.
- The results do not say why the two periods differ. In the prices of the first one, 17% of the
  minutes have no trade, against 2% since 2018.
- Volatility is never observed, and its measures are noisy: a real gap can go unnoticed.
- Forecasts of 21 days overlap: 1,000 of them hold fewer than 50 independent ones.
- On 3 of its 108 estimations since September 2020, in early 2024, GARCH(1,1) stops at parameters that
  are not the most likely ones. The most likely ones hardly react to the last returns. With them, the
  gain of HAR-RV would be a little larger.
- On 31 of its 85 estimations before September 2020, GARCH(1,1) has a persistence of 1.0000, so its
  forecasts never return to an average level. More than half of the gains of the other models with the
  squared error, over 21 days, come from the forecasts of these estimations. The report only warns when
  the persistence is not below 1 at all, and this count depends on the computer: 18 here, and 13 with
  one thread per process.
- Other settings, such as lags made for a market that never closes, can change the ranking.
- Nobody outside the project has validated these results.

## Run it yourself

From a clone of the repository:

```bash
uv run --extra ml experiments/volatility_forecasting/bitcoin_benchmark.py
```

It downloads 150 MB, always the same version of the prices, and runs for about twelve minutes on four
cores. Another computer can change the last digits of its report and of its tables. We ran it again
with one thread per process, and no score of this page changed.

[results.csv](results.csv) holds every score. `bitcoin_benchmark_page.py`, in the same folder as the
script, draws the figure and prints the tables from it.
