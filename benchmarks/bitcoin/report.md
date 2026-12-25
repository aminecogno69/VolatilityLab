# Bitcoin benchmark

Do intraday prices or machine learning forecast the volatility of bitcoin better than GARCH(1,1)?

## Protocol

- **Data:** price of bitcoin in US dollars on Bitstamp, every minute, from version `bitstamp-btcusd-1m-2026-11` of
  https://github.com/ff137/bitstamp-btcusd-minute-data, with its list of outages.
- **Licence of the data and of these results:** CC BY-SA 4.0. Credits: "Zielak (mczielinski), Bitcoin Historical Data, Kaggle" until 7 January 2025 (CC BY-SA 4.0), then "Bitstamp BTC/USD minute data, github.com/ff137/bitstamp-btcusd-minute-data" (CC BY 4.0).
- **Returns:** from midnight to midnight, UTC.
- **Forecasts:** mean variance of the next 1, 5 and 21 days, made every day with only the prices
  known that day.
- **Models that read daily returns:** `GARCH(1,1)`, the reference, and `GARCH(1,1) + trees`.
- **Model that reads the open, high, low and close of each day:** `HAR(1,5,22) on range`.
- **Models that read the sum of the squared 5-minute returns of each day:** `HAR(1,5,22) on 5-minute variance`,
  known as HAR-RV, `GARCH(1,1) + trees on 5-minute variance` and `HAR(1,5,22) on 5-minute variance + trees`.
- **Trees:** boosted decision trees correct the forecasts of a model. When they find nothing to
  correct, the forecasts stay the same and the gap is zero.
- **Estimation:** every 21 days, on the last 1,000 returns. A second run uses every past
  return.
- **What happened** is measured with squared returns, and with the 5-minute variance multiplied by a
  factor that gives it the same level. Each forecast has its own factor: the ratio of the two means
  over the returns that its models could use. Later prices never change it.
- **Scores:** QLIKE and MSE, the lower the better.
- **Tests:** Diebold-Mariano, and a 90% model confidence set, made to contain the best model
  nine times out of ten. It does so less often with returns as extreme as these. Both measure the
  noise of a gap with cosines, fewer for a long horizon because its forecasts overlap. The p-values
  come from a Student t distribution with one degree of freedom per cosine.
- **Costs:** none, because nothing is traded. This is not a trading performance.
- **Software:** Python 3.12.3, volatilitylab 0.3.0.dev0 at commit 63e25a6, arch 9.0.0, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.10.0.

Each table gives the score of the reference, then the gap of the other models with it, and the
p-value of the test. A negative gap is better. QLIKE gaps are differences, and MSE gaps are
percentages. Bold values are in the confidence set of the models of the table.

## Prices since 2018

- 3,256 daily returns, from 2018-01-01 to 2026-11-30.
- The 5-minute variance is 1.14 times the squared return on average. Over 1,000 returns, the factor that corrects it goes from 0.76 to 1.03.
- With Student t shocks, GARCH(1,1) estimates 3.2 degrees of freedom. Below 4, squared returns have no finite variance.
- 2% of the minutes have no trade, and 15 days have more than an hour in a row without one.
- 2,256 forecasts one day ahead, made from 2020-09-26 to 2026-11-29.
- The tests use 68, 68 and 53 cosines at 1, 5 and 21 days.

QLIKE with squared returns, against GARCH(1,1):

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | -6.1556                 | -6.1334                 | **-6.0977**             |
| GARCH(1,1) + trees                       | +0.0015 (p = 0.420)     | +0.0014 (p = 0.424)     | **+0.0001 (p = 0.610)** |
| HAR(1,5,22) on range                     | -0.0289 (p = 0.003)     | -0.0138 (p = 0.005)     | **-0.0002 (p = 0.968)** |
| HAR(1,5,22) on 5-minute variance         | **-0.0461 (p < 0.001)** | **-0.0249 (p < 0.001)** | **-0.0048 (p = 0.391)** |
| GARCH(1,1) + trees on 5-minute variance  | **-0.0299 (p = 0.045)** | -0.0046 (p = 0.619)     | **-0.0021 (p = 0.815)** |
| HAR(1,5,22) on 5-minute variance + trees | **-0.0401 (p = 0.009)** | **-0.0123 (p = 0.320)** | **+0.0007 (p = 0.930)** |

QLIKE with squared returns, against HAR-RV:

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | +0.0461 (p < 0.001)     | +0.0249 (p < 0.001)     | **+0.0048 (p = 0.391)** |
| GARCH(1,1) + trees                       | +0.0476 (p < 0.001)     | +0.0263 (p < 0.001)     | **+0.0049 (p = 0.383)** |
| HAR(1,5,22) on range                     | +0.0172 (p = 0.018)     | +0.0110 (p = 0.008)     | **+0.0046 (p = 0.026)** |
| HAR(1,5,22) on 5-minute variance         | **-6.2017**             | **-6.1582**             | **-6.1026**             |
| GARCH(1,1) + trees on 5-minute variance  | **+0.0162 (p = 0.106)** | +0.0202 (p = 0.022)     | **+0.0028 (p = 0.739)** |
| HAR(1,5,22) on 5-minute variance + trees | **+0.0060 (p = 0.502)** | **+0.0125 (p = 0.214)** | **+0.0055 (p = 0.168)** |

QLIKE with the 5-minute variance, against GARCH(1,1):

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | -6.1965                 | -6.1499                 | **-6.0933**             |
| GARCH(1,1) + trees                       | -0.0008 (p = 0.275)     | -0.0013 (p = 0.082)     | **-0.0001 (p = 0.557)** |
| HAR(1,5,22) on range                     | -0.0458 (p < 0.001)     | -0.0072 (p = 0.164)     | +0.0070 (p = 0.346)     |
| HAR(1,5,22) on 5-minute variance         | -0.0616 (p < 0.001)     | **-0.0256 (p < 0.001)** | **+0.0009 (p = 0.900)** |
| GARCH(1,1) + trees on 5-minute variance  | **-0.0742 (p < 0.001)** | **-0.0234 (p < 0.001)** | **-0.0079 (p = 0.184)** |
| HAR(1,5,22) on 5-minute variance + trees | **-0.0784 (p < 0.001)** | **-0.0318 (p < 0.001)** | **+0.0027 (p = 0.725)** |

QLIKE with the 5-minute variance, against HAR-RV:

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | +0.0616 (p < 0.001)     | +0.0256 (p < 0.001)     | **-0.0009 (p = 0.900)** |
| GARCH(1,1) + trees                       | +0.0608 (p < 0.001)     | +0.0242 (p < 0.001)     | **-0.0010 (p = 0.892)** |
| HAR(1,5,22) on range                     | +0.0158 (p = 0.004)     | +0.0184 (p < 0.001)     | +0.0061 (p = 0.003)     |
| HAR(1,5,22) on 5-minute variance         | -6.2581                 | **-6.1754**             | **-6.0923**             |
| GARCH(1,1) + trees on 5-minute variance  | **-0.0126 (p = 0.052)** | **+0.0022 (p = 0.694)** | **-0.0088 (p = 0.290)** |
| HAR(1,5,22) on 5-minute variance + trees | **-0.0168 (p = 0.005)** | **-0.0062 (p = 0.138)** | **+0.0018 (p = 0.425)** |

MSE with squared returns, against GARCH(1,1):

| Model                                    | 1 day                 | 5 days                | 21 days               |
| ---------------------------------------- | --------------------- | --------------------- | --------------------- |
| GARCH(1,1)                               | **4.544e-06**         | **1.145e-06**         | **4.514e-07**         |
| GARCH(1,1) + trees                       | **+0.1% (p = 0.303)** | **+0.1% (p = 0.453)** | **+0.0% (p = 0.989)** |
| HAR(1,5,22) on range                     | **+1.8% (p = 0.499)** | **-3.9% (p = 0.034)** | **-5.7% (p = 0.279)** |
| HAR(1,5,22) on 5-minute variance         | **+0.9% (p = 0.570)** | **-3.7% (p = 0.091)** | **-7.2% (p = 0.200)** |
| GARCH(1,1) + trees on 5-minute variance  | **-0.6% (p = 0.600)** | **-1.0% (p = 0.588)** | **-1.5% (p = 0.325)** |
| HAR(1,5,22) on 5-minute variance + trees | **+3.3% (p = 0.255)** | **-0.5% (p = 0.853)** | -5.2% (p = 0.348)     |

QLIKE with squared returns, against GARCH(1,1), one day ahead, by year:

| Model                                    | 2021                    | 2022                    | 2023                    | 2024                    | 2025                    | 2026                    |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | **-5.3059**             | **-5.7914**             | -6.4818                 | -6.1807                 | **-6.6919**             | **-6.5933**             |
| GARCH(1,1) + trees                       | **+0.0008 (p = 0.306)** | **-0.0010 (p = 0.576)** | +0.0000 (p = 1.000)     | **+0.0072 (p = 0.468)** | **+0.0000 (p = 1.000)** | **+0.0022 (p = 0.675)** |
| HAR(1,5,22) on range                     | **-0.0072 (p = 0.725)** | **-0.0592 (p = 0.090)** | **-0.0406 (p = 0.004)** | **-0.0313 (p = 0.011)** | **-0.0121 (p = 0.355)** | **-0.0173 (p = 0.462)** |
| HAR(1,5,22) on 5-minute variance         | **-0.0386 (p = 0.084)** | **-0.0725 (p = 0.034)** | **-0.0662 (p = 0.003)** | **-0.0370 (p = 0.037)** | **-0.0132 (p = 0.478)** | **-0.0383 (p = 0.337)** |
| GARCH(1,1) + trees on 5-minute variance  | **-0.0016 (p = 0.932)** | **-0.0848 (p = 0.117)** | **-0.0250 (p = 0.651)** | **-0.0227 (p = 0.248)** | **-0.0084 (p = 0.733)** | **-0.0373 (p = 0.249)** |
| HAR(1,5,22) on 5-minute variance + trees | **-0.0122 (p = 0.654)** | **-0.0952 (p = 0.090)** | **-0.0497 (p = 0.293)** | **-0.0292 (p = 0.151)** | **-0.0095 (p = 0.684)** | **-0.0424 (p = 0.385)** |

QLIKE with squared returns, against GARCH(1,1), when the models use every past return:

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | -6.1213                 | -6.0899                 | -6.0200                 |
| GARCH(1,1) + trees                       | -0.0023 (p = 0.212)     | -0.0004 (p = 0.278)     | -0.0001 (p = 0.068)     |
| HAR(1,5,22) on range                     | -0.0437 (p < 0.001)     | -0.0123 (p = 0.025)     | -0.0205 (p < 0.001)     |
| HAR(1,5,22) on 5-minute variance         | **-0.0705 (p < 0.001)** | **-0.0421 (p < 0.001)** | **-0.0404 (p < 0.001)** |
| GARCH(1,1) + trees on 5-minute variance  | -0.0575 (p < 0.001)     | -0.0348 (p < 0.001)     | -0.0091 (p < 0.001)     |
| HAR(1,5,22) on 5-minute variance + trees | **-0.0678 (p < 0.001)** | **-0.0441 (p < 0.001)** | **-0.0392 (p < 0.001)** |

### Lags of 1, 7 and 30 days

The usual lags of HAR are made for markets that close on weekends. Bitcoin never closes, so a week has 7 returns and a month about 30.

QLIKE with squared returns, against GARCH(1,1):

| Model                            | 1 day                   | 5 days                  | 21 days                 |
| -------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                       | -6.1556                 | -6.1334                 | **-6.0977**             |
| HAR(1,5,22) on range             | -0.0289 (p = 0.003)     | -0.0138 (p = 0.005)     | -0.0002 (p = 0.968)     |
| HAR(1,5,22) on 5-minute variance | -0.0461 (p < 0.001)     | -0.0249 (p < 0.001)     | **-0.0048 (p = 0.391)** |
| HAR(1,7,30) on range             | -0.0352 (p < 0.001)     | -0.0206 (p < 0.001)     | -0.0019 (p = 0.736)     |
| HAR(1,7,30) on 5-minute variance | **-0.0532 (p < 0.001)** | **-0.0302 (p < 0.001)** | **-0.0095 (p = 0.095)** |

QLIKE with squared returns, against the same model with the usual lags:

| Model                            | 1 day                   | 5 days                  | 21 days                 |
| -------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| HAR(1,7,30) on range             | -0.0063 (p = 0.039)     | -0.0068 (p = 0.047)     | -0.0017 (p = 0.508)     |
| HAR(1,7,30) on 5-minute variance | **-0.0071 (p = 0.006)** | **-0.0054 (p = 0.029)** | **-0.0047 (p = 0.086)** |

### Other factors for the 5-minute variance

One factor for every date also knows the prices that come after a forecast. Without any factor, the models that are too high win when the 5-minute variance is too high.

QLIKE with the 5-minute variance, against GARCH(1,1), with one factor for every date:

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | -6.2380                 | -6.1914                 | **-6.1341**             |
| GARCH(1,1) + trees                       | -0.0008 (p = 0.226)     | -0.0014 (p = 0.090)     | **-0.0001 (p = 0.392)** |
| HAR(1,5,22) on range                     | -0.0448 (p < 0.001)     | -0.0076 (p = 0.120)     | +0.0047 (p = 0.520)     |
| HAR(1,5,22) on 5-minute variance         | -0.0608 (p < 0.001)     | **-0.0258 (p < 0.001)** | **-0.0016 (p = 0.827)** |
| GARCH(1,1) + trees on 5-minute variance  | **-0.0715 (p < 0.001)** | **-0.0243 (p < 0.001)** | **-0.0096 (p = 0.125)** |
| HAR(1,5,22) on 5-minute variance + trees | **-0.0763 (p < 0.001)** | **-0.0325 (p < 0.001)** | **-0.0003 (p = 0.969)** |

QLIKE with the 5-minute variance, against GARCH(1,1), without any factor:

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | -6.1301                 | -6.0832                 | **-6.0295**             |
| GARCH(1,1) + trees                       | -0.0006 (p = 0.435)     | -0.0012 (p = 0.098)     | **-0.0001 (p = 0.654)** |
| HAR(1,5,22) on range                     | -0.0410 (p < 0.001)     | -0.0056 (p = 0.297)     | +0.0090 (p = 0.247)     |
| HAR(1,5,22) on 5-minute variance         | -0.0545 (p < 0.001)     | **-0.0219 (p = 0.002)** | **+0.0035 (p = 0.655)** |
| GARCH(1,1) + trees on 5-minute variance  | **-0.0683 (p < 0.001)** | **-0.0213 (p < 0.001)** | **-0.0072 (p = 0.233)** |
| HAR(1,5,22) on 5-minute variance + trees | **-0.0725 (p < 0.001)** | **-0.0282 (p = 0.001)** | **+0.0052 (p = 0.523)** |

### Other tests

Three tests give their answer at the 5% level. The first one is the test of every table, with cosines. The second one uses the Bartlett kernel instead, also known as Newey-West, with 1.3 √n lags for n forecasts and the critical value of Kiefer and Vogelsang (2005). The third one, subsampling (Frederiksen, Matsui and Pedersen, 2026), accepts losses without a finite variance, but its blocks of 1.5 √n dates must be much longer than the horizon.

Comparisons with GARCH(1,1) on squared returns where at least one test finds a gap:

| Model                                                  | Cosines | Bartlett | Subsampling |
| ------------------------------------------------------ | ------- | -------- | ----------- |
| QLIKE, 1 day: HAR(1,5,22) on range                     | better  | better   | better      |
| QLIKE, 1 day: HAR(1,5,22) on 5-minute variance         | better  | better   | better      |
| QLIKE, 1 day: GARCH(1,1) + trees on 5-minute variance  | better  | better   | unclear     |
| QLIKE, 1 day: HAR(1,5,22) on 5-minute variance + trees | better  | better   | unclear     |
| QLIKE, 5 days: HAR(1,5,22) on range                    | better  | better   | better      |
| QLIKE, 5 days: HAR(1,5,22) on 5-minute variance        | better  | better   | better      |
| MSE, 5 days: HAR(1,5,22) on range                      | better  | better   | unclear     |

## Prices from March 2013 to September 2020

- 2,764 daily returns, from 2013-03-01 to 2020-09-26.
- The 5-minute variance is 1.94 times the squared return on average. Over 1,000 returns, the factor that corrects it goes from 0.40 to 0.90.
- With Student t shocks, GARCH(1,1) estimates 3.2 degrees of freedom. Below 4, squared returns have no finite variance.
- 17% of the minutes have no trade, and 27 days have more than an hour in a row without one.
- The dataset lists a halt from 2015-01-05 09:13 to 2015-01-09 21:05.
- Days left out, because the price never moved: 2015-01-06, 2015-01-07, 2015-01-08.
- 1,764 forecasts one day ahead, made from 2015-11-28 to 2020-09-25.
- The tests use 58, 58 and 41 cosines at 1, 5 and 21 days.
- Estimated on the last 1,000 returns: GARCH(1,1): 18 of 85 estimations gave a warning, the first one on 2016-10-08: GARCH(1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on the last 1,000 returns: GARCH(1,1) + trees: 18 of 85 estimations gave a warning, the first one on 2016-10-08: GARCH(1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on the last 1,000 returns: GARCH(1,1) + trees on 5-minute variance: 18 of 85 estimations gave a warning, the first one on 2016-10-08: GARCH(1,1): persistence is 1.0000, long horizons are unreliable.

QLIKE with squared returns, against GARCH(1,1):

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | **-5.5547**             | **-5.5276**             | **-5.3886**             |
| GARCH(1,1) + trees                       | **-0.0009 (p = 0.938)** | **-0.0004 (p = 0.953)** | **-0.0063 (p = 0.461)** |
| HAR(1,5,22) on range                     | **+0.0337 (p = 0.397)** | **+0.0331 (p = 0.400)** | **-0.0206 (p = 0.663)** |
| HAR(1,5,22) on 5-minute variance         | **+0.0395 (p = 0.323)** | **+0.0419 (p = 0.421)** | **-0.0188 (p = 0.721)** |
| GARCH(1,1) + trees on 5-minute variance  | **+0.0486 (p = 0.324)** | **+0.0827 (p = 0.168)** | **+0.0945 (p = 0.196)** |
| HAR(1,5,22) on 5-minute variance + trees | **+0.0288 (p = 0.484)** | **+0.0312 (p = 0.543)** | **-0.0162 (p = 0.721)** |

QLIKE with squared returns, against HAR-RV:

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | **-0.0395 (p = 0.323)** | **-0.0419 (p = 0.421)** | **+0.0188 (p = 0.721)** |
| GARCH(1,1) + trees                       | **-0.0404 (p = 0.340)** | **-0.0423 (p = 0.422)** | **+0.0125 (p = 0.814)** |
| HAR(1,5,22) on range                     | **-0.0058 (p = 0.655)** | **-0.0088 (p = 0.592)** | **-0.0017 (p = 0.891)** |
| HAR(1,5,22) on 5-minute variance         | **-5.5152**             | **-5.4857**             | **-5.4074**             |
| GARCH(1,1) + trees on 5-minute variance  | **+0.0091 (p = 0.880)** | **+0.0408 (p = 0.521)** | **+0.1133 (p = 0.212)** |
| HAR(1,5,22) on 5-minute variance + trees | **-0.0107 (p = 0.809)** | **-0.0107 (p = 0.762)** | **+0.0026 (p = 0.932)** |

QLIKE with the 5-minute variance, against GARCH(1,1):

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | -5.8926                 | -5.7736                 | -5.6177                 |
| GARCH(1,1) + trees                       | +0.0041 (p = 0.763)     | -0.0088 (p = 0.040)     | **-0.0125 (p = 0.174)** |
| HAR(1,5,22) on range                     | -0.0373 (p = 0.007)     | +0.0082 (p = 0.689)     | **-0.0325 (p = 0.312)** |
| HAR(1,5,22) on 5-minute variance         | -0.0341 (p = 0.086)     | -0.0090 (p = 0.726)     | **-0.0469 (p = 0.199)** |
| GARCH(1,1) + trees on 5-minute variance  | **-0.0780 (p < 0.001)** | **-0.0395 (p = 0.167)** | +0.0148 (p = 0.739)     |
| HAR(1,5,22) on 5-minute variance + trees | **-0.0913 (p < 0.001)** | **-0.0736 (p = 0.006)** | **-0.0776 (p = 0.014)** |

QLIKE with the 5-minute variance, against HAR-RV:

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | +0.0341 (p = 0.086)     | +0.0090 (p = 0.726)     | +0.0469 (p = 0.199)     |
| GARCH(1,1) + trees                       | +0.0382 (p = 0.024)     | +0.0001 (p = 0.995)     | **+0.0345 (p = 0.332)** |
| HAR(1,5,22) on range                     | -0.0032 (p = 0.755)     | +0.0171 (p = 0.051)     | **+0.0144 (p = 0.110)** |
| HAR(1,5,22) on 5-minute variance         | -5.9267                 | -5.7825                 | **-5.6646**             |
| GARCH(1,1) + trees on 5-minute variance  | **-0.0439 (p = 0.011)** | **-0.0306 (p = 0.310)** | +0.0617 (p = 0.252)     |
| HAR(1,5,22) on 5-minute variance + trees | **-0.0572 (p < 0.001)** | **-0.0647 (p = 0.003)** | **-0.0307 (p = 0.203)** |

MSE with squared returns, against GARCH(1,1):

| Model                                    | 1 day                 | 5 days                | 21 days                |
| ---------------------------------------- | --------------------- | --------------------- | ---------------------- |
| GARCH(1,1)                               | **4.736e-05**         | 1.245e-05             | 5.096e-06              |
| GARCH(1,1) + trees                       | **-0.4% (p = 0.182)** | **-1.1% (p = 0.202)** | -9.8% (p = 0.010)      |
| HAR(1,5,22) on range                     | **-0.1% (p = 0.922)** | **-6.1% (p = 0.024)** | **-18.9% (p = 0.005)** |
| HAR(1,5,22) on 5-minute variance         | **-0.7% (p = 0.143)** | **-7.2% (p = 0.010)** | **-20.5% (p = 0.002)** |
| GARCH(1,1) + trees on 5-minute variance  | **-1.6% (p = 0.204)** | **-7.0% (p = 0.098)** | **-17.0% (p = 0.009)** |
| HAR(1,5,22) on 5-minute variance + trees | **-0.7% (p = 0.615)** | **-5.9% (p = 0.109)** | **-21.5% (p < 0.001)** |

QLIKE with squared returns, against GARCH(1,1), one day ahead, by year:

| Model                                    | 2016                    | 2017                    | 2018                    | 2019                    | 2020                    |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | **-6.5167**             | **-5.1160**             | **-5.2808**             | **-5.5559**             | **-5.1946**             |
| GARCH(1,1) + trees                       | **-0.0200 (p = 0.615)** | **-0.0136 (p = 0.654)** | **+0.0296 (p = 0.085)** | **+0.0000 (p = 1.000)** | **+0.0000 (p = 1.000)** |
| HAR(1,5,22) on range                     | **+0.0690 (p = 0.155)** | **+0.1019 (p = 0.217)** | **-0.0474 (p = 0.199)** | **-0.0668 (p = 0.346)** | **+0.1485 (p = 0.485)** |
| HAR(1,5,22) on 5-minute variance         | **+0.0838 (p = 0.147)** | **+0.0534 (p = 0.395)** | **-0.0096 (p = 0.776)** | **-0.0459 (p = 0.398)** | **+0.1596 (p = 0.476)** |
| GARCH(1,1) + trees on 5-minute variance  | **+0.0343 (p = 0.806)** | **-0.0485 (p = 0.206)** | **+0.1926 (p = 0.124)** | **+0.0449 (p = 0.712)** | **-0.0202 (p = 0.667)** |
| HAR(1,5,22) on 5-minute variance + trees | **-0.0120 (p = 0.917)** | **+0.0347 (p = 0.626)** | **+0.1381 (p = 0.135)** | **-0.0667 (p = 0.115)** | **+0.0189 (p = 0.821)** |

QLIKE with squared returns, against GARCH(1,1), when the models use every past return:

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | **-5.5763**             | **-5.5392**             | **-5.4127**             |
| GARCH(1,1) + trees                       | **+0.0002 (p = 0.924)** | **-0.0016 (p = 0.908)** | **-0.0068 (p = 0.754)** |
| HAR(1,5,22) on range                     | +0.1290 (p = 0.016)     | +0.0980 (p = 0.003)     | **+0.0326 (p = 0.270)** |
| HAR(1,5,22) on 5-minute variance         | **+0.0635 (p = 0.124)** | **+0.0657 (p = 0.061)** | **+0.0182 (p = 0.480)** |
| GARCH(1,1) + trees on 5-minute variance  | **+0.0635 (p = 0.177)** | **+0.0346 (p = 0.532)** | **+0.0242 (p = 0.767)** |
| HAR(1,5,22) on 5-minute variance + trees | **+0.0595 (p = 0.207)** | **+0.0437 (p = 0.495)** | **+0.0578 (p = 0.460)** |

### Lags of 1, 7 and 30 days

The usual lags of HAR are made for markets that close on weekends. Bitcoin never closes, so a week has 7 returns and a month about 30.

QLIKE with squared returns, against GARCH(1,1):

| Model                            | 1 day                   | 5 days                  | 21 days                 |
| -------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                       | **-5.5547**             | **-5.5276**             | **-5.3886**             |
| HAR(1,5,22) on range             | **+0.0337 (p = 0.397)** | **+0.0331 (p = 0.400)** | **-0.0206 (p = 0.663)** |
| HAR(1,5,22) on 5-minute variance | **+0.0395 (p = 0.323)** | **+0.0419 (p = 0.421)** | **-0.0188 (p = 0.721)** |
| HAR(1,7,30) on range             | **+0.0355 (p = 0.428)** | **+0.0286 (p = 0.498)** | **-0.0178 (p = 0.731)** |
| HAR(1,7,30) on 5-minute variance | **+0.0410 (p = 0.353)** | **+0.0384 (p = 0.478)** | **-0.0149 (p = 0.799)** |

QLIKE with squared returns, against the same model with the usual lags:

| Model                            | 1 day                   | 5 days                  | 21 days                 |
| -------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| HAR(1,7,30) on range             | **+0.0019 (p = 0.882)** | **-0.0045 (p = 0.642)** | **+0.0027 (p = 0.825)** |
| HAR(1,7,30) on 5-minute variance | **+0.0015 (p = 0.864)** | **-0.0035 (p = 0.621)** | **+0.0039 (p = 0.712)** |

### Other factors for the 5-minute variance

One factor for every date also knows the prices that come after a forecast. Without any factor, the models that are too high win when the 5-minute variance is too high.

QLIKE with the 5-minute variance, against GARCH(1,1), with one factor for every date:

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | -6.0102                 | -5.9012                 | -5.7471                 |
| GARCH(1,1) + trees                       | +0.0043 (p = 0.737)     | -0.0086 (p = 0.041)     | -0.0183 (p = 0.024)     |
| HAR(1,5,22) on range                     | -0.0518 (p < 0.001)     | -0.0074 (p = 0.698)     | -0.0560 (p = 0.043)     |
| HAR(1,5,22) on 5-minute variance         | -0.0682 (p = 0.002)     | -0.0427 (p = 0.060)     | **-0.0852 (p = 0.007)** |
| GARCH(1,1) + trees on 5-minute variance  | **-0.0966 (p < 0.001)** | -0.0687 (p = 0.003)     | -0.0239 (p = 0.481)     |
| HAR(1,5,22) on 5-minute variance + trees | **-0.1059 (p < 0.001)** | **-0.0978 (p < 0.001)** | **-0.1138 (p < 0.001)** |

QLIKE with the 5-minute variance, against GARCH(1,1), without any factor:

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | **-5.4152**             | **-5.2629**             | **-5.1253**             |
| GARCH(1,1) + trees                       | +0.0424 (p = 0.152)     | **-0.0077 (p = 0.431)** | **+0.0194 (p = 0.332)** |
| HAR(1,5,22) on range                     | **-0.0203 (p = 0.196)** | **+0.0067 (p = 0.791)** | **+0.0140 (p = 0.778)** |
| HAR(1,5,22) on 5-minute variance         | +0.0239 (p = 0.379)     | **+0.0329 (p = 0.311)** | **+0.0374 (p = 0.496)** |
| GARCH(1,1) + trees on 5-minute variance  | **-0.0141 (p = 0.659)** | **+0.0221 (p = 0.653)** | **+0.1192 (p = 0.110)** |
| HAR(1,5,22) on 5-minute variance + trees | **-0.0429 (p = 0.064)** | **-0.0076 (p = 0.851)** | **-0.0008 (p = 0.984)** |

### Other tests

Three tests give their answer at the 5% level. The first one is the test of every table, with cosines. The second one uses the Bartlett kernel instead, also known as Newey-West, with 1.3 √n lags for n forecasts and the critical value of Kiefer and Vogelsang (2005). The third one, subsampling (Frederiksen, Matsui and Pedersen, 2026), accepts losses without a finite variance, but its blocks of 1.5 √n dates must be much longer than the horizon.

Comparisons with GARCH(1,1) on squared returns where at least one test finds a gap:

| Model                                                  | Cosines | Bartlett | Subsampling |
| ------------------------------------------------------ | ------- | -------- | ----------- |
| QLIKE, 5 days: GARCH(1,1) + trees on 5-minute variance | unclear | unclear  | worse       |
| MSE, 5 days: HAR(1,5,22) on range                      | better  | better   | unclear     |
| MSE, 5 days: HAR(1,5,22) on 5-minute variance          | better  | better   | unclear     |
| MSE, 21 days: GARCH(1,1) + trees                       | better  | better   | not used    |
| MSE, 21 days: HAR(1,5,22) on range                     | better  | better   | not used    |
| MSE, 21 days: HAR(1,5,22) on 5-minute variance         | better  | better   | not used    |
| MSE, 21 days: GARCH(1,1) + trees on 5-minute variance  | better  | better   | not used    |
| MSE, 21 days: HAR(1,5,22) on 5-minute variance + trees | better  | better   | not used    |

### The outage

First, the days from 2015-01-05 to 2015-01-09 are left out, and every model is estimated again.

- 1,762 forecasts one day ahead, made from 2015-11-30 to 2020-09-25.
- The tests use 58, 58 and 41 cosines at 1, 5 and 21 days.
- Estimated on the last 1,000 returns: GARCH(1,1): 20 of 84 estimations gave a warning, the first one on 2016-06-27: GARCH(1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on the last 1,000 returns: GARCH(1,1) + trees: 20 of 84 estimations gave a warning, the first one on 2016-06-27: GARCH(1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on the last 1,000 returns: GARCH(1,1) + trees on 5-minute variance: 20 of 84 estimations gave a warning, the first one on 2016-06-27: GARCH(1,1): persistence is 1.0000, long horizons are unreliable.

QLIKE with squared returns, against GARCH(1,1), without these days:

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | **-5.5540**             | **-5.5273**             | **-5.3884**             |
| GARCH(1,1) + trees                       | **-0.0088 (p = 0.461)** | **-0.0133 (p = 0.127)** | **-0.0105 (p = 0.258)** |
| HAR(1,5,22) on range                     | **+0.0341 (p = 0.394)** | **+0.0328 (p = 0.404)** | **-0.0195 (p = 0.680)** |
| HAR(1,5,22) on 5-minute variance         | **+0.0397 (p = 0.323)** | **+0.0414 (p = 0.426)** | **-0.0186 (p = 0.726)** |
| GARCH(1,1) + trees on 5-minute variance  | **+0.0486 (p = 0.312)** | **+0.0651 (p = 0.298)** | **+0.0824 (p = 0.236)** |
| HAR(1,5,22) on 5-minute variance + trees | **+0.0251 (p = 0.546)** | **+0.0349 (p = 0.507)** | **-0.0182 (p = 0.690)** |

MSE with squared returns, against GARCH(1,1), without these days:

| Model                                    | 1 day                 | 5 days                | 21 days                |
| ---------------------------------------- | --------------------- | --------------------- | ---------------------- |
| GARCH(1,1)                               | **4.740e-05**         | 1.245e-05             | 5.093e-06              |
| GARCH(1,1) + trees                       | **-0.5% (p = 0.192)** | **-1.0% (p = 0.216)** | -9.0% (p = 0.016)      |
| HAR(1,5,22) on range                     | **-0.0% (p = 0.967)** | **-6.0% (p = 0.024)** | **-18.3% (p = 0.007)** |
| HAR(1,5,22) on 5-minute variance         | **-0.7% (p = 0.152)** | **-7.1% (p = 0.009)** | **-20.3% (p = 0.002)** |
| GARCH(1,1) + trees on 5-minute variance  | **-1.6% (p = 0.188)** | **-7.4% (p = 0.073)** | **-17.2% (p = 0.010)** |
| HAR(1,5,22) on 5-minute variance + trees | **-0.8% (p = 0.537)** | **-7.1% (p = 0.052)** | **-21.9% (p < 0.001)** |

Then, only the forecasts of models that were estimated on returns after the outage.

- 1,071 forecasts one day ahead, made from 2017-10-21 to 2020-09-25.
- The tests use 41, 41 and 25 cosines at 1, 5 and 21 days.

QLIKE with squared returns, against GARCH(1,1), after the outage:

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | **-5.3032**             | **-5.3123**             | **-5.2060**             |
| GARCH(1,1) + trees                       | **+0.0078 (p = 0.226)** | **+0.0041 (p = 0.560)** | **+0.0076 (p = 0.452)** |
| HAR(1,5,22) on range                     | **-0.0019 (p = 0.974)** | **+0.0022 (p = 0.968)** | **-0.0272 (p = 0.709)** |
| HAR(1,5,22) on 5-minute variance         | **+0.0206 (p = 0.728)** | **+0.0208 (p = 0.787)** | **-0.0160 (p = 0.847)** |
| GARCH(1,1) + trees on 5-minute variance  | **+0.0714 (p = 0.221)** | **+0.1180 (p = 0.199)** | **+0.1659 (p = 0.168)** |
| HAR(1,5,22) on 5-minute variance + trees | **+0.0212 (p = 0.630)** | **+0.0539 (p = 0.467)** | **+0.0129 (p = 0.852)** |

MSE with squared returns, against GARCH(1,1), after the outage:

| Model                                    | 1 day                 | 5 days                | 21 days                |
| ---------------------------------------- | --------------------- | --------------------- | ---------------------- |
| GARCH(1,1)                               | **6.924e-05**         | **1.775e-05**         | **6.299e-06**          |
| GARCH(1,1) + trees                       | **-0.0% (p = 0.947)** | **+0.1% (p = 0.792)** | **-3.8% (p = 0.232)**  |
| HAR(1,5,22) on range                     | **-0.2% (p = 0.688)** | **-5.5% (p = 0.055)** | **-9.3% (p = 0.048)**  |
| HAR(1,5,22) on 5-minute variance         | **-0.4% (p = 0.291)** | **-6.4% (p = 0.030)** | **-10.8% (p = 0.021)** |
| GARCH(1,1) + trees on 5-minute variance  | **-1.3% (p = 0.326)** | **-6.5% (p = 0.140)** | **-8.5% (p = 0.194)**  |
| HAR(1,5,22) on 5-minute variance + trees | **-0.5% (p = 0.747)** | **-6.0% (p = 0.106)** | **-10.7% (p = 0.041)** |

## Both periods together

We chose the cut between the two periods. Trades are rare on this exchange before 2018, and the first forecast needs 1,000 returns. But we had seen results on both sides of the cut when we chose it. These tables have the forecasts of both periods, one after the other.

- 4,020 forecasts one day ahead, made from 2015-11-28 to 2026-11-29.
- The tests use 101, 100 and 94 cosines at 1, 5 and 21 days.

QLIKE with squared returns, against GARCH(1,1):

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | **-5.8919**             | **-5.8676**             | **-5.7870**             |
| GARCH(1,1) + trees                       | **+0.0004 (p = 0.924)** | **+0.0006 (p = 0.826)** | **-0.0027 (p = 0.467)** |
| HAR(1,5,22) on range                     | **-0.0015 (p = 0.937)** | **+0.0068 (p = 0.704)** | **-0.0091 (p = 0.661)** |
| HAR(1,5,22) on 5-minute variance         | **-0.0085 (p = 0.649)** | **+0.0044 (p = 0.848)** | **-0.0110 (p = 0.636)** |
| GARCH(1,1) + trees on 5-minute variance  | **+0.0045 (p = 0.846)** | **+0.0337 (p = 0.202)** | **+0.0403 (p = 0.213)** |
| HAR(1,5,22) on 5-minute variance + trees | **-0.0099 (p = 0.641)** | **+0.0067 (p = 0.775)** | **-0.0067 (p = 0.739)** |

QLIKE with the 5-minute variance, against GARCH(1,1):

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | -6.0631                 | -5.9848                 | **-5.8849**             |
| GARCH(1,1) + trees                       | +0.0014 (p = 0.804)     | -0.0046 (p = 0.015)     | **-0.0055 (p = 0.172)** |
| HAR(1,5,22) on range                     | -0.0421 (p < 0.001)     | -0.0004 (p = 0.964)     | **-0.0103 (p = 0.482)** |
| HAR(1,5,22) on 5-minute variance         | -0.0495 (p < 0.001)     | -0.0183 (p = 0.137)     | **-0.0200 (p = 0.224)** |
| GARCH(1,1) + trees on 5-minute variance  | **-0.0759 (p < 0.001)** | -0.0305 (p = 0.013)     | **+0.0021 (p = 0.916)** |
| HAR(1,5,22) on 5-minute variance + trees | **-0.0840 (p < 0.001)** | **-0.0502 (p < 0.001)** | **-0.0324 (p = 0.027)** |

MSE with squared returns, against GARCH(1,1):

| Model                                    | 1 day                 | 5 days                | 21 days                |
| ---------------------------------------- | --------------------- | --------------------- | ---------------------- |
| GARCH(1,1)                               | **2.333e-05**         | 6.104e-06             | 2.487e-06              |
| GARCH(1,1) + trees                       | **-0.4% (p = 0.109)** | -1.0% (p = 0.172)     | -8.8% (p = 0.012)      |
| HAR(1,5,22) on range                     | **+0.1% (p = 0.832)** | **-5.9% (p = 0.007)** | **-17.5% (p = 0.005)** |
| HAR(1,5,22) on 5-minute variance         | **-0.5% (p = 0.268)** | **-6.8% (p = 0.004)** | **-19.2% (p = 0.002)** |
| GARCH(1,1) + trees on 5-minute variance  | **-1.5% (p = 0.185)** | **-6.3% (p = 0.071)** | **-15.4% (p = 0.010)** |
| HAR(1,5,22) on 5-minute variance + trees | **-0.3% (p = 0.822)** | **-5.3% (p = 0.052)** | **-19.8% (p = 0.001)** |

QLIKE with squared returns, against GARCH(1,1), when the models use every past return:

| Model                                    | 1 day                   | 5 days                  | 21 days                 |
| ---------------------------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)                               | **-5.8822**             | **-5.8484**             | **-5.7539**             |
| GARCH(1,1) + trees                       | **-0.0012 (p = 0.424)** | **-0.0010 (p = 0.882)** | **-0.0031 (p = 0.746)** |
| HAR(1,5,22) on range                     | +0.0321 (p = 0.206)     | +0.0361 (p = 0.029)     | +0.0028 (p = 0.835)     |
| HAR(1,5,22) on 5-minute variance         | **-0.0117 (p = 0.560)** | **+0.0052 (p = 0.762)** | **-0.0147 (p = 0.230)** |
| GARCH(1,1) + trees on 5-minute variance  | **-0.0044 (p = 0.846)** | **-0.0043 (p = 0.858)** | **+0.0055 (p = 0.877)** |
| HAR(1,5,22) on 5-minute variance + trees | **-0.0119 (p = 0.605)** | **-0.0056 (p = 0.839)** | **+0.0033 (p = 0.923)** |

## Limits

- The library was developed with the prices of this exchange at hand, until 21 December 2026. HAR works on the
  variance and not on its logarithm, and the trees end with a line that corrects their level, partly
  because of what they gave here. Only later prices can give a fully independent test.
- The lags of 1, 7 and 30 days, the factor of each forecast, the checks on the outage and the tables
  of both periods together were added after a first version of this benchmark, when its results were
  known.
- HAR multiplies its own forecasts by almost the same factor as the 5-minute variance. So this
  measure hides a part of its error on the level, and favours it a little.
- This is one asset on one exchange. It says nothing about the others.
- Volatility is never observed, and its measures are noisy: a real gap can go unnoticed.
- The tests need losses with a finite variance, and the returns of bitcoin are too extreme for that.
  In simulations with such returns, the Diebold-Mariano test finds a gap that does not exist in up
  to 27% of cases instead of 5%. So a p-value just below 5% is weak evidence.
- Forecasts of 21 days overlap: 1,000 of them hold fewer than 50 independent ones.
- Each p-value covers one comparison. Without any real gap, one in twenty would still be below 5%.
- When trades are rare, the 5-minute variance is too high. The dataset does not list every outage,
  so a minute without a trade can still be one.
- The estimation of GARCH can stop at parameters that are not the most likely ones. Another computer
  can stop at other ones, and give slightly different numbers.
- Nobody outside the project has validated these results.
