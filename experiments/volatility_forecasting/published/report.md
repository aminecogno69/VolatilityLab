# GARCH benchmark

Does a more complex model forecast volatility better than GARCH(1,1)?

## Protocol

- **Data:** daily returns, with the dividends of stocks and funds. The source and the dates are
  given for each asset.
- **Forecasts:** mean variance of the next 1, 5 and 21 sessions, made every session with only the
  returns known that day.
- **Models:** GARCH(1,1), GJR-GARCH(1,1,1), EGARCH(1,1,1), APARCH(1,1,1), EWMA(0.94), HistoricalVolatility(21). The GARCH family has a constant mean and normal shocks.
- **Estimation:** every 21 sessions, on the last 1000 returns. The tests need a constant
  size, because some models contain others. A second run uses every past return. When an estimation
  fails, the model keeps its previous parameters, and the notes of the asset say how often.
- **What happened** is measured with squared returns.
- **Score:** QLIKE, the lower the better. `results.csv` also has the MSE.
- **Tests:** Diebold-Mariano against GARCH(1,1), and a 90% model confidence set. This set
  contains the best model nine times out of ten.
- **Costs:** none, because nothing is traded. This is not a trading performance.
- **Software:** Python 3.15.3, volatilitylab 0.2.0.dev0 at commit f8bc15b, arch 9.0.0, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1.

The settings were not tuned on these assets.

## Summary

Each cell sums up 3 comparisons, one for each horizon. `+2 -1 (3)` means
significantly better than GARCH(1,1) twice, significantly worse once, and 3 times in the confidence
set. The threshold is 5%. The comparisons of a cell share the same returns, so they
are not separate proofs. A model can be significantly worse and still be in the set, because only
the set allows for the number of models.

QLIKE, models estimated on the last 1000 returns:

| Model                    | US        | Europe    | Japan     | Pacific   | Euro      | Yen       | Bitcoin   |
| ------------------------ | --------- | --------- | --------- | --------- | --------- | --------- | --------- |
| GARCH(1,1)               | (1)       | (3)       | (1)       | (2)       | (3)       | (3)       | (3)       |
| GJR-GARCH(1,1,1)         | +2 -0 (3) | +0 -0 (3) | +2 -0 (3) | +1 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) |
| EGARCH(1,1,1)            | +0 -0 (1) | +0 -0 (3) | +1 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) |
| APARCH(1,1,1)            | +2 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -1 (3) | +0 -1 (3) | +0 -1 (2) |
| EWMA(0.94)               | +0 -3 (1) | +0 -1 (3) | +0 -3 (0) | +0 -2 (2) | +0 -0 (3) | +0 -0 (3) | +0 -3 (0) |
| HistoricalVolatility(21) | +0 -3 (0) | +0 -3 (0) | +0 -3 (0) | +0 -3 (0) | +0 -3 (0) | +0 -0 (0) | +0 -3 (0) |

QLIKE, models estimated on every past return:

| Model                    | US        | Europe    | Japan     | Pacific   | Euro      | Yen       | Bitcoin   |
| ------------------------ | --------- | --------- | --------- | --------- | --------- | --------- | --------- |
| GARCH(1,1)               | (0)       | (2)       | (1)       | (1)       | (3)       | (3)       | (3)       |
| GJR-GARCH(1,1,1)         | +2 -0 (1) | +1 -0 (3) | +2 -0 (3) | +2 -0 (1) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) |
| EGARCH(1,1,1)            | +2 -0 (0) | +1 -0 (3) | +2 -0 (3) | +2 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -2 (1) |
| APARCH(1,1,1)            | +2 -0 (3) | +1 -0 (3) | +2 -0 (3) | +2 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -2 (1) |
| EWMA(0.94)               | +0 -3 (0) | +0 -3 (1) | +0 -3 (0) | +0 -2 (1) | +0 -2 (1) | +0 -1 (3) | +0 -1 (3) |
| HistoricalVolatility(21) | +0 -3 (0) | +0 -3 (0) | +0 -3 (0) | +0 -3 (0) | +0 -3 (0) | +0 -3 (0) | +0 -3 (0) |

MSE, models estimated on the last 1000 returns:

| Model                    | US        | Europe    | Japan     | Pacific   | Euro      | Yen       | Bitcoin   |
| ------------------------ | --------- | --------- | --------- | --------- | --------- | --------- | --------- |
| GARCH(1,1)               | (3)       | (3)       | (2)       | (3)       | (3)       | (3)       | (3)       |
| GJR-GARCH(1,1,1)         | +0 -0 (3) | +0 -0 (3) | +1 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) |
| EGARCH(1,1,1)            | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) |
| APARCH(1,1,1)            | +2 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) |
| EWMA(0.94)               | +0 -0 (3) | +0 -1 (2) | +0 -3 (0) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) |
| HistoricalVolatility(21) | +0 -0 (3) | +0 -3 (2) | +0 -3 (0) | +0 -2 (3) | +0 -1 (2) | +0 -3 (0) | +0 -0 (3) |

## Results by asset

The first line is the QLIKE of GARCH(1,1). The others are the gap with it, negative when the
model is better, and the p-value of the test. Bold values are in the confidence set.

### US stocks

- 8941 returns from 1990-07-02 to 2025-12-31.
- Quality: 252 returns a year, 67 below 0.005%, longest gap in days: 7.
- Source: data library of Kenneth R. French. Return of the stocks that it covers, weighted by value, in US dollars and rounded to 0.01%. The library allows statistics, but no copy of its data.
- File https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip, SHA-256 `22ddbe90cb8a14084074524f6c5c2b7d64f79ae31c7575143cefc0e68e0199fa`.
- Estimated on the last 1000 returns: 7941 forecasts from 1994-06-14 to 2025-12-30.
- Estimated on the last 1000 returns: GARCH(1,1): 5 of 379 estimations gave a warning, the first one on 2020-11-18: GARCH(1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on the last 1000 returns: GJR-GARCH(1,1,1): 4 of 379 estimations gave a warning, the first one on 2020-11-18: GJR-GARCH(1,1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on the last 1000 returns: APARCH(1,1,1): 1 of 379 estimations gave a warning, the first one on 2020-08-20: APARCH(1,1,1): persistence is 3.3352, long horizons are unreliable.
- Estimated on every past return: 7941 forecasts from 1994-06-14 to 2025-12-30.

By horizon, measured with the squared return:

| Model                    | 1 ahead                 | 5 ahead                 | 21 ahead                |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | -8.2968                 | -8.2530                 | **-8.1096**             |
| GJR-GARCH(1,1,1)         | **-0.0307 (p < 0.001)** | **-0.0169 (p = 0.015)** | **+0.0022 (p = 0.750)** |
| EGARCH(1,1,1)            | -0.0164 (p = 0.136)     | +0.0056 (p = 0.654)     | **+0.0300 (p = 0.058)** |
| APARCH(1,1,1)            | **-0.0397 (p < 0.001)** | **-0.0244 (p = 0.010)** | **-0.0066 (p = 0.456)** |
| EWMA(0.94)               | +0.0333 (p < 0.001)     | +0.0321 (p = 0.003)     | **+0.0468 (p = 0.041)** |
| HistoricalVolatility(21) | +0.0846 (p < 0.001)     | +0.0946 (p < 0.001)     | +0.1278 (p < 0.001)     |

By period, 1 session ahead, measured with the squared return:

| Model                    | all                     | to 2004                 | 2005 to 2014            | 2015 to 2019            | from 2020               |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | -8.2968                 | **-8.2523**             | -8.2525                 | -8.7586                 | -8.0639                 |
| GJR-GARCH(1,1,1)         | **-0.0307 (p < 0.001)** | **-0.0225 (p = 0.031)** | **-0.0451 (p < 0.001)** | **-0.0401 (p = 0.071)** | **-0.0133 (p = 0.585)** |
| EGARCH(1,1,1)            | -0.0164 (p = 0.136)     | **-0.0153 (p = 0.247)** | **-0.0193 (p = 0.165)** | -0.0453 (p = 0.127)     | **+0.0109 (p = 0.798)** |
| APARCH(1,1,1)            | **-0.0397 (p < 0.001)** | **-0.0238 (p = 0.054)** | **-0.0402 (p < 0.001)** | **-0.0726 (p = 0.012)** | **-0.0397 (p = 0.021)** |
| EWMA(0.94)               | +0.0333 (p < 0.001)     | **+0.0047 (p = 0.541)** | +0.0233 (p = 0.074)     | +0.0983 (p = 0.014)     | +0.0462 (p = 0.079)     |
| HistoricalVolatility(21) | +0.0846 (p < 0.001)     | +0.0456 (p = 0.002)     | +0.0713 (p = 0.002)     | +0.1765 (p = 0.002)     | +0.0987 (p = 0.007)     |

### European stocks

- 9111 returns from 1990-07-02 to 2025-12-31.
- Quality: 257 returns a year, 45 below 0.005%, longest gap in days: 5.
- Source: data library of Kenneth R. French. Return of the stocks that it covers, weighted by value, in US dollars and rounded to 0.01%. The library allows statistics, but no copy of its data.
- File https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Europe_3_Factors_Daily_CSV.zip, SHA-256 `23542b0392a94b3307081d4f087a8d018cec410c5d623c8939990fb02edfe414`.
- The file also has 152 weekdays without an open exchange (London, Frankfurt, Paris, Zurich). Their return is added to the next session.
- When only some exchanges are open, the return mixes new and old prices.
- Estimated on the last 1000 returns: 8111 forecasts from 1994-05-23 to 2025-12-30.
- Estimated on the last 1000 returns: GARCH(1,1): 4 of 387 estimations gave a warning, the first one on 2010-02-09: GARCH(1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on every past return: 8111 forecasts from 1994-05-23 to 2025-12-30.
- Estimated on every past return: APARCH(1,1,1): 3 of 387 estimations gave a warning, the first one on 1996-10-02: APARCH(1,1,1): persistence is 1.0001, long horizons are unreliable.

By horizon, measured with the squared return:

| Model                    | 1 ahead                 | 5 ahead                 | 21 ahead                |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | **-8.2601**             | **-8.2343**             | **-8.1295**             |
| GJR-GARCH(1,1,1)         | **-0.0104 (p = 0.157)** | **-0.0068 (p = 0.296)** | **+0.0034 (p = 0.609)** |
| EGARCH(1,1,1)            | **+0.0007 (p = 0.952)** | **+0.0036 (p = 0.682)** | **+0.0116 (p = 0.356)** |
| APARCH(1,1,1)            | **-0.0082 (p = 0.371)** | **-0.0050 (p = 0.512)** | **+0.0042 (p = 0.547)** |
| EWMA(0.94)               | **+0.0120 (p = 0.091)** | **+0.0161 (p = 0.047)** | **+0.0228 (p = 0.123)** |
| HistoricalVolatility(21) | +0.0619 (p < 0.001)     | +0.0663 (p < 0.001)     | +0.0728 (p < 0.001)     |

By period, 1 session ahead, measured with the squared return:

| Model                    | all                     | to 2004                 | 2005 to 2014            | 2015 to 2019            | from 2020               |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | **-8.2601**             | **-8.4029**             | -7.9947                 | **-8.6287**             | **-8.1430**             |
| GJR-GARCH(1,1,1)         | **-0.0104 (p = 0.157)** | **-0.0005 (p = 0.933)** | **-0.0226 (p = 0.007)** | **+0.0048 (p = 0.888)** | **-0.0203 (p = 0.202)** |
| EGARCH(1,1,1)            | **+0.0007 (p = 0.952)** | **+0.0061 (p = 0.504)** | **-0.0094 (p = 0.394)** | **+0.0388 (p = 0.497)** | **-0.0239 (p = 0.110)** |
| APARCH(1,1,1)            | **-0.0082 (p = 0.371)** | **+0.0045 (p = 0.572)** | **-0.0194 (p = 0.078)** | **+0.0101 (p = 0.816)** | **-0.0273 (p = 0.150)** |
| EWMA(0.94)               | **+0.0120 (p = 0.091)** | **-0.0046 (p = 0.628)** | +0.0084 (p = 0.264)     | **+0.0395 (p = 0.144)** | **+0.0247 (p = 0.116)** |
| HistoricalVolatility(21) | +0.0619 (p < 0.001)     | +0.0479 (p = 0.001)     | +0.0490 (p < 0.001)     | **+0.1072 (p = 0.039)** | +0.0703 (p = 0.002)     |

### Japanese stocks

- 7107 returns from 1997-01-06 to 2025-12-30.
- Quality: 245 returns a year, 24 below 0.005%, longest gap in days: 11.
- Source: data library of Kenneth R. French. Return of the stocks that it covers, weighted by value, in US dollars and rounded to 0.01%. The library allows statistics, but no copy of its data.
- File https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Japan_3_Factors_Daily_CSV.zip, SHA-256 `7088408ba38e3fb63f685c10c125aa55d4cb5d7afea37a2890f7dad9c9505190`.
- The file also has 459 weekdays without an open exchange (Tokyo). Their return is added to the next session.
- Estimated on the last 1000 returns: 6107 forecasts from 2001-01-26 to 2025-12-29.
- Estimated on every past return: 6107 forecasts from 2001-01-26 to 2025-12-29.

By horizon, measured with the squared return:

| Model                    | 1 ahead                 | 5 ahead                 | 21 ahead                |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | -7.8632                 | -7.8011                 | **-7.7158**             |
| GJR-GARCH(1,1,1)         | **-0.0138 (p = 0.006)** | **-0.0117 (p = 0.018)** | **-0.0057 (p = 0.260)** |
| EGARCH(1,1,1)            | **-0.0124 (p = 0.037)** | **-0.0098 (p = 0.173)** | **-0.0062 (p = 0.523)** |
| APARCH(1,1,1)            | **+0.0028 (p = 0.884)** | **-0.0029 (p = 0.839)** | **-0.0022 (p = 0.852)** |
| EWMA(0.94)               | +0.0332 (p = 0.003)     | +0.0341 (p = 0.015)     | +0.0588 (p = 0.017)     |
| HistoricalVolatility(21) | +0.0763 (p < 0.001)     | +0.0792 (p < 0.001)     | +0.1051 (p < 0.001)     |

By period, 1 session ahead, measured with the squared return:

| Model                    | all                     | to 2004                 | 2005 to 2014            | 2015 to 2019            | from 2020               |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | -7.8632                 | **-7.5064**             | **-7.7835**             | **-8.2371**             | **-7.9207**             |
| GJR-GARCH(1,1,1)         | **-0.0138 (p = 0.006)** | **-0.0093 (p = 0.099)** | **-0.0115 (p = 0.079)** | **-0.0252 (p = 0.025)** | **-0.0110 (p = 0.495)** |
| EGARCH(1,1,1)            | **-0.0124 (p = 0.037)** | **-0.0040 (p = 0.603)** | **-0.0119 (p = 0.089)** | **-0.0374 (p = 0.041)** | **+0.0024 (p = 0.867)** |
| APARCH(1,1,1)            | **+0.0028 (p = 0.884)** | **+0.0029 (p = 0.742)** | **-0.0111 (p = 0.083)** | **-0.0467 (p = 0.025)** | **+0.0672 (p = 0.369)** |
| EWMA(0.94)               | +0.0332 (p = 0.003)     | **+0.0194 (p = 0.092)** | **+0.0220 (p = 0.142)** | **+0.0179 (p = 0.334)** | +0.0740 (p = 0.008)     |
| HistoricalVolatility(21) | +0.0763 (p < 0.001)     | **+0.0438 (p = 0.024)** | +0.0577 (p = 0.004)     | +0.0908 (p = 0.010)     | +0.1167 (p = 0.002)     |

### Asia-Pacific stocks without Japan

- 9164 returns from 1990-07-02 to 2025-12-31.
- Quality: 258 returns a year, 41 below 0.005%, longest gap in days: 4.
- Source: data library of Kenneth R. French. Return of the stocks that it covers, weighted by value, in US dollars and rounded to 0.01%. The library allows statistics, but no copy of its data.
- File https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Asia_Pacific_ex_Japan_3_Factors_Daily_CSV.zip, SHA-256 `e71c898121e10e125f2d523456ec21ed98aeb3545505b19f32cc71e93c8ff67c`.
- The file also has 99 weekdays without an open exchange (Sydney, Hong Kong, Singapore). Their return is added to the next session.
- When only some exchanges are open, the return mixes new and old prices.
- Estimated on the last 1000 returns: 8164 forecasts from 1994-05-13 to 2025-12-30.
- Estimated on every past return: 8164 forecasts from 1994-05-13 to 2025-12-30.

By horizon, measured with the squared return:

| Model                    | 1 ahead                 | 5 ahead                 | 21 ahead                |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | -8.4498                 | **-8.4095**             | **-8.3016**             |
| GJR-GARCH(1,1,1)         | **-0.0140 (p = 0.025)** | **-0.0067 (p = 0.346)** | **+0.0161 (p = 0.136)** |
| EGARCH(1,1,1)            | **-0.0012 (p = 0.930)** | **+0.0110 (p = 0.571)** | **+0.0260 (p = 0.259)** |
| APARCH(1,1,1)            | **-0.0091 (p = 0.256)** | **-0.0028 (p = 0.737)** | **+0.0176 (p = 0.165)** |
| EWMA(0.94)               | +0.0192 (p = 0.014)     | **+0.0210 (p = 0.046)** | **+0.0113 (p = 0.545)** |
| HistoricalVolatility(21) | +0.0745 (p < 0.001)     | +0.0800 (p < 0.001)     | +0.0844 (p < 0.001)     |

By period, 1 session ahead, measured with the squared return:

| Model                    | all                     | to 2004                 | 2005 to 2014            | 2015 to 2019            | from 2020               |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | -8.4498                 | **-8.3941**             | **-8.2968**             | **-8.8862**             | **-8.4402**             |
| GJR-GARCH(1,1,1)         | **-0.0140 (p = 0.025)** | **-0.0140 (p = 0.161)** | **-0.0111 (p = 0.341)** | **-0.0186 (p = 0.122)** | **-0.0148 (p = 0.255)** |
| EGARCH(1,1,1)            | **-0.0012 (p = 0.930)** | **-0.0115 (p = 0.320)** | **-0.0094 (p = 0.374)** | **+0.0436 (p = 0.599)** | **-0.0068 (p = 0.634)** |
| APARCH(1,1,1)            | **-0.0091 (p = 0.256)** | **-0.0160 (p = 0.161)** | **-0.0023 (p = 0.878)** | **-0.0249 (p = 0.211)** | **+0.0053 (p = 0.786)** |
| EWMA(0.94)               | +0.0192 (p = 0.014)     | **+0.0248 (p = 0.148)** | **+0.0150 (p = 0.111)** | **+0.0058 (p = 0.596)** | **+0.0277 (p = 0.117)** |
| HistoricalVolatility(21) | +0.0745 (p < 0.001)     | +0.0861 (p = 0.002)     | +0.0648 (p < 0.001)     | +0.0782 (p = 0.013)     | +0.0671 (p = 0.004)     |

### Euro in US dollars

- 6912 returns from 1999-01-05 to 2025-12-31.
- Quality: 256 returns a year, 53 below 0.005%, longest gap in days: 5.
- Source: ECB statistics, euro reference rates at 14:15 CET.
- File https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip, SHA-256 `136277cab63e26d0c4431b9d5b30553d38124be9b50b1e3d74d7ed13cdfe11c8`.
- Estimated on the last 1000 returns: 5912 forecasts from 2002-11-27 to 2025-12-30.
- Estimated on the last 1000 returns: GARCH(1,1): 9 of 282 estimations gave a warning, the first one on 2008-09-24: GARCH(1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on the last 1000 returns: GJR-GARCH(1,1,1): 12 of 282 estimations gave a warning, the first one on 2008-09-24: GJR-GARCH(1,1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on the last 1000 returns: APARCH(1,1,1): 2 of 282 estimations failed and kept the previous parameters, the first one on 2016-08-09: APARCH(1,1,1) has no usable estimate: the optimiser stopped early (code 4).
- Estimated on the last 1000 returns: APARCH(1,1,1): 19 of 282 estimations gave a warning, the first one on 2008-09-24: APARCH(1,1,1): persistence is 1.0004, long horizons are unreliable.
- Estimated on every past return: 5912 forecasts from 2002-11-27 to 2025-12-30.

By horizon, measured with the squared return:

| Model                    | 1 ahead                 | 5 ahead                 | 21 ahead                |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | **-9.4895**             | **-9.4865**             | **-9.4723**             |
| GJR-GARCH(1,1,1)         | **+0.0024 (p = 0.352)** | **+0.0016 (p = 0.504)** | **+0.0011 (p = 0.606)** |
| EGARCH(1,1,1)            | **+0.0037 (p = 0.533)** | **+0.0020 (p = 0.716)** | **+0.0017 (p = 0.757)** |
| APARCH(1,1,1)            | **+0.0095 (p = 0.041)** | **+0.0082 (p = 0.063)** | **+0.0067 (p = 0.143)** |
| EWMA(0.94)               | **+0.0065 (p = 0.427)** | **+0.0034 (p = 0.677)** | **+0.0036 (p = 0.584)** |
| HistoricalVolatility(21) | +0.0546 (p < 0.001)     | +0.0518 (p < 0.001)     | +0.0500 (p < 0.001)     |

By period, 1 session ahead, measured with the squared return:

| Model                    | all                     | to 2004                 | 2005 to 2014            | 2015 to 2019            | from 2020               |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | **-9.4895**             | **-9.1600**             | **-9.3527**             | **-9.5992**             | **-9.7414**             |
| GJR-GARCH(1,1,1)         | **+0.0024 (p = 0.352)** | **+0.0010 (p = 0.574)** | **+0.0025 (p = 0.233)** | **+0.0015 (p = 0.892)** | **+0.0035 (p = 0.272)** |
| EGARCH(1,1,1)            | **+0.0037 (p = 0.533)** | **-0.0066 (p = 0.085)** | **+0.0050 (p = 0.304)** | **+0.0059 (p = 0.769)** | **+0.0032 (p = 0.696)** |
| APARCH(1,1,1)            | **+0.0095 (p = 0.041)** | **-0.0090 (p = 0.087)** | **+0.0046 (p = 0.352)** | **+0.0192 (p = 0.133)** | **+0.0160 (p = 0.105)** |
| EWMA(0.94)               | **+0.0065 (p = 0.427)** | +0.0254 (p = 0.046)     | **+0.0023 (p = 0.788)** | **+0.0244 (p = 0.074)** | **-0.0078 (p = 0.751)** |
| HistoricalVolatility(21) | +0.0546 (p < 0.001)     | +0.0601 (p = 0.039)     | +0.0322 (p = 0.006)     | +0.1136 (p = 0.003)     | +0.0409 (p = 0.164)     |

### Yen in US dollars

- 6912 returns from 1999-01-05 to 2025-12-31.
- Quality: 256 returns a year, 50 below 0.005%, longest gap in days: 5.
- Source: ECB statistics, euro reference rates at 14:15 CET.
- File https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip, SHA-256 `136277cab63e26d0c4431b9d5b30553d38124be9b50b1e3d74d7ed13cdfe11c8`.
- Estimated on the last 1000 returns: 5912 forecasts from 2002-11-27 to 2025-12-30.
- Estimated on the last 1000 returns: GARCH(1,1): 1 of 282 estimations gave a warning, the first one on 2024-08-21: GARCH(1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on every past return: 5912 forecasts from 2002-11-27 to 2025-12-30.

By horizon, measured with the squared return:

| Model                    | 1 ahead                 | 5 ahead                 | 21 ahead                |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | **-9.2864**             | **-9.2731**             | **-9.2227**             |
| GJR-GARCH(1,1,1)         | **-0.0042 (p = 0.522)** | **-0.0003 (p = 0.966)** | **+0.0071 (p = 0.313)** |
| EGARCH(1,1,1)            | **+0.0114 (p = 0.382)** | **+0.0106 (p = 0.397)** | **+0.0181 (p = 0.226)** |
| APARCH(1,1,1)            | **-0.0005 (p = 0.954)** | **+0.0025 (p = 0.782)** | **+0.0151 (p = 0.049)** |
| EWMA(0.94)               | **-0.0331 (p = 0.267)** | **-0.0306 (p = 0.305)** | **-0.0186 (p = 0.405)** |
| HistoricalVolatility(21) | +0.0167 (p = 0.614)     | +0.0193 (p = 0.555)     | +0.0514 (p = 0.104)     |

By period, 1 session ahead, measured with the squared return:

| Model                    | all                     | to 2004                 | 2005 to 2014            | 2015 to 2019            | from 2020               |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | **-9.2864**             | **-9.3689**             | **-9.1463**             | **-9.6284**             | **-9.2065**             |
| GJR-GARCH(1,1,1)         | **-0.0042 (p = 0.522)** | **+0.0040 (p = 0.045)** | **-0.0076 (p = 0.502)** | **+0.0033 (p = 0.290)** | **-0.0076 (p = 0.600)** |
| EGARCH(1,1,1)            | **+0.0114 (p = 0.382)** | **+0.0015 (p = 0.724)** | **-0.0013 (p = 0.937)** | **+0.0041 (p = 0.508)** | **+0.0419 (p = 0.289)** |
| APARCH(1,1,1)            | **-0.0005 (p = 0.954)** | **+0.0002 (p = 0.962)** | **+0.0015 (p = 0.921)** | **+0.0059 (p = 0.088)** | **-0.0095 (p = 0.696)** |
| EWMA(0.94)               | **-0.0331 (p = 0.267)** | **+0.0105 (p = 0.646)** | **-0.0136 (p = 0.576)** | **+0.0134 (p = 0.143)** | **-0.1195 (p = 0.249)** |
| HistoricalVolatility(21) | +0.0167 (p = 0.614)     | **+0.0145 (p = 0.565)** | +0.0453 (p = 0.289)     | **+0.0398 (p = 0.015)** | -0.0494 (p = 0.637)     |

### Bitcoin in US dollars

- 5645 returns from 2010-07-19 to 2025-12-31.
- Quality: 365 returns a year, 20 below 0.005%, longest gap in days: 1.
- Source: Coin Metrics community data, under the CC BY-NC 4.0 licence.
- File https://raw.githubusercontent.com/coinmetrics/data/master/csv/btc.csv, SHA-256 `06495ff8e643432e6948b7b4686ce44fc106217287dabdc1b38351d9ddec46c3`.
- Estimated on the last 1000 returns: 4645 forecasts from 2013-04-13 to 2025-12-30.
- Estimated on the last 1000 returns: GARCH(1,1): 24 of 222 estimations gave a warning, the first one on 2013-05-25: GARCH(1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on the last 1000 returns: GJR-GARCH(1,1,1): 30 of 222 estimations gave a warning, the first one on 2013-04-13: GJR-GARCH(1,1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on the last 1000 returns: APARCH(1,1,1): 4 of 222 estimations gave a warning, the first one on 2018-05-26: APARCH(1,1,1): persistence is 1.0169, long horizons are unreliable.
- Estimated on every past return: 4645 forecasts from 2013-04-13 to 2025-12-30.
- Estimated on every past return: GARCH(1,1): 57 of 222 estimations gave a warning, the first one on 2013-05-04: GARCH(1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on every past return: GJR-GARCH(1,1,1): 60 of 222 estimations gave a warning, the first one on 2013-04-13: GJR-GARCH(1,1,1): persistence is 1.0000, long horizons are unreliable.

By horizon, measured with the squared return:

| Model                    | 1 ahead                 | 5 ahead                 | 21 ahead                |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | **-5.7470**             | **-5.7139**             | **-5.6313**             |
| GJR-GARCH(1,1,1)         | **-0.0018 (p = 0.711)** | **+0.0025 (p = 0.430)** | **+0.0032 (p = 0.100)** |
| EGARCH(1,1,1)            | **+0.0029 (p = 0.810)** | **+0.0057 (p = 0.589)** | **+0.0226 (p = 0.076)** |
| APARCH(1,1,1)            | **+0.0038 (p = 0.703)** | **+0.0078 (p = 0.459)** | +0.0518 (p = 0.005)     |
| EWMA(0.94)               | +0.0791 (p = 0.005)     | +0.1087 (p = 0.003)     | +0.1812 (p = 0.013)     |
| HistoricalVolatility(21) | +0.3025 (p < 0.001)     | +0.3586 (p < 0.001)     | +0.5013 (p = 0.002)     |

By period, 1 session ahead, measured with the squared return:

| Model                    | all                     | 2005 to 2014            | 2015 to 2019            | from 2020               |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | **-5.7470**             | **-5.1583**             | **-5.6514**             | **-5.9954**             |
| GJR-GARCH(1,1,1)         | **-0.0018 (p = 0.711)** | **+0.0003 (p = 0.910)** | **+0.0041 (p = 0.117)** | **-0.0072 (p = 0.453)** |
| EGARCH(1,1,1)            | **+0.0029 (p = 0.810)** | **+0.0823 (p = 0.282)** | **-0.0051 (p = 0.653)** | **-0.0132 (p = 0.058)** |
| APARCH(1,1,1)            | **+0.0038 (p = 0.703)** | **+0.0088 (p = 0.854)** | **+0.0062 (p = 0.703)** | **+0.0005 (p = 0.963)** |
| EWMA(0.94)               | +0.0791 (p = 0.005)     | **+0.1309 (p = 0.157)** | **+0.0855 (p = 0.120)** | **+0.0589 (p = 0.152)** |
| HistoricalVolatility(21) | +0.3025 (p < 0.001)     | **+0.4470 (p = 0.072)** | +0.3893 (p = 0.009)     | +0.1886 (p = 0.008)     |

## Limits

- Volatility is never observed, and its measures are noisy: a real gap can go unnoticed.
- Forecasts of 21 sessions overlap: 1,000 of them hold fewer than 50 independent ones.
- Each p-value covers one comparison. Without any real gap, one in twenty would still be below 5%.
- The models see the latest version of each return, even if it was corrected later. A later download
  can therefore give slightly different numbers.
- The assets were chosen today. Markets that disappeared are not represented.
- Another computer can give slightly different numbers, because a search can end at another point.
- Other settings, such as Student t shocks or another window, can change the ranking.
