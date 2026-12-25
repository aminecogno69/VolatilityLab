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
- **Tests:** Diebold-Mariano against GARCH(1,1), and a 90% model confidence set. It is
  made to contain the best model nine times out of ten, and does so less often with extreme returns.
- **Costs:** none, because nothing is traded. This is not a trading performance.
- **Software:** Python 3.15.3, volatilitylab 0.3.0, arch 9.0.0, numpy 2.5.5, pandas 3.1.2, scipy 1.18.1.

The estimation changed after earlier runs on the open data. The limits of the EGARCH search were
chosen because it had no usable estimate for US stocks from 1990 to 1994. The returns are now
divided by their standard deviation, because the estimates depended on their unit. The estimation
now searches from several points, because one search could end on a poor estimate. The power of an
APARCH is now 1 or more, because rounding could choose a lower one. The points were chosen by the
likelihood on invented markets and on bitcoin, never by a score of this benchmark. The other
settings were not tuned.

## Summary

Each cell sums up 3 comparisons, one for each horizon. `+2 -1 (3)` means
significantly better than GARCH(1,1) twice, significantly worse once, and 3 times in the confidence
set. The threshold is 5%. The comparisons of a cell share the same returns, so they
are not separate proofs. A model can be significantly worse and still be in the set, because only
the set allows for the number of models.

QLIKE, models estimated on the last 1000 returns:

| Model                    | US        | Europe    | Japan     | Pacific   | Euro      | Yen       |
| ------------------------ | --------- | --------- | --------- | --------- | --------- | --------- |
| GARCH(1,1)               | (1)       | (3)       | (1)       | (2)       | (3)       | (3)       |
| GJR-GARCH(1,1,1)         | +2 -0 (3) | +0 -0 (3) | +2 -0 (3) | +1 -0 (3) | +0 -0 (3) | +0 -0 (3) |
| EGARCH(1,1,1)            | +0 -0 (0) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) |
| APARCH(1,1,1)            | +1 -0 (3) | +0 -0 (3) | +1 -0 (3) | +1 -0 (3) | +0 -0 (3) | +0 -1 (3) |
| EWMA(0.94)               | +0 -3 (1) | +0 -1 (3) | +0 -3 (0) | +0 -2 (2) | +0 -0 (3) | +0 -0 (3) |
| HistoricalVolatility(21) | +0 -3 (0) | +0 -3 (0) | +0 -3 (0) | +0 -3 (0) | +0 -3 (0) | +0 -0 (0) |

QLIKE, models estimated on every past return:

| Model                    | US        | Europe    | Japan     | Pacific   | Euro      | Yen       |
| ------------------------ | --------- | --------- | --------- | --------- | --------- | --------- |
| GARCH(1,1)               | (1)       | (2)       | (1)       | (1)       | (3)       | (3)       |
| GJR-GARCH(1,1,1)         | +2 -0 (2) | +1 -0 (3) | +2 -0 (3) | +2 -0 (1) | +0 -0 (3) | +0 -0 (3) |
| EGARCH(1,1,1)            | +2 -0 (0) | +1 -0 (3) | +2 -0 (3) | +2 -0 (3) | +0 -0 (3) | +0 -0 (3) |
| APARCH(1,1,1)            | +2 -0 (3) | +2 -0 (3) | +2 -0 (3) | +2 -0 (3) | +0 -0 (3) | +0 -0 (3) |
| EWMA(0.94)               | +0 -3 (0) | +0 -3 (1) | +0 -3 (0) | +0 -2 (1) | +0 -2 (1) | +0 -1 (3) |
| HistoricalVolatility(21) | +0 -3 (0) | +0 -3 (0) | +0 -3 (0) | +0 -3 (0) | +0 -3 (0) | +0 -3 (0) |

MSE, models estimated on the last 1000 returns:

| Model                    | US        | Europe    | Japan     | Pacific   | Euro      | Yen       |
| ------------------------ | --------- | --------- | --------- | --------- | --------- | --------- |
| GARCH(1,1)               | (0)       | (3)       | (2)       | (3)       | (3)       | (3)       |
| GJR-GARCH(1,1,1)         | +0 -0 (3) | +0 -0 (3) | +1 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) |
| EGARCH(1,1,1)            | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) |
| APARCH(1,1,1)            | +3 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) |
| EWMA(0.94)               | +0 -0 (3) | +0 -1 (2) | +0 -3 (0) | +0 -0 (3) | +0 -0 (3) | +0 -0 (3) |
| HistoricalVolatility(21) | +0 -0 (3) | +0 -3 (2) | +0 -3 (0) | +0 -2 (3) | +0 -1 (2) | +0 -3 (0) |

## Which gaps are not reliable

The tables above come from the usual test. Here, a gap counts only when three tests agree on it,
with QLIKE. `+2 -1 ?1` means better than GARCH(1,1) twice, worse once, and one answer that is not
reliable. Statistical inference is not reliable when there are fewer than 1,000 forecasts, when the
gap between two forecasts lasts too long for their number, or when one test finds a gap at 5% and
another does not. These criteria never prove that an inference is reliable: a gap describes the
period studied. `results.csv` has the p-value of each test.

Models estimated on the last 1000 returns:

| Model                    | US       | Europe   | Japan    | Pacific  | Euro     | Yen      |
| ------------------------ | -------- | -------- | -------- | -------- | -------- | -------- |
| GJR-GARCH(1,1,1)         | +1 -0 ?1 | +0 -0 ?0 | +2 -0 ?0 | +0 -0 ?1 | +0 -0 ?0 | +0 -0 ?0 |
| EGARCH(1,1,1)            | +0 -0 ?0 | +0 -0 ?0 | +0 -0 ?0 | +0 -0 ?0 | +0 -0 ?0 | +0 -0 ?0 |
| APARCH(1,1,1)            | +0 -0 ?1 | +0 -0 ?0 | +1 -0 ?1 | +0 -0 ?1 | +0 -0 ?0 | +0 -0 ?1 |
| EWMA(0.94)               | +0 -1 ?2 | +0 -0 ?1 | +0 -3 ?0 | +0 -2 ?0 | +0 -0 ?0 | +0 -0 ?0 |
| HistoricalVolatility(21) | +0 -3 ?0 | +0 -3 ?0 | +0 -3 ?0 | +0 -3 ?0 | +0 -3 ?0 | +0 -0 ?0 |

Models estimated on every past return:

| Model                    | US       | Europe   | Japan    | Pacific  | Euro     | Yen      |
| ------------------------ | -------- | -------- | -------- | -------- | -------- | -------- |
| GJR-GARCH(1,1,1)         | +1 -0 ?1 | +0 -0 ?1 | +2 -0 ?0 | +2 -0 ?0 | +0 -0 ?0 | +0 -0 ?0 |
| EGARCH(1,1,1)            | +1 -0 ?1 | +0 -0 ?1 | +2 -0 ?0 | +2 -0 ?0 | +0 -0 ?0 | +0 -0 ?0 |
| APARCH(1,1,1)            | +2 -0 ?0 | +0 -0 ?2 | +2 -0 ?0 | +2 -0 ?1 | +0 -0 ?0 | +0 -0 ?0 |
| EWMA(0.94)               | +0 -2 ?1 | +0 -1 ?2 | +0 -3 ?0 | +0 -2 ?0 | +0 -1 ?2 | +0 -1 ?0 |
| HistoricalVolatility(21) | +0 -3 ?0 | +0 -3 ?0 | +0 -3 ?0 | +0 -3 ?0 | +0 -3 ?0 | +0 -3 ?0 |

## Results by asset

The first line is the QLIKE of GARCH(1,1). The others are the gap with it, negative when the
model is better, and the p-value of the test. Bold values are in the confidence set.

### US stocks

- 8941 returns from 1990-07-02 to 2025-12-31.
- Quality: 252 returns a year, 67 below 0.005%, longest gap in days: 7.
- Source: data library of Kenneth R. French. Return of the stocks that it covers, weighted by value, in US dollars and rounded to 0.01%. The library allows statistics, but no copy of its data.
- File https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip, SHA-256 `22ddbe90cb8a14084074524f6c5c2b7d64f79ae31c7575143cefc0e68e0199fa`.
- Estimated on the last 1000 returns: 7941 forecasts from 1994-06-14 to 2025-12-30.
- Estimated on the last 1000 returns: GARCH(1,1): 4 of 379 estimations gave a warning, the first one on 2020-11-18: GARCH(1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on the last 1000 returns: GJR-GARCH(1,1,1): 5 of 379 estimations gave a warning, the first one on 2020-11-18: GJR-GARCH(1,1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on the last 1000 returns: APARCH(1,1,1): 1 of 379 estimations gave a warning, the first one on 1994-08-12: APARCH(1,1,1): the last search did not confirm the estimate, a better one may exist.
- Estimated on every past return: 7941 forecasts from 1994-06-14 to 2025-12-30.

By horizon, measured with the squared return:

| Model                    | 1 ahead                 | 5 ahead                 | 21 ahead                |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | -8.2970                 | -8.2529                 | **-8.1092**             |
| GJR-GARCH(1,1,1)         | **-0.0306 (p < 0.001)** | **-0.0175 (p = 0.011)** | **+0.0011 (p = 0.877)** |
| EGARCH(1,1,1)            | -0.0158 (p = 0.149)     | +0.0057 (p = 0.648)     | +0.0288 (p = 0.069)     |
| APARCH(1,1,1)            | **-0.0349 (p = 0.001)** | **-0.0178 (p = 0.103)** | **-0.0083 (p = 0.268)** |
| EWMA(0.94)               | +0.0335 (p < 0.001)     | +0.0320 (p = 0.003)     | **+0.0464 (p = 0.043)** |
| HistoricalVolatility(21) | +0.0847 (p < 0.001)     | +0.0945 (p < 0.001)     | +0.1275 (p < 0.001)     |

By period, 1 session ahead, measured with the squared return:

| Model                    | all                     | to 2004                 | 2005 to 2014            | 2015 to 2019            | from 2020               |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | -8.2970                 | **-8.2528**             | -8.2525                 | -8.7586                 | **-8.0639**             |
| GJR-GARCH(1,1,1)         | **-0.0306 (p < 0.001)** | **-0.0223 (p = 0.033)** | **-0.0451 (p < 0.001)** | -0.0401 (p = 0.071)     | **-0.0133 (p = 0.584)** |
| EGARCH(1,1,1)            | -0.0158 (p = 0.149)     | **-0.0151 (p = 0.253)** | -0.0193 (p = 0.164)     | -0.0453 (p = 0.127)     | **+0.0136 (p = 0.749)** |
| APARCH(1,1,1)            | **-0.0349 (p = 0.001)** | **-0.0282 (p = 0.021)** | **-0.0465 (p < 0.001)** | **-0.0741 (p = 0.003)** | **+0.0055 (p = 0.907)** |
| EWMA(0.94)               | +0.0335 (p < 0.001)     | **+0.0053 (p = 0.500)** | +0.0233 (p = 0.074)     | +0.0983 (p = 0.014)     | **+0.0462 (p = 0.079)** |
| HistoricalVolatility(21) | +0.0847 (p < 0.001)     | +0.0461 (p = 0.001)     | +0.0714 (p = 0.002)     | +0.1765 (p = 0.002)     | +0.0987 (p = 0.007)     |

### European stocks

- 9111 returns from 1990-07-02 to 2025-12-31.
- Quality: 257 returns a year, 45 below 0.005%, longest gap in days: 5.
- Source: data library of Kenneth R. French. Return of the stocks that it covers, weighted by value, in US dollars and rounded to 0.01%. The library allows statistics, but no copy of its data.
- File https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Europe_3_Factors_Daily_CSV.zip, SHA-256 `23542b0392a94b3307081d4f087a8d018cec410c5d623c8939990fb02edfe414`.
- The file also has 152 weekdays without an open exchange (London, Frankfurt, Paris, Zurich). Their return is added to the next session.
- When only some exchanges are open, the return mixes new and old prices.
- Estimated on the last 1000 returns: 8111 forecasts from 1994-05-23 to 2025-12-30.
- Estimated on the last 1000 returns: GARCH(1,1): 6 of 387 estimations gave a warning, the first one on 1996-10-02: GARCH(1,1): the last search did not confirm the estimate, a better one may exist.
- Estimated on the last 1000 returns: GJR-GARCH(1,1,1): 1 of 387 estimations gave a warning, the first one on 1996-07-05: GJR-GARCH(1,1,1): the last search did not confirm the estimate, a better one may exist.
- Estimated on every past return: 8111 forecasts from 1994-05-23 to 2025-12-30.
- Estimated on every past return: APARCH(1,1,1): 4 of 387 estimations gave a warning, the first one on 1996-09-03: APARCH(1,1,1): persistence is 1.0000, long horizons are unreliable.

By horizon, measured with the squared return:

| Model                    | 1 ahead                 | 5 ahead                 | 21 ahead                |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | **-8.2607**             | **-8.2351**             | **-8.1313**             |
| GJR-GARCH(1,1,1)         | **-0.0097 (p = 0.192)** | **-0.0060 (p = 0.363)** | **+0.0051 (p = 0.461)** |
| EGARCH(1,1,1)            | **-0.0002 (p = 0.988)** | **+0.0030 (p = 0.734)** | **+0.0118 (p = 0.348)** |
| APARCH(1,1,1)            | **-0.0091 (p = 0.315)** | **-0.0058 (p = 0.448)** | **+0.0032 (p = 0.643)** |
| EWMA(0.94)               | **+0.0127 (p = 0.074)** | **+0.0170 (p = 0.036)** | **+0.0246 (p = 0.097)** |
| HistoricalVolatility(21) | +0.0625 (p < 0.001)     | +0.0671 (p < 0.001)     | +0.0746 (p < 0.001)     |

By period, 1 session ahead, measured with the squared return:

| Model                    | all                     | to 2004                 | 2005 to 2014            | 2015 to 2019            | from 2020               |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | **-8.2607**             | **-8.4049**             | -7.9947                 | **-8.6287**             | **-8.1430**             |
| GJR-GARCH(1,1,1)         | **-0.0097 (p = 0.192)** | **+0.0018 (p = 0.790)** | **-0.0226 (p = 0.007)** | **+0.0048 (p = 0.888)** | **-0.0203 (p = 0.202)** |
| EGARCH(1,1,1)            | **-0.0002 (p = 0.988)** | **+0.0037 (p = 0.680)** | **-0.0094 (p = 0.394)** | **+0.0388 (p = 0.497)** | **-0.0239 (p = 0.110)** |
| APARCH(1,1,1)            | **-0.0091 (p = 0.315)** | **+0.0058 (p = 0.475)** | **-0.0224 (p = 0.024)** | **+0.0101 (p = 0.816)** | **-0.0294 (p = 0.111)** |
| EWMA(0.94)               | **+0.0127 (p = 0.074)** | **-0.0026 (p = 0.780)** | +0.0084 (p = 0.264)     | **+0.0395 (p = 0.144)** | **+0.0247 (p = 0.116)** |
| HistoricalVolatility(21) | +0.0625 (p < 0.001)     | +0.0499 (p < 0.001)     | +0.0490 (p < 0.001)     | **+0.1072 (p = 0.039)** | +0.0703 (p = 0.002)     |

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
| GJR-GARCH(1,1,1)         | **-0.0138 (p = 0.006)** | **-0.0117 (p = 0.018)** | **-0.0057 (p = 0.259)** |
| EGARCH(1,1,1)            | **+0.0050 (p = 0.799)** | **+0.0042 (p = 0.810)** | **+0.0023 (p = 0.847)** |
| APARCH(1,1,1)            | **-0.0166 (p = 0.007)** | **-0.0149 (p = 0.054)** | **-0.0097 (p = 0.249)** |
| EWMA(0.94)               | +0.0332 (p = 0.003)     | +0.0341 (p = 0.015)     | +0.0588 (p = 0.017)     |
| HistoricalVolatility(21) | +0.0763 (p < 0.001)     | +0.0792 (p < 0.001)     | +0.1051 (p < 0.001)     |

By period, 1 session ahead, measured with the squared return:

| Model                    | all                     | to 2004                 | 2005 to 2014            | 2015 to 2019            | from 2020               |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | -7.8632                 | **-7.5064**             | **-7.7835**             | -8.2371                 | **-7.9207**             |
| GJR-GARCH(1,1,1)         | **-0.0138 (p = 0.006)** | **-0.0093 (p = 0.099)** | **-0.0115 (p = 0.079)** | -0.0252 (p = 0.025)     | **-0.0110 (p = 0.495)** |
| EGARCH(1,1,1)            | **+0.0050 (p = 0.799)** | **-0.0029 (p = 0.710)** | **-0.0119 (p = 0.089)** | **-0.0374 (p = 0.041)** | **+0.0739 (p = 0.336)** |
| APARCH(1,1,1)            | **-0.0166 (p = 0.007)** | **-0.0049 (p = 0.383)** | **-0.0111 (p = 0.083)** | **-0.0482 (p = 0.007)** | **-0.0073 (p = 0.668)** |
| EWMA(0.94)               | +0.0332 (p = 0.003)     | **+0.0194 (p = 0.092)** | **+0.0220 (p = 0.142)** | +0.0179 (p = 0.334)     | +0.0740 (p = 0.008)     |
| HistoricalVolatility(21) | +0.0763 (p < 0.001)     | +0.0438 (p = 0.024)     | +0.0577 (p = 0.004)     | +0.0908 (p = 0.010)     | +0.1167 (p = 0.002)     |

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
| EGARCH(1,1,1)            | **-0.0013 (p = 0.930)** | **+0.0110 (p = 0.572)** | **+0.0260 (p = 0.259)** |
| APARCH(1,1,1)            | **-0.0149 (p = 0.034)** | **-0.0068 (p = 0.393)** | **+0.0155 (p = 0.226)** |
| EWMA(0.94)               | +0.0192 (p = 0.014)     | **+0.0210 (p = 0.046)** | **+0.0113 (p = 0.545)** |
| HistoricalVolatility(21) | +0.0745 (p < 0.001)     | +0.0800 (p < 0.001)     | +0.0844 (p < 0.001)     |

By period, 1 session ahead, measured with the squared return:

| Model                    | all                     | to 2004                 | 2005 to 2014            | 2015 to 2019            | from 2020               |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | -8.4498                 | **-8.3941**             | **-8.2968**             | **-8.8862**             | **-8.4402**             |
| GJR-GARCH(1,1,1)         | **-0.0140 (p = 0.025)** | **-0.0140 (p = 0.161)** | **-0.0111 (p = 0.341)** | **-0.0186 (p = 0.122)** | **-0.0148 (p = 0.255)** |
| EGARCH(1,1,1)            | **-0.0013 (p = 0.930)** | **-0.0116 (p = 0.319)** | **-0.0094 (p = 0.374)** | **+0.0436 (p = 0.599)** | **-0.0068 (p = 0.634)** |
| APARCH(1,1,1)            | **-0.0149 (p = 0.034)** | **-0.0160 (p = 0.161)** | **-0.0150 (p = 0.223)** | **-0.0267 (p = 0.161)** | **-0.0030 (p = 0.845)** |
| EWMA(0.94)               | +0.0192 (p = 0.014)     | **+0.0248 (p = 0.148)** | **+0.0150 (p = 0.111)** | **+0.0058 (p = 0.596)** | **+0.0277 (p = 0.117)** |
| HistoricalVolatility(21) | +0.0745 (p < 0.001)     | +0.0861 (p = 0.002)     | +0.0648 (p < 0.001)     | +0.0782 (p = 0.013)     | +0.0671 (p = 0.004)     |

### Euro in US dollars

- 6912 returns from 1999-01-05 to 2025-12-31.
- Quality: 256 returns a year, 53 below 0.005%, longest gap in days: 5.
- Source: ECB statistics, euro reference rates at 14:15 CET.
- File https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip, SHA-256 `136277cab63e26d0c4431b9d5b30553d38124be9b50b1e3d74d7ed13cdfe11c8`.
- Estimated on the last 1000 returns: 5912 forecasts from 2002-11-27 to 2025-12-30.
- Estimated on the last 1000 returns: GARCH(1,1): 5 of 282 estimations gave a warning, the first one on 2008-10-23: GARCH(1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on the last 1000 returns: GJR-GARCH(1,1,1): 17 of 282 estimations gave a warning, the first one on 2008-09-24: GJR-GARCH(1,1,1): persistence is 1.0000, long horizons are unreliable.
- Estimated on the last 1000 returns: APARCH(1,1,1): 20 of 282 estimations gave a warning, the first one on 2008-09-24: APARCH(1,1,1): persistence is 1.0004, long horizons are unreliable.
- Estimated on every past return: 5912 forecasts from 2002-11-27 to 2025-12-30.

By horizon, measured with the squared return:

| Model                    | 1 ahead                 | 5 ahead                 | 21 ahead                |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | **-9.4895**             | **-9.4865**             | **-9.4723**             |
| GJR-GARCH(1,1,1)         | **+0.0021 (p = 0.408)** | **+0.0014 (p = 0.579)** | **+0.0007 (p = 0.740)** |
| EGARCH(1,1,1)            | **+0.0045 (p = 0.435)** | **+0.0028 (p = 0.602)** | **+0.0020 (p = 0.711)** |
| APARCH(1,1,1)            | **+0.0050 (p = 0.192)** | **+0.0031 (p = 0.402)** | **+0.0027 (p = 0.543)** |
| EWMA(0.94)               | **+0.0065 (p = 0.427)** | **+0.0034 (p = 0.677)** | **+0.0036 (p = 0.584)** |
| HistoricalVolatility(21) | +0.0546 (p < 0.001)     | +0.0518 (p < 0.001)     | +0.0500 (p < 0.001)     |

By period, 1 session ahead, measured with the squared return:

| Model                    | all                     | to 2004                 | 2005 to 2014            | 2015 to 2019            | from 2020               |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | **-9.4895**             | **-9.1600**             | **-9.3527**             | **-9.5992**             | **-9.7414**             |
| GJR-GARCH(1,1,1)         | **+0.0021 (p = 0.408)** | **+0.0010 (p = 0.573)** | **+0.0023 (p = 0.262)** | **+0.0007 (p = 0.948)** | **+0.0035 (p = 0.271)** |
| EGARCH(1,1,1)            | **+0.0045 (p = 0.435)** | **-0.0066 (p = 0.085)** | **+0.0050 (p = 0.304)** | **+0.0099 (p = 0.621)** | **+0.0032 (p = 0.695)** |
| APARCH(1,1,1)            | **+0.0050 (p = 0.192)** | **-0.0077 (p = 0.065)** | **+0.0050 (p = 0.260)** | **+0.0003 (p = 0.974)** | **+0.0134 (p = 0.109)** |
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
| GARCH(1,1)               | **-9.2888**             | **-9.2744**             | **-9.2261**             |
| GJR-GARCH(1,1,1)         | **-0.0019 (p = 0.769)** | **+0.0013 (p = 0.847)** | **+0.0117 (p = 0.125)** |
| EGARCH(1,1,1)            | **+0.0135 (p = 0.305)** | **+0.0116 (p = 0.355)** | **+0.0208 (p = 0.170)** |
| APARCH(1,1,1)            | **+0.0007 (p = 0.937)** | **+0.0018 (p = 0.841)** | **+0.0162 (p = 0.045)** |
| EWMA(0.94)               | **-0.0307 (p = 0.303)** | **-0.0292 (p = 0.326)** | **-0.0153 (p = 0.488)** |
| HistoricalVolatility(21) | +0.0191 (p = 0.562)     | +0.0206 (p = 0.528)     | +0.0548 (p = 0.081)     |

By period, 1 session ahead, measured with the squared return:

| Model                    | all                     | to 2004                 | 2005 to 2014            | 2015 to 2019            | from 2020               |
| ------------------------ | ----------------------- | ----------------------- | ----------------------- | ----------------------- | ----------------------- |
| GARCH(1,1)               | **-9.2888**             | **-9.3689**             | **-9.1519**             | **-9.6284**             | **-9.2066**             |
| GJR-GARCH(1,1,1)         | **-0.0019 (p = 0.769)** | **+0.0040 (p = 0.045)** | **-0.0022 (p = 0.837)** | **+0.0033 (p = 0.290)** | **-0.0076 (p = 0.600)** |
| EGARCH(1,1,1)            | **+0.0135 (p = 0.305)** | **+0.0002 (p = 0.954)** | **+0.0039 (p = 0.818)** | **+0.0041 (p = 0.508)** | **+0.0420 (p = 0.289)** |
| APARCH(1,1,1)            | **+0.0007 (p = 0.937)** | **+0.0005 (p = 0.899)** | **+0.0043 (p = 0.767)** | **+0.0059 (p = 0.088)** | **-0.0095 (p = 0.695)** |
| EWMA(0.94)               | **-0.0307 (p = 0.303)** | **+0.0105 (p = 0.646)** | **-0.0080 (p = 0.734)** | **+0.0134 (p = 0.143)** | **-0.1195 (p = 0.249)** |
| HistoricalVolatility(21) | +0.0191 (p = 0.562)     | **+0.0145 (p = 0.565)** | +0.0509 (p = 0.227)     | **+0.0398 (p = 0.015)** | -0.0494 (p = 0.637)     |

## Limits

- Volatility is never observed, and its measures are noisy: a real gap can go unnoticed.
- Forecasts of 21 sessions overlap: 1,000 of them hold fewer than 50 independent ones.
- Each p-value covers one comparison. Without any real gap, one in twenty would still be below 5%.
- The models see the latest version of each return, even if it was corrected later. A later download
  can therefore give slightly different numbers.
- The assets were chosen today. Markets that disappeared are not represented.
- Another computer can give slightly different numbers, because a search can end at another point.
- Other settings, such as Student t shocks or another window, can change the ranking.
