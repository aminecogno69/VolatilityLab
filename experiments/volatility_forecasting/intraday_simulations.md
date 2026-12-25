# Simulations of the intraday study

Printed by `intraday_false_alarms.py`, 500 markets for each line. Everything is invented. In a situation that ties with a reference, a gain or a loss is false. Section 7 of [intraday_protocol.md](intraday_protocol.md) explains the results.

## Tests

Share of the markets where a test finds a gap, for either sign: mean, then highest value, of the nine cells. The first four columns compare the intraday model with one reference, one that is as good if there is any. The last two need the same sign against both references, before the correction of Holm.

| Case                                                     | Correlation       | Usual test    | Main test     | Control test  | All three agree | Main test, both references | Same, confirmed |
| -------------------------------------------------------- | ----------------- | ------------- | ------------- | ------------- | --------------- | -------------------------- | --------------- |
| Tie, errors halve in 7 days                              | 0.0               | 4.7%, 6.8%    | 4.6%, 6.2%    | 3.5%, 6.6%    | 2.2%, 3.8%      | 0.8%, 1.4%                 | 0.3%, 0.6%      |
| Tie, errors halve in 7 days                              | 0.5               | 5.4%, 6.6%    | 4.7%, 6.4%    | 3.6%, 6.2%    | 2.2%, 2.8%      | 0.8%, 1.2%                 | 0.3%, 0.8%      |
| Tie, errors halve in 7 days                              | 0.9               | 5.5%, 6.4%    | 5.3%, 6.4%    | 3.8%, 5.4%    | 2.3%, 3.4%      | 1.0%, 1.8%                 | 0.2%, 0.6%      |
| Tie, errors halve in 69 days                             | 0.0               | 15.1%, 19.4%  | 7.2%, 9.4%    | 5.3%, 7.4%    | 4.2%, 7.0%      | 1.0%, 1.4%                 | 0.6%, 1.0%      |
| Tie, errors halve in 69 days                             | 0.5               | 15.5%, 20.6%  | 6.3%, 8.8%    | 5.0%, 6.6%    | 3.1%, 5.0%      | 1.3%, 2.4%                 | 0.4%, 1.0%      |
| Tie, errors halve in 69 days                             | 0.9               | 15.5%, 20.2%  | 6.9%, 8.0%    | 4.0%, 5.2%    | 2.2%, 3.0%      | 1.4%, 2.4%                 | 0.3%, 1.0%      |
| Beats GARCH, ties with the daily HAR                     | 0.0               | 6.4%, 7.8%    | 5.5%, 7.0%    | 3.8%, 5.8%    | 2.9%, 4.0%      | 2.7%, 3.6%                 | 1.5%, 2.6%      |
| Beats GARCH, ties with the daily HAR                     | 0.5               | 6.8%, 8.8%    | 5.4%, 6.6%    | 4.0%, 5.8%    | 2.8%, 3.6%      | 2.5%, 3.6%                 | 1.1%, 2.2%      |
| Beats GARCH, ties with the daily HAR                     | 0.9               | 5.3%, 7.8%    | 4.4%, 5.4%    | 2.6%, 3.8%    | 1.6%, 2.2%      | 2.0%, 2.8%                 | 0.7%, 1.4%      |
| Beats the daily HAR, ties with GARCH                     | 0.0               | 6.2%, 7.6%    | 5.2%, 5.8%    | 3.9%, 6.0%    | 2.8%, 3.8%      | 2.3%, 3.0%                 | 1.5%, 2.0%      |
| Beats the daily HAR, ties with GARCH                     | 0.5               | 5.4%, 6.6%    | 4.0%, 5.4%    | 2.8%, 4.4%    | 1.7%, 2.6%      | 2.3%, 3.0%                 | 1.1%, 1.8%      |
| Beats the daily HAR, ties with GARCH                     | 0.9               | 6.8%, 9.4%    | 4.9%, 6.2%    | 3.1%, 4.6%    | 1.9%, 3.0%      | 2.4%, 3.4%                 | 0.8%, 1.4%      |
| Hard: ties with the daily HAR, 139 days                  | 0.0               | 17.9%, 24.6%  | 10.1%, 14.2%  | 6.6%, 10.0%   | 5.6%, 9.6%      | 4.6%, 6.6%                 | 2.5%, 4.0%      |
| Hard: ties with the daily HAR, 139 days                  | 0.5               | 20.4%, 28.8%  | 10.7%, 13.4%  | 7.2%, 11.0%   | 4.9%, 6.8%      | 4.9%, 6.6%                 | 1.9%, 2.8%      |
| Hard: ties with the daily HAR, 139 days                  | 0.9               | 19.5%, 29.0%  | 9.7%, 13.6%   | 6.4%, 8.6%    | 4.0%, 6.2%      | 4.0%, 6.4%                 | 1.3%, 3.0%      |
| Hard: ties with the daily HAR, 277 days                  | 0.0               | 29.4%, 41.4%  | 18.4%, 24.0%  | 12.4%, 18.6%  | 11.4%, 17.2%    | 8.8%, 12.6%                | 5.5%, 8.8%      |
| Hard: ties with the daily HAR, 277 days                  | 0.5               | 29.6%, 39.8%  | 18.0%, 24.6%  | 13.0%, 19.8%  | 10.3%, 13.6%    | 9.0%, 12.2%                | 4.3%, 7.2%      |
| Hard: ties with the daily HAR, 277 days                  | 0.9               | 28.6%, 38.8%  | 16.8%, 22.0%  | 10.8%, 14.4%  | 8.1%, 12.4%     | 6.6%, 10.0%                | 2.6%, 5.0%      |
| Hard: ties with the daily HAR, 7 and 277 days            | 0.0               | 13.5%, 17.4%  | 10.2%, 13.2%  | 7.2%, 9.2%    | 5.8%, 8.0%      | 5.0%, 6.6%                 | 3.1%, 4.0%      |
| Hard: ties with the daily HAR, 7 and 277 days            | 0.5               | 15.8%, 21.4%  | 10.7%, 14.6%  | 6.9%, 9.4%    | 5.3%, 7.2%      | 5.3%, 7.2%                 | 2.6%, 4.2%      |
| Hard: ties with the daily HAR, 7 and 277 days            | 0.9               | 14.1%, 21.0%  | 10.5%, 14.0%  | 6.9%, 10.4%   | 4.5%, 6.2%      | 4.1%, 6.2%                 | 1.4%, 2.8%      |
| Hard: ties with the daily HAR, 69 days, no surprise      | 0.0               | 20.6%, 30.8%  | 7.6%, 9.8%    | 12.0%, 18.6%  | 7.1%, 9.8%      | 3.9%, 4.8%                 | 3.7%, 4.8%      |
| Hard: ties with the daily HAR, 69 days, no surprise      | 0.5               | 23.2%, 32.8%  | 9.3%, 11.2%   | 18.4%, 30.0%  | 8.8%, 11.2%     | 5.0%, 6.6%                 | 4.7%, 6.6%      |
| Hard: ties with the daily HAR, 69 days, no surprise      | 0.9               | 21.9%, 29.0%  | 8.1%, 10.2%   | 18.3%, 31.0%  | 7.7%, 10.2%     | 4.4%, 5.8%                 | 4.2%, 5.8%      |
| Hard: ties with the daily HAR, extreme days, 27% too low | 0.0               | 15.7%, 21.8%  | 14.4%, 19.8%  | 3.9%, 5.0%    | 2.0%, 3.6%      | 12.0%, 15.8%               | 1.0%, 1.6%      |
| Hard: ties with the daily HAR, extreme days, 27% too low | 0.5               | 11.9%, 17.4%  | 10.6%, 16.6%  | 2.9%, 4.4%    | 1.3%, 2.2%      | 8.0%, 11.8%                | 0.6%, 1.2%      |
| Hard: ties with the daily HAR, extreme days, 27% too low | 0.9               | 15.7%, 23.8%  | 14.0%, 21.0%  | 3.9%, 5.2%    | 2.0%, 3.6%      | 10.0%, 15.8%               | 0.8%, 2.0%      |
| Hard: tie, extreme days, references 27% too low          | 0.0               | 14.5%, 19.8%  | 12.8%, 18.2%  | 3.2%, 3.8%    | 1.7%, 3.0%      | 9.2%, 15.0%                | 1.0%, 2.2%      |
| Hard: tie, extreme days, references 27% too low          | 0.5               | 12.3%, 19.4%  | 11.2%, 17.0%  | 3.1%, 4.0%    | 1.4%, 2.0%      | 8.0%, 13.6%                | 0.9%, 1.4%      |
| Hard: tie, extreme days, references 27% too low          | 0.9               | 15.3%, 22.2%  | 13.8%, 20.6%  | 2.7%, 3.6%    | 1.4%, 2.2%      | 10.7%, 15.6%               | 0.8%, 1.8%      |
| Real gain of 0.010                                       | 0.0               | 58.8%, 99.6%  | 53.6%, 99.0%  | 46.0%, 94.6%  | 44.5%, 94.6%    | 41.1%, 96.8%               | 32.0%, 89.6%    |
| Real gain of 0.010                                       | 0.5               | 31.5%, 42.2%  | 25.6%, 34.4%  | 17.0%, 21.0%  | 14.5%, 18.8%    | 13.1%, 19.8%               | 5.4%, 8.8%      |
| Real gain of 0.010                                       | 0.9               | 18.3%, 24.4%  | 13.1%, 18.2%  | 6.9%, 8.8%    | 5.2%, 7.6%      | 4.5%, 7.4%                 | 0.8%, 1.4%      |
| Real gain of 0.025                                       | 0.0               | 97.4%, 100.0% | 96.9%, 100.0% | 94.6%, 100.0% | 94.4%, 100.0%   | 95.2%, 100.0%              | 91.3%, 99.6%    |
| Real gain of 0.025                                       | 0.5               | 93.8%, 100.0% | 91.8%, 99.8%  | 82.8%, 96.6%  | 82.3%, 96.6%    | 86.4%, 99.4%               | 72.8%, 94.4%    |
| Real gain of 0.025                                       | 0.9               | 71.3%, 92.6%  | 65.9%, 90.2%  | 45.8%, 67.6%  | 44.4%, 67.2%    | 52.6%, 83.2%               | 27.6%, 49.2%    |
| Real gain of 0.025, 7 and 277 days                       | 0.0               | 97.4%, 100.0% | 96.7%, 100.0% | 93.5%, 100.0% | 93.3%, 100.0%   | 95.0%, 100.0%              | 89.7%, 100.0%   |
| Real gain of 0.025, 7 and 277 days                       | 0.5               | 92.4%, 99.0%  | 90.1%, 97.6%  | 80.0%, 92.6%  | 79.4%, 92.4%    | 84.3%, 96.2%               | 69.1%, 87.2%    |
| Real gain of 0.025, 7 and 277 days                       | 0.9               | 69.8%, 87.4%  | 62.5%, 81.8%  | 43.5%, 60.0%  | 41.1%, 59.6%    | 47.4%, 73.4%               | 24.1%, 42.2%    |
| Real gain of 0.050                                       | 0.0               | 99.9%, 100.0% | 99.8%, 100.0% | 99.4%, 100.0% | 99.4%, 100.0%   | 99.6%, 100.0%              | 98.8%, 100.0%   |
| Real gain of 0.050                                       | 0.5               | 99.4%, 100.0% | 99.2%, 100.0% | 97.7%, 100.0% | 97.6%, 100.0%   | 98.6%, 100.0%              | 96.0%, 100.0%   |
| Real gain of 0.050                                       | 0.9               | 92.9%, 99.8%  | 90.8%, 99.8%  | 77.6%, 95.4%  | 77.0%, 95.4%    | 85.1%, 99.8%               | 65.2%, 91.4%    |
| Real gain of 0.050, extreme days                         | 0.0               | 83.6%, 95.8%  | 82.4%, 95.4%  | 51.6%, 81.2%  | 51.4%, 81.0%    | 74.8%, 93.4%               | 38.0%, 72.8%    |
| Real gain of 0.050, extreme days                         | 0.5               | 78.2%, 92.8%  | 75.9%, 91.6%  | 28.8%, 46.6%  | 28.7%, 46.6%    | 63.7%, 87.2%               | 13.6%, 29.8%    |
| Real gain of 0.050, extreme days                         | 0.9               | 52.4%, 69.2%  | 48.5%, 67.4%  | 7.2%, 14.2%   | 7.1%, 14.2%     | 33.0%, 51.8%               | 2.0%, 5.2%      |
| Beats GARCH, ties with the daily HAR                     | 0.5, suspect days | 8.2%, 12.8%   | 5.8%, 7.4%    | 8.0%, 16.6%   | 2.5%, 5.8%      | 0.3%, 1.0%                 | 0.2%, 0.8%      |
| Real gain of 0.010                                       | 0.5, suspect days | 7.6%, 12.4%   | 5.7%, 8.0%    | 6.9%, 14.4%   | 3.1%, 6.0%      | 0.8%, 2.4%                 | 0.5%, 1.8%      |
| Real gain of 0.025                                       | 0.5, suspect days | 6.7%, 9.0%    | 5.0%, 6.4%    | 6.8%, 13.6%   | 2.6%, 5.0%      | 0.3%, 0.6%                 | 0.2%, 0.4%      |
| Real gain of 0.025, 7 and 277 days                       | 0.5, suspect days | 21.2%, 33.6%  | 16.0%, 24.8%  | 17.2%, 34.0%  | 10.4%, 21.2%    | 3.5%, 7.0%                 | 2.2%, 6.0%      |
| Real gain of 0.050                                       | 0.5, suspect days | 6.4%, 8.2%    | 4.8%, 6.2%    | 6.8%, 8.6%    | 2.4%, 3.2%      | 0.3%, 0.4%                 | 0.2%, 0.4%      |
| Real gain of 0.050, extreme days                         | 0.5, suspect days | 6.9%, 10.4%   | 5.3%, 6.0%    | 8.8%, 14.0%   | 3.3%, 4.4%      | 0.4%, 0.6%                 | 0.3%, 0.6%      |
| Hard: usual models, ties with GARCH, level that changes  | 0.0               | 60.6%, 71.8%  | 43.5%, 47.6%  | 45.2%, 59.2%  | 39.4%, 46.8%    | 7.8%, 10.0%                | 6.7%, 7.6%      |
| Hard: usual models, ties with GARCH, level that changes  | 0.5               | 54.7%, 63.0%  | 40.9%, 46.2%  | 36.4%, 48.0%  | 33.4%, 42.4%    | 6.1%, 8.0%                 | 5.5%, 6.8%      |
| Hard: usual models, ties with GARCH, level that changes  | 0.9               | 50.0%, 57.0%  | 39.0%, 43.8%  | 31.4%, 38.4%  | 29.8%, 37.0%    | 5.1%, 6.8%                 | 3.9%, 5.6%      |
| Hard: ties with the daily HAR, 10% too low               | 0.0               | 6.3%, 8.2%    | 5.1%, 6.6%    | 3.4%, 4.2%    | 2.1%, 3.2%      | 3.7%, 5.4%                 | 1.1%, 2.2%      |
| Hard: ties with the daily HAR, 10% too low               | 0.5               | 7.5%, 10.6%   | 6.3%, 9.0%    | 5.0%, 6.8%    | 2.9%, 4.6%      | 4.3%, 6.8%                 | 1.5%, 2.8%      |
| Hard: ties with the daily HAR, 10% too low               | 0.9               | 7.0%, 8.6%    | 5.8%, 7.6%    | 5.1%, 6.8%    | 2.3%, 3.2%      | 4.0%, 5.0%                 | 1.2%, 1.8%      |
| Hard: ties with the daily HAR, extreme days, 10% too low | 0.0               | 12.3%, 17.4%  | 12.1%, 16.2%  | 3.3%, 5.0%    | 1.4%, 2.6%      | 10.6%, 12.8%               | 1.0%, 2.2%      |
| Hard: ties with the daily HAR, extreme days, 10% too low | 0.5               | 12.2%, 18.4%  | 11.3%, 16.6%  | 3.1%, 4.6%    | 1.3%, 2.0%      | 9.5%, 13.4%                | 0.8%, 1.2%      |
| Hard: ties with the daily HAR, extreme days, 10% too low | 0.9               | 14.2%, 18.4%  | 12.7%, 17.0%  | 2.7%, 4.0%    | 1.1%, 3.0%      | 9.4%, 13.2%                | 0.3%, 1.2%      |

## Conclusions

Share of the markets where the whole procedure reaches a conclusion in at least one of the nine cells, with its exact 95% interval.

| Case                                                     | Correlation       | Gain                     | Robust gain              | Loss                | Not reliable             | Depends on suspect days  |
| -------------------------------------------------------- | ----------------- | ------------------------ | ------------------------ | ------------------- | ------------------------ | ------------------------ |
| Tie, errors halve in 7 days                              | 0.0               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%) | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      |
| Tie, errors halve in 7 days                              | 0.5               | 0.2% (0.0% to 1.1%)      | 0.2% (0.0% to 1.1%)      | 0.0% (0.0% to 0.7%) | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      |
| Tie, errors halve in 7 days                              | 0.9               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%) | 0.2% (0.0% to 1.1%)      | 0.0% (0.0% to 0.7%)      |
| Tie, errors halve in 69 days                             | 0.0               | 0.2% (0.0% to 1.1%)      | 0.2% (0.0% to 1.1%)      | 0.0% (0.0% to 0.7%) | 51.6% (47.1% to 56.1%)   | 0.0% (0.0% to 0.7%)      |
| Tie, errors halve in 69 days                             | 0.5               | 0.2% (0.0% to 1.1%)      | 0.2% (0.0% to 1.1%)      | 0.2% (0.0% to 1.1%) | 65.4% (61.0% to 69.6%)   | 0.0% (0.0% to 0.7%)      |
| Tie, errors halve in 69 days                             | 0.9               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%) | 73.8% (69.7% to 77.6%)   | 0.0% (0.0% to 0.7%)      |
| Beats GARCH, ties with the daily HAR                     | 0.0               | 1.6% (0.7% to 3.1%)      | 1.6% (0.7% to 3.1%)      | 0.0% (0.0% to 0.7%) | 0.4% (0.0% to 1.4%)      | 0.0% (0.0% to 0.7%)      |
| Beats GARCH, ties with the daily HAR                     | 0.5               | 1.0% (0.3% to 2.3%)      | 1.0% (0.3% to 2.3%)      | 0.0% (0.0% to 0.7%) | 0.6% (0.1% to 1.7%)      | 0.0% (0.0% to 0.7%)      |
| Beats GARCH, ties with the daily HAR                     | 0.9               | 0.6% (0.1% to 1.7%)      | 0.6% (0.1% to 1.7%)      | 0.0% (0.0% to 0.7%) | 0.2% (0.0% to 1.1%)      | 0.0% (0.0% to 0.7%)      |
| Beats the daily HAR, ties with GARCH                     | 0.0               | 2.0% (1.0% to 3.6%)      | 2.0% (1.0% to 3.6%)      | 0.0% (0.0% to 0.7%) | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      |
| Beats the daily HAR, ties with GARCH                     | 0.5               | 2.0% (1.0% to 3.6%)      | 2.0% (1.0% to 3.6%)      | 0.0% (0.0% to 0.7%) | 0.4% (0.0% to 1.4%)      | 0.0% (0.0% to 0.7%)      |
| Beats the daily HAR, ties with GARCH                     | 0.9               | 0.6% (0.1% to 1.7%)      | 0.6% (0.1% to 1.7%)      | 0.0% (0.0% to 0.7%) | 1.4% (0.6% to 2.9%)      | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, 139 days                  | 0.0               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%) | 100.0% (99.3% to 100.0%) | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, 139 days                  | 0.5               | 0.4% (0.0% to 1.4%)      | 0.4% (0.0% to 1.4%)      | 0.0% (0.0% to 0.7%) | 100.0% (99.3% to 100.0%) | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, 139 days                  | 0.9               | 0.2% (0.0% to 1.1%)      | 0.2% (0.0% to 1.1%)      | 0.0% (0.0% to 0.7%) | 99.8% (98.9% to 100.0%)  | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, 277 days                  | 0.0               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%) | 100.0% (99.3% to 100.0%) | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, 277 days                  | 0.5               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%) | 100.0% (99.3% to 100.0%) | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, 277 days                  | 0.9               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%) | 100.0% (99.3% to 100.0%) | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, 7 and 277 days            | 0.0               | 3.8% (2.3% to 5.9%)      | 3.8% (2.3% to 5.9%)      | 0.0% (0.0% to 0.7%) | 43.2% (38.8% to 47.7%)   | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, 7 and 277 days            | 0.5               | 2.0% (1.0% to 3.6%)      | 2.0% (1.0% to 3.6%)      | 0.0% (0.0% to 0.7%) | 70.8% (66.6% to 74.8%)   | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, 7 and 277 days            | 0.9               | 1.2% (0.4% to 2.6%)      | 1.2% (0.4% to 2.6%)      | 0.0% (0.0% to 0.7%) | 81.0% (77.3% to 84.3%)   | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, 69 days, no surprise      | 0.0               | 3.0% (1.7% to 4.9%)      | 3.0% (1.7% to 4.9%)      | 0.0% (0.0% to 0.7%) | 50.4% (45.9% to 54.9%)   | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, 69 days, no surprise      | 0.5               | 2.0% (1.0% to 3.6%)      | 2.0% (1.0% to 3.6%)      | 0.0% (0.0% to 0.7%) | 62.6% (58.2% to 66.9%)   | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, 69 days, no surprise      | 0.9               | 2.8% (1.5% to 4.7%)      | 2.8% (1.5% to 4.7%)      | 0.0% (0.0% to 0.7%) | 75.2% (71.2% to 78.9%)   | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, extreme days, 27% too low | 0.0               | 6.4% (4.4% to 8.9%)      | 6.4% (4.4% to 8.9%)      | 0.0% (0.0% to 0.7%) | 19.8% (16.4% to 23.6%)   | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, extreme days, 27% too low | 0.5               | 4.0% (2.5% to 6.1%)      | 4.0% (2.5% to 6.1%)      | 0.0% (0.0% to 0.7%) | 10.0% (7.5% to 13.0%)    | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, extreme days, 27% too low | 0.9               | 2.6% (1.4% to 4.4%)      | 2.6% (1.4% to 4.4%)      | 0.0% (0.0% to 0.7%) | 13.2% (10.4% to 16.5%)   | 0.0% (0.0% to 0.7%)      |
| Hard: tie, extreme days, references 27% too low          | 0.0               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 6.0% (4.1% to 8.5%) | 11.4% (8.7% to 14.5%)    | 0.0% (0.0% to 0.7%)      |
| Hard: tie, extreme days, references 27% too low          | 0.5               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 4.0% (2.5% to 6.1%) | 8.8% (6.5% to 11.6%)     | 0.0% (0.0% to 0.7%)      |
| Hard: tie, extreme days, references 27% too low          | 0.9               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 4.6% (2.9% to 6.8%) | 15.6% (12.5% to 19.1%)   | 0.0% (0.0% to 0.7%)      |
| Real gain of 0.010                                       | 0.0               | 80.8% (77.1% to 84.2%)   | 80.8% (77.1% to 84.2%)   | 0.0% (0.0% to 0.7%) | 4.4% (2.8% to 6.6%)      | 0.0% (0.0% to 0.7%)      |
| Real gain of 0.010                                       | 0.5               | 8.4% (6.1% to 11.2%)     | 8.4% (6.1% to 11.2%)     | 0.0% (0.0% to 0.7%) | 2.2% (1.1% to 3.9%)      | 0.0% (0.0% to 0.7%)      |
| Real gain of 0.010                                       | 0.9               | 1.0% (0.3% to 2.3%)      | 1.0% (0.3% to 2.3%)      | 0.0% (0.0% to 0.7%) | 1.4% (0.6% to 2.9%)      | 0.0% (0.0% to 0.7%)      |
| Real gain of 0.025                                       | 0.0               | 100.0% (99.3% to 100.0%) | 100.0% (99.3% to 100.0%) | 0.0% (0.0% to 0.7%) | 28.6% (24.7% to 32.8%)   | 0.0% (0.0% to 0.7%)      |
| Real gain of 0.025                                       | 0.5               | 100.0% (99.3% to 100.0%) | 100.0% (99.3% to 100.0%) | 0.0% (0.0% to 0.7%) | 45.8% (41.4% to 50.3%)   | 0.0% (0.0% to 0.7%)      |
| Real gain of 0.025                                       | 0.9               | 64.4% (60.0% to 68.6%)   | 64.0% (59.6% to 68.2%)   | 0.0% (0.0% to 0.7%) | 29.8% (25.8% to 34.0%)   | 0.0% (0.0% to 0.7%)      |
| Real gain of 0.025, 7 and 277 days                       | 0.0               | 99.8% (98.9% to 100.0%)  | 99.8% (98.9% to 100.0%)  | 0.0% (0.0% to 0.7%) | 65.2% (60.8% to 69.4%)   | 0.0% (0.0% to 0.7%)      |
| Real gain of 0.025, 7 and 277 days                       | 0.5               | 88.6% (85.5% to 91.3%)   | 88.6% (85.5% to 91.3%)   | 0.0% (0.0% to 0.7%) | 89.4% (86.4% to 92.0%)   | 0.0% (0.0% to 0.7%)      |
| Real gain of 0.025, 7 and 277 days                       | 0.9               | 38.6% (34.3% to 43.0%)   | 38.2% (33.9% to 42.6%)   | 0.0% (0.0% to 0.7%) | 89.6% (86.6% to 92.1%)   | 0.0% (0.0% to 0.7%)      |
| Real gain of 0.050                                       | 0.0               | 100.0% (99.3% to 100.0%) | 100.0% (99.3% to 100.0%) | 0.0% (0.0% to 0.7%) | 6.8% (4.8% to 9.4%)      | 0.0% (0.0% to 0.7%)      |
| Real gain of 0.050                                       | 0.5               | 100.0% (99.3% to 100.0%) | 100.0% (99.3% to 100.0%) | 0.0% (0.0% to 0.7%) | 19.8% (16.4% to 23.6%)   | 0.0% (0.0% to 0.7%)      |
| Real gain of 0.050                                       | 0.9               | 99.8% (98.9% to 100.0%)  | 99.8% (98.9% to 100.0%)  | 0.0% (0.0% to 0.7%) | 60.6% (56.2% to 64.9%)   | 0.0% (0.0% to 0.7%)      |
| Real gain of 0.050, extreme days                         | 0.0               | 93.4% (90.9% to 95.4%)   | 93.4% (90.9% to 95.4%)   | 0.0% (0.0% to 0.7%) | 84.0% (80.5% to 87.1%)   | 0.0% (0.0% to 0.7%)      |
| Real gain of 0.050, extreme days                         | 0.5               | 56.4% (51.9% to 60.8%)   | 56.4% (51.9% to 60.8%)   | 0.0% (0.0% to 0.7%) | 84.2% (80.7% to 87.3%)   | 0.0% (0.0% to 0.7%)      |
| Real gain of 0.050, extreme days                         | 0.9               | 11.2% (8.6% to 14.3%)    | 11.2% (8.6% to 14.3%)    | 0.0% (0.0% to 0.7%) | 39.6% (35.3% to 44.0%)   | 0.0% (0.0% to 0.7%)      |
| Beats GARCH, ties with the daily HAR                     | 0.5, suspect days | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%) | 0.2% (0.0% to 1.1%)      | 1.6% (0.7% to 3.1%)      |
| Real gain of 0.010                                       | 0.5, suspect days | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%) | 1.2% (0.4% to 2.6%)      | 6.6% (4.6% to 9.1%)      |
| Real gain of 0.025                                       | 0.5, suspect days | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%) | 49.2% (44.7% to 53.7%)   | 99.6% (98.6% to 100.0%)  |
| Real gain of 0.025, 7 and 277 days                       | 0.5, suspect days | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%) | 89.2% (86.1% to 91.8%)   | 92.4% (89.7% to 94.6%)   |
| Real gain of 0.050                                       | 0.5, suspect days | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%) | 19.4% (16.0% to 23.1%)   | 100.0% (99.3% to 100.0%) |
| Real gain of 0.050, extreme days                         | 0.5, suspect days | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%) | 81.2% (77.5% to 84.5%)   | 53.4% (48.9% to 57.8%)   |
| Hard: usual models, ties with GARCH, level that changes  | 0.0               | 1.0% (0.3% to 2.3%)      | 0.8% (0.2% to 2.0%)      | 0.0% (0.0% to 0.7%) | 63.2% (58.8% to 67.4%)   | 0.0% (0.0% to 0.7%)      |
| Hard: usual models, ties with GARCH, level that changes  | 0.5               | 0.6% (0.1% to 1.7%)      | 0.6% (0.1% to 1.7%)      | 0.0% (0.0% to 0.7%) | 63.2% (58.8% to 67.4%)   | 0.0% (0.0% to 0.7%)      |
| Hard: usual models, ties with GARCH, level that changes  | 0.9               | 0.2% (0.0% to 1.1%)      | 0.2% (0.0% to 1.1%)      | 0.0% (0.0% to 0.7%) | 62.0% (57.6% to 66.3%)   | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, 10% too low               | 0.0               | 3.4% (2.0% to 5.4%)      | 3.4% (2.0% to 5.4%)      | 0.0% (0.0% to 0.7%) | 0.8% (0.2% to 2.0%)      | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, 10% too low               | 0.5               | 3.4% (2.0% to 5.4%)      | 3.4% (2.0% to 5.4%)      | 0.0% (0.0% to 0.7%) | 1.6% (0.7% to 3.1%)      | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, 10% too low               | 0.9               | 3.0% (1.7% to 4.9%)      | 3.0% (1.7% to 4.9%)      | 0.0% (0.0% to 0.7%) | 2.4% (1.2% to 4.2%)      | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, extreme days, 10% too low | 0.0               | 4.2% (2.6% to 6.3%)      | 4.0% (2.5% to 6.1%)      | 0.0% (0.0% to 0.7%) | 14.8% (11.8% to 18.2%)   | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, extreme days, 10% too low | 0.5               | 1.8% (0.8% to 3.4%)      | 1.8% (0.8% to 3.4%)      | 0.0% (0.0% to 0.7%) | 13.2% (10.4% to 16.5%)   | 0.0% (0.0% to 0.7%)      |
| Hard: ties with the daily HAR, extreme days, 10% too low | 0.9               | 0.8% (0.2% to 2.0%)      | 0.8% (0.2% to 2.0%)      | 0.0% (0.0% to 0.7%) | 12.4% (9.6% to 15.6%)    | 0.0% (0.0% to 0.7%)      |

## Before and after the fourth criterion

Share of the same markets with a gain, or a loss, in at least one of the nine cells: with the three criteria of version 2 of the protocol, then with the comparison at the same level. Then the mean share of the nine cells that end in a gain, before and after, and the share of the cells that only the fourth criterion refuses.

| Case                                                     | Correlation       | Gain, three criteria     | Gain, four criteria      | Loss, three criteria | Loss, four criteria | Cells with a gain | Cells that the fourth criterion refuses |
| -------------------------------------------------------- | ----------------- | ------------------------ | ------------------------ | -------------------- | ------------------- | ----------------- | --------------------------------------- |
| Tie, errors halve in 7 days                              | 0.0               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.0%                                    |
| Tie, errors halve in 7 days                              | 0.5               | 0.2% (0.0% to 1.1%)      | 0.2% (0.0% to 1.1%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.0%                                    |
| Tie, errors halve in 7 days                              | 0.9               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.0%                                    |
| Tie, errors halve in 69 days                             | 0.0               | 0.2% (0.0% to 1.1%)      | 0.2% (0.0% to 1.1%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.0%                                    |
| Tie, errors halve in 69 days                             | 0.5               | 0.2% (0.0% to 1.1%)      | 0.2% (0.0% to 1.1%)      | 0.2% (0.0% to 1.1%)  | 0.2% (0.0% to 1.1%) | 0.0%, 0.0%        | 0.0%                                    |
| Tie, errors halve in 69 days                             | 0.9               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.0%                                    |
| Beats GARCH, ties with the daily HAR                     | 0.0               | 1.6% (0.7% to 3.1%)      | 1.6% (0.7% to 3.1%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.3%, 0.3%        | 0.0%                                    |
| Beats GARCH, ties with the daily HAR                     | 0.5               | 1.0% (0.3% to 2.3%)      | 1.0% (0.3% to 2.3%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.1%, 0.1%        | 0.0%                                    |
| Beats GARCH, ties with the daily HAR                     | 0.9               | 0.6% (0.1% to 1.7%)      | 0.6% (0.1% to 1.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.1%, 0.1%        | 0.0%                                    |
| Beats the daily HAR, ties with GARCH                     | 0.0               | 2.0% (1.0% to 3.6%)      | 2.0% (1.0% to 3.6%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.4%, 0.4%        | 0.0%                                    |
| Beats the daily HAR, ties with GARCH                     | 0.5               | 2.0% (1.0% to 3.6%)      | 2.0% (1.0% to 3.6%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.3%, 0.3%        | 0.0%                                    |
| Beats the daily HAR, ties with GARCH                     | 0.9               | 0.6% (0.1% to 1.7%)      | 0.6% (0.1% to 1.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.1%, 0.1%        | 0.0%                                    |
| Hard: ties with the daily HAR, 139 days                  | 0.0               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.0%                                    |
| Hard: ties with the daily HAR, 139 days                  | 0.5               | 0.4% (0.0% to 1.4%)      | 0.4% (0.0% to 1.4%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.1%, 0.1%        | 0.0%                                    |
| Hard: ties with the daily HAR, 139 days                  | 0.9               | 0.2% (0.0% to 1.1%)      | 0.2% (0.0% to 1.1%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.0%                                    |
| Hard: ties with the daily HAR, 277 days                  | 0.0               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.0%                                    |
| Hard: ties with the daily HAR, 277 days                  | 0.5               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.0%                                    |
| Hard: ties with the daily HAR, 277 days                  | 0.9               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.0%                                    |
| Hard: ties with the daily HAR, 7 and 277 days            | 0.0               | 5.2% (3.4% to 7.5%)      | 3.8% (2.3% to 5.9%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.9%, 0.6%        | 0.2%                                    |
| Hard: ties with the daily HAR, 7 and 277 days            | 0.5               | 3.4% (2.0% to 5.4%)      | 2.0% (1.0% to 3.6%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.6%, 0.4%        | 0.3%                                    |
| Hard: ties with the daily HAR, 7 and 277 days            | 0.9               | 1.4% (0.6% to 2.9%)      | 1.2% (0.4% to 2.6%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.2%, 0.2%        | 0.0%                                    |
| Hard: ties with the daily HAR, 69 days, no surprise      | 0.0               | 3.0% (1.7% to 4.9%)      | 3.0% (1.7% to 4.9%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.5%, 0.4%        | 0.0%                                    |
| Hard: ties with the daily HAR, 69 days, no surprise      | 0.5               | 2.2% (1.1% to 3.9%)      | 2.0% (1.0% to 3.6%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.5%, 0.5%        | 0.1%                                    |
| Hard: ties with the daily HAR, 69 days, no surprise      | 0.9               | 2.8% (1.5% to 4.7%)      | 2.8% (1.5% to 4.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.6%, 0.6%        | 0.0%                                    |
| Hard: ties with the daily HAR, extreme days, 27% too low | 0.0               | 6.4% (4.4% to 8.9%)      | 6.4% (4.4% to 8.9%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 1.0%, 1.0%        | 0.0%                                    |
| Hard: ties with the daily HAR, extreme days, 27% too low | 0.5               | 4.0% (2.5% to 6.1%)      | 4.0% (2.5% to 6.1%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.6%, 0.6%        | 0.0%                                    |
| Hard: ties with the daily HAR, extreme days, 27% too low | 0.9               | 3.2% (1.8% to 5.1%)      | 2.6% (1.4% to 4.4%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.6%, 0.4%        | 0.2%                                    |
| Hard: tie, extreme days, references 27% too low          | 0.0               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 6.0% (4.1% to 8.5%)  | 6.0% (4.1% to 8.5%) | 0.0%, 0.0%        | 0.0%                                    |
| Hard: tie, extreme days, references 27% too low          | 0.5               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 4.0% (2.5% to 6.1%)  | 4.0% (2.5% to 6.1%) | 0.0%, 0.0%        | 0.0%                                    |
| Hard: tie, extreme days, references 27% too low          | 0.9               | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 5.0% (3.3% to 7.3%)  | 4.6% (2.9% to 6.8%) | 0.0%, 0.0%        | 0.1%                                    |
| Real gain of 0.010                                       | 0.0               | 80.8% (77.1% to 84.2%)   | 80.8% (77.1% to 84.2%)   | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 21.5%, 21.5%      | 0.0%                                    |
| Real gain of 0.010                                       | 0.5               | 8.4% (6.1% to 11.2%)     | 8.4% (6.1% to 11.2%)     | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 1.6%, 1.6%        | 0.0%                                    |
| Real gain of 0.010                                       | 0.9               | 1.0% (0.3% to 2.3%)      | 1.0% (0.3% to 2.3%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.2%, 0.2%        | 0.0%                                    |
| Real gain of 0.025                                       | 0.0               | 100.0% (99.3% to 100.0%) | 100.0% (99.3% to 100.0%) | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 91.0%, 90.9%      | 0.1%                                    |
| Real gain of 0.025                                       | 0.5               | 100.0% (99.3% to 100.0%) | 100.0% (99.3% to 100.0%) | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 68.7%, 68.3%      | 0.4%                                    |
| Real gain of 0.025                                       | 0.9               | 64.4% (60.0% to 68.6%)   | 64.4% (60.0% to 68.6%)   | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 16.5%, 16.4%      | 0.1%                                    |
| Real gain of 0.025, 7 and 277 days                       | 0.0               | 99.8% (98.9% to 100.0%)  | 99.8% (98.9% to 100.0%)  | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 75.5%, 74.6%      | 1.0%                                    |
| Real gain of 0.025, 7 and 277 days                       | 0.5               | 90.0% (87.0% to 92.5%)   | 88.6% (85.5% to 91.3%)   | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 44.6%, 41.5%      | 3.1%                                    |
| Real gain of 0.025, 7 and 277 days                       | 0.9               | 43.4% (39.0% to 47.9%)   | 38.6% (34.3% to 43.0%)   | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 10.0%, 8.3%       | 1.7%                                    |
| Real gain of 0.050                                       | 0.0               | 100.0% (99.3% to 100.0%) | 100.0% (99.3% to 100.0%) | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 98.8%, 98.8%      | 0.0%                                    |
| Real gain of 0.050                                       | 0.5               | 100.0% (99.3% to 100.0%) | 100.0% (99.3% to 100.0%) | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 95.9%, 95.8%      | 0.0%                                    |
| Real gain of 0.050                                       | 0.9               | 99.8% (98.9% to 100.0%)  | 99.8% (98.9% to 100.0%)  | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 61.0%, 60.6%      | 0.5%                                    |
| Real gain of 0.050, extreme days                         | 0.0               | 93.4% (90.9% to 95.4%)   | 93.4% (90.9% to 95.4%)   | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 37.6%, 37.6%      | 0.0%                                    |
| Real gain of 0.050, extreme days                         | 0.5               | 56.4% (51.9% to 60.8%)   | 56.4% (51.9% to 60.8%)   | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 13.0%, 12.8%      | 0.1%                                    |
| Real gain of 0.050, extreme days                         | 0.9               | 11.4% (8.7% to 14.5%)    | 11.2% (8.6% to 14.3%)    | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 1.9%, 1.9%        | 0.0%                                    |
| Beats GARCH, ties with the daily HAR                     | 0.5, suspect days | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.0%                                    |
| Real gain of 0.010                                       | 0.5, suspect days | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.0%                                    |
| Real gain of 0.025                                       | 0.5, suspect days | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.3%                                    |
| Real gain of 0.025, 7 and 277 days                       | 0.5, suspect days | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 3.2%                                    |
| Real gain of 0.050                                       | 0.5, suspect days | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.0%                                    |
| Real gain of 0.050, extreme days                         | 0.5, suspect days | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.1%                                    |
| Hard: usual models, ties with GARCH, level that changes  | 0.0               | 1.0% (0.3% to 2.3%)      | 1.0% (0.3% to 2.3%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.2%, 0.2%        | 0.0%                                    |
| Hard: usual models, ties with GARCH, level that changes  | 0.5               | 0.6% (0.1% to 1.7%)      | 0.6% (0.1% to 1.7%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.2%, 0.2%        | 0.0%                                    |
| Hard: usual models, ties with GARCH, level that changes  | 0.9               | 0.2% (0.0% to 1.1%)      | 0.2% (0.0% to 1.1%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.0%, 0.0%        | 0.0%                                    |
| Hard: ties with the daily HAR, 10% too low               | 0.0               | 3.4% (2.0% to 5.4%)      | 3.4% (2.0% to 5.4%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.6%, 0.6%        | 0.0%                                    |
| Hard: ties with the daily HAR, 10% too low               | 0.5               | 3.4% (2.0% to 5.4%)      | 3.4% (2.0% to 5.4%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.5%, 0.5%        | 0.0%                                    |
| Hard: ties with the daily HAR, 10% too low               | 0.9               | 3.0% (1.7% to 4.9%)      | 3.0% (1.7% to 4.9%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.5%, 0.4%        | 0.0%                                    |
| Hard: ties with the daily HAR, extreme days, 10% too low | 0.0               | 5.4% (3.6% to 7.8%)      | 4.2% (2.6% to 6.3%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.8%, 0.6%        | 0.2%                                    |
| Hard: ties with the daily HAR, extreme days, 10% too low | 0.5               | 3.4% (2.0% to 5.4%)      | 1.8% (0.8% to 3.4%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.6%, 0.3%        | 0.3%                                    |
| Hard: ties with the daily HAR, extreme days, 10% too low | 0.9               | 1.6% (0.7% to 3.1%)      | 0.8% (0.2% to 2.0%)      | 0.0% (0.0% to 0.7%)  | 0.0% (0.0% to 0.7%) | 0.3%, 0.2%        | 0.1%                                    |

## Conclusions by cell

Mean share of the nine cells. `holm`: clear against both references after Holm. `analysis`: gain in the main analysis alone. Then the seven conclusions.

| Case                                                     | Correlation       | holm  | analysis | not enough data | inference not reliable | not established | fragile, depends on the suspect days | worse | improves, fragile | improves, robust |
| -------------------------------------------------------- | ----------------- | ----- | -------- | --------------- | ---------------------- | --------------- | ------------------------------------ | ----- | ----------------- | ---------------- |
| Tie, errors halve in 7 days                              | 0.0               | 0.0%  | 0.0%     | 0.0%            | 0.0%                   | 100.0%          | 0.0%                                 | 0.0%  | 0.0%              | 0.0%             |
| Tie, errors halve in 7 days                              | 0.5               | 0.0%  | 0.0%     | 0.0%            | 0.0%                   | 100.0%          | 0.0%                                 | 0.0%  | 0.0%              | 0.0%             |
| Tie, errors halve in 7 days                              | 0.9               | 0.0%  | 0.0%     | 0.0%            | 0.0%                   | 100.0%          | 0.0%                                 | 0.0%  | 0.0%              | 0.0%             |
| Tie, errors halve in 69 days                             | 0.0               | 0.0%  | 0.0%     | 0.0%            | 16.6%                  | 83.4%           | 0.0%                                 | 0.0%  | 0.0%              | 0.0%             |
| Tie, errors halve in 69 days                             | 0.5               | 0.1%  | 0.0%     | 0.0%            | 23.3%                  | 76.7%           | 0.0%                                 | 0.0%  | 0.0%              | 0.0%             |
| Tie, errors halve in 69 days                             | 0.9               | 0.0%  | 0.0%     | 0.0%            | 29.5%                  | 70.5%           | 0.0%                                 | 0.0%  | 0.0%              | 0.0%             |
| Beats GARCH, ties with the daily HAR                     | 0.0               | 0.4%  | 0.3%     | 0.0%            | 0.0%                   | 99.6%           | 0.0%                                 | 0.0%  | 0.0%              | 0.3%             |
| Beats GARCH, ties with the daily HAR                     | 0.5               | 0.2%  | 0.1%     | 0.0%            | 0.1%                   | 99.8%           | 0.0%                                 | 0.0%  | 0.0%              | 0.1%             |
| Beats GARCH, ties with the daily HAR                     | 0.9               | 0.2%  | 0.1%     | 0.0%            | 0.0%                   | 99.8%           | 0.0%                                 | 0.0%  | 0.0%              | 0.1%             |
| Beats the daily HAR, ties with GARCH                     | 0.0               | 0.4%  | 0.4%     | 0.0%            | 0.0%                   | 99.6%           | 0.0%                                 | 0.0%  | 0.0%              | 0.4%             |
| Beats the daily HAR, ties with GARCH                     | 0.5               | 0.3%  | 0.3%     | 0.0%            | 0.0%                   | 99.7%           | 0.0%                                 | 0.0%  | 0.0%              | 0.3%             |
| Beats the daily HAR, ties with GARCH                     | 0.9               | 0.1%  | 0.1%     | 0.0%            | 0.3%                   | 99.6%           | 0.0%                                 | 0.0%  | 0.0%              | 0.1%             |
| Hard: ties with the daily HAR, 139 days                  | 0.0               | 0.7%  | 0.0%     | 0.0%            | 89.1%                  | 10.9%           | 0.0%                                 | 0.0%  | 0.0%              | 0.0%             |
| Hard: ties with the daily HAR, 139 days                  | 0.5               | 0.8%  | 0.1%     | 0.0%            | 87.1%                  | 12.8%           | 0.0%                                 | 0.0%  | 0.0%              | 0.1%             |
| Hard: ties with the daily HAR, 139 days                  | 0.9               | 0.4%  | 0.0%     | 0.0%            | 80.8%                  | 19.1%           | 0.0%                                 | 0.0%  | 0.0%              | 0.0%             |
| Hard: ties with the daily HAR, 277 days                  | 0.0               | 2.7%  | 0.0%     | 0.0%            | 100.0%                 | 0.0%            | 0.0%                                 | 0.0%  | 0.0%              | 0.0%             |
| Hard: ties with the daily HAR, 277 days                  | 0.5               | 2.1%  | 0.0%     | 0.0%            | 99.8%                  | 0.2%            | 0.0%                                 | 0.0%  | 0.0%              | 0.0%             |
| Hard: ties with the daily HAR, 277 days                  | 0.9               | 1.0%  | 0.0%     | 0.0%            | 98.4%                  | 1.6%            | 0.0%                                 | 0.0%  | 0.0%              | 0.0%             |
| Hard: ties with the daily HAR, 7 and 277 days            | 0.0               | 1.0%  | 0.6%     | 0.0%            | 15.6%                  | 83.8%           | 0.0%                                 | 0.0%  | 0.0%              | 0.6%             |
| Hard: ties with the daily HAR, 7 and 277 days            | 0.5               | 1.2%  | 0.4%     | 0.0%            | 32.4%                  | 67.3%           | 0.0%                                 | 0.0%  | 0.0%              | 0.4%             |
| Hard: ties with the daily HAR, 7 and 277 days            | 0.9               | 0.5%  | 0.2%     | 0.0%            | 42.3%                  | 57.5%           | 0.0%                                 | 0.0%  | 0.0%              | 0.2%             |
| Hard: ties with the daily HAR, 69 days, no surprise      | 0.0               | 0.6%  | 0.4%     | 0.0%            | 16.1%                  | 83.5%           | 0.0%                                 | 0.0%  | 0.0%              | 0.4%             |
| Hard: ties with the daily HAR, 69 days, no surprise      | 0.5               | 0.6%  | 0.5%     | 0.0%            | 22.6%                  | 77.0%           | 0.0%                                 | 0.0%  | 0.0%              | 0.5%             |
| Hard: ties with the daily HAR, 69 days, no surprise      | 0.9               | 0.8%  | 0.6%     | 0.0%            | 31.1%                  | 68.2%           | 0.0%                                 | 0.0%  | 0.0%              | 0.6%             |
| Hard: ties with the daily HAR, extreme days, 27% too low | 0.0               | 4.2%  | 1.0%     | 0.0%            | 3.3%                   | 95.8%           | 0.0%                                 | 0.0%  | 0.0%              | 1.0%             |
| Hard: ties with the daily HAR, extreme days, 27% too low | 0.5               | 2.3%  | 0.6%     | 0.0%            | 1.6%                   | 97.7%           | 0.0%                                 | 0.0%  | 0.0%              | 0.6%             |
| Hard: ties with the daily HAR, extreme days, 27% too low | 0.9               | 2.8%  | 0.4%     | 0.0%            | 2.6%                   | 97.0%           | 0.0%                                 | 0.0%  | 0.0%              | 0.4%             |
| Hard: tie, extreme days, references 27% too low          | 0.0               | 2.5%  | 0.0%     | 0.0%            | 1.7%                   | 97.5%           | 0.0%                                 | 0.8%  | 0.0%              | 0.0%             |
| Hard: tie, extreme days, references 27% too low          | 0.5               | 2.1%  | 0.0%     | 0.0%            | 1.3%                   | 97.9%           | 0.0%                                 | 0.8%  | 0.0%              | 0.0%             |
| Hard: tie, extreme days, references 27% too low          | 0.9               | 3.5%  | 0.0%     | 0.0%            | 2.7%                   | 96.5%           | 0.0%                                 | 0.7%  | 0.0%              | 0.0%             |
| Real gain of 0.010                                       | 0.0               | 22.0% | 21.5%    | 0.0%            | 0.6%                   | 78.0%           | 0.0%                                 | 0.0%  | 0.1%              | 21.4%            |
| Real gain of 0.010                                       | 0.5               | 1.9%  | 1.6%     | 0.0%            | 0.3%                   | 98.1%           | 0.0%                                 | 0.0%  | 0.0%              | 1.6%             |
| Real gain of 0.010                                       | 0.9               | 0.2%  | 0.2%     | 0.0%            | 0.3%                   | 99.5%           | 0.0%                                 | 0.0%  | 0.0%              | 0.2%             |
| Real gain of 0.025                                       | 0.0               | 94.6% | 90.9%    | 0.0%            | 3.7%                   | 5.4%            | 0.0%                                 | 0.0%  | 0.1%              | 90.8%            |
| Real gain of 0.025                                       | 0.5               | 76.5% | 68.3%    | 0.0%            | 8.2%                   | 23.5%           | 0.0%                                 | 0.0%  | 0.1%              | 68.2%            |
| Real gain of 0.025                                       | 0.9               | 21.4% | 16.4%    | 0.0%            | 5.2%                   | 78.4%           | 0.0%                                 | 0.0%  | 0.1%              | 16.4%            |
| Real gain of 0.025, 7 and 277 days                       | 0.0               | 93.4% | 74.6%    | 0.0%            | 20.1%                  | 5.4%            | 0.0%                                 | 0.0%  | 0.1%              | 74.4%            |
| Real gain of 0.025, 7 and 277 days                       | 0.5               | 74.0% | 41.5%    | 0.0%            | 41.9%                  | 16.6%           | 0.0%                                 | 0.0%  | 0.0%              | 41.5%            |
| Real gain of 0.025, 7 and 277 days                       | 0.9               | 21.0% | 8.3%     | 0.0%            | 45.2%                  | 46.5%           | 0.0%                                 | 0.0%  | 0.1%              | 8.2%             |
| Real gain of 0.050                                       | 0.0               | 99.6% | 98.8%    | 0.0%            | 0.8%                   | 0.4%            | 0.0%                                 | 0.0%  | 0.0%              | 98.8%            |
| Real gain of 0.050                                       | 0.5               | 98.5% | 95.8%    | 0.0%            | 2.6%                   | 1.5%            | 0.0%                                 | 0.0%  | 0.0%              | 95.8%            |
| Real gain of 0.050                                       | 0.9               | 73.1% | 60.6%    | 0.0%            | 12.5%                  | 26.9%           | 0.0%                                 | 0.0%  | 0.1%              | 60.5%            |
| Real gain of 0.050, extreme days                         | 0.0               | 63.2% | 37.6%    | 0.0%            | 25.6%                  | 36.8%           | 0.0%                                 | 0.0%  | 0.0%              | 37.6%            |
| Real gain of 0.050, extreme days                         | 0.5               | 41.1% | 12.8%    | 0.0%            | 28.3%                  | 58.9%           | 0.0%                                 | 0.0%  | 0.0%              | 12.8%            |
| Real gain of 0.050, extreme days                         | 0.9               | 10.2% | 1.9%     | 0.0%            | 8.7%                   | 89.5%           | 0.0%                                 | 0.0%  | 0.0%              | 1.9%             |
| Beats GARCH, ties with the daily HAR                     | 0.5, suspect days | 0.0%  | 0.0%     | 0.0%            | 0.0%                   | 99.7%           | 0.3%                                 | 0.0%  | 0.0%              | 0.0%             |
| Real gain of 0.010                                       | 0.5, suspect days | 0.0%  | 0.0%     | 0.0%            | 0.2%                   | 98.7%           | 1.1%                                 | 0.0%  | 0.0%              | 0.0%             |
| Real gain of 0.025                                       | 0.5, suspect days | 0.0%  | 0.0%     | 0.0%            | 8.3%                   | 23.9%           | 67.8%                                | 0.0%  | 0.0%              | 0.0%             |
| Real gain of 0.025, 7 and 277 days                       | 0.5, suspect days | 0.2%  | 0.0%     | 0.0%            | 41.4%                  | 18.3%           | 40.3%                                | 0.0%  | 0.0%              | 0.0%             |
| Real gain of 0.050                                       | 0.5, suspect days | 0.0%  | 0.0%     | 0.0%            | 2.4%                   | 1.4%            | 96.1%                                | 0.0%  | 0.0%              | 0.0%             |
| Real gain of 0.050, extreme days                         | 0.5, suspect days | 0.0%  | 0.0%     | 0.0%            | 26.8%                  | 61.0%           | 12.2%                                | 0.0%  | 0.0%              | 0.0%             |
| Hard: usual models, ties with GARCH, level that changes  | 0.0               | 1.8%  | 0.2%     | 0.0%            | 23.4%                  | 76.5%           | 0.0%                                 | 0.0%  | 0.0%              | 0.1%             |
| Hard: usual models, ties with GARCH, level that changes  | 0.5               | 1.4%  | 0.2%     | 0.0%            | 22.7%                  | 77.2%           | 0.0%                                 | 0.0%  | 0.0%              | 0.2%             |
| Hard: usual models, ties with GARCH, level that changes  | 0.9               | 0.6%  | 0.0%     | 0.0%            | 22.5%                  | 77.5%           | 0.0%                                 | 0.0%  | 0.0%              | 0.0%             |
| Hard: ties with the daily HAR, 10% too low               | 0.0               | 0.7%  | 0.6%     | 0.0%            | 0.1%                   | 99.3%           | 0.0%                                 | 0.0%  | 0.0%              | 0.6%             |
| Hard: ties with the daily HAR, 10% too low               | 0.5               | 0.7%  | 0.5%     | 0.0%            | 0.2%                   | 99.3%           | 0.0%                                 | 0.0%  | 0.0%              | 0.5%             |
| Hard: ties with the daily HAR, 10% too low               | 0.9               | 0.6%  | 0.4%     | 0.0%            | 0.5%                   | 99.1%           | 0.0%                                 | 0.0%  | 0.0%              | 0.4%             |
| Hard: ties with the daily HAR, extreme days, 10% too low | 0.0               | 3.2%  | 0.6%     | 0.0%            | 2.5%                   | 96.8%           | 0.0%                                 | 0.0%  | 0.0%              | 0.6%             |
| Hard: ties with the daily HAR, extreme days, 10% too low | 0.5               | 2.6%  | 0.3%     | 0.0%            | 2.2%                   | 97.4%           | 0.0%                                 | 0.0%  | 0.0%              | 0.3%             |
| Hard: ties with the daily HAR, extreme days, 10% too low | 0.9               | 2.2%  | 0.2%     | 0.0%            | 2.2%                   | 97.7%           | 0.0%                                 | 0.0%  | 0.0%              | 0.2%             |

## Threshold on lasting gaps

For each value of `LASTING`: share of the markets with a gain in at least one cell, then share of the cells above the threshold.

| Case                                                     | Correlation       | 0.2        | 0.3        | 0.4        | 0.5        | No criterion |
| -------------------------------------------------------- | ----------------- | ---------- | ---------- | ---------- | ---------- | ------------ |
| Tie, errors halve in 7 days                              | 0.0               | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%     |
| Tie, errors halve in 7 days                              | 0.5               | 0.2%, 0%   | 0.2%, 0%   | 0.2%, 0%   | 0.2%, 0%   | 0.2%, 0%     |
| Tie, errors halve in 7 days                              | 0.9               | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%     |
| Tie, errors halve in 69 days                             | 0.0               | 0.2%, 48%  | 0.2%, 17%  | 0.2%, 0%   | 0.2%, 0%   | 0.2%, 0%     |
| Tie, errors halve in 69 days                             | 0.5               | 0.2%, 56%  | 0.2%, 23%  | 0.2%, 5%   | 0.2%, 1%   | 0.2%, 0%     |
| Tie, errors halve in 69 days                             | 0.9               | 0.0%, 55%  | 0.0%, 29%  | 0.0%, 13%  | 0.0%, 3%   | 0.0%, 0%     |
| Beats GARCH, ties with the daily HAR                     | 0.0               | 1.6%, 0%   | 1.6%, 0%   | 1.6%, 0%   | 1.6%, 0%   | 1.6%, 0%     |
| Beats GARCH, ties with the daily HAR                     | 0.5               | 1.0%, 0%   | 1.0%, 0%   | 1.0%, 0%   | 1.0%, 0%   | 1.0%, 0%     |
| Beats GARCH, ties with the daily HAR                     | 0.9               | 0.6%, 3%   | 0.6%, 0%   | 0.6%, 0%   | 0.6%, 0%   | 0.6%, 0%     |
| Beats the daily HAR, ties with GARCH                     | 0.0               | 2.0%, 0%   | 2.0%, 0%   | 2.0%, 0%   | 2.0%, 0%   | 2.0%, 0%     |
| Beats the daily HAR, ties with GARCH                     | 0.5               | 2.0%, 0%   | 2.0%, 0%   | 2.0%, 0%   | 2.0%, 0%   | 2.0%, 0%     |
| Beats the daily HAR, ties with GARCH                     | 0.9               | 0.6%, 3%   | 0.6%, 0%   | 0.6%, 0%   | 0.6%, 0%   | 0.6%, 0%     |
| Hard: ties with the daily HAR, 139 days                  | 0.0               | 0.0%, 100% | 0.0%, 89%  | 1.2%, 55%  | 2.0%, 21%  | 2.4%, 0%     |
| Hard: ties with the daily HAR, 139 days                  | 0.5               | 0.2%, 98%  | 0.4%, 87%  | 0.8%, 59%  | 1.0%, 26%  | 1.8%, 0%     |
| Hard: ties with the daily HAR, 139 days                  | 0.9               | 0.2%, 94%  | 0.2%, 81%  | 0.6%, 58%  | 1.2%, 31%  | 1.2%, 0%     |
| Hard: ties with the daily HAR, 277 days                  | 0.0               | 0.0%, 100% | 0.0%, 100% | 0.0%, 100% | 0.8%, 85%  | 5.8%, 0%     |
| Hard: ties with the daily HAR, 277 days                  | 0.5               | 0.0%, 100% | 0.0%, 100% | 0.0%, 97%  | 0.8%, 83%  | 2.6%, 0%     |
| Hard: ties with the daily HAR, 277 days                  | 0.9               | 0.0%, 100% | 0.0%, 98%  | 0.0%, 93%  | 0.2%, 77%  | 1.6%, 0%     |
| Hard: ties with the daily HAR, 7 and 277 days            | 0.0               | 1.2%, 89%  | 3.8%, 15%  | 3.8%, 1%   | 4.0%, 0%   | 4.0%, 0%     |
| Hard: ties with the daily HAR, 7 and 277 days            | 0.5               | 1.2%, 82%  | 2.0%, 32%  | 2.8%, 5%   | 2.8%, 1%   | 2.8%, 0%     |
| Hard: ties with the daily HAR, 7 and 277 days            | 0.9               | 1.0%, 76%  | 1.2%, 42%  | 1.8%, 15%  | 1.8%, 3%   | 1.8%, 0%     |
| Hard: ties with the daily HAR, 69 days, no surprise      | 0.0               | 2.4%, 50%  | 3.0%, 16%  | 3.4%, 0%   | 3.4%, 0%   | 3.4%, 0%     |
| Hard: ties with the daily HAR, 69 days, no surprise      | 0.5               | 1.2%, 54%  | 2.0%, 22%  | 2.4%, 4%   | 2.4%, 0%   | 2.4%, 0%     |
| Hard: ties with the daily HAR, 69 days, no surprise      | 0.9               | 2.2%, 58%  | 2.8%, 31%  | 3.2%, 12%  | 3.4%, 3%   | 3.4%, 0%     |
| Hard: ties with the daily HAR, extreme days, 27% too low | 0.0               | 6.4%, 0%   | 6.4%, 0%   | 6.4%, 0%   | 6.4%, 0%   | 6.4%, 0%     |
| Hard: ties with the daily HAR, extreme days, 27% too low | 0.5               | 4.0%, 0%   | 4.0%, 0%   | 4.0%, 0%   | 4.0%, 0%   | 4.0%, 0%     |
| Hard: ties with the daily HAR, extreme days, 27% too low | 0.9               | 2.6%, 3%   | 2.6%, 0%   | 2.6%, 0%   | 2.6%, 0%   | 2.6%, 0%     |
| Hard: tie, extreme days, references 27% too low          | 0.0               | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%     |
| Hard: tie, extreme days, references 27% too low          | 0.5               | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%     |
| Hard: tie, extreme days, references 27% too low          | 0.9               | 0.0%, 2%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%     |
| Real gain of 0.010                                       | 0.0               | 80.8%, 0%  | 80.8%, 0%  | 80.8%, 0%  | 80.8%, 0%  | 80.8%, 0%    |
| Real gain of 0.010                                       | 0.5               | 8.4%, 0%   | 8.4%, 0%   | 8.4%, 0%   | 8.4%, 0%   | 8.4%, 0%     |
| Real gain of 0.010                                       | 0.9               | 1.0%, 4%   | 1.0%, 0%   | 1.0%, 0%   | 1.0%, 0%   | 1.0%, 0%     |
| Real gain of 0.025                                       | 0.0               | 100.0%, 0% | 100.0%, 0% | 100.0%, 0% | 100.0%, 0% | 100.0%, 0%   |
| Real gain of 0.025                                       | 0.5               | 100.0%, 0% | 100.0%, 0% | 100.0%, 0% | 100.0%, 0% | 100.0%, 0%   |
| Real gain of 0.025                                       | 0.9               | 64.0%, 3%  | 64.4%, 0%  | 64.4%, 0%  | 64.4%, 0%  | 64.4%, 0%    |
| Real gain of 0.025, 7 and 277 days                       | 0.0               | 24.0%, 91% | 99.8%, 16% | 100.0%, 1% | 100.0%, 0% | 100.0%, 0%   |
| Real gain of 0.025, 7 and 277 days                       | 0.5               | 37.4%, 83% | 88.6%, 33% | 97.0%, 6%  | 97.8%, 1%  | 98.0%, 0%    |
| Real gain of 0.025, 7 and 277 days                       | 0.9               | 15.0%, 75% | 38.6%, 40% | 50.4%, 14% | 54.2%, 3%  | 54.6%, 0%    |
| Real gain of 0.050                                       | 0.0               | 100.0%, 0% | 100.0%, 0% | 100.0%, 0% | 100.0%, 0% | 100.0%, 0%   |
| Real gain of 0.050                                       | 0.5               | 100.0%, 0% | 100.0%, 0% | 100.0%, 0% | 100.0%, 0% | 100.0%, 0%   |
| Real gain of 0.050                                       | 0.9               | 99.8%, 3%  | 99.8%, 0%  | 99.8%, 0%  | 99.8%, 0%  | 99.8%, 0%    |
| Real gain of 0.050, extreme days                         | 0.0               | 93.4%, 0%  | 93.4%, 0%  | 93.4%, 0%  | 93.4%, 0%  | 93.4%, 0%    |
| Real gain of 0.050, extreme days                         | 0.5               | 56.2%, 0%  | 56.4%, 0%  | 56.4%, 0%  | 56.4%, 0%  | 56.4%, 0%    |
| Real gain of 0.050, extreme days                         | 0.9               | 11.2%, 4%  | 11.2%, 0%  | 11.2%, 0%  | 11.2%, 0%  | 11.2%, 0%    |
| Beats GARCH, ties with the daily HAR                     | 0.5, suspect days | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%     |
| Real gain of 0.010                                       | 0.5, suspect days | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%     |
| Real gain of 0.025                                       | 0.5, suspect days | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%     |
| Real gain of 0.025, 7 and 277 days                       | 0.5, suspect days | 0.0%, 1%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%     |
| Real gain of 0.050                                       | 0.5, suspect days | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%     |
| Real gain of 0.050, extreme days                         | 0.5, suspect days | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%   | 0.0%, 0%     |
| Hard: usual models, ties with GARCH, level that changes  | 0.0               | 0.0%, 52%  | 1.0%, 23%  | 3.6%, 8%   | 5.4%, 2%   | 6.0%, 0%     |
| Hard: usual models, ties with GARCH, level that changes  | 0.5               | 0.4%, 50%  | 0.6%, 23%  | 2.0%, 8%   | 3.2%, 2%   | 5.0%, 0%     |
| Hard: usual models, ties with GARCH, level that changes  | 0.9               | 0.0%, 46%  | 0.2%, 23%  | 0.6%, 9%   | 1.2%, 3%   | 1.8%, 0%     |
| Hard: ties with the daily HAR, 10% too low               | 0.0               | 3.4%, 0%   | 3.4%, 0%   | 3.4%, 0%   | 3.4%, 0%   | 3.4%, 0%     |
| Hard: ties with the daily HAR, 10% too low               | 0.5               | 3.4%, 0%   | 3.4%, 0%   | 3.4%, 0%   | 3.4%, 0%   | 3.4%, 0%     |
| Hard: ties with the daily HAR, 10% too low               | 0.9               | 3.0%, 4%   | 3.0%, 0%   | 3.0%, 0%   | 3.0%, 0%   | 3.0%, 0%     |
| Hard: ties with the daily HAR, extreme days, 10% too low | 0.0               | 4.2%, 0%   | 4.2%, 0%   | 4.2%, 0%   | 4.2%, 0%   | 4.2%, 0%     |
| Hard: ties with the daily HAR, extreme days, 10% too low | 0.5               | 1.8%, 0%   | 1.8%, 0%   | 1.8%, 0%   | 1.8%, 0%   | 1.8%, 0%     |
| Hard: ties with the daily HAR, extreme days, 10% too low | 0.9               | 0.8%, 3%   | 0.8%, 0%   | 0.8%, 0%   | 0.8%, 0%   | 0.8%, 0%     |
