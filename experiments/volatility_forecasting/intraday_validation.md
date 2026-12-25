# The third protocol on new invented markets

No model has been run on VOLARE data. The two changes of the third protocol were chosen on invented markets:
[intraday_limits.md](intraday_limits.md) tells how. A rule often looks better on the markets that chose it. So
`intraday_validation.py` tries both changes on other markets:

```bash
uv run experiments/volatility_forecasting/intraday_validation.py estimated
uv run experiments/volatility_forecasting/intraday_validation.py known
```

## 1. Plan, written before the first result

This section was committed and pushed before any market of the plan was computed. Only the mechanics were
checked before, on other seeds: means, alignment of the dates, expected losses, time and memory. No answer of
the study was read.

**What is new.** Nothing below was used to choose a change:

| | Markets that chose the changes | New markets |
| --- | --- | --- |
| Surprise of a day | Student t with 4 or 6 degrees of freedom | Lognormal, and rare jumps in one world |
| Movement of the variance | GARCH(1,1), level that changes, two slow factors | Long memory, three regimes with crises, falls that raise volatility, slow cycles with announcements |
| Measure | Noise only | One world where the measure is also too high, less and less |
| GARCH(1,1) in the estimated markets | The daily HAR with a noise | Estimated by maximum likelihood on the same windows |
| Tie with the daily HAR | The better model is made worse, by an amount set on other stocks | The intraday input is a second squared return, so both are equally good by symmetry |
| Error that all models share | Normal, fading at a constant rate | Changes at random dates, one crisis, slow cycle |
| Constant distance between the forecasts | 5% and 10% lower | 7% and 15% lower, 15% higher |
| Correlation between assets | 0, 0.5 and 0.9 | 0.4, or 0.6 for the long memory |

The author knows both changes and wrote these markets. They are new, not blind.

**Two parts.** The number of markets is fixed: 200 for each line of the first part, 300 for the second one.

- `estimated`: the three main models are estimated on rolling windows of 1,000 sessions, on five worlds. Each
  market is answered three times: as in the version of 2026-12-25, with positive weights, then with both
  changes. In six more lines, the intraday model is only as good as the daily HAR, with the usual GARCH(1,1) or
  a weak one. The factor of the target is estimated too, as in the study.
- `known`: forecasters of a known quality share the new errors. Thirteen lines have no true gain. In three of
  them the distance between the forecasts moves, which the fourth criterion is not made for. Five lines have a
  true gain that does not come from the level. In two lines, both references are 22% too high and nothing else
  differs: the gain is true, and only comes from the level.

**What is kept apart.** The true variance is known, so each part gives:

1. the **performance of the original forecasts**: their true gap, and the gap that the study measures;
2. the **control at the same level**: the same two gaps, once one number for each asset has multiplied the
   intraday forecasts. Nobody made these forecasts. They only say how much of a gap needs a constant distance;
3. the answers of the study.

**What each change must do.** The conditions were written before the results:

| | Condition |
| --- | --- |
| A | In the five worlds, one session ahead, positive weights give the daily HAR a lower true loss than the rule of 2026-12-25 |
| B | With positive weights, one forecast decides at most 5% of the classes, in each of the eleven lines |
| C | With both changes, no line has clearly more than 5% of false gains, in any of the cells without a true gain: the 95% interval must reach 5% or less. The three lines with a moving distance are only described |
| D | The fourth criterion costs at most 5 points of the cells with a gain, in each of the five lines whose true gain does not come from the level |

**What follows.** No rule and no setting is changed after these results, whatever they are. If the four
conditions hold, the third version can be frozen. If one fails, it is not frozen, and the owner of the study
decides. The world where the bias of the measure fades has no condition: there the target itself is wrong, so it
can only show a limit.

## 2. Results in short

Computed on 2026-12-25 with VolatilityLab 0.3.0 as published. In the plan above, "the version of 2026-12-25" is
version 2 of the protocol.

**The four conditions hold**, so the plan lets the third version be frozen:

| | Condition | Result |
| --- | --- | --- |
| A | Positive weights give the daily HAR a lower true loss, one session ahead, in the five worlds | Yes, in the five worlds |
| B | One forecast decides at most 5% of the classes, in each of the eleven lines | 0 of 600 classes in each line, instead of 188 to 450 with version 2 |
| C | No line clearly above 5% of false gains with both changes | 3.0% (1.1% to 6.4%) at most with estimated models, 1.0% (0.2% to 2.9%) at most with known forecasters |
| D | The fourth criterion costs at most 5 points of the cells with a gain | 0.7 points at most |

No rule and no setting changed after these results.

## 3. Positive weights, against the true variance

Mean QLIKE loss against the true variance, with version 2, then with positive weights. The last column counts the
classes where one forecast of the daily HAR, one session ahead, moves the mean loss by more than 0.010:

| World | Daily HAR, 1 session | Daily HAR, 5 sessions | Daily HAR, 21 sessions | Intraday HAR, 1 session | Intraday HAR, 5 sessions | Intraday HAR, 21 sessions | Classes decided by one forecast |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Long memory | 11,495,643.0991, 0.2020 | 1,785,651.6750, 0.1358 | 0.1041, 0.1039 | 0.1498, 0.1497 | 0.0974, 0.0974 | 0.0791, 0.0791 | 188, 0 of 600 |
| Calm, agitated and crisis regimes | 99,765,240.1986, 0.1220 | 42,701,529.4936, 0.1262 | 1,155,891.2225, 0.1407 | 0.0581, 0.0562 | 0.0711, 0.0685 | 0.1072, 0.1037 | 340, 0 of 600 |
| Falls that raise volatility, and jumps | 94,694,843.8914, 0.0630 | 43,311,702.7853, 0.0677 | 4,733,567.9836, 0.0805 | 0.0780, 0.0752 | 0.0810, 0.0789 | 0.0891, 0.0882 | 450, 0 of 600 |
| Measure whose bias fades | 14,301,607.0256, 0.1358 | 1,367,860.0634, 0.0917 | 13,827.7479, 0.0698 | 0.1015, 0.1015 | 0.0658, 0.0658 | 0.0526, 0.0526 | 237, 0 of 600 |
| Slow cycles and announcements | 26,611,515.7333, 0.0762 | 460,834.9861, 0.0628 | 0.0609, 0.0614 | 0.0434, 0.0432 | 0.0305, 0.0305 | 0.0295, 0.0295 | 319, 0 of 600 |

- **Condition A holds.** One session ahead, the loss of the daily HAR is in the millions with version 2, because
  of a few forecasts that are almost zero. It is between 0.06 and 0.20 with positive weights.
- **Condition B holds.** With version 2, one forecast decides 188 to 450 classes out of 600. With positive
  weights, none out of 600, in each of the eleven lines. The six lines without a gain read the same squared
  returns as three of the worlds, so this rests on 3,000 different classes.
- The rule does not favour the intraday model: its loss falls by 4% at most, and the one of the daily HAR falls
  much more.
- It is not better everywhere. In the last world, 21 sessions ahead, the loss of the daily HAR goes from 0.0609 to
  0.0614.

## 4. Models that are estimated

**Performance of the original forecasts**, with positive weights. A negative gap means that the intraday model is
better. "True" is against the true variance, "measured" is what the study reads:

| World | Sessions ahead | True gap, GARCH(1,1) | Measured gap, GARCH(1,1) | True gap, daily HAR | Measured gap, daily HAR |
| --- | --- | --- | --- | --- | --- |
| Long memory | 1 | -0.0446 | -0.0448 | -0.0522 | -0.0523 |
| Long memory | 5 | -0.0314 | -0.0315 | -0.0384 | -0.0384 |
| Long memory | 21 | -0.0181 | -0.0179 | -0.0248 | -0.0248 |
| Calm, agitated and crisis regimes | 1 | -0.0543 | -0.0551 | -0.0658 | -0.0660 |
| Calm, agitated and crisis regimes | 5 | -0.0470 | -0.0474 | -0.0577 | -0.0576 |
| Calm, agitated and crisis regimes | 21 | -0.0276 | -0.0276 | -0.0371 | -0.0368 |
| Falls that raise volatility, and jumps | 1 | +0.0189 | +0.0186 | +0.0121 | +0.0119 |
| Falls that raise volatility, and jumps | 5 | +0.0167 | +0.0163 | +0.0113 | +0.0111 |
| Falls that raise volatility, and jumps | 21 | +0.0052 | +0.0048 | +0.0077 | +0.0077 |
| Measure whose bias fades | 1 | -0.0296 | -0.0333 | -0.0343 | -0.0383 |
| Measure whose bias fades | 5 | -0.0216 | -0.0250 | -0.0259 | -0.0297 |
| Measure whose bias fades | 21 | -0.0127 | -0.0153 | -0.0172 | -0.0201 |
| Slow cycles and announcements | 1 | -0.0235 | -0.0237 | -0.0329 | -0.0330 |
| Slow cycles and announcements | 5 | -0.0228 | -0.0230 | -0.0323 | -0.0323 |
| Slow cycles and announcements | 21 | -0.0207 | -0.0208 | -0.0318 | -0.0319 |

The measured gap follows the true one, within 0.001 in four worlds. In the world where the bias of the measure
fades, the study sees a gain that is 0.003 to 0.004 too large. The gain is real there, but its size is not right.

**Control at the same level.** One number for each asset multiplies the intraday forecasts. **This is not a
performance**: the number comes from the whole sample, and nobody had it at the time.

| World | Sessions ahead | True gap, GARCH(1,1) | Measured gap, GARCH(1,1) | True gap, daily HAR | Measured gap, daily HAR | Mean distance to the daily HAR |
| --- | --- | --- | --- | --- | --- | --- |
| Long memory | 1 | -0.0437 | -0.0437 | -0.0499 | -0.0498 | -3.5% |
| Long memory | 5 | -0.0308 | -0.0308 | -0.0365 | -0.0364 | -2.5% |
| Long memory | 21 | -0.0176 | -0.0175 | -0.0233 | -0.0232 | -1.3% |
| Calm, agitated and crisis regimes | 1 | -0.0537 | -0.0538 | -0.0634 | -0.0631 | -5.7% |
| Calm, agitated and crisis regimes | 5 | -0.0467 | -0.0467 | -0.0555 | -0.0550 | -4.7% |
| Calm, agitated and crisis regimes | 21 | -0.0275 | -0.0273 | -0.0361 | -0.0357 | -2.3% |
| Falls that raise volatility, and jumps | 1 | +0.0200 | +0.0197 | +0.0123 | +0.0122 | +0.7% |
| Falls that raise volatility, and jumps | 5 | +0.0172 | +0.0166 | +0.0114 | +0.0113 | +0.4% |
| Falls that raise volatility, and jumps | 21 | +0.0062 | +0.0054 | +0.0077 | +0.0078 | +0.2% |
| Measure whose bias fades | 1 | -0.0302 | -0.0295 | -0.0342 | -0.0335 | -6.8% |
| Measure whose bias fades | 5 | -0.0222 | -0.0218 | -0.0259 | -0.0255 | -5.8% |
| Measure whose bias fades | 21 | -0.0132 | -0.0131 | -0.0169 | -0.0169 | -4.2% |
| Slow cycles and announcements | 1 | -0.0233 | -0.0233 | -0.0323 | -0.0322 | -3.1% |
| Slow cycles and announcements | 5 | -0.0226 | -0.0226 | -0.0315 | -0.0314 | -3.3% |
| Slow cycles and announcements | 21 | -0.0205 | -0.0204 | -0.0310 | -0.0309 | -3.3% |

The models stay within 7% of each other on average, and the control changes the gap with the daily HAR by 0.003 at
most, or 0.005 for the measured gap when the bias fades.

**Answers of the study.** In six lines, the intraday model reads a second squared return, so it has no more
information than the daily HAR and every gain is false. "Version 2" has the former weights and three criteria,
"change 1" the positive weights, "both changes" is version 3. "True gains found" is the mean share of the cells:

| World | The intraday model reads | Cells with a true gain | False gain in any cell, version 2 | False gain in any cell, change 1 | False gain in any cell, both changes | True gains found | False loss in any cell, both changes | Cells not reliable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Long memory | intraday prices | 9 of 9 | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | 86.9%, 99.0%, 98.9% | 0.0% (0.0% to 1.8%) | 1% |
| Calm, agitated and crisis regimes | intraday prices | 9 of 9 | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | 56.9%, 89.4%, 89.4% | 0.0% (0.0% to 1.8%) | 2% |
| Falls that raise volatility, and jumps | intraday prices | 0 of 9 | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | none to find | 0.0% (0.0% to 1.8%) | 13% |
| Measure whose bias fades | intraday prices | 9 of 9 | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | 83.7%, 97.7%, 97.7% | 0.0% (0.0% to 1.8%) | 2% |
| Slow cycles and announcements | intraday prices | 9 of 9 | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | 80.8%, 98.8%, 98.8% | 0.0% (0.0% to 1.8%) | 1% |
| Long memory | a second squared return | 0 of 9 | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | none to find | 4.5% (2.1% to 8.4%) | 1% |
| Long memory | the same, and a weak GARCH | 0 of 9 | 2.5% (0.8% to 5.7%) | 3.0% (1.1% to 6.4%) | 3.0% (1.1% to 6.4%) | none to find | 0.0% (0.0% to 1.8%) | 0% |
| Calm, agitated and crisis regimes | a second squared return | 0 of 9 | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | none to find | 1.5% (0.3% to 4.3%) | 0% |
| Calm, agitated and crisis regimes | the same, and a weak GARCH | 0 of 9 | 0.5% (0.0% to 2.8%) | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | none to find | 0.0% (0.0% to 1.8%) | 0% |
| Slow cycles and announcements | a second squared return | 0 of 9 | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | 0.0% (0.0% to 1.8%) | none to find | 5.5% (2.8% to 9.6%) | 1% |
| Slow cycles and announcements | the same, and a weak GARCH | 0 of 9 | 1.0% (0.1% to 3.6%) | 1.0% (0.1% to 3.6%) | 1.0% (0.1% to 3.6%) | none to find | 0.0% (0.0% to 1.8%) | 0% |

- **No false gain in the five worlds with intraday prices.** In the third one, the intraday model is truly
  worse, and the study never says that it is better.
- **Version 3 finds more real gains.** All of the difference comes from the positive weights, which repair the
  daily HAR. The fourth criterion removes 0.1 point at most here.
- **Six lines without any gain: 3.0% of false gains at most** (1.1% to 6.4%).
- **These ties are not exact.** The plan said that both models are equally good by symmetry. In fact the
  forecasts of the intraday model are also brought to the level of the squared returns, with a number estimated
  on its window. This makes it 0.0005 to 0.0014 worse than the daily HAR. So these six rates are a little too
  low.
- A loss appears in up to 5.5% of the markets when the intraday model reads a second squared return. It is
  counted as false because both models should be equal, but the model is slightly worse there, as said above.

## 5. Forecasters of a known quality, with new shared errors

**No true gain.** Every gain is false. "Three criteria" is version 2, "four criteria" is version 3, on the same
300 markets:

| Shared error, and forecasters | True gap, original forecasts | True gap, same level | Gain in any cell, three criteria | Gain in any cell, four criteria | Loss in any cell, three criteria | Loss in any cell, four criteria | Mean share of the cells with a gain | Cells not reliable, before the fourth criterion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| changes at random dates, 15% lower | -0.0013 | -0.0002 | 17.3% (13.2% to 22.1%) | 0.7% (0.1% to 2.4%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 5.1%, 0.1% | 6% |
| changes at random dates, 7% lower | +0.0004 | +0.0000 | 8.7% (5.7% to 12.4%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 2.2%, 0.0% | 3% |
| changes at random dates, 15% higher | +0.0000 | +0.0000 | 10.3% (7.1% to 14.3%) | 1.0% (0.2% to 2.9%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 2.8%, 0.2% | 1% |
| one crisis, 15% lower | +0.0002 | +0.0000 | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0%, 0.0% | 1% |
| one crisis, 7% lower | -0.0000 | +0.0000 | 0.7% (0.1% to 2.4%) | 0.7% (0.1% to 2.4%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.1%, 0.1% | 1% |
| one crisis, 15% higher | -0.0000 | -0.0000 | 0.7% (0.1% to 2.4%) | 0.3% (0.0% to 1.8%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.1%, 0.0% | 0% |
| slow cycle, 15% lower | -0.0001 | -0.0001 | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0%, 0.0% | 0% |
| slow cycle, 7% lower | +0.0002 | -0.0000 | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0%, 0.0% | 0% |
| slow cycle, 15% higher | -0.0001 | -0.0000 | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0%, 0.0% | 0% |
| none, 15% lower | +0.0000 | -0.0000 | 0.7% (0.1% to 2.4%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.1%, 0.0% | 1% |
| changes at random dates, from 15% lower to 18% higher | -0.0000 | -0.0000 | 3.7% (1.8% to 6.5%) | 3.7% (1.8% to 6.5%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.9%, 0.9% | 3% |
| slow cycle, from 15% lower to 18% higher | -0.0002 | -0.0002 | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0%, 0.0% | 1% |
| none, from 15% lower to 18% higher | +0.0000 | -0.0000 | 0.3% (0.0% to 1.8%) | 0.3% (0.0% to 1.8%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 0.0%, 0.0% | 1% |

- **Condition C holds.** With an error that changes at random dates and a constant distance, version 2 gives
  8.7% to 17.3% of false gains. Version 3 gives 1.0% or less.
- Among the three shared errors, only the one that changes at random dates creates false gains in version 2.
  With a crisis or a slow cycle, the rate is 0.7% or less before and after.
- The true gap is a mean over 300 markets, so it moves a little around 0.
- **A distance that moves escapes the fourth criterion**, as the plan said. The rate is 3.7% before and after
  when the distance goes from 15% lower to 18% higher. It stays below 5% here, and nothing says that it always
  does.

**A true gain.** In the first five lines it does not come from the level. In the last two, both references are 22%
too high, and nothing else differs:

| Shared error, and forecasters | True gap, original forecasts | True gap, same level | Gain in any cell, three criteria | Gain in any cell, four criteria | Loss in any cell, three criteria | Loss in any cell, four criteria | Mean share of the cells with a gain | Cells not reliable, before the fourth criterion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| changes at random dates, real gain of 0.025 | -0.0252 | -0.0247 | 63.3% (57.6% to 68.8%) | 62.0% (56.2% to 67.5%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 18.3%, 17.6% | 29% |
| one crisis, real gain of 0.025 | -0.0251 | -0.0245 | 99.3% (97.6% to 99.9%) | 99.3% (97.6% to 99.9%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 36.5%, 36.5% | 44% |
| slow cycle, real gain of 0.025 | -0.0252 | -0.0246 | 66.7% (61.0% to 72.0%) | 66.7% (61.0% to 72.0%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 18.1%, 18.1% | 30% |
| none, real gain of 0.025 | -0.0250 | -0.0245 | 99.7% (98.2% to 100.0%) | 99.7% (98.2% to 100.0%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 37.5%, 37.5% | 47% |
| changes at random dates, real gain of 0.010 | -0.0102 | -0.0100 | 14.3% (10.6% to 18.8%) | 13.3% (9.7% to 17.7%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 3.0%, 2.8% | 4% |
| changes at random dates, references 22% too high | -0.0182 | -0.0000 | 40.3% (34.7% to 46.1%) | 1.0% (0.2% to 2.9%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 12.8%, 0.1% | 14% |
| none, references 22% too high | -0.0188 | -0.0000 | 87.7% (83.4% to 91.2%) | 0.7% (0.1% to 2.4%) | 0.0% (0.0% to 1.2%) | 0.0% (0.0% to 1.2%) | 25.3%, 0.1% | 41% |

- **Condition D holds.** The fourth criterion costs 0.0 to 0.7 points of the cells with a gain, when the gain
  does not come from the level.
- **A gain that only comes from the level is refused**, as intended. It is found in 40.3% of the markets with
  three criteria and in 1.0% with four, and without any shared error in 87.7%, then 0.7%. The gain of the
  original forecasts is true there, so this is a price, and not only a protection. The answer is then "not
  reliable", never "worse".
- **Many real gains stay hidden, before and after.** A gain of 0.025 is found in 18% to 38% of the cells here,
  against 68.3% in the simulations of the protocol for a close correlation between assets. The fourth criterion
  is not the reason. In 30 markets of the first line and 30 of the fourth one, 206 of the 210 refusals say that
  the control test does not confirm the gap. This criterion was already in version 2.

## 6. Limits

- The author knew both changes when writing these markets. They are new, not blind, and nobody else has checked
  them.
- Five worlds, and three ways to share an error, are only the ones that were tried.
- The tie of section 4 is not exact, and makes its false gains a little too low.
- The GARCH(1,1) of this script is a fast maximum likelihood. On a sample, its loss is within about 0.01 of the
  one of the library. The study itself uses the library, and [intraday_rehearsal.md](intraday_rehearsal.md) runs
  it.
- When the measure itself has a bias that fades, no criterion sees it: the target is wrong for every model.
- With real prices, nobody knows the true variance, so none of these true gaps can be computed on VOLARE.
