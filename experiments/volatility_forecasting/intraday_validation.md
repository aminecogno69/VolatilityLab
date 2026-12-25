# The third protocol on new invented markets

No model has been run on VOLARE data. The two changes of the third protocol were chosen on invented markets:
[intraday_limits.md](intraday_limits.md) tells how. A rule often looks better on the markets that chose it. So
`intraday_validation.py` tries both changes on other markets:

```bash
uv run experiments/volatility_forecasting/intraday_validation.py estimated
uv run experiments/volatility_forecasting/intraday_validation.py known
```

## 1. Plan, written before the first result

This section was committed and pushed before any market of the plan was computed. Only the mechanics were checked
before, on other seeds: means, alignment of the dates, expected losses, time and memory. No answer of the study was
read.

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

- `estimated`: the three main models are estimated on rolling windows of 1,000 sessions, on five worlds. Each market
  is answered three times: as in the version of 2026-12-25, with positive weights, then with both changes. In six
  more lines, the intraday model is only as good as the daily HAR, with the usual GARCH(1,1) or a weak one. The
  factor of the target is estimated too, as in the study.
- `known`: forecasters of a known quality share the new errors. Thirteen lines have no true gain. In three of them
  the distance between the forecasts moves, which the fourth criterion is not made for. Five lines have a true gain
  that does not come from the level. In two lines, both references are 22% too high and nothing else differs: the
  gain is true, and only comes from the level.

**What is kept apart.** The true variance is known, so each part gives:

1. the **performance of the original forecasts**: their true gap, and the gap that the study measures;
2. the **control at the same level**: the same two gaps, once one number for each asset has multiplied the intraday
   forecasts. Nobody made these forecasts. They only say how much of a gap needs a constant distance;
3. the answers of the study.

**What each change must do.** The conditions were written before the results:

| | Condition |
| --- | --- |
| A | In the five worlds, one session ahead, positive weights give the daily HAR a lower true loss than the rule of 2026-12-25 |
| B | With positive weights, one forecast decides at most 5% of the classes, in each of the eleven lines |
| C | With both changes, no line has clearly more than 5% of false gains, in any of the cells without a true gain: the 95% interval must reach 5% or less. The three lines with a moving distance are only described |
| D | The fourth criterion costs at most 5 points of the cells with a gain, in each of the five lines whose true gain does not come from the level |

**What follows.** No rule and no setting is changed after these results, whatever they are. If the four conditions
hold, the third version can be frozen. If one fails, it is not frozen, and the owner of the study decides. The world
where the bias of the measure fades has no condition: there the target itself is wrong, so it can only show a limit.
