# Two limits of the multi-asset study, measured on invented markets

Written on 2026-12-25, after the freeze of the protocol. No model has been run on VOLARE data, and the
protocol in force did not change. `intraday_limits.py` prints every table of this page:

```bash
uv run experiments/volatility_forecasting/intraday_limits.py forecasts
uv run experiments/volatility_forecasting/intraday_limits.py errors
```

The tables come from the branch `intraday-study`. On the branch of the proposal, the study already asks for the
comparison at the same level, so the columns before and after it are almost equal there.

The page keeps four things apart: what was run, what was checked in a second way, what is only a hypothesis, and
what is proposed. The two limits are described in [intraday_rehearsal.md](intraday_rehearsal.md).

## In short

| Limit | Result | What is proposed |
| --- | --- | --- |
| Tiny HAR forecasts | One session ahead, a single forecast decides 468 invented classes out of 480 with the rule in force, 35 with the first proposal, and 1 with weights that cannot be negative. They also give the most accurate reference | Use such weights for every HAR of the study |
| Shared errors that last | False gains reach 29.0% when a known forecaster is always 10% too low. With models that are really estimated, they stay between 0.7% and 6.0% | Ask a gap to survive once both forecasts have the same level: 29.0% becomes 1.0% |

Neither proposal is in force. The owner of the study decides, before any run on VOLARE.

## 1. HAR forecasts that are negative or almost zero

**What happens.** A HAR model is a regression with free weights. On squared returns, one weight is sometimes
negative. After an extreme day, the model then expects a variance that is negative, or positive but almost zero.
The library replaces a forecast below every value of the window by the lowest one, which is almost zero for a
squared return. QLIKE divides by the forecast, so one day decides the comparison of a whole class.

**How often.** 60 classes of 40 stocks for each line, one session ahead, prices in cents. The extreme days follow
a Student t with 6 or 4 degrees of freedom. The last column is about the rule proposed below.

| Invented world | Degrees of freedom | Negative, for 100,000 forecasts | From 0 to 5% of the mean of the window | Stocks with at least one | Classes with at least one | Below 5% of the true variance with positive weights |
| --- | --- | --- | --- | --- | --- | --- |
| Intraday prices help | 6 | 6.1 | 0.6 | 5.8% | 92% | 0 in 0 classes |
| Intraday prices help | 4 | 27.8 | 3.0 | 18.8% | 100% | 1 in 1 classes |
| Only daily returns matter | 6 | 8.5 | 1.5 | 10.0% | 98% | 8 in 2 classes |
| Only daily returns matter | 4 | 25.4 | 3.7 | 21.2% | 100% | 18 in 8 classes |
| Level that changes every 500 days | 6 | 10.1 | 4.7 | 12.8% | 97% | 0 in 0 classes |
| Level that changes every 500 days | 4 | 30.2 | 4.0 | 24.1% | 100% | 10 in 4 classes |
| Level that moves slowly | 6 | 9.8 | 1.4 | 10.3% | 97% | 0 in 0 classes |
| Level that moves slowly | 4 | 56.8 | 5.6 | 29.2% | 100% | 0 in 0 classes |

One such forecast is rare, a stock with one is not, and nearly every class of 40 stocks has one. The first
proposal, the mean of the window in place of a forecast below its lowest value, does not touch the forecasts of
the fourth column. They are positive, and still far too low.

**Which rule is the best?** The criterion was written before the comparison: **the rule that gives the daily
reference its lowest loss against the true variance**, which only an invented market shows. The number of gains
that the study would find was never the criterion. A good rule must make the reference as strong as it can
be, because a weak reference is easier to beat.

- "Mean, below 5%" replaces a forecast under 5% of the mean of the window by this mean.
- "Positive weights" uses the best weights for least squares among those that are zero or more, the constant
  included.
- The last rule adds the mean to positive weights, for a forecast under 5% of the window.

First, how many classes does a single forecast decide? The table counts the classes, out of 60, where one forecast
of the daily HAR moves the mean loss of the class by more than 0.010, the smallest real gain that the protocol
simulates:

| Invented world | Degrees of freedom | Lowest value, as in force | Mean | Mean, below 5% | Mean, below 20% | Positive weights | Positive weights, then mean below 5% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Intraday prices help | 6 | 53 of 60 | 2 of 60 | 0 of 60 | 0 of 60 | 0 of 60 | 0 of 60 |
| Intraday prices help | 4 | 60 of 60 | 2 of 60 | 0 of 60 | 0 of 60 | 0 of 60 | 0 of 60 |
| Only daily returns matter | 6 | 59 of 60 | 4 of 60 | 0 of 60 | 0 of 60 | 0 of 60 | 0 of 60 |
| Only daily returns matter | 4 | 60 of 60 | 7 of 60 | 0 of 60 | 0 of 60 | 0 of 60 | 0 of 60 |
| Level that changes every 500 days | 6 | 58 of 60 | 4 of 60 | 0 of 60 | 0 of 60 | 0 of 60 | 0 of 60 |
| Level that changes every 500 days | 4 | 60 of 60 | 9 of 60 | 0 of 60 | 0 of 60 | 1 of 60 | 0 of 60 |
| Level that moves slowly | 6 | 58 of 60 | 1 of 60 | 0 of 60 | 0 of 60 | 0 of 60 | 0 of 60 |
| Level that moves slowly | 4 | 60 of 60 | 6 of 60 | 0 of 60 | 0 of 60 | 0 of 60 | 0 of 60 |
| **All, out of 480** |  | 468 | 35 | 0 | 0 | 1 | 0 |

Then the mean QLIKE loss of the daily HAR against the true variance, one session ahead. The lowest one is in bold:

| Invented world | Degrees of freedom | Lowest value, as in force | Mean | Mean, below 5% | Mean, below 20% | Positive weights | Positive weights, then mean below 5% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Intraday prices help | 6 | 99,975,396 | 0.2126 | 0.2108 | 0.2105 | **0.2065** | **0.2065** |
| Intraday prices help | 4 | 428,241,366 | 0.2425 | 0.2400 | 0.2388 | **0.2321** | **0.2321** |
| Only daily returns matter | 6 | 1,085,527,301 | 0.0328 | 0.0295 | 0.0291 | **0.0234** | **0.0234** |
| Only daily returns matter | 4 | 3,210,062,753 | 0.0672 | 0.0581 | 0.0571 | **0.0466** | **0.0466** |
| Level that changes every 500 days | 6 | 617,724,302 | 0.0631 | 0.0597 | 0.0605 | **0.0526** | 0.0527 |
| Level that changes every 500 days | 4 | 5,235,185,255 | 0.1039 | 0.0966 | 0.0955 | 0.0910 | **0.0833** |
| Level that moves slowly | 6 | 133,465,044 | 0.1471 | 0.1459 | 0.1451 | **0.1401** | **0.1401** |
| Level that moves slowly | 4 | 662,485,160 | 0.2362 | 0.1720 | 0.1700 | **0.1617** | **0.1617** |

- Positive weights have a lower loss than the four rules before them in 31 of the 32 comparisons: 8 lines, the
  daily and the intraday HAR, 1 and 21 sessions ahead. The exception is 0.1235 against 0.1233, for the daily HAR
  at 21 sessions.
- Against the first proposal, the mean of the window, the loss of the daily HAR falls by 3% to 32% at 1 session,
  and moves by about 1% at most at 21 sessions. The loss of the intraday HAR falls by 0% to 4%. So the rule does
  not favour the intraday model.
- A threshold alone has a setting, and no value suits every model: 20% helps the daily HAR and hurts the intraday
  one, whose loss is then up to 24% above the one with positive weights.
- **Positive weights are not perfect.** Out of 38 million forecasts, 37 are still below 5% of the true variance,
  in 15 classes. Most come from windows where the whole weight goes to yesterday, which can be quiet in the middle
  of an agitated month. One of them decides one class out of 480. The last rule removes it, and changes almost
  nothing else.

**What the study would answer.** Share of the classes where the main test and the control test agree, at 5%,
against the daily HAR alone: intraday model better, worse, and answers whose sign is wrong for this class. The
third number compares each answer with the true losses of the same class.

| Invented world | Degrees of freedom | Lowest value, as in force | Mean | Mean, below 5% | Mean, below 20% | Positive weights | Positive weights, then mean below 5% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Intraday prices help | 6 | 10%, 0%, 0% | 95%, 0%, 0% | 100%, 0%, 0% | 100%, 0%, 0% | 100%, 0%, 0% | 100%, 0%, 0% |
| Intraday prices help | 4 | 0%, 0%, 0% | 80%, 0%, 0% | 93%, 0%, 0% | 93%, 0%, 0% | 92%, 0%, 0% | 92%, 0%, 0% |
| Only daily returns matter | 6 | 5%, 2%, 0% | 0%, 50%, 0% | 0%, 65%, 0% | 0%, 83%, 0% | 0%, 98%, 0% | 0%, 98%, 0% |
| Only daily returns matter | 4 | 18%, 0%, 0% | 0%, 13%, 0% | 0%, 22%, 0% | 0%, 40%, 0% | 0%, 68%, 0% | 0%, 68%, 0% |
| Level that changes every 500 days | 6 | 3%, 2%, 0% | 5%, 8%, 0% | 13%, 8%, 0% | 5%, 12%, 0% | 5%, 20%, 0% | 5%, 20%, 0% |
| Level that changes every 500 days | 4 | 7%, 0%, 0% | 3%, 2%, 0% | 3%, 8%, 2% | 0%, 17%, 0% | 0%, 23%, 0% | 0%, 23%, 0% |
| Level that moves slowly | 6 | 3%, 0%, 0% | 98%, 0%, 0% | 100%, 0%, 0% | 100%, 0%, 0% | 100%, 0%, 0% | 100%, 0%, 0% |
| Level that moves slowly | 4 | 5%, 0%, 0% | 63%, 0%, 0% | 87%, 0%, 0% | 87%, 0%, 0% | 88%, 0%, 0% | 88%, 0%, 0% |

- With the rule in force, a real gain is almost never seen, and a false one appears in up to 18% of the classes
  where only daily returns matter.
- With positive weights, the study sees the gains of the first and the last world, and says "worse" more often
  than with any other rule of the table where the intraday model is truly worse.

## 2. Errors that all models share

**What happens.** Two models can be wrong in the same direction for months. `LASTING` reads the ratio of their
forecasts, and a shared error is not in it. If one model is also always a little lower, it wins while both
are too high, then loses while both are too low. The sample holds few such periods, so chance decides.

**The comparison that was tried.** The forecasts of the intraday model are multiplied by one number for each
asset, so that the logarithm of their ratio to the reference is 0 on average. The main test then runs again. A
gain that only comes from a constant distance disappears. The comparison has no setting, and treats a gain and
a loss alike.

**With known forecasters.** They beat GARCH(1,1) and are exactly as good as the daily HAR, so every gain is
false. 300 markets for each line, the whole procedure of the study with its nine cells:

| Intraday forecast, exactly as good as the daily HAR | Correlation between assets | False gain in any of the nine cells | Also at the same level |
| --- | --- | --- | --- |
| 10% lower, shared error of 0.30 that halves in 277 days | 0.0 | 26.0% (21.1% to 31.4%) | 2.3% (0.9% to 4.7%) |
| 10% lower, shared error of 0.30 that halves in 277 days | 0.5 | 29.0% (23.9% to 34.5%) | 1.0% (0.2% to 2.9%) |
| 10% lower, shared error of 0.30 that halves in 277 days | 0.9 | 24.7% (19.9% to 29.9%) | 1.3% (0.4% to 3.4%) |
| 10% lower, shared error of 0.15 that halves in 277 days | 0.5 | 17.0% (12.9% to 21.7%) | 0.7% (0.1% to 2.4%) |
| 5% lower, shared error of 0.15 that halves in 277 days | 0.5 | 7.3% (4.7% to 10.9%) | 2.7% (1.2% to 5.2%) |
| 10% lower, shared error of 0.30 that halves in 69 days | 0.5 | 6.3% (3.9% to 9.7%) | 1.0% (0.2% to 2.9%) |
| 10% lower, shared error of 0.30 that halves in 23 days | 0.5 | 2.7% (1.2% to 5.2%) | 0.3% (0.0% to 1.8%) |
| The same level, shared error of 0.30 that halves in 277 days | 0.5 | 1.0% (0.2% to 2.9%) | 0.7% (0.1% to 2.4%) |
| Beats GARCH, ties with the daily HAR | 0.5 | 0.7% (0.1% to 2.4%) | 0.7% (0.1% to 2.4%) |
| Hard: ties with the daily HAR, 10% too low | 0.5 | 3.0% (1.4% to 5.6%) | 3.0% (1.4% to 5.6%) |

**What a real gain loses.** Correlation of 0.5 between assets:

| Situation | Real gain found in any cell | Also at the same level | Mean share of the cells, before and after |
| --- | --- | --- | --- |
| Real gain of 0.010 | 8.7% (5.7% to 12.4%) | 8.7% (5.7% to 12.4%) | 1.5%, 1.5% |
| Real gain of 0.025 | 100.0% (98.8% to 100.0%) | 100.0% (98.8% to 100.0%) | 68.1%, 67.7% |
| Real gain of 0.025, 7 and 277 days | 90.3% (86.4% to 93.4%) | 89.0% (84.9% to 92.3%) | 43.9%, 41.0% |

**With models that are really estimated.** The markets above are built on purpose. Here the models are estimated
as in the study, with positive weights, on invented prices. First, how large are the errors one session ahead?

| Invented world | Mean distance between the two forecasts | Shared error, standard deviation of its logarithm | Part of it that is still there after 99 sessions |
| --- | --- | --- | --- |
| Only daily returns matter | +1.0% | 0.21 | 0.08 |
| Level that changes every 500 days | +1.8% | 0.26 | 0.11 |
| Level that changes every 1,000 days | +1.9% | 0.32 | 0.20 |
| Level that moves slowly | -1.3% | 0.47 | 0.17 |
| Level that moves very slowly | -1.4% | 0.43 | 0.14 |

The shared errors are there, and they last. But the two forecasts stay within 2% of each other on average, far
from the 10% of the first table. The models are estimated again every 21 sessions, on the same 1,000 days.

Then the false gains. On each market the better of the two models was made worse, until both have the same
expected loss: always lower, always higher, nearer the mean, or noisier. The amount was set on 2,400 other stocks.
All four ways were tried in the two worlds whose level changes, and only the noise in the three others. 300
markets for each line:

| Invented world, and how the better model was made worse | Mean gap | Tests of one cell alone: better, worse | Cells refused by `LASTING` | False gain in any of the nine cells | Also at the same level |
| --- | --- | --- | --- | --- | --- |
| Only daily returns matter, noisier | -0.0006 | 1.6%, 4.1% | 0% | 2.3% (0.9% to 4.7%) | 2.3% (0.9% to 4.7%) |
| Level that changes every 500 days, lower | +0.0013 | 2.8%, 24.8% | 6% | 0.7% (0.1% to 2.4%) | 0.7% (0.1% to 2.4%) |
| Level that changes every 500 days, higher | +0.0005 | 1.6%, 15.0% | 3% | 1.3% (0.4% to 3.4%) | 1.3% (0.4% to 3.4%) |
| Level that changes every 500 days, nearer the mean | -0.0000 | 3.0%, 22.3% | 0% | 6.0% (3.6% to 9.3%) | 6.0% (3.6% to 9.3%) |
| Level that changes every 500 days, noisier | +0.0005 | 2.9%, 23.9% | 1% | 2.3% (0.9% to 4.7%) | 2.3% (0.9% to 4.7%) |
| Level that changes every 1,000 days, lower | -0.0004 | 3.5%, 24.4% | 4% | 3.0% (1.4% to 5.6%) | 2.7% (1.2% to 5.2%) |
| Level that changes every 1,000 days, higher | -0.0003 | 3.0%, 22.9% | 3% | 3.0% (1.4% to 5.6%) | 3.0% (1.4% to 5.6%) |
| Level that changes every 1,000 days, nearer the mean | -0.0001 | 3.7%, 26.9% | 2% | 5.7% (3.3% to 8.9%) | 5.7% (3.3% to 8.9%) |
| Level that changes every 1,000 days, noisier | -0.0005 | 3.3%, 27.2% | 2% | 3.7% (1.8% to 6.5%) | 3.7% (1.8% to 6.5%) |
| Level that moves slowly, noisier | +0.0030 | 1.0%, 13.5% | 0% | 0.7% (0.1% to 2.4%) | 0.7% (0.1% to 2.4%) |
| Level that moves very slowly, noisier | +0.0026 | 2.3%, 18.5% | 0% | 3.7% (1.8% to 6.5%) | 2.7% (1.2% to 5.2%) |

- **The 29.0% does not appear here.** The false gains go from 0.7% to 6.0%, close to the 6.4% that the protocol
  gives for the worst of its 60 situations.
- The comparison at the same level changes almost nothing here: it removes 3 markets of 300 at most. It protects
  against a situation that these models did not reach.
- One cell alone would often be wrong: the two tests find a gap in 6% to 31% of the cells, mostly against the
  intraday model. Its loss is equal in the long run, but not in most samples. The second reference and the
  correction for nine cells keep the gains low. A small real gain can stay hidden.
- The ties are not perfect: in the last two lines, the intraday model is 0.003 worse on average, so their
  false gains are a little too low.

## 3. The whole study with both changes

The study was rehearsed again on the 50 invented assets of [intraday_rehearsal.md](intraday_rehearsal.md),
with the branch of the proposal at commit `6e011ea` and the library of `main` (`7de4a52d...`). The 21 checks pass
in both worlds. Against the rehearsal of the protocol in force, on the same archives:

| Invented world | Conclusions that change, out of nine | False or missed gains |
| --- | --- | --- |
| Intraday prices help | One. Equities, one session ahead: "not established" becomes "improves, robust". The gap with the daily HAR is -0.103 instead of -9,664 | A real gain that was hidden is now found |
| Only daily returns matter | Three. Equities at 1 session: "not established" becomes "fragile, depends on the suspect days". Equities and commodity futures at 21 sessions: the reverse | No gain before, no gain after |

The comparison at the same level refuses none of these eighteen answers. This is one draw of each world, so it
shows that the changes work from the archives to the report, not how often they are right.

## 4. What was checked in a second way

- The fast HAR of the script gives the forecasts of `HARModel` in the library, with a rolling window, to a
  relative 1e-6 at 1, 5 and 21 sessions. A test checks it.
- The positive weights are those of `scipy.optimize.nnls` on 200 regressions. On the branch of the proposal,
  the model of the study is also compared with `scipy.optimize.lsq_linear`.
- No forecast reads a later session: a test changes the future and finds the same forecasts, with each rule.
- The comparison at the same level is written twice, here and in the study of the proposal. Both give the same
  number, and a constant factor on the forecasts changes neither.
- These checks were made by the same author, a Claude instance. Nobody else has checked them.

## 5. Decisions

| Decision | Why |
| --- | --- |
| The criterion for the rule on tiny forecasts is the true loss of the reference, written before the comparison | The number of gains would favour the rule that weakens the reference |
| Positive weights, and not the mean of the window or a threshold | Lowest loss in 31 comparisons out of 32, and no setting |
| Positive weights alone, without the mean below 5% | The addition needs a setting, for one class out of 480. The study already repeats each comparison without each asset in turn, which shows a gain that one stock decides |
| The same rule for every HAR, intraday or daily | A rule for one side only would favour it |
| `HARModel` does not change in the library | Its published results depend on it. The rule belongs to the study |
| `LASTING` stays at 0.3 | No threshold on a ratio can see an error that both models share |
| The comparison at the same level is proposed although the estimated models hardly need it | It has no setting, it can only refuse an answer, and it costs 0.4 points of power for a gain of 0.025, 2.9 when half of the errors last. Nobody knows yet how far apart the forecasts are on real prices |
| 300 markets for each line, not 500 | Enough to tell 29% from 1%. Every rate has its 95% interval |
| The frozen protocol, its settings and its code did not change | Only its owner can change it, in a new version |

A first comparison, on 1,200 other invented stocks, tried fourteen rules: the first five of these tables and nine
others, with other thresholds or another value in their place. Positive weights were the best overall. That
comparison is not in the repository.

## 6. Hypotheses, not proved

- **Real forecasts are as close to each other as the invented ones.** Nothing here proves it. The run on VOLARE
  would show the mean distance, and the comparison at the same level does not depend on it.
- **Real extreme days look like a Student t with 4 to 6 degrees of freedom.** Section 7 of the protocol gives the
  sources. With more extreme days, tiny forecasts would be more frequent.
- **The five invented worlds cover the ways in which a level moves.** They are the ones that were tried, no more.

## 7. Proposal

The branch
[intraday-protocol-proposal](https://github.com/aminecogno69/VolatilityLab/tree/intraday-protocol-proposal) holds
both changes, each one in its own commit, with their tests and a new text of the protocol. It says "Proposal, not
frozen". Its owner can accept both, the first one alone, or none.

If a change is accepted, three things must be done before the new version is frozen: run the 60 situations of
section 7 again, because their tables come from the three former criteria, rehearse the whole study once with the
released library, and write the new SHA-256. The former versions stay, each with its own.
