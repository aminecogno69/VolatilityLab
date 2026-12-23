# Does Intraday Information Improve Volatility Forecasting Across Asset Classes?

Protocol, written on 2026-12-23. Status: **draft, not frozen**. No model has been run on VOLARE data.

The protocol is frozen when its owner notes the SHA-256 of this file. `intraday_study.py run` asks for
that hash and writes it in the report. After that, a change needs a new version of this file, with the
reason and the results already seen, in section 10.

## 1. Question and claims

For each asset class, and 1, 5 and 21 sessions ahead: does a model that reads intraday prices forecast
the variance of the session better than models that only read its open and its close?

A gain must appear against **two references at once**:

- `HAR(1,5,22) on squared return` has the same equation and the same estimation as the intraday model.
  Only its input differs, so this gap measures the information. Alone it would be too easy to beat.
- `GARCH(1,1)` is a usual daily model, and hard to beat. Alone it would mix the information with the
  form of the model.

The study does not claim that intraday prices are useless when it finds no gain, nor that a gain pays
for the data or for a trade.

## 2. Data

Source: [VOLARE](https://volare.unime.it), described by
[Cipollini et al. (2026)](https://arxiv.org/abs/2602.19732). Only the three archives of realized
variances are used. The archives of covariances are out of scope.

| Class | Assets | Session, in the paper |
| --- | --- | --- |
| Equities | 40 US stocks, since 2015 | 9:30 to 16:05 New York, or 13:00 on short days. Trades, cleaned |
| Exchange rates | 5, since 2009 | About 24 hours. Mid-quotes, not cleaned |
| Commodity futures | CL, NG, GC and C, since 2009 | About 23 hours. Mid-quotes, not cleaned |
| Equity index future | ES, since 2009 | About 23 hours. Mid-quotes, not cleaned |

ES is one asset, so it is described apart and supports no claim about a class.

- **Frozen files.** `SHA256SUMS` lists every archive. A file that is changed, missing or not listed
  stops the study. The bytes that are checked are the bytes that are read.
- **Privacy.** No VOLARE file, value or daily result enters this repository, PyPI or the tests. The
  scripts refuse a folder inside a Git repository. Nothing is published, and no archive goes to an
  external AI service, before a written answer from the VOLARE team.
- **Tests.** They use invented prices, written in the public layout by `intraday_synthetic.py`.

## 3. Quality rules

No day is left out because its move is large. `intraday_quality.py` gives each flag a verdict, from
the row itself and the sessions before it, never from later ones. Two analyses run side by side:

| Nature of the day | Evidence | Main analysis | Second analysis |
| --- | --- | --- | --- |
| Impossible | The row contradicts itself | Left out | Left out |
| Proved error | A person found an independent proof | Three periods, see below | The same |
| Probable quote anomaly | Suspect, and the low is half the price, as a mid-quote with an empty side | **Kept** | Left out |
| Uncertain | Suspect: looks like a wrong price, whatever its size | **Kept** | Left out |
| Market event | Large move that the measures confirm | Kept | Kept |
| Confirmed event | A person found an independent proof | Kept | Kept once the proof is public |
| Variance of zero, possible | No price contradicts it | Kept | Kept |
| Split | The night looks like a split | Kept | Kept |

A suspect day is not proved wrong: a flash crash that comes back within five minutes looks the same.
So the main analysis keeps it. But one such day can decide the answer for a whole class: on invented
prices, one wrong minute at half the price, on one of three currencies, hides a gain that is clear
without it. So the second analysis leaves these days out, by the rules below and nothing else. Both
are always shown, and a conclusion that depends on the choice is called fragile (section 7).

**An error has three periods.** The rules of an evening only use that evening and the past. A proof
often comes later. `--reviews` gives each decision its source and `known_at`, when it became public.
`--corrections` gives the published values of a proved error, with their own `known_at`.

| Period | What a forecast reads for the wrong day | Forecasts already made |
| --- | --- | --- |
| Before the proof is public | What was published then. The second analysis already leaves a suspect day out | |
| Proof public, no correction yet | Nothing: the day leaves the inputs, the estimations and the factor of the target | Never computed again |
| Correction public | The corrected values, everywhere | Never computed again |

A proof that a suspect day was real follows the same rule: the day comes back in the second analysis
from that moment. No proof saves an impossible row. Only a correction can replace it.

From the first forecast of a new period, the models are estimated again on the data as then known, over
the same rolling window, every `REFIT_EVERY` sessions. This uses nothing that was unknown.

**Hour of a forecast.** A stock forecast counts as made at 16:05 in New York on the day of its origin.
The end of a session of currencies and futures is not public, so their forecast counts as made at 00:00
UTC of its date. This is too early, so a proof can only be used too late, never too soon. `known_at`
holds an hour with its offset. If the hour is not known, the proof counts from the next date.

**Horizons keep the original calendar.** The calendar of an asset holds every session that was open,
with those that are missing or left out. A forecast at 5 sessions covers the 5 next sessions of this
calendar, never a sixth one. A forecast has no score when its target covers at least one session that

- has no data;
- is left out once every proof is known, and has no published correction. One bad session `d` removes
  the scores of the origins `d-1` to `d-h`, so 1, 5 or 21 of them;
- or belongs to a hole of more than `7h/5 + 6` calendar days, for closures that no source lists.

A corrected day is scored with its corrected value. No forecast starts from a session without usable
data. In the past that a model reads, the usable sessions follow each other: a mean over 5 sessions
then holds the 5 last usable ones.

**Zero is not always impossible.** A negative variance is. A variance of zero is possible when no
5-minute price changed. It is impossible in two cases, by the definitions of the measures:

- the open and the close differ by more than rounding (`ROUNDING` for each price). The 5-minute returns
  add up to the return of the session, so they cannot all be zero;
- `rv5_ss` is zero and `rv5` is not. `rv5` is one of the five grids that `rv5_ss` averages.

`bv5` can be zero alone, because it multiplies neighbours and a single jump has none. A possible zero is
kept in both analyses. As a target it stays zero, which QLIKE accepts. As an input it becomes 1e-12.

**Every exclusion has a trace.** Before any model runs, `exclusions.csv` gives for each analysis the
asset, the session, what is done, from which session, its nature, the rule with the value measured, or
the source of the person. `unscored.csv` gives each forecast without a score, and why. `flags.csv` keeps the days that
stay in. These files describe single days of the data, so they are private.

**The thresholds are locked.** They are in section 5. The script stops if the code uses another value,
and it never replaces results that exist. The report holds the SHA-256 of this file, of the scripts
and of the decisions. After the first run on VOLARE, a changed threshold is a new study: section 10
says so, and both results are shown.

**Errors:** missing value; price that is not positive; negative variance; impossible zero; open or close outside the low and the high;
`rsp5 + rsn5` different from `rv5`; `pr` more than twice, or less than half, the value that the high
and the low give.

**Wrong price or real event?** A wrong price goes and comes back, so it makes two huge returns of
opposite signs and no net move. A real jump makes one return and stays. A crisis, or a flash crash of
half an hour, makes many.

- `half_price`: the low is half of the open and of the close, within `HALF_PRICE` in logarithm, and the
  session itself moves by less than `NIGHT`. For mid-quotes only: trades have no empty side.
- `reversed_spike`: `rv5` comes from at most `FEW_RETURNS` returns, from the ratio of `rq5` to `rv5²`,
  the positive ones hold a share within `BALANCE` of it, and the squared return of the session is under `RETURNED`
  times `rv5`.
- `grid_disagreement`: `rv5` and `rv5_ss` differ by a factor above `GRIDS`.
- `hidden_spike`: `pr` is above `RANGE` times the larger of `rv5` and `rv5_ss`. The high or the low saw
  a price that no 5-minute grid saw.
- `kernel_spike`: `rk` is above `KERNEL` times the larger of both. No model reads `rk`, so the
  day is kept.
- `copied_prices`: the four prices are those of the session before.
- Events: `jump`, `volatile_day` (`rv5_ss` above `VOLATILE` times its median over the last `PAST` sessions,
  once `FEWEST` are known) and
  `large_night` (a night above `NIGHT` in logarithm that is not a split).

**`rv5_ss` is not assumed to be clean.** It averages five grids, one per minute. A wrong price that
lasts for one minute reaches `rv5` only if it falls on its grid, but it always reaches `rv5_ss`, five
times smaller. `rv5_ss` is therefore touched more often and less strongly than `rv5`. `bv5` does not
solve this: it resists one large return, not two in a row.

**A person can prove an error.** `--reviews` reads decisions on single days, `error` or `event`, each
with an independent source. They are made before any model result.

**Splits.** The return used here goes from the open to the close of the same session, so a split
cannot enter it. Splits only matter to the "whole days" check, which refuses an asset until each
probable split has a confirmed ratio (`--splits`), 1 if it was not a split. The detection knows the
ratio 3 for 2 and whole ratios up to 50, both ways, within `SPLIT_ERROR`. Spin-offs appear as
`large_night`. Dividends are not known, so they stay in the nights.

**Missing sessions.** A session is expected when half of the assets of the archive have it, or when
New York was open for stocks. Missing sessions are listed and never filled.

**Different sessions.** Horizons are counted in sessions of each asset. The realized variance of a
stock covers about 6.5 hours, the one of a currency about 24. Levels are never compared or averaged
between assets, only gaps between two models on the same asset and date.

## 4. Models

| Name | Reads | Role |
| --- | --- | --- |
| `HAR(1,5,22) on rv5_ss` | Intraday prices | Intraday model |
| `GARCH(1,1)` | Open and close | Reference |
| `HAR(1,5,22) on squared return` | Open and close | Reference |
| `EWMA(0.94)`, `GJR-GARCH(1,1)` | Open and close | Described |
| `HAR(1,5,22) on daily range` | High and low (`pr`) | Described: is a free daily range enough? |
| `HAR(1,5,22) on rv5`, `on bv5` | Intraday prices | Robustness of the input |

The parameters of the models are those of VolatilityLab, and no setting is chosen on this data. A
squared return, a range or a realized variance of zero is replaced by 1e-12 when a model reads it.

## 5. Design

| Setting | Value | Meaning |
| --- | --- | --- |
| `TRAIN_SIZE` | 1000 | Sessions in each estimation, rolling window |
| `REFIT_EVERY` | 21 | Sessions between two estimations |
| `HORIZONS` | 1, 5, 21 | Sessions ahead, mean variance over the horizon |
| `SMALLEST_SAMPLE` | 600 | Scored forecasts that an asset needs at the longest horizon |
| `LEVEL` | 0.05 | Level of the tests |
| `SLOWEST` | 63 | Shortest horizon that the test assumes, see section 7 |
| `BLOCK` | 3.0 | Blocks of the control test, see section 7 |
| `FEWEST_DATES` | 1000 | Dates that a class needs for a reliable inference, section 7 |
| `HALF_YEAR` | 126 | Sessions between two forecasts, for the memory of their ratio, section 7 |
| `LASTING` | 0.2 | Highest memory for a reliable inference, section 7 |
| `FEW_RETURNS` | 3.0 | Quality, section 3 |
| `COMPARABLE` | 0.8, 1.25 | Target without a factor, section 8 |
| `NEUTRAL` | 22 | Usual value of a suspect day in the impact table, section 8 |
| `RETURNED` | 0.1 | Quality, section 3 |
| `BALANCE` | 0.4, 0.6 | Quality, section 3 |
| `HALF_PRICE` | 0.1 | Quality, section 3 |
| `PAST` | 250 | Quality, section 3 |
| `FEWEST` | 60 | Quality, section 3 |
| `ROUNDING` | 0.0001 | Quality, section 3 |
| `GRIDS` | 2.5 | Quality, section 3 |
| `RANGE` | 20.0 | Quality, section 3 |
| `KERNEL` | 5.0 | Quality, section 3 |
| `VOLATILE` | 10.0 | Quality, section 3 |
| `NIGHT` | 0.15 | Quality, section 3 |
| `SPLIT_ERROR` | 0.05 | Quality, section 3 |

**Target.** `rv5_ss` in the main analysis. A realized variance does not have the level of the squared
returns that the daily models aim at. So at each date the target is multiplied by the ratio of both
means over the last 1000 sessions known at that date. This favours HAR a little, because it uses
almost the same factor. The target `squared return` needs no factor and controls for it.

**Losses.** QLIKE decides. The squared error is always shown next to it. To compare assets, it is
divided by the squared mean variance of the first 1000 sessions of the asset.

## 6. What protects from bias

**Later information**

- A forecast for session `t+1` reads sessions up to `t`. `walk_forward` checks it at each estimation,
  and a test runs the study with and without the later sessions.
- The factor of the target, the scale of the squared error and the quality flags only read the past. A
  proof found later never changes a forecast (section 3).
- The archives may hold values that were revised later. No vintage is public, so this stays unknown.

**Selection**

- The stocks are 40 large companies of 2026, followed back to 2015. They all survived. So the claim is
  about these stocks, not about US equities of the time. The column `index` is the membership of today
  and is never used.
- Every asset of the three archives is in. An asset leaves only if it has fewer usable sessions than
  the design needs, or if one of the three main models cannot be estimated. The report counts these cases.
- The question, the pair of references, the horizons, the target and the loss were chosen before any
  result. Every comparison is in `results.csv`, including those that find nothing.

**What was already known on 2026-12-23**

- A quality report on the archives, made before this protocol: dates, counts, and a few abnormal days
  with their values. `RANGE`, `KERNEL` and the idea of `half_price` come from it. The other thresholds
  were set on invented prices. Its list of suspicious days was not opened to write this protocol.
- On bitcoin (`benchmarks/bitcoin/README.md`), a HAR model on realized variance beat GARCH(1,1) at
  short horizons in the forecasts since September 2020, not before. The prices of that period start in
  2018, because the first forecast needs 1,000 days. With the squared error, the same
  forecasts show no clear gain. The literature mostly finds gains. So a gain is expected here, and the
  protocol is made to contradict it.

## 7. Tests and answers

**One series per class.** On each date, the gaps of the assets are averaged when at least half of them
have one. Assets move together, and testing them one by one would count the same event many times.
[Qu, Timmermann and Zhu (2024)](https://econpapers.repec.org/RePEc:eee:intfor:v:40:y:2024:i:3:p:918-941)
discuss such tests on panels. The number of assets with a gain is described, not tested.

**Main test.** The Diebold-Mariano test of VolatilityLab (`docs/comparison.md`) on this series, two-sided,
with one change: every horizon counts as at least `SLOWEST` sessions. With `n` dates, the test then
reads the `n / 126` slowest waves. The simulations below explain why.

**Control test.** Subsampling, for QLIKE only
([Frederiksen, Matsui and Pedersen, 2026](https://arxiv.org/abs/2605.16866)). The gaps are first put in
the order of the target days, see below. Then `r`, the sum of the gaps divided by the root of the sum of
their squares, is compared with the same ratio on every block of `BLOCK * sqrt(n)` days. The test
accepts losses without a finite variance.

**What its agreement means.** For each of the two references, the control test answers:

- -1, a gain, if `r` is below the 2.5% quantile of the ratios of the blocks;
- +1, a loss, if `r` is above their 97.5% quantile;
- 0, nothing clear, otherwise.

It agrees when it answers -1 for **both** references. A silence counts as a disagreement. Each test is
two-sided at 5%, without a correction for the nine cells or the two references. None is needed: this
test can only turn a robust gain into a fragile one. It never creates a gain, and the answer "worse"
does not read it. It finds almost nothing with the squared error, so the reports say "not used" there.

**The order of the target days keeps the sum.** Let `K` be the set of scored origins of the class. An
origin `o` covers the set `W(o)` of the `h` sessions that follow it on the original calendar. With the
forecast `f`, the factor `c` known at `o` and the measure `y` of a day, the QLIKE of an asset is

    L(o) = log f(o) + (1/h) * sum over d in W(o) of c(o) * y(d) / f(o)
         = sum over d in W(o) of g(o, d),   g(o, d) = (1/h) * (log f(o) + c(o) * y(d) / f(o)),

because `W(o)` has exactly `h` sessions. The gap between two models is the difference of two such sums,
so it has the same form. An asset `a` enters the class mean of an origin with the weight
`w(o) = 1 / N(o)`, where `N(o)` is the number of assets with a score, or 0 if fewer than half have one.
Give each day the parts that belong to it: `D(d) = sum of w(o) * g_a(o, d)` over the assets `a` and the
origins `o` in `K_a` with `d` in `W_a(o)`. All sums are finite, so their order does not matter:

    sum over d of D(d) = sum over a, o in K_a of w(o) * sum over d in W_a(o) of g_a(o, d)
                       = sum over o of w(o) * sum over a of L_a(o) = sum of the class gaps by origin.

The proof only needs `h` sessions with a measure in each scored window. This holds at both ends, where a
day has fewer origins, and next to a missing or excluded day, since a window that touches one is not in
`K`. The weight must be the one of the origin: a mean of the assets by target day would change the sum.
Tests compare the function with a slow double loop and check the sum to 1e-9 with holes of every size, at
both ends, for assets that start on different dates and lose sessions at random.

**Claim.** For a class and a horizon, the p-value is the larger one of both references, and 1 if they
disagree on the sign. The family has nine p-values, three classes by three horizons, corrected
together with the method of Holm at 5%. A class without enough data counts as 1.

**Two analyses, one conclusion.** The answer below is computed twice, with the suspect days and without
them, each with its own checks and its own family of nine p-values.

The rules are tried in this order, and the first that applies gives the answer:

| Order | Answer of one analysis | Condition |
| --- | --- | --- |
| 1 | Not established | Corrected p of 5% or more, or the two references disagree on the sign. It is not a proof of equality: read the interval |
| 2 | Worse | Loss against both references |
| 3 | Improves, robust | Gain against both, the control test agrees, and every deciding check of section 8 passes |
| 4 | Improves, fragile | Every other gain. The report names what disagrees |

The study then gives one conclusion for each class and horizon, again the first that applies:

| Order | Conclusion | Condition |
| --- | --- | --- |
| 1 | Not enough data | At least one analysis has no answer |
| 2 | Not established | Not established in both analyses |
| 3 | Fragile, depends on the suspect days | One analysis finds a gain, a loss or nothing, and the other one something else. Or a gap of one analysis is outside the 95% interval of the other one, for one reference |
| 4 | Worse | Worse in both |
| 5 | Improves, fragile | A gain in both, fragile in at least one |
| 6 | Improves, robust | A robust gain in both |

After rules 1 to 3, both analyses share the same direction and close gaps, so exactly one of the last
three applies. A test tries every pair of answers. Only the conclusions 5 and 6 are gains.

A robust conclusion needs both analyses, so running two of them cannot create more false gains than
running one. The price is that one wrong price kept in the data is often enough to hide a real gain. This
is wanted: an honest doubt is better than a gain that depends on the cleaning.

@@SIM@@

## 8. Checks

Each check repeats the comparison with one change, in both analyses. All were chosen before any result.

**These checks decide.** They pass when both gaps keep the sign of a gain. The squared error is noisier:
it only fails when it is clearly worse (p below 5%). A check without data fails. One failure turns a
robust gain into a fragile one, and nothing else.

1. Target: `rv5`, `bv5`, squared return. `bv5` leaves out jumps, so it asks a slightly different
   question.
2. Input of the intraday model: `rv5`, `bv5`.
3. Whole days, for stocks only and in the main analysis: returns from close to close, squared night
   added to each measure. A session leaves this check when the close before it is missing. The night of a
   future can hold a change of contract, whose rule is not public.
4. First and second half of the dates.
5. Dates shared by the classes, because stocks start in 2015 and the others in 2009.
6. Without each asset in turn.
7. Squared error.

**These diagnostics do not decide.** The report shows them, and names those that disagree with a gain, but
they change no conclusion.

8. **Growing window.** The three main models are estimated on the whole past instead of the last 1000
   sessions, and the factor of the target reads the same past.
9. **Target not rescaled.** `rv5_ss` as it is, without the factor of section 5. The forecasts have the
   level of the squared returns from the open to the close, and `rv5_ss` measures the same hours, so both
   scales can be compared when their ratio is near 1. An asset enters only if this ratio, over its first
   1000 sessions, is within `COMPARABLE`. This is known before its first forecast.
10. **Same forecasts in both analyses.** The gaps of both analyses, only on the origins and horizons of the
    same calendar that both score. What still differs comes from the inputs, the estimations and the
    factor, not from the list of the days.

They do not decide because each answers another question: another way to estimate, a target known to be
biased, and the source of a difference that the conclusion already punishes.

**Where the suspect days act.** A wrong price does not only touch a score. It enters the next forecasts,
the estimations of the next 1000 sessions, and the factor of the target. `impact.csv` gives each suspect
day a usual value of `rv5_ss`, the median of the `NEUTRAL` usable sessions before it, in one of these
places at a time, then in all of them. The change of the gap shows the effect of the place, next to the
share of the forecasts that read a suspect day there. Effects do not add up. The opens and the closes
stay as they are, so the references do not move. This describes, it decides nothing.

On invented prices (`synthetic FOLDER --seed 1`), one wrong minute on one of three currencies moves the
gap with `GARCH(1,1)` at one session by 0.029 through the estimations and 0.028 through the inputs, as
much as many real gains. Through the target it moves the gap with the daily HAR by 1.5.

## 9. Limits

**Data**

- The classes differ by their session, their cleaning, their price (trade or mid-quote) and their
  number of assets. A difference between two classes has several possible causes, and no test compares
  the classes with each other.
- Forty stocks and four commodities do not carry the same weight of evidence. The stocks all survived.
- The day boundary of currencies and futures, the roll of futures and later revisions are not public. So
  the hour of their forecasts is a cautious guess.
- A session that half of the assets of an archive lack is not known to be missing. Only the rule on long
  holes covers it.
- The rules on wrong prices were set on invented faults. They can miss others, and call a real event
  suspect.

**Method**

- Leaving out a session removes up to 21 scores at the longest horizon. With many suspect days, the second
  analysis loses much of its sample, and the days that it loses are not random.
- In the past that a model reads, the usable sessions follow each other, so a lag can span a hole.
- After a proof, the models are estimated again at once. A real user could wait for the next estimation.
- The daily models do not see the night in the main analysis. Check 3 gives it to them.
- Only one intraday model decides. HARQ and semivariance models are left for another study.
- The factor of the target favours HAR a little (section 5). Diagnostic 9 removes it.

**Statistics**

- A gain of about 0.010 is often missed (section 7), so "not established" does not mean equal.
- With extreme shocks the single tests are not exact. The whole procedure is what keeps false gains rare.
- The simulations use known forecasters. They do not estimate the models, and only show the situations that
  were tried.
- Each analysis has its own correction for nine cells. The other models and targets of `results.csv` are
  described without a correction, and support no claim.
- Sessions after 2026-11-30 are not in the frozen archives. A later archive can confirm the
  answers on data that nobody had seen when the protocol was written.

## 10. Changes

| Date | Change | Results already seen |
| --- | --- | --- |
| 2026-12-23 | First version. Two choices come from invented data: `SLOWEST` (section 7), and leaving the suspect days out of the main analysis (section 3) | None on VOLARE |
| 2026-12-23 | The control test is subsampling by target day instead of the Bartlett kernel, which shared the weak points of the main test. Chosen on invented data | None on VOLARE |
| 2026-12-23 | Decision of the owner: the main analysis keeps the suspect days, a second one leaves them out, and a conclusion that depends on them is fragile. Added: nature of each day, proofs dated, effect by place, trace of each exclusion, locked thresholds, `half_price` | None on VOLARE |
| 2026-12-23 | Requested by the owner after reading: three periods for an error, hour of availability, published corrections, horizons on the original calendar, possible zeros, proof that the sum is kept (class weights now follow the origin), exact meaning of the control test, ordered and exclusive conclusions, three diagnostics that do not decide, simulations of the whole procedure, date of the bitcoin benchmark. A deciding check without data now fails | None on VOLARE |
