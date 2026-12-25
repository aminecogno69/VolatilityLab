# Does Intraday Information Improve Volatility Forecasting Across Asset Classes?

Protocol, version 3, frozen on 2026-12-25 with the agreement of its owner. No model has been run on VOLARE data.
Two rules change since version 2: the weights of every HAR model are never negative (section 4), and a fourth
criterion compares the forecasts at the same level (section 7). Section 10 gives the reasons and the results
before and after. The former versions stay as they were:

| Version | SHA-256 |
| --- | --- |
| [Version 2, 2026-12-25](intraday_protocol_2026-12-25.md) | `9f42c246df2a6f2155863af07eeebeb4f919499b2c75ce073ce23ee7d0944523` |
| [Version 1, 2026-12-24](intraday_protocol_2026-12-24.md) | `2aec457db947eb6778038b75ae17a66311612d05dbfe96d5a27d806f949cb711` |

`intraday_study.py run` asks for the SHA-256 of this file and writes it in the report. From now on, a
change needs a new version of this file, with the reason and the results already seen, in section 10.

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

**When a session can be read.** A forecast with the origin `t` reads the row of session `t` and the
rows before it, for its own asset only. So it is made after the real close of session `t`, whatever its
hour, and it covers the sessions `t+1` to `t+h`, which never open before this close. For currencies the
next session can open at once, so the time to compute a forecast is neglected. No rule gives an hour to
a row, and nothing reads a row before its own origin. A test changes one session: no forecast and no
factor of an earlier origin moves.

**When a proof can be read.** This is another clock, and the only use of an hour. A proof counts for the
origin `t` if it was public before a deadline on the date of `t`:

| Class | Deadline of a proof | Real close of the session |
| --- | --- | --- |
| Equities | 16:05 in New York, when the forecast counts as made | 16:05 in the paper, or 13:00 on short days |
| Currencies, futures | 00:00 UTC, when the date begins | Later on the same date, or after it |

So 00:00 UTC is not the hour of a forecast, and gives no access to the session of that date. It comes
before every close: a session that ends during its date in New York ends at 04:00 UTC or later. In
practice this is 18:20 UTC or later for corn, which closes at 14:20 in New York, and 21:00 UTC or later
for the others, except on short days. A proof may therefore be used too late, never too soon.

This caution is needed because the paper gives the hours of the markets, but not the hour that separates
two days. The rule only assumes that a session is not dated after the day of its close. Tests try closes at
9:15 (a short holiday session), 14:20, 17:00 and midnight in New York, midnight UTC, and dates that name
the opening. `known_at` holds an hour with its offset. Without an hour, the proof counts from the next
date: its day is then over everywhere before the next close.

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
the source of the person. `unscored.csv` gives each forecast without a score, and why. `flags.csv` keeps
the days that stay in. These files describe single days of the data, so they are private.

**The thresholds are locked.** They are in section 5. The script stops if the code uses another value,
and it never replaces results that exist. The report holds the SHA-256 of this file, of the scripts
and of the decisions. After the first run on VOLARE, a changed threshold is a new study: section 10
says so, and both results are shown.

**Errors:** missing value; price that is not positive; negative variance; impossible zero; open or close
outside the low and the high; `rsp5 + rsn5` different from `rv5`; `pr` more than twice, or less than
half, the value that the high and the low give.

**Wrong price or real event?** A wrong price goes and comes back, so it makes two huge returns of
opposite signs and no net move. A real jump makes one return and stays. A crisis, or a flash crash of
half an hour, makes many.

- `half_price`: the low is half of the open and of the close, within `HALF_PRICE` in logarithm, and the
  session itself moves by less than `NIGHT`. For mid-quotes only: trades have no empty side.
- `reversed_spike`: `rv5` comes from at most `FEW_RETURNS` returns, from the ratio of `rq5` to `rv5²`,
  the positive ones hold a share within `BALANCE` of it, and the squared return of the session is under
  `RETURNED` times `rv5`.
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

**The weights of a HAR model are never negative.** The constant and the three weights of every HAR model are the
best ones for least squares among those that are zero or more. The rule is the same for every HAR model, and
it has no setting. A usual regression can give a negative weight. The model then expects a negative or an
almost zero variance after an extreme day, and HARModel takes the lowest value of the window instead. That is a
usual choice for a realized variance, but the lowest squared return is almost zero, and QLIKE divides by the
forecast: one such day then decides the comparison of a whole class. With positive weights, a forecast is a
constant plus a weighted sum of past variances, so it is never negative. It can still be far too low when the
constant is zero and the day before was quiet, but this is rare (section 10). In the library, the weights of the
model stay free: only this study changes them.

**The library was corrected first.** On 2026-12-24, before any run on VOLARE, a defect
was found in its estimation of GARCH models: the search for the highest likelihood can stop on a lower
peak. A reference that is badly estimated is easier to beat. On the invented archives, this touches 21
of the 3,374 estimations of `GARCH(1,1)`. The correction is
[pull request 33](https://github.com/aminecogno69/VolatilityLab/pull/33), made for all users of the library.
With it, as it was on 2026-12-24 (commit `13ace07`), the gaps that decide move by 0.0006 at most. With a
longer search, from seven points, they move by 0.0015 at most. No conclusion changes in either case, but
real prices may be more sensitive, and even the correction does not guarantee the highest peak. The
simulations of section 7 do not estimate the models, so they do not depend on it.

**One exact library.** The study uses VolatilityLab 0.3.0 as published on PyPI on 2026-12-25, which holds this
correction. `run` asks for the SHA-256 of its files, and writes it in the report:
`7de4a52d9e811b2db216b7f1aed7866938fee9e35897551fd092bd8464134600`.
[intraday_rehearsal.md](intraday_rehearsal.md) says how to compute it, and gives the rehearsal on invented
archives with the same files.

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
| `MEMORY_LAG` | 20 | The dates of a class, divided by this, give the lag of `LASTING`, section 7 |
| `LASTING` | 0.3 | Highest autocorrelation of a ratio of forecasts for a reliable inference, section 7 |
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
- On the same bitcoin forecasts, the autocorrelation that `LASTING` limits is 0.13 to 0.22 against the
  daily HAR and 0.16 or less against GARCH(1,1). No loss was read. So 0.3 accepts this series at the
  three horizons, and 0.2 would refuse it one day ahead. When 0.3 was chosen, on 2026-12-23, other values
  were known, from a wrong calculation: 0.26 to 0.29, and 0.14 or less (section 10). With them too, 0.3
  accepts this series. The choice followed a rule on invented markets, written before its calculation
  (section 7).

## 7. Tests and answers

**One series per class.** On each date, the gaps of the assets are averaged when at least half of them
have one. Assets move together, and testing them one by one would count the same event many times.
[Qu, Timmermann and Zhu (2024)](https://econpapers.repec.org/RePEc:eee:intfor:v:40:y:2024:i:3:p:918-941)
discuss such tests on panels. The number of assets with a gain is described, not tested.

**Main test.** The Diebold-Mariano test of VolatilityLab (`docs/comparison.md`) on this series, two-sided,
with one change: every horizon counts as at least `SLOWEST` sessions. With `n` dates, the test then
reads the `n / 126` slowest waves. In the simulations below, when the errors of the models halve in 69
days and the assets are independent, the usual test finds a false gap in 15.1% of the cells, and this
one in 7.2%.

**Control test.** Subsampling, for QLIKE only
([Frederiksen, Matsui and Pedersen, 2026](https://arxiv.org/abs/2605.16866)). The gaps are first put in
the order of the target days, see below. Then `r`, the sum of the gaps divided by the root of the sum of
their squares, is compared with the same ratio on every block of `BLOCK * sqrt(n)` days. The test
accepts losses without a finite variance.

**What its agreement means.** For each of the two references, the control test answers:

- -1, a gain, if `r` is below the 2.5% quantile of the ratios of the blocks;
- +1, a loss, if `r` is above their 97.5% quantile;
- 0, nothing clear, otherwise.

It confirms a gap when it gives the sign of the main test for **both** references. A silence does not
confirm. Each test is two-sided at 5%, without a correction for the nine cells or the two references.
None is needed: this test can only remove a gain or a loss, never create one. It finds almost nothing
with the squared error, so the reports say "not used" there.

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

**When the inference is not reliable.** Four criteria, chosen on invented data. None depends on which
model is better, and one is enough, in one analysis, for one reference:

| Criterion | Rule | Reason |
| --- | --- | --- |
| Too few dates | The series of the class has fewer than `FEWEST_DATES` dates | Both tests need a long sample |
| The forecasts stay apart for too long | The logarithm of the ratio of the two forecasts, minus its mean for each asset, has an autocorrelation above `LASTING` at the lag `n / MEMORY_LAG`: about 98 sessions for stocks and 170 for the other classes. Products and squares are added over all assets. No target is read | The sample then holds few independent gaps, and both tests are wrong together |
| The two tests contradict each other | The main test finds a clear gap against both references after Holm, and the control test does not confirm it | With extreme days, only their agreement protects |
| The gap needs a constant distance between the forecasts | The main test finds a clear gap against both references after Holm. The forecasts of the intraday model are then multiplied by one number for each asset, so that the logarithm of their ratio to the reference is 0 on average over its scored origins. The main test must find a gap in the same direction again, at 5% without Holm | When all models share an error that lasts for months, a model that is always a little lower wins for months, then loses for months. `LASTING` cannot see it, because a shared error is not in the ratio |

The report says which criterion applies. **These criteria can show that an inference is not reliable.
They never prove that it is: a gap describes the period studied.** Such an answer is neither a gain,
nor a loss, nor a sign that the models are equal.

**The performance is the one of the original forecasts.** Every gap, interval and p-value of a conclusion comes
from the forecasts as the models made them. The comparison at the same level is a control, and nobody made its
forecasts: the number of each asset is computed on the whole sample, which no one knew at the time. So its gap
is never quoted as a performance. The report writes both in separate tables, the original gaps first.

The rules are tried in this order, and the first that applies gives the answer:

| Order | Answer of one analysis | Condition |
| --- | --- | --- |
| 1 | Inference not reliable | One of the four criteria |
| 2 | Not established | Corrected p of 5% or more, or the two references disagree on the sign. It is not a proof of equality: read the interval |
| 3 | Worse | Loss against both references |
| 4 | Improves, robust | Gain against both, and every deciding check of section 8 passes |
| 5 | Improves, fragile | Every other gain. The report names what disagrees |

The study then gives one conclusion for each class and horizon, again the first that applies:

| Order | Conclusion | Condition |
| --- | --- | --- |
| 1 | Not enough data | At least one analysis has no answer |
| 2 | Inference not reliable | Not reliable in at least one analysis |
| 3 | Not established | Not established in both analyses |
| 4 | Fragile, depends on the suspect days | One analysis finds a gain, a loss or nothing, and the other one something else. Or a gap of one analysis is outside the 95% interval of the other one, for one reference |
| 5 | Worse | Worse in both |
| 6 | Improves, fragile | A gain in both, fragile in at least one |
| 7 | Improves, robust | A robust gain in both |

After rules 1 to 4, both analyses share the same direction and close gaps, so exactly one of the last
three applies. A test tries every pair of answers. Only the conclusions 6 and 7 are gains.

A robust conclusion needs both analyses, so running two of them cannot create more false gains than
running one. The price is that one wrong price kept in the data is often enough to hide a real gain. This
is wanted: an honest doubt is better than a gain that depends on the cleaning.

**Simulations of the whole procedure.** `intraday_false_alarms.py` invents the three classes, with the
number of assets and dates of the archives, and runs everything above and the checks of section 8 on
them. Only the estimation of the models is skipped. A forecaster is the best possible forecast times the
exponential of an error that lasts, so its quality is known. There are 60 situations and 500 markets for
each. [intraday_simulations.md](intraday_simulations.md) holds every table with its exact 95% intervals.

**A single test is not the procedure.** In each line below, the intraday model is only as good as one
reference. The tests face this reference, for either sign, and their rates are means over the nine cells.
The procedure is wrong when any of the nine cells is a gain. The last two columns are the same markets, with the
three criteria of version 2, then with the four of version 3. Each number is the highest of three correlations
between assets, 0, 0.5 and 0.9, so two numbers of a line can come from different ones.

| Situation | Main test alone | It agrees with the two others | Procedure, three criteria | Procedure, four criteria |
| --- | --- | --- | --- | --- |
| Beats GARCH(1,1), ties with the daily HAR | 5.5% | 2.9% | 1.6% (0.7% to 3.1%) | 1.6% (0.7% to 3.1%) |
| Beats the daily HAR, ties with GARCH(1,1) | 5.2% | 2.8% | 2.0% (1.0% to 3.6%) | 2.0% (1.0% to 3.6%) |
| Errors halve in 139 days | 10.7% | 5.6% | 0.4% (0.0% to 1.4%) | 0.4% (0.0% to 1.4%), 2.4% without `LASTING` |
| Errors halve in 277 days | 18.4% | 11.4% | 0.0% (0.0% to 0.7%) | 0.0% (0.0% to 0.7%), 5.8% without `LASTING` |
| Half of the errors in 7 days, half in 277 | 10.7% | 5.8% | 5.2% (3.4% to 7.5%) | 3.8% (2.3% to 5.9%), 4.0% without `LASTING` |
| Real HAR and GARCH(1,1), level of volatility that changes every 500 days | 43.5% | 39.4% | 1.0% (0.3% to 2.3%) | 1.0% (0.3% to 2.3%), 6.0% without `LASTING` |
| Intraday model always 10% too low | 6.3% | 2.9% | 3.4% (2.0% to 5.4%) | 3.4% (2.0% to 5.4%) |
| The same, with extreme days | 12.7% | 1.4% | 5.4% (3.6% to 7.8%) | 4.2% (2.6% to 6.3%) |
| Always 27% too low, with extreme days | 14.4% | 2.0% | 6.4% (4.4% to 8.9%) | 6.4% (4.4% to 8.9%) |

**The worst scenario still reaches 6.4% of false gains, with a 95% interval from 4.4% to 8.9%.** The intraday
model is then always 27% too low, with extreme days and independent assets. The rate is 4.0% with a
correlation of 0.5 and 2.6% with 0.9. It is the same for every value of `LASTING` from 0.2 to 0.5. The fourth
criterion does not help here. This model follows the variance better than the daily HAR, and its bias takes this
advantage away. At the same level it is truly better, so the control confirms the gap.

The two others are the control test and the usual Diebold-Mariano test. False losses appear in 0.2% of the
markets or fewer, except 6.0% (4.1% to 8.5%) when both references are 27% too low with extreme days. When
the model ties with both references, a false gain appears in at most 0.2% of the markets.

For the line with real models, GARCH(1,1) moves a little towards the usual level of the variance, so that
both models are equally good in the long run, within about 0.002.

A refusal can hide errors, so here is the other count: among the cells that get an answer, about 1% at
most are false gains. When errors halve in 277 days almost no cell gets one, so nothing can be said.

**When the tests are wrong together.** One kind of situation: the same model stays better for months.

- Its errors, or those of the other one, last. The mean over the sample then holds a few independent
  periods, and every test takes them for many.
- The level of the volatility changes. After a change, GARCH(1,1) returns slowly to its old level and HAR
  does not. The rest of the time GARCH(1,1) is better. A sample holds few changes, so its mean can be
  far from the long run, on either side.

Averaging many assets does not help, because they share these periods. Extreme days are different: they
mislead the main test, and the agreement of the tests removes most of its errors, not all. The main test
errs most in samples where no extreme day has come yet. Nothing in such a sample shows it, so a
criterion on extreme days was tried and dropped.

**Are these situations plausible here?**

| Situation | Plausible? | Why |
| --- | --- | --- |
| Usual case of the simulations: shocks with a Student t of 6 degrees of freedom, seen by the realized variance too | Yes | GARCH(1,1) gives 5.1 for the S&P 500 and 7.5 for the FTSE ([Gundersen et al., 2023](https://arxiv.org/abs/2306.15438)). The logarithm of the variance then moves by 0.63 a day, near the 0.6 of [Gatheral, Jaisson and Rosenbaum (2014)](https://arxiv.org/abs/1410.3394) |
| Level that changes, one model better for months | Yes | On bitcoin, the ratio of the forecasts of HAR on realized variance and on squared returns still has an autocorrelation of 0.20 after 126 days |
| Errors that halve in 139 or 277 days | Cannot be excluded | This is why `LASTING` exists |
| Extreme days: 3.2 degrees of freedom | On bitcoin, yes. Probably too many for these classes | Value estimated on the bitcoin benchmark |
| Model 27% too low during the whole sample | Hardly | It is estimated again every 21 sessions |

**Why 0.3.** The rule was written before its calculation. Among 0.2, 0.3, 0.4 and 0.5, take the widest
threshold that keeps the false gains of the procedure at 5% or less in every situation with lasting gaps
tried then. It gave 0.3, with 4.8% in the worst one, against 6.0% for 0.4. The final run, on other
markets, gave 5.2% for the same situation. Together: 50 markets of 1000, so 5.0% (3.7% to 6.5%). The
threshold was therefore at the limit of its rule. All these figures use the three criteria that existed then. With
the fourth one, this situation gives 3.8%. The threshold was not chosen again. No setting of the study was changed
after the final run. Only the two situations with a bias of 10% were added, to compare with the one of 27%.

The library uses 0.2 from version 0.3.0, because it compares two models on one series, without a second
reference or a correction for nine cells. Here 0.2 would give fewer false gains in the situation above.
With three criteria, the highest rates over the three correlations were 5.2% with 0.3 and 1.4% with 0.2, but they
do not come from the same correlation. At the same one, and with the four criteria:

| Correlation | False gain in any cell, 0.3 | 0.2 | Cells above the threshold, 0.3 | 0.2 |
| --- | --- | --- | --- | --- |
| 0 | 3.8% (2.3% to 5.9%) | 1.2% (0.4% to 2.6%) | 15% | 89% |
| 0.5 | 2.0% (1.0% to 3.6%) | 1.2% (0.4% to 2.6%) | 32% | 82% |
| 0.9 | 1.2% (0.4% to 2.6%) | 1.0% (0.3% to 2.3%) | 42% | 76% |

The price of 0.2 is the answers that it refuses. When a real gain of 0.025 comes with such errors, 83% of
the cells are above 0.2 and 33% above 0.3, and the gain is found somewhere in 37% of the markets instead
of 89% (correlation of 0.5).

**Power.** Mean share of the nine cells that end in a gain, on the same markets, with the three criteria of
version 2 and the four of version 3:

| Real gain | Criteria | Correlation 0 | 0.5 | 0.9 | 0.5, wrong prices kept |
| --- | --- | --- | --- | --- | --- |
| 0.010 | Three | 21.5% | 1.6% | 0.2% | 0.0% |
| 0.010 | Four | 21.5% | 1.6% | 0.2% | 0.0%, and 1.1% depends on the suspect days |
| 0.025 | Three | 91.0% | 68.7% | 16.5% | 0.0% |
| 0.025 | Four | 90.9% | 68.3% | 16.4% | 0.0%, and 67.8% depends on the suspect days |
| 0.025, half of the errors halve in 277 days | Three | 75.5% | 44.6% | 10.0% | 0.0% |
| 0.025, half of the errors halve in 277 days | Four | 74.6% | 41.5% | 8.3% | 0.0%, and 40.3% depends on the suspect days |
| 0.050 | Three | 98.8% | 95.9% | 61.0% | 0.0% |
| 0.050 | Four | 98.8% | 95.8% | 60.6% | 0.0%, and 96.1% depends on the suspect days |
| 0.050, with extreme days | Three | 37.6% | 13.0% | 1.9% | 0.0% |
| 0.050, with extreme days | Four | 37.6% | 12.8% | 1.9% | 0.0%, and 12.2% depends on the suspect days |

The fourth criterion costs 0.5 points at most in the usual lines, and 1.0 to 3.1 points when half of the errors
last for months. A gain is then found somewhere in 88.6% of the markets instead of 90.0% with a correlation of
0.5, and in 38.6% instead of 43.4% with 0.9.

The last column adds one wrong minute per stock and five per other asset. The main analysis then sees
nothing, and the second one still does. So a doubt about a few prices is enough to refuse a gain.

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
gap with `GARCH(1,1)` at one session by 0.015 through the estimations and 0.007 through the inputs, as
much as a small real gain. Through the target it moves the gap with the daily HAR by 0.55.

## 9. Limits

**Data**

- The classes differ by their session, their cleaning, their price (trade or mid-quote) and their
  number of assets. A difference between two classes has several possible causes, and no test compares
  the classes with each other.
- Forty stocks and four commodities do not carry the same weight of evidence. The stocks all survived.
- The hour that separates two days of currencies and futures, the roll of futures and later revisions are
  not public. So a proof about them waits for a cautious deadline (section 3).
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
- Two computers can give slightly different gaps, because the estimation of GARCH(1,1) stops at a
  tolerance. On invented prices the difference was 1e-7, and changed no answer.

**Statistics**

- **5% is not guaranteed.** The worst simulated scenario gives a false gain in 6.4% of the markets (4.4% to
  8.9%, section 7), and the fourth criterion does not lower it. The simulations only show the situations that
  were tried.
- **The fourth criterion protects against a constant distance only.** `LASTING` reads the ratio of two
  forecasts, so an error that all models share for months escapes it. When the intraday forecast is also always
  10% below the daily HAR, a false gain appears in up to 29.0% of 300 markets with three criteria, and in 1.0%
  of the same markets with four ([intraday_limits.md](intraday_limits.md)). A distance that moves escapes both
  criteria. In the markets tried for it, the rate was 3.7% (1.8% to 6.5%), the same with three and four criteria
  ([intraday_validation.md](intraday_validation.md)).
- **The fourth criterion has a price.** A gain that only comes from a better mean level is refused, even if it
  is real: in one situation it is found in 87.7% of the markets with three criteria, and in 0.7% with four. The
  study asks whether intraday prices help to follow the variance, not whether they set its mean. The criterion
  also costs 1.0 to 3.1 points of power when half of the errors last for months (section 7).
- **Positive weights do not remove every bad forecast.** One forecast still decides 1 invented class out of 480
  one session ahead, and 0 out of 3,000 in the new markets. Section 8 repeats each comparison without each asset
  in turn.
- **Both changes were chosen and tried by the same author, on invented markets.** The new markets of section 10
  are different, but the author knew the changes when writing them. Nobody else has checked them.
- **A gap describes the period studied.** Two models that are equal in the long run can differ for years
  when the volatility changes its level. The criteria catch many of these cases, not all, and never prove
  that an inference is reliable.
- `LASTING` is at the limit of its rule, and it was chosen on invented markets.
- A gain of about 0.010 is mostly missed when the assets move together, so "not established" does not
  mean equal. With extreme days, even a gain of 0.050 is often missed.
- A few wrong prices kept in the main analysis are enough to hide every gain. The conclusion then says
  that it depends on them, and nothing more.
- The 60 situations do not estimate the models, nor the factor of the target. Their forecasters are known.
  [intraday_validation.md](intraday_validation.md) estimates them on five invented worlds, no more.
- A real gain can stay hidden behind the control test. In the new markets with known forecasters, a gain of
  0.025 is found in 18% to 38% of the cells.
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
| 2026-12-23 | Requested by the owner: a conclusion for an inference that is not reliable, with three criteria (`FEWEST_DATES`, `MEMORY_LAG`, `LASTING`). A gain without the control test is no longer "fragile" but "not reliable", and a loss needs the control test too. The invented markets were corrected: a surprise of the day now moves the realized variance as well as the return. Every simulation was run again, with 60 situations | None on VOLARE. The memory of the bitcoin forecasts, without their losses (section 6) |
| 2026-12-24 | Approved by the owner: `LASTING` at 0.3 here and 0.2 in the library, the design and the decision rules. Last requests before freezing, all in the text: 0.3 and 0.2 compared at the same correlation, worst scenario with its interval, and the two clocks of section 3 told apart. Corrected on the way: a rounding in the power table (21.5%, not 21.4%), and the comparison of the usual test with the main one, now at the same correlation. Added: the wait for the corrected estimation of GARCH models (section 4), and a limit on the last decimals. No rule, setting or calculation changed. New tests check that a session is never read before its own close. Every simulation was run again with the frozen code and gives the same tables | None on VOLARE |
| 2026-12-25 | Second frozen version, asked by the owner. It corrects three figures measured on bitcoin, see below. Also written: the commit on which the effect of the corrected estimation was measured, and the exact library of the study (section 4). No rule, setting, threshold or criterion changed, and `LASTING` stays at 0.3 | None on VOLARE |
| 2026-12-25 | **Version 3**, asked by the owner, who accepted both rules: positive weights for every HAR model (section 4), and a fourth criterion for an inference that is not reliable (section 7). The report keeps the performance of the original forecasts apart from the control at the same level. The exact library is VolatilityLab 0.3.0 as published. The 60 situations were run again with it. A rounding in the power table is corrected (13.0%, not 12.9%). The reasons and the results before and after are below | None on VOLARE |

**The three corrections of version 2.** They are autocorrelations of the logarithm of the ratio of two
forecasts of bitcoin, one of them by the HAR model on realized variance. The dates divided by 20 give a lag
of 112 days.

| Figure | Section | Version 1 | Version 2 | By horizon: 1, 5 and 21 days |
| --- | --- | --- | --- | --- |
| Against the daily HAR, after 112 days | 6 | 0.26 to 0.29 | 0.13 to 0.22 | 0.264, 0.288, 0.290 become 0.216, 0.198, 0.132 |
| Against GARCH(1,1), after 112 days | 6 | 0.14 or less | 0.16 or less | 0.140, 0.055, -0.008 become 0.164, 0.060, 0.082 |
| Against the daily HAR, after 126 days | 7 | 0.25 | 0.20 | One day ahead. The two other horizons give 0.19 and 0.13 |

- **Origin of the error.** The models were estimated on every past day, which is the default of
  `walk_forward`. The study and the bitcoin benchmark use the last 1,000 days. The mistake was in a separate
  calculation on bitcoin, never in the code of the study.
- **Independent check.** `bitcoin_memory.py` starts again from the prices of each minute, without
  VolatilityLab. With the last 1,000 days it gives 0.216, 0.198 and 0.133 against the daily HAR, 0.144, 0.061
  and 0.107 against GARCH(1,1), and 0.202 after 126 days. With every past day, it finds the wrong figures
  again: 0.265, 0.288 and 0.290, then 0.133, 0.047 and -0.013, and 0.251.
- **GARCH(1,1) depends on its estimation.** The values of version 2 come from the library before pull
  request 33. With it, they are 0.140, 0.060 and 0.127. All are 0.16 or less.
- **No effect on a decision.** These figures describe bitcoin, which is not in the study. Nothing reads
  them. The rule that chose 0.3 only used invented markets (section 7).

**The changes of version 3.** The owner of the study accepted both rules on 2026-12-25, after results on invented
markets and before any run on VOLARE:

| | What changes | Kind | Why |
| --- | --- | --- | --- |
| 1 | The weights of every HAR model of the study are never negative (section 4) | Rule | One almost zero forecast could decide a whole class |
| 2 | A fourth criterion: a gap must survive when both forecasts have the same mean level (section 7) | Rule | An error that all models share could create false gains, and no criterion saw it |
| 3 | The report writes the performance of the original forecasts and the control at the same level in separate tables (section 7) | Presentation | The control uses the whole sample, so it is not a performance |
| 4 | The exact library is 0.3.0 as published, and its SHA-256 is in the text (section 4) | Fact | It was not published when version 2 was frozen |
| 5 | The tables of section 7 give the rates with three and with four criteria | Figures | The 60 situations were run again, on the same markets, with the published library |
| 6 | New limits (section 9) | Text | What the new simulations showed |

Nothing else changes: not the data, the targets, the windows, the horizons, the tests, the correction of Holm, the
rules on suspect days, `LASTING` at 0.3 or any other setting. `HARModel` does not change in the library.

**First change, before and after.** In the rehearsal of version 2, one forecast of one stock, out of 77,053 for
39 stocks, moved the mean gap of the equities with the daily HAR from about -0.1 to -9,664, one session ahead.
The model expected a negative variance, and took the lowest value of its window. The rule was then chosen on
invented markets, where the true variance is known. The criterion, written before the comparison, was the lowest
loss of the daily HAR against this variance, and never the number of gains found. Positive weights were the best
of fourteen rules, and they have no setting.

Out of 480 invented classes of 40 stocks, one session ahead, a single forecast moves the mean loss by more than
0.010 in 468 classes with version 2, 35 with the mean of the window as the lowest value, and 1 with positive
weights. Another rule on top would remove this last one, but it adds a setting for one class.
[intraday_limits.md](intraday_limits.md) gives the losses. The table gives the share of 60 classes where the
main test and the control test find the intraday model better, then worse, than the daily HAR:

| Invented world | Degrees of freedom | Version 2 | Version 3 |
| --- | --- | --- | --- |
| Intraday prices help | 6 | 10%, 0% | 100%, 0% |
| Intraday prices help | 4 | 0%, 0% | 92%, 0% |
| Only daily returns matter | 6 | 5%, 2% | 0%, 98% |
| Only daily returns matter | 4 | 18%, 0% | 0%, 68% |
| Level that changes every 500 days | 6 | 3%, 2% | 5%, 20% |
| Level that changes every 500 days | 4 | 7%, 0% | 0%, 23% |
| Level that moves slowly | 6 | 3%, 0% | 100%, 0% |
| Level that moves slowly | 4 | 5%, 0% | 88%, 0% |

**Second change, before and after.** Where every model shares an error that lasts for months, the false gains fall
from 29.0% (23.9% to 34.5%) to 1.0% (0.2% to 2.9%) in the worst case, out of 300 markets. The criterion has no
setting. It can only turn an answer into "not reliable", so it cannot create a gain.
On the 60 situations of section 7, a real gain of 0.025 is found in 68.3% of the cells instead of 68.7% with a
correlation of 0.5, and in 41.5% instead of 44.6% when half of the errors last for months. The worst rate of false
gains stays at 6.4%.

**On new markets.** A rule can look good only on the markets that chose it. So both changes were tried on other
invented markets, with other laws, other movements of the variance and a GARCH(1,1) estimated by maximum
likelihood. The plan and four conditions were pushed before the first result, in commit `a7da55b`.
[intraday_validation.md](intraday_validation.md) gives every table.

| Condition written before the results | Result |
| --- | --- |
| Positive weights give the daily HAR a lower loss against the true variance, one session ahead, in five new worlds | Yes, in the five worlds |
| One forecast decides at most 5% of the classes, in each of eleven lines | 0 of 600 classes in each line, instead of 188 to 450 with version 2 |
| No line is clearly above 5% of false gains with both changes | 3.0% (1.1% to 6.4%) at most with estimated models, 1.0% (0.2% to 2.9%) at most with known forecasters, where version 2 reaches 17.3% (13.2% to 22.1%). When the distance moves, which the plan only described, 3.7% (1.8% to 6.5%) |
| The fourth criterion costs at most 5 points of the cells with a real gain that does not come from the level | 0.7 points at most |

In the four new worlds with a real gain, version 3 finds it in 89.4% to 98.9% of the cells, and version 2 in
56.9% to 86.9%. The difference comes from the positive weights, because a damaged daily HAR hid the gain. No
rule and no setting changed after these results.

**What was corrected on the way.** In the study that led to the fourth criterion, the estimated models of eleven
lines used forecasts that were one session old. No forecast read the future, and the rule does not rest on these
lines. They were run again: [intraday_limits.md](intraday_limits.md) gives the new figures.
