# Do conclusions about volatility forecasts hold across stock markets?

**Draft of 2026-12-25. Not frozen, not approved, and nothing has been run.** It proposes a design to discuss.
Its settings are proposals, and section 10 lists the decisions that are still open. It is separate from the
[study on VOLARE](https://github.com/aminecogno69/VolatilityLab/tree/intraday-study): no data, result or
threshold of one study decides anything in the other, and their results are never put in one test.

## 1. Question

A conclusion found on the S&P 500 is often repeated as a fact about markets. The question is whether it
holds elsewhere:

> On stock indices, does a model that reads a realized variance forecast the variance of the session better
> than models that only read daily prices, and is the answer the same in the American, European, Asian and
> emerging markets?

This is a study of generalization. It does not ask which market is the most volatile, whether a
volatility can be traded, or why two markets differ.

## 2. Data

Source: the Oxford-Man realized library, version 0.3, one file with its SHA-256. No version is joined to
another one. The library announces 31 indices. **The study does not assume that they are all available or
usable**: the rules of section 3 decide, before any model runs, and the report counts what they remove.

[oxford_man_measures.md](oxford_man_measures.md) gives the limits of each measure.

## 3. Which indices enter

**Groups, fixed before any result.** One index per country is primary. Several indices of one country hold the
same companies, and counting them as separate markets would count the same evidence twice.

| Group | Primary | Second index of a country, robustness only |
| --- | --- | --- |
| America, developed | `.SPX`, `.GSPTSE` | `.DJI`, `.IXIC`, `.RUT` |
| Europe, developed | `.FTSE`, `.FCHI`, `.GDAXI`, `.SSMI`, `.AEX`, `.BFX`, `.IBEX`, `.FTMIB`, `.OMXSPI`, `.OMXC20`, `.OMXHPI`, `.OSEAX`, `.BVLG` | `.SMSI` |
| Asia-Pacific, developed | `.N225`, `.HSI`, `.AORD`, `.STI` | |
| Emerging | `.BVSP`, `.MXX`, `.SSEC`, `.NSEI`, `.KS11`, `.KSE` | `.BSESN` |

`.STOXX50E` covers several countries of the European group, so it is only described.

These limits of the groups are part of any conclusion:

- **America is two countries**, and the United States is one market. Its answer describes `.SPX` and
  `.GSPTSE`. It is also the group where most models were invented, so it is a point of reference, not a
  sample of markets.
- **"Emerging" is a classification that moves.** Korea is emerging for MSCI
  ([June 2026](https://www.businesswire.com/news/home/20260623223577/en/MSCI-Announces-the-Results-of-the-MSCI-2026-Market-Classification-Review))
  and developed for others. Pakistan went to the frontier markets
  [at the end of 2021](https://www.businesswire.com/news/home/20210907005911/en). A second analysis therefore moves
  Korea to Asia-Pacific and leaves Pakistan out. The class of each country must be checked again before the
  protocol is frozen, Portugal included.
- **The indices are those that the library chose.** They are not a random sample of the markets of the world.

**An index enters** if, by the checks of `oxford_man_quality.py`:

1. its unit is a daily variance in decimal in every year;
2. it has at least 2,100 usable sessions: 1,000 to estimate, 1,000 dates to test, and room for the longest
   horizon and the longest lag;
3. at most 2% of the sessions of its calendar are missing, not counting a single hole that is cut away. After a
   hole of more than 60 sessions, only the longest side is kept;
4. at most 1% of its sessions are filled.

These limits are proposals. They must be confirmed on invented data, or by an argument, and never by looking
at which index they remove. **A group needs three primary indices to support a claim about a group.** With
fewer, as in America, its results are described under the names of the indices.

**Days.** A filled or impossible day leaves the inputs and the targets. A day is never left out because it is
large. A `rv5` of zero is kept as a target and replaced by 1e-12 as an input. A second analysis leaves these
days out. No missing day is filled.

## 4. Target, horizons and losses

- **Target:** `rv5`, the variance of the session. The night is not in it, so the returns of every model go from
  the open to the close. Robustness: `rk_parzen` and `bv`, and `rv5_ss` only if it differs from `rv5`.
- **Horizons:** 1, 5 and 21 sessions of the calendar of each market, mean variance over the horizon.
- **Level:** a realized variance does not have the mean of the squared returns. As in the library,
  `evaluate(proxy, rescale=True)` gives it this level with the past only. The target "squared return" needs no
  factor and controls for it.
- **Loss:** QLIKE decides ([Patton, 2011](https://doi.org/10.1016/j.jeconom.2010.03.034)). The squared error is
  shown next to it and decides nothing.

## 5. Models

| Name | Reads | Role |
| --- | --- | --- |
| `HAR(1,5,22) on rv5` ([Corsi, 2009](https://doi.org/10.1093/jjfinec/nbp001)) | Intraday prices | Model under test |
| `HAR(1,5,22) on squared return` | Open and close | Reference: same equation, other input |
| `GARCH(1,1)` | Open and close | Reference: usual daily model |
| `EWMA(0.94)`, `GJR-GARCH(1,1)` | Open and close | Described |

A gain needs both references, because the first one isolates the information and the second one is hard to
beat. The settings are those of VolatilityLab, the same for every market. No HARQ, which needs a quarticity
that the library does not give. Rolling window of 1,000 sessions, estimation every 21 sessions.

**No market reads another one.** The same date does not close at the same time: Tokyo closes before London
opens, and New York closes after both. A model for Tokyo that reads New York on the same date reads the
future. A study of transmission between markets is another study, and must compare the closes in UTC (`closes`).

## 6. Answers

**One series per group.** On each date, the gap between two models is averaged over the primary indices of the
group, if at least half of them have a score. Markets move together, so indices are never counted as
independent evidence. The Diebold-Mariano test and the control tests of
[`compare`](../../docs/accuracy-tests.md) then read this one series.

**Family.** One p-value for each group and horizon, the larger one of both references. Holm at 5% over all of
them.

**Not reliable** has the meaning that it has in the library: fewer than 1,000 dates, forecasts that stay apart
for too long, or tests that disagree. The threshold on the autocorrelation stays at 0.2, the one of the
library, unless simulations with the shape of this data justify another one before the freeze.

| Answer of a group and horizon | Condition |
| --- | --- |
| Not enough data | Fewer than three primary indices, or a model that cannot be estimated |
| Not reliable | One criterion above |
| Gain, or loss | Clear against both references after Holm, same sign |
| Not established | Everything else |

**Does it generalize?** For each horizon:

| Answer | Condition |
| --- | --- |
| Holds in the groups studied | A gain in every group that can be tested, at least three of them, and in each of them when any one of its markets is left out |
| Holds in some | A gain in at least one group, and not in all |
| Contradicted | A gain in one group and a loss in another one |
| Not shown | No gain anywhere, or fewer than three groups that can be tested |

"A gain here, nothing there" is **not** a proof that two groups differ: the second one may only have less data
or more noise. So the study also tests the difference itself: the gap of a group minus the gap of the others, on
the same dates, with its interval. "Groups differ" needs this test, corrected in its own family. Nothing in this
design can prove that groups are equal. The interval says how large a difference stays possible.

**Dates and time zones.** The difference between two groups joins days that share a date and not an hour. This
does not leak the future, because every forecast is already made, but it hides a part of the common moves. A
second calculation uses means by week.

## 7. Checks that decide whether an answer is fragile

1. Without each market in turn. A group that depends on one country is described under the name of this country.
2. The other target measures, and the target "squared return".
3. Two halves of the period, and without 2008-2009 and 2020. One crisis reaches every group at once.
4. With and without the days of zero, filled or doubtful.
5. With the second index of a country in place of the first one.
6. Korea and Pakistan in the other class.

## 8. Known limits

- **It cannot be fully confirmatory.** The library ends in 2022 and has been read by many papers. On 13
  indices, [Kourtis, Markellos and Symeonidis (2016)](https://doi.org/10.1002/fut.21792) already compared implied,
  realized and GARCH forecasts across countries. A result here is a replication with stricter rules.
- **Common shocks.** Groups share their crises, so four groups are fewer than four independent answers.
- **Other quality, other answer.** Stale prices or gaps can be more frequent in one group. A difference
  between groups can then come from the measures. Section 7 only sees a part of it.
- **Indices, not stocks, and the session, not the night.** In some markets, a large part of the news arrives at
  night.
- Local currency only. Nothing is said about the variance that a foreign investor bears.
- No history of revisions, see [oxford_man_measures.md](oxford_man_measures.md).

## 9. Before any run

- [ ] The rights on the data are clear, in writing, or the study stays private.
- [ ] The file is chosen by its SHA-256, and `oxford_man_check.py` has been run on it by its owner.
- [ ] Section 10 is decided, and "what was already seen" is filled in.
- [ ] The estimation of GARCH models is corrected in the library
      ([pull request 33](https://github.com/aminecogno69/VolatilityLab/pull/33)).
- [ ] The false alarms and the power of the **whole** procedure are measured on invented markets: groups of 2, 4, 6
      and 13 indices, correlated between groups, with extreme days, holes and unequal samples.
- [ ] This file becomes a protocol with a version and a SHA-256, and the run asks for it.

## 10. Open decisions

| Decision | Proposal | Why it is open |
| --- | --- | --- |
| Is America a group? | No claim about a group, two named markets | With `.MXX` and `.BVSP`, it would be a group by geography, but mix developed and emerging markets |
| Korea, Pakistan, Portugal | Table of section 3, and a second analysis | Depends on the source and on its date |
| Limits of section 3: 2,100, 2%, 1% | As written | Not tested |
| Threshold of 0.2 | That of the library | The study on VOLARE uses 0.3, for reasons that belong to its own data |
| Third horizon | 21 sessions | Costs power for a question that may only need 1 and 5 |
| Start of the period | First common date of each group | A common date for every group is fairer and shorter |

**What was already seen.** To be written by the owner of the study before the freeze: every file opened, every
figure read and every model tried on this data, whatever the result.
