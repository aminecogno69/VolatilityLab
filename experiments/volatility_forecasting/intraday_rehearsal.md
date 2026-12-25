# Versions and rehearsal of the intraday study

This page changes, unlike [the protocol](intraday_protocol.md). It holds no rule and no VOLARE value.

## Versions of the protocol

| Date | SHA-256 of `intraday_protocol.md` | State |
| --- | --- | --- |
| 2026-12-25 | `9f42c246df2a6f2155863af07eeebeb4f919499b2c75ce073ce23ee7d0944523` | **Frozen, the one to use** |
| 2026-12-24 | `2aec457db947eb6778038b75ae17a66311612d05dbfe96d5a27d806f949cb711` | Frozen, replaced: three wrong figures about bitcoin. Kept in [intraday_protocol_2026-12-24.md](intraday_protocol_2026-12-24.md) |
| 2026-12-23 | `bb8e2771e51d5ca5b0093b0ebc32044675e160a24dab2e86cd2784683b7c8ebb` | Draft, commit `8ac0f9c` |
| 2026-12-23 | `0e7c58f0ec69cd1b0d53e6e1e693cae3b9ce0ae9aaa4a1efa527cbbfca94823b` | Draft, commit `6cf9d5e` |
| 2026-12-23 | `be71771e58d7ceb1f18dca9f630135dbcd69d1626b0528f575105dd9b9889579` | Draft, commit `20080b7` |
| 2026-12-23 | `d0ebecbc1c4e8f38ff959ee67a6e9a91d24c9679ecac4292f2144383a6fac3a1` | Draft, commit `7161a35` |
| 2026-12-23 | `e09ff26a39b86bf112365d3a7a1b6925ed9455d50b8b2e716eb3fb91e1003ebc` | Draft, commit `fdb2ff0` |
| 2026-12-23 | `f93a5d34ede89893306badaa8ad7c76639122bf3fef38ad4b242bcaa8ad077a4` | Draft, commit `6d08b3e` |
| 2026-12-23 | `a4023ca10b849d863e698be2e54e3a0ce03422637109b76f8be6b7075c3083cc` | Draft, commit `394fb28` |

`git show COMMIT:experiments/volatility_forecasting/intraday_protocol.md | shasum -a 256` gives each draft
and its SHA-256 again.

## Library

**The study will use VolatilityLab 0.3.0, not released yet.** Its files are on `main`, and this branch holds them:

| Library | SHA-256 of its files | State |
| --- | --- | --- |
| **`main` at commit `367577d`**, with pull requests 32, 33 and 35 | `7de4a52d9e811b2db216b7f1aed7866938fee9e35897551fd092bd8464134600` | **The latest one.** The whole test suite of this branch passes, 1,079 tests |
| Pull request 33, last commit `786dbf8` | `bac40a78dcc52b689ac6fbfe5f1b1f2bfb6f89bfe4377d94504699c9914bfe63` | On `main` |
| Pull request 35 at commit `09434f2` | `c373fd93ea349fbe436613204777a2313579a56cf2cef2d27811a72448af32c8` | Library of the full rehearsal below |
| Pull request 33 at commit `13ace07` | `d6ef4e3c259b307fca41ab93f71a864a39e75fed22dd071e061d768f00378c2b` | Replaced. Library of the first rehearsals |

- The first three give the same results to the byte, on a study of 9 small invented assets. Only the line of
  the report that names the library differs.
- [Pull request 33](https://github.com/aminecogno69/VolatilityLab/pull/33) changes the estimation of `GARCH(1,1)`
  and `GJR-GARCH(1,1)`: they start from several points and keep the highest likelihood. No forecast score is
  read. **No rule, threshold, horizon or reference of the protocol changes**, and section 4 announces this
  correction.
- **Before the run on VOLARE**, the full rehearsal is run once more with the released files, as section 4 of the
  protocol asks.

`run --library` asks for this SHA-256. From the root of the repository, this prints it:

```bash
(cd src/volatilitylab && find . -name '*.py' | sed 's|^\./||' | LC_ALL=C sort | xargs shasum -a 256) | shasum -a 256
```

## Rehearsal

`intraday_rehearsal.py` goes through the whole study on invented archives, with the commands of the real
run:

1. It invents the six archives, with 40 stocks, 5 currencies and 5 futures, from the first session of the
   real ones to 2026-11-30. The list of their SHA-256 has the columns of the real one.
2. `check` reads them. Fourteen faults have a known place: wrong prices, an impossible row, copied prices, a
   day without any move, a split, real shocks. Three assets have holes, and two start late, one of them too
   late for the study.
3. A person decides on some days: a proved error, one with its published correction, a confirmed event and a
   split.
4. Six mistakes must be refused: a changed archive, a missing one, another protocol, another library, a
   private folder inside a Git repository, and a second run on the same results.
5. `run` forecasts, compares and writes the report.
6. An audit reads the tables of the run and finds the nine conclusions again. Its rules come from section 7
   and are written a second time, without the functions of the study.

```bash
uv run experiments/volatility_forecasting/intraday_rehearsal.py rehearse ~/volare-rehearsal
```

### Results of 2026-12-25

Two worlds, with the library of commit `09434f2` (third line of the table above), on four cores. **All 21
checks pass in both worlds.**

| Class | Sessions ahead | Intraday prices help (15 minutes) | They bring nothing (13 minutes) |
| --- | --- | --- | --- |
| Equities | 1 | not established | not established |
| Equities | 5 | fragile, depends on the suspect days | inference not reliable |
| Equities | 21 | improves, robust | fragile, depends on the suspect days |
| Exchange rates | 1 | not established | not established |
| Exchange rates | 5 | not established | not established |
| Exchange rates | 21 | not established | not established |
| Commodity futures | 1 | fragile, depends on the suspect days | not established |
| Commodity futures | 5 | fragile, depends on the suspect days | fragile, depends on the suspect days |
| Commodity futures | 21 | fragile, depends on the suspect days | fragile, depends on the suspect days |

- No gain appears where there is none, and no real gain is called a loss.
- The first rehearsals used commit `13ace07` and the same archives. The nine conclusions are the same in both
  worlds. The mean gaps that decide move by 0.0008 at most.
- The faults were chosen to be hard: three of the five currencies have a wrong price. So a real gain is mostly
  hidden, as section 7 of the protocol says.
- The numbers of these archives are invented and say nothing about a market.
- macOS starts the workers of a parallel run in another way than Linux. A study of 9 small assets, run in both
  ways on Linux, writes the same files to the byte. Nothing was run on a Mac.

### A defect that the rehearsal found

**One session ahead, the comparison with the daily HAR can depend on a single forecast.** Among the equities of
the first world, the mean gap is -9,664 instead of about -0.1. It comes from one forecast of one stock without
any fault.

- **Cause.** A HAR model is a regression, so it can expect a negative variance after an extreme day. HARModel
  then takes the lowest value of its window. For a realized variance, this is a small but possible value. For
  a squared return, it is almost zero, because some sessions close where they opened. QLIKE divides by the
  forecast, so this day weighs millions of times more than the others.
- **How often.** With the invented markets below, prices in cents and extreme days, 83% to 100% of the classes
  of 40 stocks have at least one such forecast.
- **Effect.** The test then sees almost nothing else. The table counts the markets, out of 60, where the main
  test and the control test both find that the intraday model beats the daily HAR.

| Invented classes of 40 stocks, one session ahead | Protocol in force | With the rule proposed |
| --- | --- | --- |
| Real gain, shocks with 6 degrees of freedom | 17% | 97% |
| Real gain, 4 degrees | 0% | 90% |
| No gain, 6 degrees | 8% | 0% |
| No gain, 4 degrees | 10% | 0% |

`intraday_negative_forecasts.py`, on the branch below, prints these numbers. The defect hides real gains, and it
can also create a false one against this reference. The other reference, GARCH(1,1), does not have it, and a
gain needs both. At 5 and 21 sessions, one step among others has little weight.

In the first world, the whole study was run again with the rule proposed, on the same archives, with the
library of commit `13ace07`. One conclusion
out of nine changes: equities, one session ahead, go from "not established" to "improves, robust". Their mean
gap with the daily HAR is -0.110. With GARCH(1,1), it goes from -0.090 to -0.092. In the second world, no
forecast decides alone for the equities, and the study was not run again there.

**The frozen protocol was not changed.** A rule is proposed on the branch
[intraday-protocol-proposal](https://github.com/aminecogno69/VolatilityLab/tree/intraday-protocol-proposal). The
first proposal, measured above, replaced a step of a HAR model below every value of its window by the mean of the
window. [intraday_limits.md](intraday_limits.md) compares it with other rules, against a true variance. It leaves
forecasts that are almost zero, so the branch now proposes weights that cannot be negative. Its owner decides,
before any run on VOLARE.

## A limit measured after the freeze

**A false gain is more likely than section 7 says when all models make the same slow errors.** The criterion
`LASTING` reads the ratio of two forecasts, and an error that both models share is not in this ratio. If one
model is also always a little lower, it wins for months, then loses for months. A review of the library found
this limit in `compare`, so it was measured here on the whole procedure of the study.

In each line, the intraday model beats GARCH(1,1) and is exactly as good as the daily HAR, so every gain is
false. The shared error is the standard deviation of a logarithm. There are 500 invented markets for each
line, and `intraday_common_errors.py` prints them.

| Intraday forecast | Shared error | Correlation between assets | False gain in any of the nine cells |
| --- | --- | --- | --- |
| 10% lower than the daily HAR | 0.30, halves in 277 days | 0 | 24.6% (20.9% to 28.6%) |
| 10% lower | 0.30, halves in 277 days | 0.5 | **27.2% (23.3% to 31.3%)** |
| 10% lower | 0.30, halves in 277 days | 0.9 | 23.2% (19.6% to 27.2%) |
| 10% lower | 0.15, halves in 277 days | 0.5 | 17.6% (14.4% to 21.2%) |
| 5% lower | 0.15, halves in 277 days | 0.5 | 6.6% (4.6% to 9.1%) |
| 10% lower | 0.30, halves in 69 days | 0.5 | 6.4% (4.4% to 8.9%) |
| 10% lower | 0.30, halves in 23 days | 0.5 | 2.2% (1.1% to 3.9%) |
| The same level | 0.30, halves in 277 days | 0.5 | 1.2% (0.4% to 2.6%) |

- `LASTING` refuses less than 0.5% of the cells in each line.
- Both conditions are needed: a constant gap between the two forecasts, and an error that lasts for many
  months. The models of the study are estimated again every 21 sessions, which limits both. How often real
  prices meet them is not known.
- **No rule was changed or added.** Section 9 of the protocol already says that 5% is not guaranteed, that the
  simulations only show what was tried, and that the criteria miss some cases. The 6.4% that it gives is the
  worst of its 60 situations, not a bound. A report on VOLARE must quote this table with it.
- [intraday_limits.md](intraday_limits.md) goes further. With models that are really estimated, false gains stay
  between 0.7% and 6.0%. A comparison of both forecasts at the same level brings the worst line above to about
  1%. It is proposed on the same branch, and it is not in force.

## Commands of the real run

**Not before the written answer of the VOLARE team.** `ARCHIVES` holds the six files and nothing else,
`PRIVATE` is a new folder, and both are outside every Git repository.

```bash
uv run experiments/volatility_forecasting/intraday_study.py check ARCHIVES --checksums fichiers.csv \
    --output PRIVATE/check
```

`PRIVATE/check/flags.csv` lists the doubtful days. The decisions on them, with a source, go in
`reviews.csv`, `corrections.csv` and `splits.csv`, **before** the next command. No decision is needed on a day
that stays doubtful.

```bash
uv run experiments/volatility_forecasting/intraday_study.py run ARCHIVES --checksums fichiers.csv \
    --output PRIVATE/run --reviews reviews.csv --corrections corrections.csv --splits splits.csv \
    --protocol PROTOCOL_SHA256 --library LIBRARY_SHA256
uv run experiments/volatility_forecasting/intraday_rehearsal.py audit PRIVATE/run
```
