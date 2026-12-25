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

**Not fixed yet.** The study waits for the last commit of
[pull request 33](https://github.com/aminecogno69/VolatilityLab/pull/33). Its commit and its SHA-256 will be
written here, after a rehearsal with the same files.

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

Two worlds, with the library of pull request 33 as it was at commit `13ace07`, on four cores. This library is
not the final one, so the rehearsal will be run again with it. **All 21 checks pass in both worlds.**

| Class | Sessions ahead | Intraday prices help (15 minutes) | They bring nothing (19 minutes) |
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

In the first world, the whole study was run again with the rule proposed, on the same archives. One conclusion
out of nine changes: equities, one session ahead, go from "not established" to "improves, robust". Their mean
gap with the daily HAR is -0.110. With GARCH(1,1), it goes from -0.090 to -0.092. In the second world, no
forecast decides alone for the equities, and the study was not run again there.

**The frozen protocol was not changed.** A rule is proposed on the branch
[intraday-protocol-proposal](https://github.com/aminecogno69/VolatilityLab/tree/intraday-protocol-proposal): a
step of a HAR model below every value of its window becomes the mean of the window. Its owner decides,
before any run on VOLARE.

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
