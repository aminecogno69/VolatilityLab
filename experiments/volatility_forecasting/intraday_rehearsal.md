# Versions and rehearsal of the intraday study

This page changes, unlike [the protocol](intraday_protocol.md). It holds no rule and no VOLARE value.

## Versions of the protocol

| Date | SHA-256 of `intraday_protocol.md` | State |
| --- | --- | --- |
| **Version 3**, 2026-12-25 | `7ea74bc0d640615f7f9b5dbcde59733340b34682c8735d207fb63dea2fa3966e` | **Frozen, the one to use** |
| Version 2, 2026-12-25 | `9f42c246df2a6f2155863af07eeebeb4f919499b2c75ce073ce23ee7d0944523` | Frozen, replaced: two rules changed, for the reasons of section 10 of version 3. Kept in [intraday_protocol_2026-12-25.md](intraday_protocol_2026-12-25.md) |
| Version 1, 2026-12-24 | `2aec457db947eb6778038b75ae17a66311612d05dbfe96d5a27d806f949cb711` | Frozen, replaced: three wrong figures about bitcoin. Kept in [intraday_protocol_2026-12-24.md](intraday_protocol_2026-12-24.md) |
| 2026-12-25 | `4a2d49c8b3dff785352a7aac8409fcf09ee3aedc0dc79a09d6610b88bc38e65d` | Proposal of version 3, never in force, commit `2ea185c` |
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

**The study uses VolatilityLab 0.3.0, published on PyPI on 2026-12-25** from the tag `v0.3.0`, commit `bc5afc4`.

| Library | SHA-256 of its files | State |
| --- | --- | --- |
| **0.3.0 on PyPI** | `7de4a52d9e811b2db216b7f1aed7866938fee9e35897551fd092bd8464134600` | **The one to use.** Library of the rehearsal below. The same files as `main` since commit `367577d` |
| Pull request 33, last commit `786dbf8` | `bac40a78dcc52b689ac6fbfe5f1b1f2bfb6f89bfe4377d94504699c9914bfe63` | Replaced |
| Pull request 35 at commit `09434f2` | `c373fd93ea349fbe436613204777a2313579a56cf2cef2d27811a72448af32c8` | Replaced. Library of the rehearsal of version 2 |
| Pull request 33 at commit `13ace07` | `d6ef4e3c259b307fca41ab93f71a864a39e75fed22dd071e061d768f00378c2b` | Replaced. Library of the first rehearsals |

- The wheel on PyPI has the SHA-256 `29fb3ee4d907af2dc402ba2cbb856e1e6f76717b71b6bed72f757d8cda502e56`. The
  rehearsal and the simulations of version 3 ran with a wheel built from the same commit before the release. Both
  files are the same, byte for byte.
- `7de4a52d...`, `bac40a78...` and `c373fd93...` give the same results to the byte, on a study of 9 small invented
  assets. Only the line of the report that names the library differs.
- [Pull request 33](https://github.com/aminecogno69/VolatilityLab/pull/33) changed the estimation of `GARCH(1,1)`
  and `GJR-GARCH(1,1)`: they start from several points and keep the highest likelihood. No forecast score is
  read.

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

### Results with version 3 and the published library

Three rehearsals, on four cores: `--world latent`, `--world garch --seed 1` and `--world garch`. **All 21 checks
pass in each of them.** The first two read the same invented files as the rehearsal of version 2, so their
conclusions can be compared. A conclusion that changed is in bold:

| Class | Sessions ahead | Intraday prices help: version 2 | Version 3 | They bring nothing: version 2 | Version 3 |
| --- | --- | --- | --- | --- | --- |
| Equities | 1 | not established | **improves, robust** | not established | **fragile, depends on the suspect days** |
| Equities | 5 | fragile, depends on the suspect days | fragile, depends on the suspect days | inference not reliable | inference not reliable |
| Equities | 21 | improves, robust | improves, robust | fragile, depends on the suspect days | **not established** |
| Exchange rates | 1 | not established | not established | not established | not established |
| Exchange rates | 5 | not established | not established | not established | not established |
| Exchange rates | 21 | not established | not established | not established | not established |
| Commodity futures | 1 | fragile, depends on the suspect days | fragile, depends on the suspect days | not established | not established |
| Commodity futures | 5 | fragile, depends on the suspect days | fragile, depends on the suspect days | fragile, depends on the suspect days | fragile, depends on the suspect days |
| Commodity futures | 21 | fragile, depends on the suspect days | fragile, depends on the suspect days | fragile, depends on the suspect days | **not established** |

- **Where intraday prices help, one conclusion changes.** Equities at 1 session go from "not established" to
  "improves, robust". Their gap with the daily HAR was -9,664 with version 2, because of one forecast, and is
  -0.103 with version 3. The other gaps of this class with the daily HAR move by 0.0005 or less.
- **Where they bring nothing, three conclusions change, and none is a gain** before or after. All three are
  answers of the kind "not established" or "fragile", that a small change of the gaps moves from one to the
  other.
- The third rehearsal uses other invented archives of the world where intraday prices bring nothing. It was not
  run with version 2. It finds no gain: six conclusions are "not established", two are "inference not reliable"
  and one is "fragile, depends on the suspect days".
- The comparison at the same level refuses none of these 27 conclusions. Its effect is measured on many markets,
  in section 7 of the protocol and in the table of shared errors below.
- They took 22, 11 and 12 minutes.
- The faults were chosen to be hard: three of the five currencies have a wrong price. So a real gain is mostly
  hidden, as section 7 of the protocol says.
- The numbers of these archives are invented and say nothing about a market.
- macOS starts the workers of a parallel run in another way than Linux. A study of 9 small assets, run in both
  ways on Linux, writes the same files to the byte. Nothing was run on a Mac.

### Two limits of version 2, and what version 3 does

- **One forecast could decide a whole class.** The rehearsal of version 2 found it. Among the equities of the
  first world, one session ahead, the mean gap with the daily HAR was -9,664 instead of about -0.1, because of
  one forecast of one stock without any fault. A HAR model expected a negative variance after an extreme day,
  and took the lowest value of its window, which is almost zero for a squared return. In version 3, the weights
  of a HAR model are never negative.
- **Errors that all models share could create false gains.** The criterion `LASTING` reads the ratio of two
  forecasts, and a shared error is not in it. If one model is also always a little lower, it wins for months, then
  loses for months. In version 3, a gap must survive when both forecasts have the same mean level.

`intraday_common_errors.py` measures the second limit, on 500 invented markets for each line. The intraday model
beats GARCH(1,1) and is exactly as good as the daily HAR, so every gain is false. The shared error is the
standard deviation of a logarithm:

| Intraday forecast | Shared error | Correlation between assets | False gain in any of the nine cells, version 2 | Version 3 |
| --- | --- | --- | --- | --- |
| 10% lower than the daily HAR | 0.30, halves in 277 days | 0.0 | 24.6% (20.9% to 28.6%) | 3.0% (1.7% to 4.9%) |
| 10% lower | 0.30, halves in 277 days | 0.5 | 27.2% (23.3% to 31.3%) | 1.0% (0.3% to 2.3%) |
| 10% lower | 0.30, halves in 277 days | 0.9 | 23.2% (19.6% to 27.2%) | 1.0% (0.3% to 2.3%) |
| 10% lower | 0.15, halves in 277 days | 0.5 | 17.6% (14.4% to 21.2%) | 1.4% (0.6% to 2.9%) |
| 5% lower | 0.15, halves in 277 days | 0.5 | 6.6% (4.6% to 9.1%) | 2.6% (1.4% to 4.4%) |
| 10% lower | 0.30, halves in 69 days | 0.5 | 6.4% (4.4% to 8.9%) | 1.2% (0.4% to 2.6%) |
| 10% lower | 0.30, halves in 23 days | 0.5 | 2.2% (1.1% to 3.9%) | 0.4% (0.0% to 1.4%) |
| The same level | 0.30, halves in 277 days | 0.5 | 1.2% (0.4% to 2.6%) | 0.8% (0.2% to 2.0%) |

`LASTING` refuses less than 0.5% of the cells in each line. Both conditions are needed: a constant distance
between the two forecasts, and an error that lasts for many months. How often real prices meet them is not
known.

[intraday_limits.md](intraday_limits.md) tells how both rules were chosen, and
[intraday_validation.md](intraday_validation.md) tries them on other invented markets.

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
    --protocol 7ea74bc0d640615f7f9b5dbcde59733340b34682c8735d207fb63dea2fa3966e \
    --library 7de4a52d9e811b2db216b7f1aed7866938fee9e35897551fd092bd8464134600
uv run experiments/volatility_forecasting/intraday_rehearsal.py audit PRIVATE/run
```
