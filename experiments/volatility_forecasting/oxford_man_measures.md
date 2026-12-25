# What each measure of the Oxford-Man library can and cannot say

This page prepares a study that does not exist yet. It rests on the public description of the library
(Heber, Lunde, Shephard and Sheppard, 2009, *Oxford-Man Institute's realized library*) and on the papers
cited below. No value here comes from a file of the library.

## Status of each statement

| Kind | Here |
| --- | --- |
| Tested on invented archives | What the reader accepts and refuses, what each check finds |
| Taken from published papers | The definitions and the known weaknesses of the measures |
| To check on the files | Which indices are present, the period of each, how many days are missing, filled or zero, whether a `_ss` column differs from the one without it |

The library announces 31 indices. This page does not assume that all of them are present or usable.

## Limits that all the measures share

- **The session only.** The measures cover the hours between the open and the close. The night is absent,
  so a daily value is lower than the variance from one close to the next. It must be compared with the
  return from the open to the close, never with the return between two closes.
- **An index is not a traded price.** It is computed from the last trade of each member. At the open, some
  members have not traded yet, so the first values are partly those of the day before. This makes
  neighbouring returns look alike and moves a part of the night into the session.
- **Markets differ.** Hours, lunch breaks, number of members and frequency of publication change between
  exchanges, and in time on the same exchange. Levels must not be compared between indices. Only the gap
  between two models on the same index and date can be.
- **Units.** Expected: variance of one session, squared decimal logarithmic returns, not annualized. 0.0001 is
  a volatility of 1% a session. `unit_issues` checks it against the prices, year by year.
- **Dates.** Version 0.3 writes midnight with the offset of London. The date is the session of the exchange:
  the reader keeps the first ten characters and never converts them to UTC.
- **No quarticity.** Without it, neither the standard error of a daily value nor a HARQ model can be computed.
- **Revisions.** No history of the published values is public. A value may have been corrected after the
  day that it describes, and a study of the past cannot see it.

## Each measure

| Column | Reads | Good for | Limits |
| --- | --- | --- | --- |
| `rv5` | Squared 5-minute returns | Simple, and hard to beat as a target ([Liu, Patton and Sheppard, 2015](https://doi.org/10.1016/j.jeconom.2015.02.008)) | Includes jumps. One wrong price enters twice. Depends on where the 5-minute grid starts |
| `rv10` | Squared 10-minute returns | Less sensitive to stale prices | Twice fewer returns, so more random |
| `rv5_ss`, `rv10_ss` | Mean over grids that start at different times | Less random than one grid | A wrong price reaches it more often, but weighs less. Same bias from stale prices. If its values equal those of `rv5`, it is no second opinion |
| `bv`, `bv_ss` | Products of neighbouring absolute returns ([Barndorff-Nielsen and Shephard, 2004](https://doi.org/10.1093/jjfinec/nbh001)) | Leaves out rare jumps | Two large returns in a row are not left out, so a wrong price that comes back is not either. Zero returns pull it down |
| `medrv` | Median of three neighbouring absolute returns ([Andersen, Dobrev and Schaumburg, 2012](https://doi.org/10.1016/j.jeconom.2012.01.011)) | Resists one jump, and some zero returns | Pulled down when many returns are zero |
| `rsv`, `rsv_ss` | Squares of the negative 5-minute returns ([Barndorff-Nielsen, Kinnebrock and Shephard, 2010](https://doi.org/10.1093/acprof:oso/9780199549498.003.0007)) | Falls and rises apart | About half of `rv5`: it is not a target for a total variance |
| `rk_parzen`, `rk_th2`, `rk_twoscale` | Autocovariances of fine returns, with weights ([Barndorff-Nielsen et al., 2008](https://doi.org/10.3982/ECTA6495); [Zhang, Mykland and Aït-Sahalia, 2005](https://doi.org/10.1198/016214505000000169)) | Corrects market noise and a part of the stale prices | Depends on a bandwidth that the file does not give. The noise of an index is not the one of a stock, for which they were designed. Some estimators of this family can be negative |
| `open_to_close`, `open_price`, `close_price` | First and last value of the index | Return on the same hours as the measures | The open can be stale, see above |
| `nobs` | Number of observations | A fall shows a short or damaged session | Its level depends on the exchange and the period, not on quality alone |
| `open_time`, `close_time` | Hours of the first and the last value | Short sessions | Their time zone and format must be confirmed on the files. No check reads them for now |

## The versions are not one series

| Version | Layout | Differences to expect |
| --- | --- | --- |
| 0.1 | One row per date, `SPX_rv` | Few measures, short period. Its return is not used as the return of the session |
| 0.2 | One row per date, `SPX2.rv`, two rows of titles | Other names, other cleaning, other values for the same days |
| 0.3 | One row per index and session, `Symbol` | Names of the table above |

The reader gives the same names to the three layouts, so that they can be compared, not joined. `compare`
always answers `other version` for two versions. A series that starts in one and ends in the other would
show a break of level that no market made.

## What the checks see, and what they miss

| Check | Sees | Misses |
| --- | --- | --- |
| SHA-256 | A file that differs from the listed one. The bytes that are checked are the bytes that are read | Whether the listed file is the original one |
| `compare` | Copies that are identical, rounded, revised, or one day apart | An error that every copy holds |
| `unit_issues` | Percent, volatility, annualized values, a year in another unit. The factors in question are 15.9 (the root of 252) or more | A factor below 3. Near 1% a session, a volatility in percent and its square look the same, and the answer names both |
| `calendar_gaps` | Sessions missing, unexpected, on a weekend, and long holes, with the calendar of each exchange | Errors of the calendar itself, above all in old years. `.NSEI` uses the calendar of Bombay and `.STOXX50E` the one of Frankfurt: their gaps are only hints |
| `filled` | Days copied, or on a straight line between their neighbours, in level or in logarithm | Splines, a Kalman filter, the median of the last days, a line that was then rounded, and a single day copied for some measures only |
| `values_to_know` | Zero, negative and missing values, and `rsv` above `rv5` | Values that are wrong but possible |
| `repeated_measures` | Two columns that hold the same numbers | |

Nothing is changed, filled or deleted. `interpolated` reads the next session, so it may exclude a day from a
study by a rule that is fixed in advance, but it must never enter a forecast.

## Rights

The terms of the library could not be read again on its site when this page was written, so its rights are
uncertain. The note that comes with an older copy (version 0.1, in the
[archive of the Journal of Applied Econometrics](http://qed.econ.queensu.ca/jae/datasets/shephard001/readme.ss.txt))
says that the data "may not be posted elsewhere on the web". So no file, value or daily result of the library
enters this repository, PyPI, the tests or the documentation, and the scripts refuse to work inside a Git
repository.

## Use

```bash
uv run experiments/volatility_forecasting/oxford_man_check.py synthetic ~/oxford-man-invented
uv run experiments/volatility_forecasting/oxford_man_check.py check ~/oxford-man-invented \
    --output ~/oxford-man-report
```

The first command writes seven invented copies with known faults, and their `SHA256SUMS`. The second one
reads any folder with such a list. No model is run.
