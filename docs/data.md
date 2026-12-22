# Data and time

## Times

Each bar carries four times, in UTC.

| Column | Meaning |
| --- | --- |
| `event_time` | Close of the session, early closes included |
| `published_at` | Publication by the source, empty when unknown |
| `available_at` | First moment a strategy may use the bar |
| `ingested_at` | Moment of the import |

`availability` is `assumed` when `available_at` is the close plus a delay (one hour by default). It
is `observed` for a bar corrected by a later import, which becomes usable at that import.

`data.as_of(moment)` returns the dataset as it was known at `moment`.

An import made today cannot tell when an old value was last corrected by its source. Point-in-time
accuracy is therefore only complete from your first import onwards.

## Dates

Text dates follow ISO 8601. Numeric dates need `timestamp_unit`, and are refused outside a plausible
range. Dates with a time of day are converted to the session of the exchange. A time without an
offset needs `timezone`.

## Splits and dividends

Prices are stored as traded. The return of a session is
`log(split * (close + dividend) / previous close)`, with only the actions of that session.
`adjusted_close` is rebuilt from these returns and changes as new actions happen, so it should not be
stored.

A table that contains already adjusted prices gives wrong results if it also lists the splits.

## Yahoo Finance

Read [the terms of Yahoo](https://legal.yahoo.com/xw/en/yahoo/terms/otos/index.html) before you use or
publish anything based on its data. They restrict automated downloads, derivative works and commercial
use.

`MarketData.from_yahoo` asks for unadjusted prices, but Yahoo still adjusts them for later splits.
Traded prices, dividends and volumes are therefore rebuilt from the splits, and the provenance records
this assumption.

The split of Apple on 31 August 2020 confirms it. A download of December 2026 returned prices divided
by four before that date. For the dividend of August 2020, a
[published yfinance output](https://zoo.cs.yale.edu/classes/cs458/lectures/yfinance.html) shows 0.205
where Apple
[declared 0.82 dollars](https://www.apple.com/newsroom/2020/07/apple-reports-third-quarter-results/).
If the assumption were wrong for the prices of an asset, the `extreme_return` check would flag its split
dates.

## Quality

The import refuses data it cannot interpret: duplicated sessions, invalid numbers, implausible dates.
Everything else is reported in `data.quality` with a warning, and left unchanged.

| Code | Meaning |
| --- | --- |
| `incomplete_bar` | The session was not over at import. The bar is left out. |
| `missing_session` | The market was open but there is no bar |
| `unexpected_session` | There is a bar but the market was closed |
| `missing_value` | A price is missing |
| `nonpositive_price` | A price is zero or negative |
| `inconsistent_bar` | High or low does not contain the other prices |
| `negative_volume` | Volume is negative |
| `extreme_return` | More than 10%, and 12 robust deviations from the median |

After a missing session, the next return covers several sessions.

## Snapshots

`SnapshotStore.save` writes Parquet files and a manifest, and returns the SHA-256 of the manifest. The
manifest holds the hash of each file, the provenance and the quality report. `load` checks every hash.
