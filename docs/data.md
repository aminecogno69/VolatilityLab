# Importing data

## Times

Each bar carries four times, in UTC.

| Column | Meaning |
| --- | --- |
| `event_time` | Close of the session, early closes included |
| `published_at` | Publication by the source, empty when unknown |
| `available_at` | First moment a strategy may use the bar |
| `ingested_at` | Moment of the import |

`availability` is `assumed` when `available_at` is the close plus a delay (one hour by default). It
is `observed` for a bar that `revise` takes from a later import, because the first one had another
value for it, or no value at all. Such a bar becomes usable at the later import.

`data.as_of(moment)` returns the dataset as it was known at `moment`. Here, the last close of the first
import is corrected the next morning:

```python
import pandas as pd

from volatilitylab import MarketData

dates = ["2026-03-02", "2026-03-03"]
prices = pd.DataFrame(
    {"date": dates, "open": 99.5, "high": 102.0, "low": 99.0, "close": [100.0, 101.0]}
)
first = MarketData.from_frame(
    prices,
    symbol="INVENTED",
    calendar="XNYS",
    ingested_at=pd.Timestamp("2026-03-03 23:00", tz="UTC"),
)
second = MarketData.from_frame(
    prices.assign(close=[100.0, 101.5]),
    symbol="INVENTED",
    calendar="XNYS",
    ingested_at=pd.Timestamp("2026-03-04 08:00", tz="UTC"),
)
data = first.revise(second)
print(data.as_of(pd.Timestamp("2026-03-04 07:00", tz="UTC")).bars["close"].iloc[-1])
print(data.as_of(pd.Timestamp("2026-03-04 09:00", tz="UTC")).bars["close"].iloc[-1])
```

```text
101.0
101.5
```

An import made today cannot tell when an old value was last corrected by its source. Point-in-time
accuracy is therefore only complete from your first import onwards.

## Dates

Text dates follow ISO 8601. Numeric dates need `timestamp_unit`, and are refused outside a plausible
range. A time without an offset needs `timezone`.

A date with a time of day goes to the session in which it falls. For the futures of the CME, which open
at 17:00 in Chicago, a bar dated 17:00 on a Sunday is the session of Monday. Outside trading hours, the
date is the one of the day in the timezone of the exchange.

```python
sunday = prices.iloc[:1].assign(date="2026-03-01T17:00:00-06:00")
futures = MarketData.from_frame(sunday, symbol="INVENTED", calendar="CMES")
print(futures.bars[["close", "event_time"]])
```

```text
            close                event_time
session
2026-03-02  100.0 2026-03-02 22:00:00+00:00
```

A crypto day starts and ends at midnight UTC, so a bar dated by a midnight can be the day before or the
day after. The import takes the day after, as if each date were the start of its bar, and says so with a
warning. A date without a time, such as `2026-03-02`, names its day and gives no warning. Pass `stamped="start"` to confirm it, or `stamped="end"` when your source dates each bar by its
end. A day of error would let a forecast see the return that it predicts, once these prices are used with
a variance measured from intraday prices.

Some daily bars do not follow the sessions of their calendar. The days of a currency often start at
17:00 in New York, and those of an exchange in Asia at midnight in Tokyo. On the calendars `24/7` and
`24/5`, such a bar ends in the session after the one where it starts. The import refuses it, because its
close would be known too early. Give the time of its end, with `stamped="end"`: the bar then belongs to
the session in which it ends, and can be used from the end of this session.

## Splits and dividends

Prices are stored as traded. The return of a session is
`log(split * (close + dividend) / previous close)`, with only the actions of that session.
`adjusted_close` is rebuilt from these returns and changes as new actions happen, so it should not be
stored.

A table that contains already adjusted prices gives wrong results if it also lists the splits.

## Intraday prices

`IntradayData`, new in version 0.3, reads bars shorter than a day and cuts them into the sessions of a
calendar. This example invents a file with 400 days of 5-minute prices, whose dates are in seconds:

```python
import numpy as np

from volatilitylab import IntradayData
from volatilitylab.forecasting import realized_variance

rng = np.random.default_rng(1)
dates = pd.date_range("2025-01-01", periods=400 * 288, freq="5min", tz="UTC")
volatility = np.exp(np.repeat(rng.normal(-6.7, 0.4, 400), 288))
close = pd.Series(100 * np.exp(np.cumsum(rng.standard_normal(len(dates)) * volatility)))
table = pd.DataFrame(
    {"date": dates.as_unit("s").asi8, "open": close.shift(fill_value=100), "close": close}
)
table["high"] = table[["open", "close"]].max(axis=1)
table["low"] = table[["open", "close"]].min(axis=1)
table.to_csv("prices.csv", index=False)

data = IntradayData.from_csv("prices.csv", calendar="24/7", stamped="start", timestamp_unit="s")
variance = realized_variance(data, step="5min")
daily = data.daily()
print(data.quality)
print((variance.head(3) ** 0.5).round(4))
```

```text
115200 rows, no issue found
session
2025-01-01    0.0248
2025-01-02    0.0300
2025-01-03    0.0244
Name: realized variance (5 min), dtype: float64
```

`stamped` says whether each date is the `start` or the `end` of its bar. Look for it in the
documentation of your source, because the wrong answer shows each price one bar too early or too late.
The import notices the mistake when the source only has the trading hours of a market that closes at
night. It cannot notice it when the source has prices around the clock.

- All bars must have the same length, which is read from the most common gap between two dates. A
  session whose bars last longer is left out, because their prices would be known too early.
- A bar that spans the open or the close is cut there when the source has nothing else outside the
  trading hours. When it has prices of the night too, such a bar mixes both and is left out.
- Only the sessions that the source covers from the open to the close are kept, because half a session
  would look calm. Inside the file, a hole is reported and nothing is left out, because the import
  cannot tell a missing bar from a time without trades.
- Bars outside the sessions are left out, and the provenance says how many.
- A bar can span the open or the close. The last hourly bar of New York, for example, starts at 15:30
  and trading stops at 16:00. Such a bar is cut there when the source has nothing else in the closed
  period. Otherwise it mixes the prices of two periods and is left out, so use shorter bars.

`data.returns("5min")` gives the log returns over each step. The price at a time is the last one known,
never a later one. The night is left out, because a session starts at the open of its first bar. When
the market did not close before the session, it starts at the last price instead.

`data.daily()` builds one bar per session. It knows no split and no dividend, so use daily data for the
returns of a stock.

## Realized measures

`RealizedMeasures`, new in version 0.3, reads daily variances that someone else measured from intraday
prices. The file has one row per day, with a date and one column per measure. Here, it holds the
variances above:

```python
from volatilitylab import RealizedMeasures
from volatilitylab.volatility import HARModel

variance.rename("rv5").rename_axis("date").to_csv("measures.csv")

measures = RealizedMeasures.from_csv("measures.csv", symbol="INVENTED")
measured = measures.table["rv5"]
returns = daily.returns
fit = HARModel(measured).fit(returns[measured.reindex(returns.index) > 0])
print(f"{fit.forecast(1).annualized_vol(365):.1%}")
```

```text
42.1%
```

- **Instrument.** `symbol` picks one when the file holds several, in a column named `symbol`, `ticker` or
  `asset`.
- **Names.** The columns keep their names, in lower case. If the date has an unusual name, pass
  `columns={"its name": "date"}`.
- **Returns.** Take them from daily prices that know the splits and the dividends, as above. The last
  line keeps the days that have a measure.
- **Unit.** It does not matter to `HARModel`, which scales the measure to the returns. To compare
  forecasts with `evaluate`, the measure must be in squared decimal returns, such as 0.0001 for a day
  that moves by 1%. With `rescale=True`, `evaluate` gives it this unit.

The [VOLARE archive](https://volare.unime.it) publishes such measures for stocks, exchange rates and
futures, and [its paper](https://arxiv.org/abs/2602.19732) explains how they are computed. You need an
account to download its files. VolatilityLab does not include or download any of them.

- We found no licence on its public pages in December 2026. So ask its authors before you publish
  results based on its files, and cite their paper.
- The layout of these files is not public, so the reader has only been tested on invented tables. If it
  refuses yours, [open an issue](https://github.com/aminecogno69/VolatilityLab/issues) with the first
  line of the file, which only holds the names of the columns.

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

After a missing session, the next return covers several sessions. A session whose close is missing or zero
is different: it has no return, and neither has the next one. `adjusted_close` keeps the move between the two
known closes. To keep it in the returns as well, remove the row before the import: the session is then a
missing one.

For intraday data, `missing_session`, `missing_value`, `nonpositive_price`, `inconsistent_bar` and
`negative_volume` mean the same, and a bar without a price is left out. It also has six codes of its
own:

| Code | Meaning |
| --- | --- |
| `incomplete_session` | The source starts or stops during the session. The session is left out. |
| `crossing_bar` | A bar mixes two periods, such as the session and the night. The bar is left out. |
| `longer_bars` | The bars last longer than the others. The session is left out. It takes at least three bars to see it: two can also be two rare trades. |
| `long_gap` | No trade for more than an hour, not counting the lunch break |
| `quiet_edge` | No trade in the first or the last 15 minutes, in a market that closes at night |
| `flat_session` | The price never moved |

## Snapshots

`SnapshotStore.save` writes Parquet files and a manifest, and returns the SHA-256 of the manifest. The
manifest holds the hash of each file, the provenance and the quality report. `load` checks every hash.

Snapshots hold daily data. For intraday data, `data.provenance.source_sha256` identifies the file it
came from.
