# First version of the bitcoin benchmark

The report, the scores and the figure of this folder come from before the review of the benchmark, and
they are kept unchanged for comparison. Please quote [the current version](../README.md) instead.

What the review changed:

- **The 5-minute variance** had one factor for every date, to give it the level of the squared returns.
  That factor also knew the prices that come after a forecast. Now, each forecast has its own factor,
  which only knows the prices before it. The scores that are measured with squared returns do not use
  it: they are the same in both versions.
- **One conclusion of the report:** before September 2020, HAR-RV had a clear gain when the 5-minute
  variance measured what happened, for the next day and over the next 21 days. With the new factor, it
  has none.
- **New tables:** both periods together, lags of 1, 7 and 30 days for HAR, two other tests, and the
  outage of January 2015.

To run this version again, from a clone of the repository:

```bash
git checkout 7324df9
uv run --extra ml experiments/volatility_forecasting/bitcoin_benchmark.py
```

These files have the [licence](../LICENSE.md) and the credits of the current version, CC BY-SA 4.0.
