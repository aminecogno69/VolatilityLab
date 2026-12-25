# API

Every public name is in one of six modules. What is not listed here can change without notice.

| Module | What it does | Main names |
| --- | --- | --- |
| [`volatilitylab.market_data`](api-market-data.md) | Import, check and store prices | `MarketData`, `IntradayData`, `RealizedMeasures`, `SnapshotStore`, `load_sample` |
| [`volatilitylab.volatility`](api-volatility.md) | Econometric models | `GARCHModel`, `GJRGARCHModel`, `EGARCHModel`, `APARCHModel`, `HARModel`, `EWMA`, `HistoricalVolatility` |
| [`volatilitylab.regimes`](api-regimes.md) | Regimes and breaks | `RegimeModel`, `BreakModel`, `simulate_regimes`, `simulate_breaks` |
| [`volatilitylab.forecasting`](api-forecasting.md) | Out-of-sample forecasts, scores, tests, boosted trees | `walk_forward`, `diebold_mariano`, `subsampling_test`, `model_confidence_set`, `BoostedModel` |
| [`volatilitylab.dashboard`](api-dashboard.md) | A study in one HTML page | `write_dashboard`, `score_table` |
| [`volatilitylab.core`](api-core.md) | Contracts, calendars and errors | `VolatilityModel`, `VarianceForecast`, `TradingCalendar`, `VolatilityLabError` |

`MarketData`, `IntradayData` and `RealizedMeasures` can also be imported from `volatilitylab` itself.

## Conventions

- **Units.** Returns are decimal log returns, and variances are per period, in squared returns. See
  [Core concepts](concepts.md#returns-and-variance).
- **Immutable objects.** No method changes the object that it is called on. It returns a new one.
- **Errors.** Every error raised on purpose is a `VolatilityLabError`: a `DataError` for the data, a `ModelError` for a model,
  a `SnapshotError` for a stored study. The only exception is a missing extra, which raises an `ImportError` with the command
  to install it.
- **Random draws.** What is random takes a `seed` or has a fixed one, so two calls give the same answer.
- **Versions.** Until 1.0, a minor version can change the API. The
  [changelog](https://github.com/aminecogno69/VolatilityLab/blob/main/CHANGELOG.md) lists each change.
- **Types.** The package has type hints, checked with mypy in strict mode.
