# Architecture

VolatilityLab is one Python package made of layers. A module only imports the layers below it, and the
CI enforces this rule.

| Layer | Modules | Status |
| --- | --- | --- |
| Interfaces | `dashboard` | version 0.3 |
| Interfaces | API | planned |
| Research | `ai_research`, `experiments` | planned |
| Trading | `strategies`, `backtesting` | planned |
| Risk | `portfolio`, `risk` | planned |
| Forecasting | `forecasting` | version 0.2 |
| Engines | `market_data`, `volatility` | version 0.1 |
| Engines | `regimes` | version 0.3 |
| Engines | `options` | planned |
| Core | `core` | version 0.1 |

The engines do not import each other. They exchange pandas objects and the contracts defined in
`core`: `VolatilityModel`, `FittedVolatilityModel` and `VarianceForecast`.

## Plan

1. **0.1:** data, historical volatility, EWMA, GARCH, EGARCH.
2. **0.2:** GJR-GARCH, APARCH, out-of-sample comparison and a first benchmark.
3. **0.3:** intraday data and HAR, one machine learning model, regimes, a vectorized backtester and a
   small dashboard.
4. **0.4:** experiment manager and research assistant.
5. **0.5:** options and risk.
6. **1.0:** event-driven backtester, portfolio and paper trading.
