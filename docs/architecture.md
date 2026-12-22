# Architecture

VolatilityLab is one Python package made of layers. A module only imports the layers below it, and the
CI enforces this rule.

| Layer | Modules | Status |
| --- | --- | --- |
| Interfaces | dashboard, API | planned |
| Research | `ai_research`, `experiments` | planned |
| Trading | `strategies`, `backtesting` | planned |
| Risk | `portfolio`, `risk` | planned |
| Forecasting | `forecasting` | version 0.2 |
| Forecasting | `regimes` | planned |
| Engines | `market_data`, `volatility` | version 0.1 |
| Engines | `options` | planned |
| Core | `core` | version 0.1 |

The engines do not import each other. They exchange pandas objects and the contracts defined in
`core`: `VolatilityModel`, `FittedVolatilityModel` and `VarianceForecast`.

## Plan

1. **0.1:** data, historical volatility, EWMA, GARCH, EGARCH.
2. **0.2:** HAR, more GARCH models, one machine learning model, regimes, out-of-sample comparison, a
   vectorized backtester and a small dashboard.
3. **0.3:** experiment manager and research assistant.
4. **0.4:** options and risk.
5. **1.0:** event-driven backtester, portfolio and paper trading.
