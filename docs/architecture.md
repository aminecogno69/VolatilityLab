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
3. **0.3:** intraday data and HAR, one machine learning model, volatility regimes and breaks, stricter
   tests between models, and a dashboard that is a single HTML file.
4. **0.4:** a vectorized backtester, which asks for the costs of every trade.
5. **0.5:** experiment manager and research agent. The engines still compute every number.
6. **0.6:** options and risk.
7. **1.0:** event-driven backtester, portfolio and paper trading.

Version 0.3 stays about the evaluation of forecasts, so that the backtester starts from forecasts that
have been checked. Its dashboard is a file rather than a web application: it opens without a server,
needs no other package, and can be archived with a study.
