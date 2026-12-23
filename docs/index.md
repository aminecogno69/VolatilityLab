# VolatilityLab

VolatilityLab imports daily and intraday prices, forecasts volatility and compares models out of
sample, with the assumptions of each step kept visible. It is alpha software.

- [Data and time](data.md) explains imports, availability dates, corporate actions and snapshots.
- [Volatility models](models.md) gives the formula and the limits of each model.
- [Volatility regimes](regimes.md) finds calm and volatile periods, and shows when it fails.
- [Volatility breaks](breaks.md) finds the dates when the volatility took a new level.
- [Comparing models](comparison.md) explains the protocol, the scores and the tests.
- [Research dashboard](dashboard.md) puts a study in one HTML page.
- [GARCH benchmark](garch-benchmark.md) compares six models on stocks and currencies.
- [Architecture](architecture.md) describes the layers and the plan.
- [API](api.md) lists every public class.
- [Bitcoin benchmark](https://github.com/aminecogno69/VolatilityLab/blob/main/benchmarks/bitcoin/README.md),
  outside this site, compares GARCH with models that read 5-minute prices and with machine learning.

The [README](https://github.com/aminecogno69/VolatilityLab#quick-start) has a first example. The Python
examples of these pages are complete, need no download, and run on every change of the code.
