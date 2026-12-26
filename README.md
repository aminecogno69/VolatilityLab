# VolatilityLab

[![CI](https://github.com/aminecogno69/VolatilityLab/actions/workflows/ci.yml/badge.svg)](https://github.com/aminecogno69/VolatilityLab/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/volatilitylab)](https://pypi.org/project/volatilitylab/)

Open-source Python framework for reproducible volatility research.

VolatilityLab imports daily and intraday prices, tracks when each value became available, forecasts
volatility and compares the models out of sample. It is alpha software: the API can change, and the
results have not been independently validated.

- **Models:** historical volatility, EWMA, GARCH, GJR-GARCH, EGARCH, APARCH,
  [HAR](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/models.md#har) on a realized
  variance or a daily range, [boosted
  trees](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/models.md#boosted-trees) that
  correct another model, [volatility
  regimes](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/regimes.md) and
  [breaks](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/breaks.md).
- **Comparison:** forecasts made only with the past, QLIKE and MSE scores, a model confidence set, and
  [three tests](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/accuracy-tests.md) that say
  when the data cannot answer.
- **Dashboard:** [one HTML
  page](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/dashboard.md) that holds a whole
  study and opens without a server.

## Benchmarks

[![Gap of three models with GARCH(1,1) on six assets, with 95% intervals. The gaps below zero whose interval
excludes zero are all on stocks.](https://raw.githubusercontent.com/aminecogno69/VolatilityLab/main/docs/assets/garch-benchmark.png)](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/garch-benchmark.md)

The [GARCH benchmark](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/garch-benchmark.md)
compares six models on six assets, with open data and forecasts made from 1994 to 2025. One session
ahead, GJR-GARCH beats GARCH(1,1) in 7 of 8 comparisons on stocks with QLIKE, and in 3 of 8 with MSE. These
counts use a level of 5% for each comparison. After a correction for the 180 QLIKE comparisons of the
benchmark, 3 of the 7 remain. On the euro and the yen, no model does. This is not a trading performance. The
page gives the protocol, the limits and the command that runs it again.

The [bitcoin benchmark](https://github.com/aminecogno69/VolatilityLab/blob/main/benchmarks/bitcoin/README.md)
adds models that read 5-minute prices, and machine learning. Its results have their own licence, CC
BY-SA 4.0.

## Install

VolatilityLab needs Python 3.12 or later.

```bash
pip install volatilitylab
```

Add an extra for more: `"volatilitylab[ml]"` for the boosted trees, `"volatilitylab[yahoo]"` to download
data from Yahoo Finance.

## Quick start

The package includes a synthetic sample. It is a simulated GARCH process, not a real asset.

```python
from volatilitylab.market_data import load_sample
from volatilitylab.volatility import EWMA, EGARCHModel, GARCHModel, HistoricalVolatility

data = load_sample()
print(data.quality)

for model in (HistoricalVolatility(window=21), EWMA(decay=0.94), GARCHModel(), EGARCHModel()):
    forecast = model.fit(data.returns).forecast(horizon=5)
    print(f"{forecast.model:26} {forecast.annualized_vol():.1%}")
```

This prints the annualised volatility each model expects over the next five sessions:

```text
2516 rows, no issue found
HistoricalVolatility(21)   23.6%
EWMA(0.94)                 21.6%
GARCH(1,1)                 20.4%
EGARCH(1,1,1)              19.3%
```

Ask what was known at a past date, then pin the exact data an experiment used:

```python
import tempfile

import pandas as pd

from volatilitylab.market_data import SnapshotStore

past = data.as_of(pd.Timestamp("2020-06-30 23:00", tz="UTC"))
print(past.bars.index.max())

with tempfile.TemporaryDirectory() as folder:
    store = SnapshotStore(folder)
    snapshot_id = store.save(data)
    same_data = store.load(snapshot_id)
```

To use real prices, import `MarketData` or `IntradayData` from `volatilitylab`:

- `MarketData.from_csv("prices.csv", calendar="XNYS")` needs the columns `date`, `open`, `high`, `low`
  and `close`, with prices as traded.
- `MarketData.from_yahoo("SPY", start="2015-01-01", calendar="XNYS")` needs the Yahoo extra.
- `IntradayData.from_csv("bars.csv", calendar="XNYS", stamped="start")` needs the same columns, one row
  per bar.

## Compare models

`walk_forward` asks every model for forecasts at the same dates, with only the returns known at each
date, and `evaluate` compares them with what happened:

```python
from volatilitylab.forecasting import walk_forward
from volatilitylab.volatility import GJRGARCHModel

models = [HistoricalVolatility(), EWMA(), GARCHModel(), GJRGARCHModel()]
result = walk_forward(models, data.returns, refit_every=63).evaluate()
print(result)
print(result.compare("GARCH(1,1)", "EWMA(0.94)"))
print(result.confidence_set())
```

```text
1515 forecasts from 2018-12-21 to 2024-12-30, horizon 1
Proxy: squared return
Estimation: every 63 periods, on all past returns, at least 1000
Volatility errors: annualised with 252 periods

                           qlike       mse mae_volatility rmse_volatility
GARCH(1,1)               -8.3778 1.915e-08         0.0793          0.0967
GJR-GARCH(1,1,1)         -8.3775 1.917e-08         0.0793          0.0967
EWMA(0.94)               -8.3665 1.924e-08         0.0782          0.0959
HistoricalVolatility(21) -8.3480 1.979e-08         0.0782          0.0970
GARCH(1,1) against EWMA(0.94): QLIKE difference -0.01129, t = -1.82, p = 0.074, 1515 forecasts
With 8 degrees: p = 0.027. From blocks of 116 periods: p = 0.049
Statistical inference is not reliable: only 2 of 3 tests find a gap at 5%.
90% confidence set, QLIKE, 1515 forecasts: GARCH(1,1), GJR-GARCH(1,1,1), EWMA(0.94)
```

Lower is better. `qlike` and `mse` rank models, while a noisy proxy distorts the errors on volatility.
The model that generated the sample comes first, as it should, but `compare` does not call its gap with
EWMA reliable, because its three tests do not agree. The confidence set keeps every model that could be
the best one.
[Evaluating forecasts](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/comparison.md) explains
the protocol, the scores and the tests, and how to run the GARCH benchmark on open data.

## See a study in one page

```python
from volatilitylab.dashboard import write_dashboard
from volatilitylab.forecasting import range_variance
from volatilitylab.regimes import RegimeModel
from volatilitylab.volatility import HARModel

models = [GARCHModel(), HARModel(range_variance(data)), RegimeModel()]
write_dashboard(
    "study.html",
    title="Three models on the synthetic sample",
    source="The sample of VolatilityLab, which is a simulated GARCH process.",
    limits=["This is not a real asset."],
    forecasts=walk_forward(models, data.returns, refit_every=63),
    regimes=RegimeModel(),
)
```

[![The top of a page: title, limits, scores of four models, then their forecasts next to the measured
volatility.](https://raw.githubusercontent.com/aminecogno69/VolatilityLab/main/docs/assets/dashboard.png)](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/dashboard.md)

The picture is the page that `python -m volatilitylab.dashboard demo.html` writes, on an invented market.

## What it guards against

- **Look-ahead bias.** Each bar has an availability time, and `as_of` hides everything later. A
  later split never changes an earlier return. Between two estimations, `walk_forward` makes two of the
  forecasts again without the later returns, and refuses the model if they change.
- **Wrong timestamp units.** Microseconds read as milliseconds land in the year 56971 without any
  error in pandas 3. VolatilityLab refuses dates outside a plausible range.
- **Silent assumptions.** Assumed values are recorded in `data.provenance`. Suspicious data is
  reported in `data.quality`, never corrected.
- **Hidden randomness.** EGARCH and APARCH forecasts beyond one step are simulated, and record their
  seed.
- **Lucky rankings.** The report of a comparison names its proxy, its dates and its settings. `compare`
  says whether a gap could be luck, or that the data cannot tell. It can still be wrong:
  [the documentation](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/accuracy-tests.md)
  says how often, on invented markets.

## Limits

- A better forecast is not a profit. There is no backtest yet, so no result here includes costs.
- Free sources rarely include delisted assets, so a study on a basket of stocks has survivorship
  bias.
- Availability times are assumed, one hour after the close by default, unless a bar was revised.
- Yahoo Finance data is for personal use, and
  [its terms](https://legal.yahoo.com/xw/en/yahoo/terms/otos/index.html) restrict automated downloads
  and derivative works. No market data is distributed with this project.
- Nothing here is investment advice.

## Roadmap

- **0.4.0** adds a backtester, which will ask for the costs of every trade.
- **0.5.0** adds a research agent. The engines will still compute every number.

The [plan](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/architecture.md#plan) goes
further.

## Citation

To cite VolatilityLab in a paper, use "Cite this repository" on GitHub, or
[CITATION.cff](https://github.com/aminecogno69/VolatilityLab/blob/main/CITATION.cff). Please name the
version, because the forecasts can change from one version to the next.

## Contributing

See [CONTRIBUTING.md](https://github.com/aminecogno69/VolatilityLab/blob/main/CONTRIBUTING.md) for the
setup and the checks to run. The code is under the
[Apache License 2.0](https://github.com/aminecogno69/VolatilityLab/blob/main/LICENSE).
