# VolatilityLab

[![CI](https://github.com/aminecogno69/VolatilityLab/actions/workflows/ci.yml/badge.svg)](https://github.com/aminecogno69/VolatilityLab/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/volatilitylab)](https://pypi.org/project/volatilitylab/)

Open-source Python framework for reproducible volatility research.

VolatilityLab imports daily market data, tracks when each value became available, forecasts volatility
with six models (historical, EWMA, GARCH, GJR-GARCH, EGARCH and APARCH) and compares them out of
sample. It is alpha software: the API can change, and the results have not been independently
validated.

## Benchmarks

[![Gap of three models with GARCH(1,1) on six assets, with 95% intervals. The only clear gains are on
stocks.](https://raw.githubusercontent.com/aminecogno69/VolatilityLab/main/docs/assets/garch-benchmark.png)](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/garch-benchmark.md)

The [GARCH benchmark](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/garch-benchmark.md)
compares six models on six assets, with open data and forecasts made from 1994 to 2025. One session
ahead, GJR-GARCH beats GARCH(1,1) in 7 of 8 comparisons on stocks. On the euro and the yen, no model
does. This is not a trading performance. The page gives the protocol, the limits and the command that
runs it again.

The [bitcoin benchmark](https://github.com/aminecogno69/VolatilityLab/blob/main/benchmarks/bitcoin/README.md)
adds models that read 5-minute prices, and machine learning.

## Install

VolatilityLab needs Python 3.12 or later.

```bash
pip install volatilitylab
```

Install `"volatilitylab[yahoo]"` instead to download data from Yahoo Finance.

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

To use real prices, import `MarketData` from `volatilitylab`:

- `MarketData.from_csv("prices.csv", calendar="XNYS")` needs the columns `date`, `open`, `high`, `low`
  and `close`, with prices as traded.
- `MarketData.from_yahoo("SPY", start="2015-01-01", calendar="XNYS")` needs the Yahoo extra.

## Compare models

`walk_forward` asks every model for forecasts at the same dates, with only the returns known at each
date, and `evaluate` compares them with what happened:

```python
from volatilitylab.forecasting import walk_forward
from volatilitylab.volatility import GJRGARCHModel

models = [HistoricalVolatility(), EWMA(), GARCHModel(), GJRGARCHModel()]
result = walk_forward(models, data.returns, refit_every=63).evaluate()
print(result)
print(result.diebold_mariano("GARCH(1,1)", "EWMA(0.94)"))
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
90% confidence set, QLIKE, 1515 forecasts: GARCH(1,1), GJR-GARCH(1,1,1), EWMA(0.94)
```

Lower is better. `qlike` and `mse` rank models, while a noisy proxy distorts the errors on volatility.
The model that generated the sample comes first, as it should, but its gap with EWMA could still be
luck. The confidence set keeps every model that could be the best one.
[Comparing models](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/comparison.md) explains
the protocol, the scores and the tests, and how to run the GARCH benchmark on open data.

## What it guards against

- **Look-ahead bias.** Each bar has an availability time, and `as_of` hides everything later. A
  later split never changes an earlier return. `walk_forward` refuses a model whose forecast changes
  when later returns are added.
- **Wrong timestamp units.** Microseconds read as milliseconds land in the year 56971 without any
  error in pandas 3. VolatilityLab refuses dates outside a plausible range.
- **Silent assumptions.** Assumed values are recorded in `data.provenance`. Suspicious data is
  reported in `data.quality`, never corrected.
- **Hidden randomness.** EGARCH and APARCH forecasts beyond one step are simulated, and record their
  seed.
- **Lucky rankings.** Every comparison names its proxy, its dates and its settings, and tests show
  whether a gap could be luck.

## Limits

- The released version only has daily bars. The next one, 0.3, also reads
  [intraday prices](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/data.md#intraday-prices)
  from your own files. It adds the HAR model,
  [a machine learning model](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/models.md#boosted-trees)
  that corrects the others,
  [volatility regimes](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/regimes.md) and
  [a page](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/dashboard.md) that shows a whole
  study in a browser. To try it early, run
  `pip install "volatilitylab[ml] @ git+https://github.com/aminecogno69/VolatilityLab"`.
- A better forecast is not a profit. There is no backtest yet, so no result here includes costs.
- Free sources rarely include delisted assets, so a study on a basket of stocks has survivorship
  bias.
- Availability times are assumed, one hour after the close by default, unless a bar was revised.
- Yahoo Finance data is for personal use, and
  [its terms](https://legal.yahoo.com/xw/en/yahoo/terms/otos/index.html) restrict automated downloads
  and derivative works. No market data is distributed with this project.
- Nothing here is investment advice.

## Roadmap

- **0.3.0** is about forecasts: intraday prices, HAR, machine learning, volatility regimes and breaks,
  stricter tests between models, and a dashboard in a single HTML file.
- **0.4.0** adds a backtester, which will ask for the costs of every trade.
- **0.5.0** adds a research agent. The engines will still compute every number.

The [plan](https://github.com/aminecogno69/VolatilityLab/blob/main/docs/architecture.md#plan) goes
further.

## Contributing

See [CONTRIBUTING.md](https://github.com/aminecogno69/VolatilityLab/blob/main/CONTRIBUTING.md) for the
setup and the checks to run. The code is under the
[Apache License 2.0](https://github.com/aminecogno69/VolatilityLab/blob/main/LICENSE).
