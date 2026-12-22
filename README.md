# VolatilityLab

Open-source Python framework for reproducible volatility research.

Version 0.1 imports daily market data, tracks when each value became available, and forecasts
volatility with four models: historical, EWMA, GARCH and EGARCH. It is alpha software: the API can
change, and the results have not been independently validated.

## Install

VolatilityLab needs Python 3.12 or later. It is not on PyPI yet, so install it from GitHub:

```bash
git clone https://github.com/aminecogno69/VolatilityLab.git
cd VolatilityLab
pip install .
```

Add `".[yahoo]"` instead of `.` to download data from Yahoo Finance.

## Quick start

Run this from the repository folder. The sample file is synthetic: it is a simulated GARCH process,
not a real asset.

```python
from volatilitylab import MarketData
from volatilitylab.volatility import EWMA, EGARCHModel, GARCHModel, HistoricalVolatility

data = MarketData.from_csv("datasets/sample/synthetic_daily.csv", calendar="XNYS")
print(data.quality)

fitted = GARCHModel(p=1, q=1).fit(data.returns)
print(fitted.parameters)
print(fitted.forecast(horizon=5))

for model in (HistoricalVolatility(window=21), EWMA(decay=0.94), GARCHModel(), EGARCHModel()):
    forecast = model.fit(data.returns).forecast(horizon=5)
    print(f"{forecast.model:26} {forecast.annualized_vol():.1%}")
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

## What it guards against

- **Look-ahead bias.** Each bar has an availability time, and `as_of` hides everything later. A
  later split never changes an earlier return.
- **Wrong timestamp units.** Microseconds read as milliseconds land in the year 56971 without any
  error in pandas 3. VolatilityLab refuses dates outside a plausible range.
- **Silent assumptions.** Assumed values are recorded in `data.provenance`. Suspicious data is
  reported in `data.quality`, never corrected.
- **Hidden randomness.** EGARCH forecasts beyond one step are simulated, and record their seed.

## Limits

- Daily bars only. Realized volatility and HAR models need intraday data, planned for version 0.2.
- Free sources rarely include delisted assets, so a study on a basket of stocks has survivorship
  bias.
- Availability times are assumed, one hour after the close by default, unless a bar was revised.
- Yahoo Finance data is for personal use. No market data is distributed with this project.
- Nothing here is investment advice.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the setup and the checks to run. The code is under the
[Apache License 2.0](LICENSE).
