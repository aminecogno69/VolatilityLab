# Quickstart

This page goes from daily prices to a comparison of models that you can defend. It takes about ten minutes, and
needs no download: the data is a synthetic sample that comes with the package. It was simulated from a
GARCH(1,1), so **nothing here is a result on a real asset**.

## 1. Load prices

```python
from volatilitylab.market_data import load_sample

data = load_sample()
print(data.quality)
print(data.returns.tail(3).round(4))
```

```text
2516 rows, no issue found
session
2024-12-27   -0.0005
2024-12-30   -0.0002
2024-12-31    0.0228
Name: returns, dtype: float64
```

`data.returns` holds decimal log returns, dividends included: 0.01 is about 1%. `data.quality` lists what looks
wrong in the prices. The import reports it and changes nothing.

With your own file, only this line changes, after `from volatilitylab import MarketData`. The prices must be those that were traded, before any
adjustment for splits or dividends:

```py
data = MarketData.from_csv("prices.csv", calendar="XNYS")
```

[Importing data](data.md) describes the columns, the calendars and intraday prices.

## 2. Estimate a model

```python
from volatilitylab.volatility import GARCHModel

fit = GARCHModel().fit(data.returns)
print({name: float(f"{value:.3g}") for name, value in fit.parameters.items()})
print(f"persistence {fit.diagnostics.persistence:.3f}")
print(f"local maximum: {fit.diagnostics.local_maximum}")
```

```text
{'mu': 0.00055, 'omega': 2.26e-06, 'alpha[1]': 0.0809, 'beta[1]': 0.898}
persistence 0.979
local maximum: True
```

The model does not change when you call `fit`. The answer is a separate object, with its parameters and its
diagnostics. `local_maximum` says that a last search, started beside the estimate, came back to it. It does not say
that no better estimate exists: see [Several searches](models.md#several-searches).

## 3. Forecast

```python
forecast = fit.forecast(horizon=5)
print(f"{forecast.annualized_vol():.1%}")
```

```text
20.4%
```

This is the volatility expected over the next five sessions, on average and per year. `forecast.variance` has the
variance of each session.

## 4. Compare models out of sample

A model that describes the past well can forecast badly. `walk_forward` goes back in time, and asks each model
for forecasts with only the returns known on each date:

```python
from volatilitylab.forecasting import walk_forward
from volatilitylab.volatility import EWMA, GJRGARCHModel, HistoricalVolatility

models = [GARCHModel(), GJRGARCHModel(), EWMA(), HistoricalVolatility()]
result = walk_forward(models, data.returns, refit_every=63).evaluate()
print(result)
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
```

Rank the models with `qlike` or `mse`, where lower is better. The first lines are part of the result, because the
scores mean nothing without them: quote the dates, the proxy and the estimation with any number that you publish.

## 5. Ask whether the gap could be luck

```python
print(result.compare("GARCH(1,1)", "HistoricalVolatility(21)"))
print()
print(result.compare("GARCH(1,1)", "EWMA(0.94)"))
print()
print(result.confidence_set())
```

```text
GARCH(1,1) against HistoricalVolatility(21): QLIKE difference -0.02978, t = -3.15, p = 0.003, 1515 forecasts
With 8 degrees: p = 0.017. From blocks of 116 periods: p = 0.001
GARCH(1,1) has the lower loss over this period.

GARCH(1,1) against EWMA(0.94): QLIKE difference -0.01129, t = -1.82, p = 0.074, 1515 forecasts
With 8 degrees: p = 0.027. From blocks of 116 periods: p = 0.049
Statistical inference is not reliable: only 2 of 3 tests find a gap at 5%.

90% confidence set, QLIKE, 1515 forecasts: GARCH(1,1), GJR-GARCH(1,1,1), EWMA(0.94)
```

`compare` has three possible answers:

| Answer | What you can say |
| --- | --- |
| A gap | One model had the lower loss **over this period** |
| No gap | The data shows no difference. It does not show that the models are equal |
| Not reliable | These forecasts cannot tell. The reason is given |

Here, GARCH(1,1) made the sample, so it really is better than EWMA. Six years of forecasts are not enough for the
three tests to agree on it. This is common, and it is why VolatilityLab does not stop at a ranking.

!!! warning "An answer can still be wrong"

    `compare` finds false gaps too, and often when the level of volatility changes from one year to the next.
    [Scientific limits](limitations.md#when-compare-can-be-wrong) gives the numbers. Before you say that a model
    is better in general, look for the same gap in other periods and on other assets.

## 6. Keep the study

```python
from volatilitylab.dashboard import write_dashboard

write_dashboard(
    "study.html",
    title="Four models on the synthetic sample",
    source="The sample of VolatilityLab, which is a simulated GARCH process.",
    limits=["This is not a real asset."],
    forecasts=walk_forward(models, data.returns, refit_every=63),
)
```

The page opens in any browser without a server, and holds the scores, the charts, the assumptions and the limits. See
[Research dashboard](dashboard.md).

## Where to go next

- [Core concepts](concepts.md) explains the words used here: variance, proxy, horizon, loss.
- [Econometric models](models.md) and [Machine learning](machine-learning.md) describe each model.
- [Evaluating forecasts](comparison.md) gives the protocol, and [Statistical tests](accuracy-tests.md) shows how
  often each test is wrong.
- [Scientific limits](limitations.md) is the page to read before you publish.
