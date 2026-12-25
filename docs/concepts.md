# Core concepts

A few ideas come back on every page. This one defines them, in the order in which a study meets them.

## Returns and variance

Volatility is the size of the moves of a price, not their direction. The models work on **decimal log returns**:
`log(price today / price yesterday)`, so 0.01 is about 1%.

They forecast a **variance per period**, in squared returns. The variances of returns without correlation
add up over time, and volatilities do not. So VolatilityLab only turns a variance into a volatility at the end, for people to read:

```python
from volatilitylab.market_data import load_sample
from volatilitylab.volatility import GARCHModel

returns = load_sample().returns
forecast = GARCHModel().fit(returns).forecast(horizon=21)

print(f"variance of the next session: {forecast.variance.iloc[0]:.6f}")
print(f"variance of the 21 sessions together: {forecast.total_variance():.5f}")
print(f"volatility over these sessions, per year: {forecast.annualized_vol():.1%}")
```

```text
variance of the next session: 0.000168
variance of the 21 sessions together: 0.00330
volatility over these sessions, per year: 19.9%
```

`annualized_vol()` is `sqrt(mean variance * periods per year)`. A calendar gives the number of periods: 252 for an
exchange, 365 for a market that never closes. This is a unit, not a forecast for a whole year.

## Model, fit, forecast

| Object | What it is | Example |
| --- | --- | --- |
| Model | Settings, without any data | `GARCHModel(distribution="t")` |
| Fit | What the model learned from some returns | `model.fit(returns)` |
| Forecast | The variance of the next periods | `fit.forecast(horizon=5)` |

None of them changes once it is made. So the same model can be estimated on many samples, and an old fit still
gives the forecasts that it gave.

`fit.apply(returns)` reads other returns with the same parameters. This is how a model follows the market between
two estimations.

## What was known, and when

The easiest way to forecast well is to use the future by accident. This is **look-ahead bias**, and it rarely
looks like a bug. Three words help to avoid it:

- **Event time:** when something happened, such as the close of a session.
- **Availability time:** when you could first use it. A close is known a little later, and a corrected price much
  later. `data.as_of(moment)` gives the data as it was known at that moment. See
  [Importing data](data.md#times).
- **In sample, out of sample:** a fit has seen the returns that it was estimated on. `fit.conditional_variance`
  describes them with parameters that already know how they end. Only forecasts of later returns say how good a
  model is.

`walk_forward` only gives a model the past, and makes some of its forecasts a second time without the later
returns. If the two answers differ, it refuses the model. [Your own model](custom-models.md#a-model-that-cheats) shows
this check at work. It covers the models. It cannot know that a file of prices was corrected later.

## Horizon and overlap

The **horizon** is the number of periods that a forecast covers. With `horizon=21`, a score compares the mean
variance forecast for the next 21 periods with what they had.

Two forecasts made one day apart then share 20 of their 21 days. So 1,000 forecasts of 21 days hold fewer than 50
independent ones, and a test that ignores this finds far too many gaps.

## The proxy

Nobody can observe the variance of a day, even afterwards. A **proxy** estimates it: the squared return of the day, its
high and low, or its 5-minute prices. Each forecast is compared with a proxy, never with the truth. So:

- the scores depend on it, and every report names it;
- with a noisy proxy, a real difference between two models can stay invisible;
- with a biased proxy, the worse model can win.

[Evaluating forecasts](comparison.md#the-proxy) says how to choose one.

## The loss

A **loss** turns a forecast and a proxy into a number, the lower the better.

| Loss | Formula | It depends mostly on |
| --- | --- | --- |
| QLIKE | `log(forecast) + proxy / forecast` | the ratio of the two, so every period counts |
| MSE | `(proxy - forecast)²` | the most volatile periods |

Both still rank models correctly on average when the proxy is noisy but right on average
([Patton, 2011](https://doi.org/10.1016/j.jeconom.2010.03.034)). Errors on volatility do not have this property.
The two losses can disagree, because they do not ask the same question. Publish both.

QLIKE punishes a variance that is too low more than one that is too high:

```python
from volatilitylab.forecasting import qlike

true = 1.0
for forecast_variance in (0.5, 1.0, 2.0):
    print(f"{forecast_variance}: {qlike(true, forecast_variance) - qlike(true, true):.3f} lost")
```

```text
0.5: 0.307 lost
1.0: 0.000 lost
2.0: 0.193 lost
```

A QLIKE can be negative, and its level depends on the unit of the returns. Only the gap between two models means
something.

## Three answers, not two

A test usually asks whether a gap is significant. `result.compare` can also answer that **statistical inference is
not reliable**, for example when there are too few forecasts, or when the tests disagree. This is an answer about the
data. It says nothing about the models.

[Statistical tests](accuracy-tests.md) explains the criteria, and [Scientific limits](limitations.md) says what they
cannot see.

## Likelihood is not accuracy

The GARCH models take the parameters that make the past returns the most likely. A higher likelihood means a better
description of these returns by this formula. It does not mean better forecasts: at its best, a more general model
always has a likelihood at least as high as the one it contains, and can still forecast worse. So choose between models with
`walk_forward`, never with their likelihood alone.

## Provenance

A number that nobody can trace is hard to criticise. `data.provenance` records the source, the time of the import, the
hash of the file and each assumption. `SnapshotStore` keeps the exact data of a study, and refuses to load it if one
byte changed. See [Snapshots](data.md#snapshots).
