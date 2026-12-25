# Machine learning

`BoostedModel(base, horizon=1)` corrects the forecasts of another model with machine learning. It
needs scikit-learn: `pip install "volatilitylab[ml]"`.

VolatilityLab has one machine learning model, on purpose. It does not replace an econometric model: it starts from
its forecasts and only corrects what they miss, so its gain can be measured against a model that everybody knows.

## The model

Each forecast of the base model is multiplied by a factor. Small decision trees learn it, one after
the other: each tree asks one question about what was known that day, such as "is the return of the
last week below -1?", and applies a tenth of the correction that it finds. They read:

| Input | Meaning |
| --- | --- |
| `volatility[k]` | Measured volatility of the last `k` days, divided by the forecast volatility |
| `return[k]` | Return of the last `k` days, in units of the forecast volatility over `k` days |
| `level` | Forecast volatility, divided by the volatility of the estimation sample |

## What it learned

In this simulated market, a loss raises volatility more than a gain. A GARCH model cannot see it, but
the trees find it:

```python
import numpy as np
import pandas as pd

from volatilitylab.forecasting import BoostedModel
from volatilitylab.volatility import GARCHModel

rng = np.random.default_rng(1)
values, variance = [], 1e-4
for _ in range(4000):
    values.append(rng.standard_normal() * variance**0.5)
    variance = 2e-6 + (0.03 + 0.10 * (values[-1] < 0)) * values[-1] ** 2 + 0.90 * variance
returns = pd.Series(values, pd.date_range("2010-01-01", periods=4000))

fit = BoostedModel(GARCHModel()).fit(returns)
print(fit.diagnostics.trees)
print(fit.effect("return[5]", at=[-2, -1, 0, 1, 2]).round(2))
```

`effect` gives the factor for some values of one input, the others being equal. After a week of losses
the forecast is raised, and after a week of gains it is lowered:

```text
{'1': 23}
return[5]
-2.0    1.09
-1.0    1.00
 0.0    1.00
 1.0    0.90
 2.0    0.83
Name: factor, dtype: float64
```

## Did it help?

`fit.diagnostics.gain` is measured on the dates that chose the number of trees, so it is optimistic. Compare the
model with its base out of sample. Here, a third model has the formula that made the market:

```python
from volatilitylab.forecasting import walk_forward
from volatilitylab.volatility import GJRGARCHModel

models = [GARCHModel(), BoostedModel(GARCHModel()), GJRGARCHModel()]
result = walk_forward(models, returns, train_size=2000, refit_every=500).evaluate()
print(result.scores()["qlike"].round(4))
print(result.compare(BoostedModel(GARCHModel()).name, "GARCH(1,1)"))
```

```text
GJR-GARCH(1,1,1)     -8.4686
GARCH(1,1) + trees   -8.4622
GARCH(1,1)           -8.4597
Name: qlike, dtype: float64
GARCH(1,1) + trees against GARCH(1,1): QLIKE difference -0.002501, t = -0.87, p = 0.387, 2000 forecasts
With 8 degrees: p = 0.598. From blocks of 134 periods: p = 0.781
No gap found.
```

The trees come second, as they should on this market: the simulation is made for them. Yet **2,000 forecasts are
not enough to exclude luck**, and the right formula still does better. Expect less on real prices.

## Settings

- **Number of trees.** It is the one that does best on dates left out of the estimation. The sample is
  cut into five blocks, and each block is forecast by trees that saw neither its dates nor those whose
  future overlaps with it. When no tree helps, the forecasts are exactly those of the base model.
- **Horizon.** The next day, the rest of the week and the rest of the month have their own trees. Give
  the longest horizon that you need when you create the model.
- **Measure.** The trees learn to forecast squared returns. A less noisy measure, such as
  `measure=realized_variance(intraday)`, teaches them more. A `HARModel` lends its own measure and
  lags.
- **Level.** A measure can miss more of the variance on calm days than on others. So a line, estimated
  on the squared returns, brings the forecasts back to their level after the trees.

## How many returns it needs

A model with the right formula does better. `uv run experiments/volatility_forecasting/known_trees.py`
invents 200 markets like this one in two or three minutes. It gives the QLIKE that each model loses against
the best possible forecast of the next day, with its standard error, and the share of the loss of the GARCH
model that the two others remove:

| Returns | GARCH           | GARCH + trees   | GJR-GARCH       | Removed by trees | Removed by GJR-GARCH |
| ------- | --------------- | --------------- | --------------- | ---------------- | -------------------- |
| 1,000   | 0.0165 ± 0.0004 | 0.0146 ± 0.0005 | 0.0055 ± 0.0004 | 11% ± 2          | 67% ± 2              |
| 4,000   | 0.0128 ± 0.0001 | 0.0067 ± 0.0001 | 0.0012 ± 0.0001 | 48% ± 1          | 91% ± 1              |

So the trees need many returns. After 1,000 of them, they learn little.

## On real markets

Real markets have no known formula, and studies disagree.
[Christensen, Siggaard and Veliyev (2023)](https://arxiv.org/abs/2601.13014) find that machine learning
beats HAR on the stocks of the Dow Jones index. [Branco, Rubesam and Zevallos
(2024)](https://ideas.repec.org/a/eee/empfin/v78y2024ics0927539824000598.html) find no general gain
from nonlinear models on ten stock indices.
[Audrino and Bühlmann (2009)](https://stat.ethz.ch/Manuscripts/buhlmann/splinevola-jrssb.pdf), who boost
a GARCH model in a similar way, measure gains of 1% to 6% on the S&P 500 and on US Treasury bonds. So
compare the model with its base, with [`walk_forward`](comparison.md), before you use it. One
estimation takes about a second.

The [bitcoin benchmark](https://github.com/aminecogno69/VolatilityLab/blob/main/benchmarks/bitcoin/README.md) tests
the trees on real prices, with and without 5-minute data.

## Limits

- **No gain is promised.** When the base model misses nothing that the trees can see, the forecasts stay the same or
  become slightly worse.
- **Few inputs.** The trees read the past returns, the past variance and the forecast of the base model. They read no
  news, no option price and no other asset.
- **A choice can be luck too.** If you try many settings and keep the best one, its score is no longer out of sample.
- **Another computer can change a tree**, when a very small change of an input moves a day from one side of a question to
  the other.
- `effect` describes the model. It does not show what causes volatility.
