# Your own model

`walk_forward` compares any object that has the methods of a `VolatilityModel`. There is nothing to inherit from
and nothing to register. So you can put your own model through the same protocol as the others.

## What a model needs

| Object | Needs |
| --- | --- |
| Model | `name`, and `fit(returns)` which returns a fit |
| Fit | `conditional_variance`, `forecast(horizon)`, `rolling_forecast(horizon, dates)` and `apply(returns)` |

`rolling_forecast` returns one row for each of the last `dates` dates, and one column per step, starting at 1. Each row
only uses the returns up to its date.

## An example

This model forecasts the median of the last squared returns, so one extreme day does not move it. A median is lower
than a mean, so it learns the factor between the two on its estimation sample:

```python
from dataclasses import dataclass

import numpy as np
import pandas as pd

from volatilitylab.core import VarianceForecast


@dataclass(frozen=True)
class MedianFit:
    model: str
    returns: pd.Series
    window: int
    factor: float

    def _next(self) -> pd.Series:
        """Forecast made at each date, for every later period."""
        return self.factor * (self.returns**2).rolling(self.window).median().dropna()

    @property
    def conditional_variance(self) -> pd.Series:
        return self._next().shift(1).dropna()

    def rolling_forecast(self, horizon: int = 1, dates: int = 1) -> pd.DataFrame:
        made = self._next().iloc[-dates:]
        return pd.DataFrame({step: made for step in range(1, horizon + 1)})

    def forecast(self, horizon: int = 1) -> VarianceForecast:
        return VarianceForecast(
            model=self.model,
            origin=self.returns.index[-1],
            variance=self.rolling_forecast(horizon).iloc[-1],
            periods_per_year=self.returns.attrs.get("periods_per_year"),
        )

    def apply(self, returns: pd.Series) -> "MedianFit":
        return MedianFit(self.model, returns, self.window, self.factor)


@dataclass(frozen=True)
class MedianModel:
    window: int = 63

    @property
    def name(self) -> str:
        return f"Median({self.window})"

    def fit(self, returns: pd.Series) -> MedianFit:
        squares = returns**2
        factor = squares.mean() / squares.rolling(self.window).median().mean()
        return MedianFit(self.name, returns, self.window, factor)
```

It now goes through the same comparison as the models of the library:

```python
from volatilitylab.forecasting import walk_forward
from volatilitylab.market_data import load_sample
from volatilitylab.volatility import GARCHModel

returns = load_sample().returns
result = walk_forward([GARCHModel(), MedianModel()], returns, refit_every=63).evaluate()
print(result.scores()[["qlike", "mse"]])
print(result.compare("GARCH(1,1)", "Median(63)"))
```

```text
               qlike           mse
GARCH(1,1) -8.377803  1.914586e-08
Median(63) -8.281925  2.007891e-08
GARCH(1,1) against Median(63): QLIKE difference -0.09588, t = -3.16, p = 0.003, 1515 forecasts
With 8 degrees: p = 0.011. From blocks of 116 periods: p = 0.001
GARCH(1,1) has the lower loss over this period.
```

`fit` does not change the model, and `apply` keeps the parameters: here, the `factor`. If `apply` estimated it again,
the parameters would change every day, and not every `refit_every` periods.

## A model that cheats

This version makes a common mistake. It centres its window, so each median also reads the next returns:

```python
class CentredFit(MedianFit):
    def _next(self) -> pd.Series:
        squares = self.returns**2
        return self.factor * squares.rolling(self.window, center=True, min_periods=1).median()

    def apply(self, returns: pd.Series) -> "CentredFit":
        return CentredFit(self.model, returns, self.window, self.factor)


class CentredModel(MedianModel):
    def fit(self, returns: pd.Series) -> CentredFit:
        made = super().fit(returns)
        return CentredFit(made.model, returns, made.window, made.factor)


try:
    walk_forward([CentredModel()], returns, refit_every=63)
except Exception as error:
    print(f"{type(error).__name__}: {error}")
```

```text
ModelError: a rolling forecast uses returns that were not known yet, or changes from one call to the next
```

`walk_forward` makes the forecasts of the first and of the middle dates of each period again, without the later
returns, and refuses a model whose answer changes. The check has limits:

- A model that reads the future from somewhere else, such as a file or a global variable, gives the same answer twice
  and is not seen.
- Settings chosen after looking at the results are look-ahead too. No program can see it.

## Errors

- Raise `ConvergenceError`, from `volatilitylab.core`, when an estimation fails. `walk_forward` then keeps the previous
  parameters, and says how often it happened.
- Any other `ModelError` stops the comparison, with the name of the model and the date.
- A forecast that is negative, zero or missing is refused.

Test a new model on a simulated market first, where the right answer is known. `simulate_regimes` and
`simulate_breaks`, in `volatilitylab.regimes`, invent some.
