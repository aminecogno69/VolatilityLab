# Volatility models

Every model follows the same steps: `model.fit(returns)` gives an immutable result, and
`result.forecast(horizon)` gives a `VarianceForecast`.

## Conventions

- Returns are decimal log returns: 0.01 is about 1%.
- `variance` is the variance of each future period, starting at step 1.
- `annualized_vol()` is `sqrt(mean variance * periods per year)`: 252 for exchanges, 365 for `24/7`.
  Returns that do not come from `MarketData` need `annualized_vol(252)`.
- Missing or constant returns are refused.

## Historical volatility

`HistoricalVolatility(window=21)` uses the sample variance of the last returns, with divisor
`window - 1`. The forecast is flat.

## EWMA

`EWMA(decay=0.94)` applies `variance[t+1] = decay * variance[t] + (1 - decay) * return[t]²`. It starts
from the mean square of the first 20 returns, so no later return affects the start. The forecast is
flat.

## GARCH

`GARCHModel(p=1, q=1)` applies `variance[t] = omega + alpha * shock[t-1]² + beta * variance[t-1]`.
Forecasts are analytic. Persistence is `alpha + beta`.

## EGARCH

`EGARCHModel(p=1, o=1, q=1)` models the logarithm of the variance, so a loss and a gain can have
different effects. A negative `gamma` means that losses raise volatility more. One step is analytic.
Longer horizons are simulated with 10,000 paths, and the forecast records its seed. Persistence is
`beta`.

## Estimation

GARCH and EGARCH are estimated by maximum likelihood with the
[arch](https://github.com/bashtage/arch) library, with normal or Student t shocks. A fit that does not
converge raises `ConvergenceError`. A persistence of 1 or more raises a `ModelWarning`.

`conditional_variance` of a GARCH fit uses parameters estimated on the whole sample. To judge
forecasts, fit on past data only and compare with later returns.

## Checks

The tests recompute historical volatility and EWMA from their definitions, replay the GARCH and EGARCH
recursions independently, recover known GARCH parameters from a simulation, and compare the simulated
EGARCH variance with a numerical integral.
