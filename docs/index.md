# VolatilityLab

VolatilityLab is an open-source Python framework to forecast the volatility of financial markets, and to find out whether one
forecast is really better than another. It keeps the assumptions of each step visible, and says when the data cannot
answer.

```python
from volatilitylab.forecasting import walk_forward
from volatilitylab.market_data import load_sample
from volatilitylab.volatility import EWMA, GARCHModel

returns = load_sample().returns
result = walk_forward([GARCHModel(), EWMA()], returns, refit_every=63).evaluate()
print(result.compare("GARCH(1,1)", "EWMA(0.94)"))
```

```text
GARCH(1,1) against EWMA(0.94): QLIKE difference -0.01129, t = -1.82, p = 0.074, 1515 forecasts
With 8 degrees: p = 0.027. From blocks of 116 periods: p = 0.049
Statistical inference is not reliable: only 2 of 3 tests find a gap at 5%.
```

The sample is a simulated market, not a real asset.

!!! note "Alpha software"

    The API can change until version 1.0, and nobody outside the project has validated the results. Read the
    [scientific limits](limitations.md) before you publish a number. Nothing here is investment advice.

## Start here

| If you want to | Read |
| --- | --- |
| Install the package | [Installation](installation.md) |
| Compare models in ten minutes | [Quickstart](quickstart.md) |
| Understand the words: variance, proxy, loss, horizon | [Core concepts](concepts.md) |
| Know what a result can and cannot prove | [Scientific limits](limitations.md) |

## Guides

- **Data.** [Importing data](data.md) covers daily and intraday prices, dates of availability, splits, quality checks and
  snapshots.
- **Models.** [Econometric models](models.md) has the GARCH family and HAR. [Machine learning](machine-learning.md) corrects a
  model with boosted trees. [Volatility regimes](regimes.md) and [Volatility breaks](breaks.md) look for changes of the market.
  You can also bring [your own model](custom-models.md).
- **Evaluation.** [Evaluating forecasts](comparison.md) gives the protocol and the scores, [Statistical tests](accuracy-tests.md)
  shows how often each test is wrong, and the [Research dashboard](dashboard.md) puts a study in one page.
- **Benchmarks.** [Reproducible benchmarks](benchmarks.md) lists the studies and how to run them again. The
  [GARCH benchmark](garch-benchmark.md) compares six models on stocks and currencies.

## Reference

- [API](api.md): every public class and function.
- [References and citation](references.md): the articles behind each method, and how to cite the library.
- [FAQ](faq.md): frequent questions, errors and warnings.
- [Architecture](architecture.md): the layers of the code, and the plan.

The Python examples of this site are complete and need no download. They run on every change of the code, which also checks the
output that they show.
