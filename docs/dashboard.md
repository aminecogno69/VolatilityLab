# Research dashboard

`write_dashboard` puts a study in one HTML page: the forecasts, the scores, the regimes, the assumptions
and the limits. Any browser opens the file. There is no server, and the page never uses the network.

![The top of a page: title, limits, scores of four models, then their forecasts next to the measured
volatility.](assets/dashboard.png)

*This page compares four models on an invented market. It is not a result on real prices.*

This command writes it in about 15 seconds:

```bash
python -m volatilitylab.dashboard demo.html
```

## Make a page

```python
from volatilitylab.dashboard import write_dashboard
from volatilitylab.forecasting import walk_forward
from volatilitylab.market_data import load_sample
from volatilitylab.regimes import RegimeModel
from volatilitylab.volatility import EWMA, GARCHModel

models = [GARCHModel(), EWMA(), RegimeModel()]
forecasts = walk_forward(models, load_sample().returns, horizon=5, refit_every=63)

write_dashboard(
    "study.html",
    title="Three models on the synthetic sample",
    source="The sample of VolatilityLab, which is a simulated GARCH process.",
    limits=["This is not a real asset."],
    forecasts=forecasts,
    horizons=(1, 5),
    regimes=RegimeModel(),
)
```

A page needs a title, a source and at least one limit. The limits stand next to the title.

| Part of the page | What it answers |
| --- | --- |
| Scores | Which models do better than the reference? Could the gap be luck? |
| Volatility | What did each model expect, and what happened next? |
| Gains over time | Is a gain steady, or does it come from a few dates? |
| Regimes | How likely was each regime, as it could be known on each date? |
| Assumptions | How were the numbers made? |

- Drag on a chart to zoom, and double-click to come back.
- From the keyboard, the arrows read each date, 20 dates at a time with Shift. Escape comes back.
- A click on a name hides or shows the model.
- **Download these values** gives a CSV file of what the chart shows.

The first model is the reference, unless you name another one with `reference`.

The page estimates the regimes itself, on the same dates and samples as the forecasts. So it cannot show
a probability that uses later returns as if it had been known. A box shows the probability with
hindsight too, and it is not ticked at first.

## Compare on a more precise measure

Squared returns are right on average but very noisy, so a real gap can stay hidden. `measures` takes other
[proxies](comparison.md#the-proxy), and a menu goes from one to the next:

```python
from volatilitylab.forecasting import range_variance, squared_returns

data = load_sample()

write_dashboard(
    "measures.html",
    title="Three models, with two measures of the variance",
    source="The sample of VolatilityLab, which is a simulated GARCH process.",
    limits=["This is not a real asset."],
    forecasts=forecasts,
    measures=[squared_returns(data.returns), range_variance(data)],
    rescale=True,
)
```

A precise measure often misses a part of the variance, such as the night for 5-minute prices. It then
favours the models that are too low. `rescale=True` gives it the level of the squared returns, as `evaluate`
does. Each forecast has its own factor, which only uses the returns known on its date, so a later price never
changes an earlier score. The page names the measures that are rescaled, and says how in its assumptions.

Start with the squared returns, which need no factor. A gap that only a rescaled measure shows also depends
on this factor.

## Explore a benchmark

`score_table` gives the scores of a study as a table. Add a column for what changes from one study to the
next, join the tables, and pass them as `results`:

```python
import pandas as pd

from volatilitylab.dashboard import score_table

tables = []
for decay in (0.90, 0.94, 0.97):
    models = [GARCHModel(), EWMA(decay)]
    made = walk_forward(models, load_sample().returns, refit_every=250)
    table = score_table(made).replace(f"EWMA({decay})", "EWMA")
    table.insert(0, "decay", decay)
    tables.append(table)

write_dashboard(
    "decays.html",
    title="Which decay for EWMA?",
    source="The sample of VolatilityLab, which is a simulated GARCH process.",
    limits=["This is not a real asset.", "Choosing the best decay here would be overfitting."],
    results=pd.concat(tables),
)
```

The columns before `model` become menus. The published scores of the
[GARCH benchmark](garch-benchmark.md) have this form too. From a copy of the repository:

```python
write_dashboard(
    "garch-benchmark.html",
    title="GARCH benchmark",
    source="Kenneth French Data Library and European Central Bank, daily returns.",
    limits=["See the limits in docs/garch-benchmark.md.", "This is not a trading performance."],
    results=pd.read_csv("experiments/volatility_forecasting/published/results.csv"),
)
```

## Limits

- **Many comparisons, some luck.** The p-values are not corrected for the number of comparisons, and each
  table says how many it makes. Trying every menu and quoting the best cell is not a test.
- The page only draws. The library computes every number when it writes the file, so a page never updates
  itself.
- **Check the licence of your data before you share a page.** The file contains the measured variance of
  every date. With squared returns, this gives the size of each return.
- A study has at most 8 models, because more colours could not be told apart. A benchmark has no limit.
- The page says nothing about trading: it has no position, no cost and no profit.
- A study of 5,000 dates, 8 models and 3 horizons weighs 3.5 MB.

A file is less than an application, but it can be archived next to the results. It holds no date of
creation and no random part: on the same computer, the same study gives the same file, byte for byte.
Another computer can change the last digits of an estimate.
