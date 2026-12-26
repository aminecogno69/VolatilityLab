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
| Scores | Which gap does each model have with the reference? Does `compare` find a gap, find none, or refuse to answer? |
| Volatility | What did each model expect, and what happened next? |
| Gaps over time | When did the gap with the reference build up? Does it come from a few dates? |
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

## Read the scores

Each cell compares a model with the reference, on the same dates. QLIKE and MSE are two losses: they measure the
error of the forecasts, and lower is better. Below zero, the model has the lower loss on these forecasts. Four things are easy to confuse, so the cell keeps them apart:

- **The gap** is a number. It is almost never zero, even between two models that are equally good.
- **p** comes from the usual Diebold-Mariano test. Alone, it finds too many gaps when returns are
  extreme and one model is too low, or when gaps last. It never gives a colour.
- **The answer**, in words, is the one of [`compare`](comparison.md), which asks two more tests and checks two
  criteria. A cell has a colour only when `compare` finds a gap.
- **A general conclusion** is not on the page. A gap that is found describes one period, and `compare` can be
  [wrong](limitations.md#when-compare-can-be-wrong).

| Words of the cell | Colour | What they mean |
| --- | --- | --- |
| `gap found: lower loss` | Blue | The three tests find a gap at 5%, and no criterion says that they are not reliable. The model has the lower loss over this period |
| `gap found: higher loss` | Red | The same, in the other direction |
| `no gap found` | None | None of the three tests finds a gap. This does not show that the models are equal: the tests miss many real gaps |
| `not reliable: too few forecasts` | None | There are fewer than 1,000 forecasts |
| `not reliable: the gap lasts` | None | The ratio between the two forecasts changes slowly: the autocorrelation of its logarithm, after one twentieth of the dates, is above 0.2. The sample then holds few independent gaps |
| `not reliable: tests disagree` | None | One or two of the three tests find a gap at 5% |
| `not tested: too few forecasts` | None | The three tests need at least 225 periods, and more for a long horizon |
| `not reliable: reason not given` | None | The results that you passed say so, without the numbers that would explain it |
| `not checked` | None | `compare` does not read the MSE, or the results that you passed hold no answer |

Several reasons can stand in one cell. The full reasons are in a list under the table, which opens with a click.

A dot marks the models of the 90% confidence set. It is another tool, which `compare` does not check. It is made
to keep the best model in 90% of cases, but it can [lose a good model more
often](accuracy-tests.md#the-confidence-set) when returns are extreme and one model is too low, or when gaps last.
A dot is not the mark of a winner, and it can disagree with the words of the cell.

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

### Columns of the results

Only `score` and `difference` are required after `model`. The page shows `p_value`, `confidence`, `forecasts`,
`first` and `last` when they exist. It also reads the answers of `compare`, with the names that `score_table`
gives them:

| Column | Content |
| --- | --- |
| `cautious_p_value` | p-value of the Diebold-Mariano test with 8 degrees of freedom |
| `blocks_p_value` | p-value of the subsampling test |
| `memory` | Autocorrelation of the logarithm of the ratio between the two forecasts, after one twentieth of the dates |
| `answer` | `gap`, `no gap` or `not reliable`. Empty for the reference and for the MSE |

- Pass the values as `score_table` gives them. A rounded p-value of 0.05 no longer says on which side of 5% it was, so
  the page refuses it next to a `gap`.
- If `horizon` holds numbers, they are numbers of periods, the same periods as `forecasts`. Write another unit as
  text, such as `60 minutes`.
- Without `answer`, every gap is `not checked`, however small its p-value is.
- The page does not make the tests again. It checks that `answer` agrees with the other values of the row, and
  refuses the table if they contradict each other: for example a `gap` with a p-value of 0.21, or any answer for
  the MSE. The message names the row.
- The page never guesses a reason. If the columns that explain `not reliable` are missing, it says so.

## Limits

- **An answer can be wrong.** On invented markets where two usual models are equally good in the long run, 4% to
  51% of the answers of `compare` are false gaps, and up to 75% for the worst pair. These shares count
  every answer, and do not say how often a gap found on real prices is false. It cannot see an error that both
  models share. [Scientific limits](limitations.md) has the details.
- **Many comparisons, some luck.** Nothing corrects for the number of comparisons, and each view says how many
  it shows. Trying every menu and quoting the best cell is not a test.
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

## Correction to version 0.3.0

**What was wrong.** In version 0.3.0, the score tables coloured a cell "Clearly better" or "Clearly worse" as soon as
the usual Diebold-Mariano test gave p < 5%. They did not use the answer of `compare`, so they hid its doubts. The page
only advised to call it. It also said that luck alone would make about 5% of the comparisons look clear, which is too
low when returns are extreme and one model is too low, or when gaps last.

**How many cells.** The published [GARCH benchmark](garch-benchmark.md) has 900 comparisons with QLIKE and 900 with
the MSE:

| Cells that 0.3.0 coloured | Number | Still coloured in 0.3.1 |
| --- | --- | --- |
| QLIKE, `compare` finds a gap | 158 | 158: 52 lower losses and 106 higher ones |
| QLIKE, `compare` says `not reliable` | 131 | 0 |
| MSE, which `compare` does not read | 164 | 0 |

The 131 cells are 45% of the 289 QLIKE cells that had a colour: 18 of 87 over the whole period, and 113 of 202 in the
shorter periods. This share describes the display. **It is not a rate of false gaps**: the data cannot tell which of
these gaps are real. The comparisons also share the same returns, so they are not separate proofs.

**What is concerned.** Every page written by 0.3.0 with scores: the studies, the demonstration, and the benchmarks
passed as `results`. The colours, the legend and a few sentences said too much.

**What stays valid.** The forecasts, scores, gaps, p-values and confidence sets do not change, nor does `compare`. The
published results are the same file, and the text of the benchmark already counted the answers of `compare` apart.

**What to do.** A saved page does not correct itself. If its last line says "Made with volatilitylab 0.3.0", write it
again with 0.3.1.

**What can change in your code.**

- `score_table` has four more columns at its end. The names, the order, the types and the values of the others do not
  change. Code that reads columns by name, or by position from the start, still works. Code that counts from the end,
  such as `table.iloc[:, -1]`, or that expects 11 columns, must be changed.
- `write_dashboard` now reads the columns above in `results`, and refuses an `answer` that is unknown or that
  contradicts its row. If you used one of these names for something else, rename the column.
- `score_table` and `write_dashboard` are a little slower, because they make two more tests for each QLIKE comparison.

**What remains.** A gap that 0.3.1 colours is still not a proof, for the reasons given in the limits above.
