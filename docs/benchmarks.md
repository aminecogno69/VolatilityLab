# Reproducible benchmarks

A benchmark is only useful if someone else can run it again and disagree. This page lists the studies of
VolatilityLab, says how to repeat each one, and what you can expect to find.

## Studies on real prices

| Benchmark | Question | Data | Time |
| --- | --- | --- | --- |
| [GARCH benchmark](garch-benchmark.md) | Does a more complex model beat GARCH(1,1)? | Daily returns of four stock regions, the euro and the yen | About 45 minutes |
| [Bitcoin benchmark](https://github.com/aminecogno69/VolatilityLab/blob/main/benchmarks/bitcoin/README.md) | Do 5-minute prices or machine learning beat GARCH(1,1)? | Minute prices of Bitstamp | 20 minutes or more |

The bitcoin benchmark is outside this site and outside the package because its results have another licence, CC
BY-SA 4.0.

## Studies on invented markets

On a real market, nobody knows the true variance. These scripts invent markets where it is known, so they can measure
when a method is wrong. They download nothing. The times are for four cores.

| Script | What it measures | Explained in | Time |
| --- | --- | --- | --- |
| `volatility_forecasting/false_alarms.py` | False gaps of the usual test | [Evaluating forecasts](comparison.md#the-tests) | 1 minute |
| `volatility_forecasting/accuracy_tests.py` | False and real gaps of seven tests | [Statistical tests](accuracy-tests.md#false-gaps) | A few minutes |
| `volatility_forecasting/lasting_gaps.py` | Wrong answers of `compare` | [Statistical tests](accuracy-tests.md#gaps-that-last) | A few minutes |
| `volatility_forecasting/likelihood_peaks.py` | Estimates that miss the best peak | [Econometric models](models.md#several-searches) | 4 to 8 minutes |
| `volatility_forecasting/unexpected_shocks.py` | Cost of a wrong distribution | [Econometric models](models.md#student-t-shocks) | 7 minutes |
| `volatility_forecasting/known_trees.py` | What the boosted trees learn | [Machine learning](machine-learning.md#how-many-returns-it-needs) | 2 to 3 minutes |
| `regimes/known_regimes.py` | Regimes found, missed and invented | [Volatility regimes](regimes.md#test-on-markets-whose-regimes-are-known) | 25 minutes |
| `regimes/known_breaks.py` | Breaks found, missed and invented | [Volatility breaks](breaks.md#test-on-markets-whose-breaks-are-known) | 30 minutes |

## Run one

The scripts are in the repository, not in the package that pip installs:

```bash
git clone https://github.com/aminecogno69/VolatilityLab
cd VolatilityLab
uv run experiments/volatility_forecasting/false_alarms.py
```

`uv` installs the versions of `uv.lock`, which are those of the tests. To repeat the results of a past version, go to
its tag first, for example `git checkout v0.2.0`.

The GARCH benchmark needs the network. `sample` tries the whole script without it, on synthetic prices:

```bash
uv run experiments/volatility_forecasting/garch_benchmark.py sample
```

## What should be the same

| | On the same computer | On another one |
| --- | --- | --- |
| Data | Same SHA-256 | Same SHA-256, or the source has changed its file |
| Random draws | Same | Same |
| Estimates | Same | The last digits can differ. Rarely, a search ends on another peak |
| Conclusions | Same | Same, except for a p-value very close to the threshold |

The number of processor threads matters too. For the closest results, use one: set `OPENBLAS_NUM_THREADS=1` before the
command. The reports give the version of Python and of each package, and the SHA-256 of each file.

`benchmark_changes.py` compares two runs of the GARCH benchmark, score by score and conclusion by conclusion:

```bash
uv run experiments/volatility_forecasting/benchmark_changes.py garch-benchmark/results.csv
```

Sources such as the library of Kenneth R. French revise their past values. So the same command can give other numbers a
few months later, without any error on your side. The script keeps the files that it downloads: archive them if their
licence lets you.

## Make your own

This short study can be repeated by anyone who has the file. It pins the data, names its settings, and keeps every
score:

```python
import volatilitylab
from volatilitylab.forecasting import walk_forward
from volatilitylab.market_data import SnapshotStore, load_sample
from volatilitylab.volatility import EWMA, GARCHModel

store = SnapshotStore("snapshots")
snapshot = store.save(load_sample())

data = store.load(snapshot)
settings = {"horizon": 5, "train_size": 1000, "refit_every": 63, "expanding": False}
result = walk_forward([GARCHModel(), EWMA()], data.returns, **settings).evaluate()

result.scores().to_csv("scores.csv")
report = f"volatilitylab {volatilitylab.__version__}\nsnapshot {snapshot}\n{settings}\n\n{result}\n"
with open("report.txt", "w", encoding="utf-8") as file:
    file.write(report)
```

Before you publish it, check this list:

- [ ] The question, the assets, the period and the score were chosen **before** looking at the results. If not, the
      report says what was chosen afterwards.
- [ ] Every comparison that was made is counted, not only those that worked.
- [ ] Both losses are given, QLIKE and MSE.
- [ ] The period, the proxy, the horizon and the estimation are next to the scores.
- [ ] The report says what `compare` answered, "not reliable" included.
- [ ] The licence of the data allows it. [Yahoo Finance](data.md#yahoo-finance) restricts it, for example.
- [ ] The limits are on the same page as the result.
