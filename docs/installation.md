# Installation

VolatilityLab needs Python 3.12 or later. The tests run on Python 3.12, 3.13, 3.14 and 3.15.

=== "pip"

    ```bash
    python -m venv .venv
    source .venv/bin/activate  # on Windows: .venv\Scripts\activate
    pip install volatilitylab
    ```

=== "uv"

    ```bash
    uv init my-study && cd my-study
    uv add volatilitylab
    ```

## Optional extras

| Extra | Adds | Needed for |
| --- | --- | --- |
| `volatilitylab[ml]` | scikit-learn, threadpoolctl | [`BoostedModel`](machine-learning.md) |
| `volatilitylab[yahoo]` | yfinance | `MarketData.from_yahoo`, for [personal use](data.md#yahoo-finance) |

Take both with `pip install "volatilitylab[ml,yahoo]"`. The quotes matter in some shells, such as zsh.

Everything else works without an extra: imports, econometric models, regimes, breaks, comparisons and the
dashboard. The package itself depends on NumPy, pandas, SciPy, PyArrow,
[arch](https://github.com/bashtage/arch) and exchange-calendars, which pip installs with it.

## Check the installation

This command needs no data and no network. It writes a page that you can open in a browser:

```bash
python -m volatilitylab.dashboard demo.html
```

To see which version you have:

```python
import volatilitylab

print("VolatilityLab", volatilitylab.__version__)
```

## Pin the version of a study

The API can change between minor versions until 1.0, and so can the last digits of an estimate, or more when
an estimation is corrected. The [changelog](https://github.com/aminecogno69/VolatilityLab/blob/main/CHANGELOG.md)
says what changed. So a study that others should reproduce needs the exact version, written as
`volatilitylab==X.Y.Z`, and a lock file for the other packages, such as the `uv.lock` that uv writes.

Even then, another processor can change the last digits. [Reproducible benchmarks](benchmarks.md) says what
stays the same and what does not.

## From the source

To run the benchmarks, or to change the code, clone the repository and install
[uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/aminecogno69/VolatilityLab
cd VolatilityLab
uv sync --all-extras
make check
```

`make check` runs the same checks as the continuous integration. [CONTRIBUTING.md](https://github.com/aminecogno69/VolatilityLab/blob/main/CONTRIBUTING.md)
has the rules for a contribution.

Next: the [quickstart](quickstart.md).
