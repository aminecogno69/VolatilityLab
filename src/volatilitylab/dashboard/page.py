"""Write the page. Every number comes from the library: the page only draws them."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence
from html import escape
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from typing import Any, get_args

import numpy as np
import numpy.typing as npt
import pandas as pd

from volatilitylab.core.errors import ModelError
from volatilitylab.core.returns import annualisation
from volatilitylab.dashboard.verdicts import DETAILS, numbers, testable, verdicts
from volatilitylab.forecasting.accuracy import FEWEST_FORECASTS, SIGNIFICANCE, Loss
from volatilitylab.forecasting.evaluation import Evaluation, RollingForecasts
from volatilitylab.forecasting.proxies import squared_returns
from volatilitylab.regimes.markov import RegimeModel

Json = dict[str, Any]

MODELS = 8  # more colours could not be told apart
LEVEL = 0.90
DIGITS = 6


def write_dashboard(
    path: str | Path,
    *,
    title: str,
    source: str,
    limits: Sequence[str],
    forecasts: RollingForecasts | None = None,
    reference: str | None = None,
    horizons: Sequence[int] = (1,),
    measures: Sequence[pd.Series] = (),
    rescale: bool = False,
    regimes: RegimeModel | None = None,
    results: pd.DataFrame | None = None,
) -> Path:
    """Write one HTML page that any browser opens, without a server or a network.

    Pass ``forecasts``, ``results`` or both. On the same computer, the same arguments always give
    the same file.

    Args:
        path: File to write.
        title: Title of the page.
        source: Where the data comes from, and under which conditions.
        limits: What a reader must not conclude. The page shows them first, and cannot be made
            without them.
        forecasts: Forecasts to compare, from ``volatilitylab.forecasting.walk_forward``.
        reference: Model that the others are compared with, the first one by default.
        horizons: Numbers of periods to compare.
        measures: Variances measured after the fact, squared returns by default. Each one is a
            proxy of ``volatilitylab.forecasting.RollingForecasts.evaluate``.
        rescale: Give the measures the level of the squared returns, as ``evaluate`` does. Each
            forecast has its own factor, which only uses the returns known on its date.
        regimes: Volatility regimes to show. They are estimated on the returns of ``forecasts``,
            with the same dates and samples, so each date only uses the returns known then. The
            page can also show the probabilities given every return, and hides them at first.
        results: Scores of a benchmark, as ``score_table`` gives them. The columns before
            ``model`` are the settings, such as the asset. ``score`` and ``difference``, the gap
            with the reference, are required: only the reference has no difference. ``p_value``,
            ``confidence``, ``forecasts``, ``first`` and ``last`` are shown when they exist.
            ``answer`` holds the answers of ``volatilitylab.forecasting.Evaluation.compare``.
            Without it, no gap has a colour, whatever its p-value.

    Raises:
        ModelError: Something is missing, or cannot be shown, or an ``answer`` contradicts the
            other values of its row.
    """
    said = [text for text in ([limits] if isinstance(limits, str) else limits) if text.strip()]
    if not said or not title.strip() or not source.strip():
        raise ModelError("a page needs a title, a source and at least one limit")
    if forecasts is None and results is None:
        raise ModelError("pass forecasts, results or both")
    if forecasts is None and regimes is not None:
        raise ModelError("the regimes are estimated on the returns of the forecasts, pass both")
    content: Json = {
        "title": title,
        "source": source,
        "limits": said,
        "version": version("volatilitylab"),
        "level": LEVEL,
    }
    if forecasts is not None:
        content["study"] = _study(forecasts, reference, horizons, measures, rescale)
        if regimes is not None:
            content["regimes"] = _regimes(regimes, forecasts)
    if results is not None:
        content["benchmark"] = _table(results)
    content["assumptions"] = _assumptions(
        forecasts,
        benchmark=results is not None,
        rescaled=rescale and bool(measures),
    )
    path = Path(path)
    path.write_text(_filled(content), encoding="utf-8", newline="\n")
    return path


def _filled(content: Json) -> str:
    """Put the data, the style and the code into the template."""
    folder = files("volatilitylab.dashboard")
    data = json.dumps(content, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    parts = {
        "title": escape(content["title"]),
        # A name that contains "</script>" must not end the block.
        "data": data.replace("<", "\\u003c"),
        "style": (folder / "page.css").read_text(encoding="utf-8"),
        "code": (folder / "page.js").read_text(encoding="utf-8"),
    }
    template = (folder / "page.html").read_text(encoding="utf-8")
    return re.sub("<!--([a-z]+)-->", lambda found: parts[found[1]], template)


def score_table(
    forecasts: RollingForecasts,
    *,
    reference: str | None = None,
    horizons: Sequence[int] = (1,),
    measures: Sequence[pd.Series] = (),
    rescale: bool = False,
) -> pd.DataFrame:
    """Compare every model with a reference, with one row per setting and model.

    The arguments are those of ``write_dashboard``. ``p_value`` comes from the usual
    Diebold-Mariano test, and ``confidence`` from a model confidence set. To gather several assets
    in one benchmark, add a column before the others and join the tables with ``pandas.concat``.

    With QLIKE, the last four columns come from ``volatilitylab.forecasting.Evaluation.compare``:
    ``cautious_p_value`` and ``blocks_p_value`` are its two other tests, ``memory`` is its
    autocorrelation, and ``answer`` is ``gap``, ``no gap`` or ``not reliable``. When the forecasts
    are too few for the three tests, the answer is ``not reliable`` and the three others are
    missing. All four are missing with the MSE, which ``compare`` does not read.
    """
    reference = _reference(forecasts, reference)
    rows = [
        row
        for found in _evaluations(forecasts, horizons, measures, rescale)
        for row in _scores(found, reference)
    ]
    return pd.DataFrame(rows)


def _evaluations(
    forecasts: RollingForecasts,
    horizons: Sequence[int],
    measures: Sequence[pd.Series],
    rescale: bool,
) -> Iterator[Evaluation]:
    """Compare the forecasts with each measure, at each horizon."""
    if not horizons:
        raise ModelError("pass at least one horizon")
    if isinstance(measures, pd.Series):
        raise ModelError("measures must be a list, even with one measure: [measure]")
    squares = squared_returns(forecasts.returns)
    for measure in measures or [squares]:
        # The squared returns already have this level: their name must not say otherwise.
        scaled = rescale and not squares.equals(measure)
        for horizon in horizons:
            yield forecasts.evaluate(measure, horizon=horizon, rescale=scaled)


def _reference(forecasts: RollingForecasts, name: str | None) -> str:
    """Check the name of the reference, or take the first model."""
    models = list(forecasts.variance.columns.unique("model"))
    if name is not None and name not in models:
        raise ModelError(f"no model named {name!r}, use one of {models}")
    return str(models[0] if name is None else name)


def _study(
    forecasts: RollingForecasts,
    reference: str | None,
    horizons: Sequence[int],
    measures: Sequence[pd.Series],
    rescale: bool,
) -> Json:
    """Series and scores of a comparison."""
    models = [str(name) for name in forecasts.variance.columns.unique("model")]
    if len(models) > MODELS:
        raise ModelError(f"a page compares at most {MODELS} models, got {len(models)}")
    reference = _reference(forecasts, reference)
    periods = annualisation(forecasts.returns)
    dates = forecasts.variance.index
    found = list(_evaluations(forecasts, horizons, measures, rescale))
    return {
        "dates": _dates(dates),
        "models": models,
        "reference": reference,
        "periods": periods,
        "series": [_series(one, dates, reference, periods or 1) for one in found],
        "scores": _table(pd.DataFrame([row for one in found for row in _scores(one, reference)])),
    }


def _assumptions(
    forecasts: RollingForecasts | None, *, benchmark: bool, rescaled: bool
) -> list[str]:
    """Say how the numbers of the page were made."""
    if forecasts is None:
        made = ["The scores are shown as they were given. The page does not calculate them again."]
    else:
        size = f"{forecasts.train_size:,}"
        past = f"every past return, at least {size}" if forecasts.expanding else f"the last {size}"
        periods = annualisation(forecasts.returns)
        unit = f"annualised with {periods} periods" if periods else "per period"
        made = [
            "Every forecast only uses the returns known on its date. The parameters are estimated "
            f"every {forecasts.refit_every} periods, on {past}. In between, they stay the same and "
            "the models read the new returns.",
            "A forecast is the mean variance over its horizon. The charts show its square root in "
            f"percent, {unit}.",
            "Nobody observes the variance of a period, so it is measured after the fact. Squared "
            "returns are right on average, but very noisy: a real gap between two models can stay "
            "hidden.",
        ]
        if rescaled:
            made.append(
                "A measure that is rescaled before each forecast takes the level of the squared "
                "returns. Its factor is the ratio of their means over the returns that the "
                "forecast could use. This is fair if the measure misses a steady share of the "
                "variance, such as the night."
            )
        if benchmark:
            made.append(
                "The benchmark results are shown as they were given. They can come from other "
                "returns and other settings than the rest of the page."
            )
    return [
        *made,
        "QLIKE is the mean of log(forecast) + measured / forecast, and MSE the mean squared error "
        "of the variance. Lower is better for both. A gap is the score of a model minus the score "
        "of the reference. For the MSE, it is in percent of the MSE of the reference.",
        "p comes from the usual Diebold-Mariano test that two models are equally good. It allows "
        "for horizons that overlap, but not for the number of comparisons. Alone, it finds too "
        "many gaps when returns are extreme and one model is too low, or when the gap between two "
        "models lasts for months.",
        "With QLIKE, a cell also gives the answer of Evaluation.compare. It says that a gap is "
        f"found when three tests find one at {SIGNIFICANCE:.0%}, with at least "
        f"{FEWEST_FORECASTS:,} forecasts and a gap between the forecasts that does not last too "
        "long. Only these cells have a colour. Evaluation.compare does not read the MSE.",
        *(
            [
                "The p-values and the answers of the benchmark are those that its results hold. "
                "The page assumes that they come from these tests, and does not make them again. "
                "It refuses an answer that contradicts the other values of its row. Without an "
                "answer, a gap is not checked."
            ]
            if benchmark
            else []
        ),
        "A gap that is found describes this period, not the models in general, and it can be "
        "false. On some invented markets where two usual models are equally good in the long run, "
        "4% to 51% of the answers, gap or no gap, were false gaps, and up to 75% for the worst "
        "pair. Other invented markets gave less or more. These shares do not say how many of the "
        "coloured cells are wrong. Evaluation.compare cannot see an error that both models share.",
        f"The {LEVEL:.0%} confidence set is made to contain the best model with this probability. "
        "It can lose it more often when returns are extreme and one model is too low, or when gaps "
        "last. Evaluation.compare does not check it, so the two can disagree.",
    ]


def _series(found: Evaluation, dates: pd.Index, reference: str, scale: int) -> Json:
    """Volatilities in percent, and how the gap with the reference builds up, on every date."""
    gaps = {}
    for loss in get_args(Loss):
        losses = found.losses(loss)
        gap = losses.sub(losses[reference], axis=0).cumsum() / len(losses)
        if loss == "mse":
            gap *= 100 / losses[reference].mean()
        gaps[loss] = {
            str(name): _numbers(values)
            for name, values in gap.reindex(dates).items()
            if name != reference
        }
    return {
        "horizon": found.horizon,
        "measure": found.proxy,
        "measured": _numbers(100 * (found.realized.reindex(dates) * scale) ** 0.5),
        "forecasts": {
            str(name): _numbers(100 * (values * scale) ** 0.5)
            for name, values in found.forecasts.reindex(dates).items()
        },
        "gaps": gaps,
    }


def _scores(found: Evaluation, reference: str) -> list[Json]:
    """Score of each model, next to the tests of the library."""
    rows = []
    enough = testable(len(found.forecasts), found.horizon)
    first, last = (_day(found.forecasts.index[position]) for position in (0, -1))
    for loss in get_args(Loss):
        scores = found.losses(loss).mean()
        kept = found.confidence_set(loss, LEVEL).p_values if len(scores) > 1 else {}
        for name in map(str, found.forecasts):
            row = {
                "measure": found.proxy,
                "loss": loss,
                "horizon": found.horizon,
                "model": name,
                "forecasts": len(found.forecasts),
                "first": first,
                "last": last,
                "score": float(scores[name]),
                "difference": None,
                "p_value": None,
                "confidence": kept.get(name),
                **dict.fromkeys(DETAILS),
            }
            if name != reference:
                test = found.diebold_mariano(name, reference, loss)
                row |= {"difference": test.mean_difference, "p_value": test.p_value}
            if name != reference and loss == "qlike":
                row["answer"] = "not reliable"
                if enough:
                    compared = found.compare(name, reference)
                    row |= {
                        "cautious_p_value": compared.cautious.p_value,
                        "blocks_p_value": compared.blocks.p_value,
                        "memory": compared.memory,
                        "answer": compared.answer,
                    }
            rows.append(row)
    return rows


def _table(results: pd.DataFrame) -> Json:
    """Describe a table of scores: its settings, its models and one row for each score."""
    columns = [str(name) for name in results.columns]
    missing = [name for name in ("model", "score", "difference") if name not in columns]
    if missing or results.empty:
        raise ModelError(f"the results have no {missing[0] if missing else 'row'}")
    settings = columns[: columns.index("model")]
    if not settings:
        raise ModelError("the results need a setting before the model, such as the asset")
    if results[[*settings, "model"]].isna().any(axis=None):
        raise ModelError("a setting or a model is missing in the results")
    if results.duplicated([*settings, "model"]).any():
        raise ModelError("two rows of the results have the same model and the same settings")
    if not np.isfinite(results["score"].astype(float)).all():
        raise ModelError("a score is missing or infinite in the results")
    groups = [results[name] for name in settings]
    gap = numbers(results, "difference")
    if np.isinf(gap).any():
        raise ModelError("a difference is infinite in the results")
    if (gap.isna().groupby(groups).sum() != 1).any():
        raise ModelError("each setting needs one reference, the only row without a difference")

    if "loss" in settings:
        # The MSE of a variance is tiny, so its gap is a share of the MSE of the reference.
        base = results["score"].astype(float).where(gap.isna()).groupby(groups).transform("max")
        gap = gap.where(results["loss"] != "mse", 100 * gap / base)
        if (base[(results["loss"] == "mse") & gap.notna()] == 0).any():
            raise ModelError("the MSE of a reference is 0, so no gap can be a share of it")
    judged = verdicts(results, settings)
    said = list(dict.fromkeys((one.tone, one.text) for one in judged if one))
    models = list(dict.fromkeys(results["model"].astype(str)))
    values = {name: list(dict.fromkeys(results[name])) for name in settings}
    blank = pd.Series(np.nan, results.index)
    shown = {
        name: numbers(results, name) if name in results else blank
        for name in ("p_value", "confidence", "forecasts")
    }
    rows = zip(
        *([values[name].index(value) for value in results[name]] for name in settings),
        [models.index(str(name)) for name in results["model"]],
        _numbers(results["score"]),
        _numbers(gap),
        # Not rounded, because the page compares the confidence with 10%.
        *(_numbers(shown[name], digits=17) for name in shown),
        *(
            [None if pd.isna(date) else _day(date) for date in results.get(name, blank)]
            for name in ("first", "last")
        ),
        [None if one is None else said.index((one.tone, one.text)) for one in judged],
        [[] if one is None else list(one.reasons) for one in judged],
        strict=True,
    )
    return {
        "settings": [
            {"name": name, "values": [_plain(value) for value in values[name]]} for name in settings
        ],
        "models": models,
        "verdicts": [list(pair) for pair in said],
        "rows": [list(row) for row in rows],
    }


def _regimes(model: RegimeModel, forecasts: RollingForecasts) -> Json:
    """Probability of each regime, from the calmest to the most volatile."""
    known = model.known_probabilities(
        forecasts.returns,
        train_size=forecasts.train_size,
        expanding=forecasts.expanding,
        refit_every=forecasts.refit_every,
    )
    hindsight = model.fit(forecasts.returns).smoothed().loc[known.index]
    return {
        "names": [str(name) for name in known],
        "known": [_numbers(known[name]) for name in known],
        "hindsight": [_numbers(hindsight[name]) for name in known],
    }


def _dates(index: pd.Index) -> Json:
    """Dates in seconds, or the numbers of the index when it has no date."""
    if pd.api.types.is_integer_dtype(index):
        return {"values": [int(value) for value in index], "unit": "period"}
    if not isinstance(index, pd.DatetimeIndex):
        raise ModelError("the returns need dates or whole numbers as an index")
    stamps = index.tz_convert("UTC").tz_localize(None) if index.tz is not None else index
    days = bool((stamps == stamps.normalize()).all())
    return {
        "values": [int(value) for value in stamps.as_unit("s").asi8],
        "unit": "day" if days else "second",
    }


def _day(label: object) -> str:
    """Write a date without its time when there is none."""
    if isinstance(label, pd.Timestamp) and label == label.normalize():
        return str(label.date())
    return str(label)


def _numbers(values: pd.Series, digits: int = DIGITS) -> list[float | None]:
    """Round to what a chart can show, and replace a missing value with ``None``."""
    array: npt.NDArray[np.float64] = values.to_numpy(dtype=float, na_value=np.nan)
    return [float(f"{value:.{digits}g}") if np.isfinite(value) else None for value in array]


def _plain(value: object) -> object:
    """Turn a setting into a value that JSON can hold."""
    if isinstance(value, np.generic):
        value = value.item()
    return value if isinstance(value, str | int | float) else _day(value)
