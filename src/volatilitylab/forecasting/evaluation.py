"""Walk-forward evaluation of volatility models."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from math import isclose

import numpy as np
import pandas as pd

from volatilitylab.core.errors import ModelError, ModelWarning
from volatilitylab.core.forecasts import FittedVolatilityModel, VolatilityModel
from volatilitylab.core.returns import annualisation, checked, positive_integer
from volatilitylab.forecasting.accuracy import LOSSES, DieboldMariano, Loss, diebold_mariano
from volatilitylab.forecasting.proxies import squared_returns

FORMATS = {
    "qlike": "{:.4f}".format,
    "mse": "{:.3e}".format,
    "mae_volatility": "{:.4f}".format,
    "rmse_volatility": "{:.4f}".format,
}


@dataclass(frozen=True, slots=True, eq=False)
class Evaluation:
    """Out-of-sample forecasts of several models, next to what happened.

    ``forecasts`` has one column per model and ``realized`` holds the proxy. Both are mean
    variances per period over the horizon, indexed by the last return a forecast could use.
    """

    forecasts: pd.DataFrame
    realized: pd.Series
    horizon: int
    train_size: int
    expanding: bool
    refit_every: int
    periods_per_year: int | None

    @property
    def proxy(self) -> str:
        """Name of the proxy the forecasts are compared with."""
        return str(self.realized.name)

    def losses(self, loss: Loss = "qlike") -> pd.DataFrame:
        """Loss of each forecast, with ``qlike`` or ``mse``."""
        if loss not in LOSSES:
            raise ModelError(f"unknown loss {loss!r}, use one of {sorted(LOSSES)}")
        realized = self.realized.to_numpy()[:, None]
        table: pd.DataFrame = LOSSES[loss](realized, self.forecasts)
        return table

    def scores(self) -> pd.DataFrame:
        """Average errors, best QLIKE first.

        Only ``qlike`` and ``mse`` rank models: a noisy proxy distorts errors on volatility.
        ``mae_volatility`` and ``rmse_volatility`` are annualised when the returns say how.
        """
        scale = self.periods_per_year or 1
        volatility = (self.forecasts * scale) ** 0.5
        errors = volatility.sub((self.realized * scale) ** 0.5, axis=0)
        table = pd.DataFrame(
            {
                "qlike": self.losses("qlike").mean(),
                "mse": self.losses("mse").mean(),
                "mae_volatility": errors.abs().mean(),
                "rmse_volatility": (errors**2).mean() ** 0.5,
            }
        )
        return table.sort_values("qlike")

    def diebold_mariano(self, first: str, second: str, loss: Loss = "qlike") -> DieboldMariano:
        """Test whether two models have the same expected loss."""
        unknown = [name for name in (first, second) if name not in self.forecasts]
        if unknown:
            raise ModelError(f"no model named {unknown[0]!r}, use one of {list(self.forecasts)}")
        losses = self.losses(loss)
        return diebold_mariano(
            losses[first],
            losses[second],
            horizon=self.horizon,
            first=first,
            second=second,
            loss=loss,
        )

    def __str__(self) -> str:
        dates = [_date(self.forecasts.index[position]) for position in (0, -1)]
        sample = "all past returns, at least" if self.expanding else "the last"
        unit = (
            f"annualised with {self.periods_per_year} periods"
            if self.periods_per_year
            else "per period"
        )
        return "\n".join(
            [
                f"{len(self.forecasts)} forecasts from {dates[0]} to {dates[1]}, "
                f"horizon {self.horizon}",
                f"Proxy: {self.proxy}",
                f"Estimation: every {self.refit_every} periods, on {sample} {self.train_size}",
                f"Volatility errors: {unit}",
                "",
                self.scores().to_string(formatters=FORMATS),
            ]
        )


def walk_forward(
    models: Sequence[VolatilityModel],
    returns: pd.Series,
    *,
    proxy: pd.Series | None = None,
    horizon: int = 1,
    train_size: int = 1000,
    expanding: bool = True,
    refit_every: int = 21,
) -> Evaluation:
    """Compare models on periods they have not seen.

    At each date, every model forecasts the next ``horizon`` periods from the returns known
    at that date. The first forecast comes after ``train_size`` returns.

    Args:
        models: Models to compare.
        returns: Decimal log returns, without missing values.
        proxy: Variance of each period, measured after the fact. Its name appears in every
            report. Squared returns by default.
        horizon: Number of periods each forecast covers.
        train_size: Number of returns before the first forecast.
        expanding: Estimate on every past return if true, or on the last ``train_size``.
        refit_every: Periods between two estimations. In between, the parameters stay the
            same and the models read the new returns.

    Raises:
        ModelError: The settings or the data are unusable, or a model fails.
    """
    positive_integer("horizon", horizon)
    positive_integer("train_size", train_size)
    positive_integer("refit_every", refit_every)
    names = [model.name for model in models]
    if not names:
        raise ModelError("pass at least one model")
    repeated = [name for name in names if names.count(name) > 1]
    if repeated:
        raise ModelError(f"two models are named {repeated[0]}")
    values = checked(returns, train_size + horizon)
    measured = _measured(squared_returns(values) if proxy is None else proxy, values.index)

    ends = range(train_size, len(values) - horizon + 1)
    origins = values.index[train_size - 1 : len(values) - horizon]
    forecasts = {
        model.name: _forecasts(model, values, ends, horizon, expanding, refit_every)
        for model in models
    }
    windows = np.lib.stride_tricks.sliding_window_view(measured.to_numpy(), horizon)
    return Evaluation(
        forecasts=pd.DataFrame(forecasts, index=origins),
        realized=pd.Series(windows[train_size:].mean(axis=1), index=origins, name=measured.name),
        horizon=horizon,
        train_size=train_size,
        expanding=expanding,
        refit_every=refit_every,
        periods_per_year=annualisation(returns),
    )


def _forecasts(
    model: VolatilityModel,
    returns: pd.Series,
    ends: range,
    horizon: int,
    expanding: bool,
    refit_every: int,
) -> list[float]:
    """Mean variance forecast at each date. ``ends`` counts the returns known at each one."""
    means: list[float] = []
    warned: list[str] = []
    starts = ends[::refit_every]
    for first in starts:
        begin = 0 if expanding else first - ends.start
        dates = min(refit_every, ends.stop - first)
        try:
            fitted, messages = _estimated(model, returns.iloc[begin:first])
            warned += messages[:1]
            latest = fitted.apply(returns.iloc[begin : first + dates - 1])
            table = latest.rolling_forecast(horizon, dates).to_numpy(dtype=float)
            if not (np.isfinite(table) & (table > 0)).all():
                raise ModelError("a forecast is not positive and finite")
            # The later returns must not change a forecast made before them. Only step 1 is
            # compared, because it is never simulated.
            known = fitted.forecast(1).variance.iloc[0]
            if not isclose(table[0, 0], known, rel_tol=1e-6):
                raise ModelError("a rolling forecast uses returns that were not known yet")
        except ModelError as error:
            error.add_note(f"{model.name}, estimated on returns up to {returns.index[first - 1]}")
            raise
        means += table.mean(axis=1).tolist()
    if warned:
        warnings.warn(
            f"{model.name}: {len(warned)} of {len(starts)} estimations gave a warning, "
            f"the first one is '{warned[0]}'",
            ModelWarning,
            stacklevel=3,
        )
    return means


def _estimated(
    model: VolatilityModel, returns: pd.Series
) -> tuple[FittedVolatilityModel, list[str]]:
    """Fit a model, and return its warnings instead of showing one per estimation."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ModelWarning)
        fitted = model.fit(returns)
    messages = []
    for item in caught:
        if issubclass(item.category, ModelWarning):
            messages.append(str(item.message))
        else:
            warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
    return fitted, messages


def _measured(proxy: pd.Series, index: pd.Index) -> pd.Series:
    if not isinstance(proxy, pd.Series) or proxy.name is None:
        raise ModelError("the proxy must be a pandas Series with a name, shown in every report")
    aligned = proxy.reindex(index).astype(float)
    if not np.isfinite(aligned).all():
        raise ModelError(f"the proxy {proxy.name!r} is missing for some returns")
    if (aligned < 0).any():
        raise ModelError(f"the proxy {proxy.name!r} has negative values")
    return aligned


def _date(label: object) -> object:
    if isinstance(label, pd.Timestamp) and label == label.normalize():
        return label.date()
    return label
