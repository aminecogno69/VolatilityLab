"""Walk-forward evaluation of volatility models."""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
import pandas as pd

from volatilitylab.core.callers import FILTERS
from volatilitylab.core.errors import ConvergenceError, ModelError, ModelWarning
from volatilitylab.core.forecasts import FittedVolatilityModel, VolatilityModel
from volatilitylab.core.measures import check_dates
from volatilitylab.core.returns import annualisation, checked, positive_integer, steps
from volatilitylab.forecasting.accuracy import (
    CAUTIOUS_DEGREES,
    LOSSES,
    Comparison,
    DieboldMariano,
    Loss,
    ModelConfidenceSet,
    SubsamplingTest,
    diebold_mariano,
    model_confidence_set,
    remembered,
    subsampling_test,
)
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
    ``measured`` holds the proxy of each period that the forecasts cover, and ``factors`` what
    multiplied it for each forecast, if it was rescaled.
    """

    forecasts: pd.DataFrame
    realized: pd.Series
    horizon: int
    train_size: int
    expanding: bool
    refit_every: int
    periods_per_year: int | None
    measured: pd.Series | None = None
    factors: pd.Series | None = None

    def between(self, start: str | None = None, end: str | None = None) -> Evaluation:
        """Keep the forecasts made from ``start`` to ``end``, both included."""
        forecasts = self.forecasts.loc[start:end]
        if forecasts.empty:
            raise ModelError(f"no forecast was made from {start} to {end}")
        measured, factors = self.measured, self.factors
        if measured is not None:
            position = self.forecasts.index.get_indexer(forecasts.index[:1])[0]
            measured = measured.iloc[position : position + len(forecasts) + self.horizon - 1]
        return replace(
            self,
            forecasts=forecasts,
            realized=self.realized.loc[start:end],
            measured=measured,
            factors=None if factors is None else factors.loc[start:end],
        )

    @property
    def proxy(self) -> str:
        """Name of the proxy the forecasts are compared with."""
        return str(self.realized.name)

    def losses(self, loss: Loss = "qlike", *, by_period: bool = False) -> pd.DataFrame:
        """Loss of each forecast, with ``qlike`` or ``mse``.

        With ``by_period``, there is one row per period instead. Each forecast gives an equal
        share of its loss to every period that it covers, measured on this period alone. The
        gaps between models keep the same sum, but horizons no longer make them overlap.
        """
        if loss not in LOSSES:
            raise ModelError(f"unknown loss {loss!r}, use one of {sorted(LOSSES)}")
        if not by_period:
            realized = self.realized.to_numpy()[:, None]
            table: pd.DataFrame = LOSSES[loss](realized, self.forecasts)
            return table
        if self.measured is None:
            raise ModelError("this evaluation does not hold the proxy of each period")
        ahead = np.lib.stride_tricks.sliding_window_view(self.measured.to_numpy(), self.horizon)
        if self.factors is not None:
            ahead = ahead * self.factors.to_numpy()[:, None]
        periods = np.add.outer(np.arange(len(ahead)), np.arange(self.horizon)).ravel()
        shares = {
            model: LOSSES[loss](ahead, forecast.to_numpy()[:, None]).ravel() / self.horizon
            for model, forecast in self.forecasts.items()
        }
        return pd.DataFrame(
            {model: np.bincount(periods, share) for model, share in shares.items()},
            index=self.measured.index,
        )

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

    def compare(self, first: str, second: str) -> Comparison:
        """Say whether two models have a different QLIKE, or that the data cannot tell.

        It asks :meth:`diebold_mariano`, the same test with ``degrees=8``, and
        :meth:`subsampling_test`. Statistical inference is not reliable when there are fewer than
        1,000 forecasts, when the gap between the two forecasts lasts too long for this number, or
        when one test finds a gap at 5% and another does not.

        Raises:
            ModelError: A name is unknown, or the forecasts are too few for one of the tests.
        """
        usual = self.diebold_mariano(first, second)
        memory, lag = remembered(self.forecasts[first], self.forecasts[second])
        return Comparison(
            usual=usual,
            cautious=self.diebold_mariano(first, second, degrees=CAUTIOUS_DEGREES),
            blocks=self.subsampling_test(first, second),
            memory=memory,
            lag=lag,
        )

    def diebold_mariano(
        self, first: str, second: str, loss: Loss = "qlike", *, degrees: int | None = None
    ) -> DieboldMariano:
        """Test whether two models have the same expected loss.

        ``degrees=8`` gives fewer false gaps when the gaps between two models last for months,
        but misses more real ones.
        """
        self._check_names(first, second)
        losses = self.losses(loss)
        return diebold_mariano(
            losses[first],
            losses[second],
            horizon=self.horizon,
            first=first,
            second=second,
            loss=loss,
            degrees=degrees,
        )

    def subsampling_test(self, first: str, second: str, loss: Loss = "qlike") -> SubsamplingTest:
        """Test whether two models have the same expected loss, even with extreme returns.

        This second opinion on :meth:`diebold_mariano` gives fewer false gaps when returns are
        extreme, but misses more real ones. It uses the losses of each period.
        """
        self._check_names(first, second)
        shares = self.losses(loss, by_period=True)
        found = subsampling_test(
            shares[first],
            shares[second],
            horizon=self.horizon,
            first=first,
            second=second,
            loss=loss,
        )
        losses = self.losses(loss)
        difference = float((losses[first] - losses[second]).mean())
        return replace(found, mean_difference=difference, observations=len(losses))

    def confidence_set(
        self, loss: Loss = "qlike", level: float = 0.90, *, degrees: int | None = None
    ) -> ModelConfidenceSet:
        """Find the models that could be the best one.

        ``degrees`` has the same role as in :meth:`diebold_mariano`.
        """
        return model_confidence_set(
            self.losses(loss), horizon=self.horizon, level=level, loss=loss, degrees=degrees
        )

    def _check_names(self, *names: str) -> None:
        unknown = [name for name in names if name not in self.forecasts]
        if unknown:
            raise ModelError(f"no model named {unknown[0]!r}, use one of {list(self.forecasts)}")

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


@dataclass(frozen=True, slots=True, eq=False)
class RollingForecasts:
    """Forecasts of several models at the same dates, not compared with anything yet.

    ``variance`` has one row per date, and one column per model and step. A row only uses the
    returns up to its date.
    """

    variance: pd.DataFrame
    returns: pd.Series
    train_size: int
    expanding: bool
    refit_every: int

    @property
    def horizon(self) -> int:
        """Number of periods each forecast covers."""
        return len(self.variance.columns.unique("step"))

    def evaluate(
        self,
        proxy: pd.Series | None = None,
        *,
        horizon: int | None = None,
        rescale: bool = False,
    ) -> Evaluation:
        """Compare the forecasts with what happened next.

        Args:
            proxy: Variance of each period, measured after the fact. Its name appears in every
                report. Squared returns by default.
            horizon: Number of periods to compare, all of them by default.
            rescale: Give the proxy the level of the squared returns. Each forecast has its own
                factor, the ratio of their means over the returns it could use: the last
                ``train_size``, or all of them if ``expanding``. Later data never change it.

        Raises:
            ModelError: The proxy is unusable, or the forecasts do not reach the horizon.
        """
        horizon = self.horizon if horizon is None else positive_integer("horizon", horizon)
        if horizon > self.horizon:
            raise ModelError(f"the forecasts only cover {self.horizon} periods, not {horizon}")
        proxy = squared_returns(self.returns) if proxy is None else proxy
        measured = _measured(proxy, self.returns.index)
        windows = np.lib.stride_tricks.sliding_window_view(measured.to_numpy(), horizon)
        realized = windows[self.train_size :].mean(axis=1)
        name, factors = measured.name, None
        if rescale:
            level = self._past_mean(self.returns**2) / self._past_mean(measured)
            factors = level.iloc[: len(realized)]
            realized = realized * factors.to_numpy()
            name = f"{name}, rescaled before each forecast"
        known = self.variance.iloc[: len(realized)]
        return Evaluation(
            forecasts=pd.DataFrame(
                {
                    model: known[[model]].iloc[:, :horizon].mean(axis=1)
                    for model in known.columns.unique("model")
                }
            ),
            realized=pd.Series(realized, index=known.index, name=name),
            horizon=horizon,
            train_size=self.train_size,
            expanding=self.expanding,
            refit_every=self.refit_every,
            periods_per_year=annualisation(self.returns),
            measured=measured.iloc[self.train_size :],
            factors=factors,
        )

    def _past_mean(self, values: pd.Series) -> pd.Series:
        """Mean over the returns that each forecast could use."""
        used = values.expanding() if self.expanding else values.rolling(self.train_size)
        mean: pd.Series = used.mean().iloc[self.train_size - 1 :]
        return mean


def walk_forward(
    models: Sequence[VolatilityModel],
    returns: pd.Series,
    *,
    horizon: int = 1,
    train_size: int = 1000,
    expanding: bool = True,
    refit_every: int = 21,
) -> RollingForecasts:
    """Make the forecasts each model would have made in the past.

    At each date, every model forecasts the next ``horizon`` periods from the returns known
    at that date. The first forecast comes after ``train_size`` returns, and the last one
    after the last return.

    Args:
        models: Models to compare.
        returns: Decimal log returns, without missing values.
        horizon: Number of periods each forecast covers.
        train_size: Number of returns before the first forecast.
        expanding: Estimate on every past return if true, or on the last ``train_size``.
        refit_every: Periods between two estimations. In between, the parameters stay the
            same and the models read the new returns. They also stay the same, with a
            ``ModelWarning``, when an estimation does not converge.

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

    ends = range(train_size, len(values) + 1)
    tables = [_forecasts(model, values, ends, horizon, expanding, refit_every) for model in models]
    return RollingForecasts(
        variance=pd.DataFrame(
            np.hstack(tables),
            index=values.index[train_size - 1 :],
            columns=pd.MultiIndex.from_product([names, steps(horizon)], names=["model", "step"]),
        ),
        returns=values,
        train_size=train_size,
        expanding=expanding,
        refit_every=refit_every,
    )


def _forecasts(
    model: VolatilityModel,
    returns: pd.Series,
    ends: range,
    horizon: int,
    expanding: bool,
    refit_every: int,
) -> npt.NDArray[np.float64]:
    """Variance at each date and step. ``ends`` counts the returns known at each date."""
    tables = []
    failed: list[str] = []
    warned: list[str] = []
    fitted: FittedVolatilityModel | None = None
    starts = ends[::refit_every]
    for first in starts:
        begin = 0 if expanding else first - ends.start
        dates = min(refit_every, ends.stop - first)
        origin = _date(returns.index[first - 1])
        given: list[str] = []
        try:
            with _collecting(given):
                try:
                    fitted = model.fit(returns.iloc[begin:first])
                except ConvergenceError as error:
                    if fitted is None:
                        raise
                    fitted = fitted.apply(returns.iloc[begin:first])
                    failed.append(f"{origin}: {error}")
                latest = fitted.apply(returns.iloc[begin : first + dates - 1])
                table = latest.rolling_forecast(horizon, dates).to_numpy(dtype=float)
                if table.shape != (dates, horizon):
                    raise ModelError(
                        f"expected {dates} dates and {horizon} steps, got {table.shape}"
                    )
                if not (np.isfinite(table) & (table > 0)).all():
                    raise ModelError("a forecast is not positive and finite")
                # The later returns must not change a forecast made before them.
                for date in sorted({0, dates // 2}):
                    known = fitted.apply(returns.iloc[begin : first + date]) if date else fitted
                    alone = known.rolling_forecast(horizon, 1).to_numpy(dtype=float)
                    if not np.allclose(table[date], alone, rtol=1e-6, atol=0):
                        raise ModelError(
                            "a rolling forecast uses returns that were not known yet, or changes "
                            "from one call to the next"
                        )
        except ModelError as error:
            error.add_note(f"{model.name}, estimated on returns up to {origin}")
            raise
        warned += [f"{origin}: {message}" for message in given[:1]]
        tables.append(table)
    for messages, what in (
        (failed, "failed and kept the previous parameters"),
        (warned, "gave a warning"),
    ):
        if messages:
            warnings.warn(
                f"{model.name}: {len(messages)} of {len(starts)} estimations {what}, "
                f"the first one on {messages[0]}",
                ModelWarning,
                stacklevel=3,
            )
    return np.concatenate(tables)


@contextmanager
def _collecting(messages: list[str]) -> Iterator[None]:
    """Put the warnings of a model in a list, instead of showing the same one at each estimation."""
    with FILTERS, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ModelWarning)
        yield
    for item in caught:
        if issubclass(item.category, ModelWarning):
            messages.append(str(item.message))
        else:
            warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)


def _measured(proxy: pd.Series, index: pd.Index) -> pd.Series:
    if not isinstance(proxy, pd.Series) or proxy.name is None:
        raise ModelError("the proxy must be a pandas Series with a name, shown in every report")
    check_dates(proxy, index)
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
