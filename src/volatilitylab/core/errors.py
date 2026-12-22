"""Exceptions and warnings shared by every module."""


class VolatilityLabError(Exception):
    """Base class for every error raised on purpose by VolatilityLab."""


class DataError(VolatilityLabError):
    """Input data is malformed, ambiguous or unusable."""


class TimestampError(DataError):
    """A timestamp is missing, ambiguous or outside its plausible range."""


class SnapshotError(VolatilityLabError):
    """A stored snapshot is missing or no longer matches its hashes."""


class ModelError(VolatilityLabError):
    """A model cannot be fitted or cannot produce the requested forecast."""


class ConvergenceError(ModelError):
    """The optimiser stopped without reaching a solution."""


class AssumptionWarning(UserWarning):
    """A value was assumed because the caller did not provide it."""


class DataQualityWarning(UserWarning):
    """Imported data has issues listed in its quality report."""


class ModelWarning(UserWarning):
    """A model was fitted, but the result needs attention."""
