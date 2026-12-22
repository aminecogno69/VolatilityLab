"""Where a dataset comes from and what was assumed while reading it."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True, slots=True)
class Provenance:
    """Origin of a dataset.

    ``source_sha256`` is the hash of the original file, when there is one.
    """

    source: str
    request: tuple[tuple[str, str], ...]
    ingested_at: pd.Timestamp
    license_note: str = "not declared"
    source_sha256: str | None = None
    assumptions: tuple[str, ...] = ()
