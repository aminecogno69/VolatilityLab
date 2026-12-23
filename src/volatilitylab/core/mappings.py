"""Read-only mappings that can be copied and sent to another process.

Results show their numbers in a ``MappingProxyType``, which nobody can change by mistake. Python
cannot pickle one by itself, so a fitted model could not come back from a pool of processes.
"""

import copyreg
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any


def read_only(values: Mapping[Any, Any]) -> MappingProxyType[Any, Any]:
    """Return a copy of ``values`` that cannot be changed."""
    return MappingProxyType(dict(values))


def _reduced(mapping: MappingProxyType[Any, Any]) -> tuple[Any, ...]:
    return read_only, (dict(mapping),)


copyreg.pickle(MappingProxyType, _reduced)
