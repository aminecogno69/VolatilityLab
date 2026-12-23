"""Where a warning should point."""

import sys


def caller_level() -> int:
    """Stack level of the first frame outside this package, for readable warnings."""
    level, frame = 1, sys._getframe(1)
    while frame.f_back is not None and frame.f_globals.get("__name__", "").startswith(
        "volatilitylab."
    ):
        level, frame = level + 1, frame.f_back
    return level
