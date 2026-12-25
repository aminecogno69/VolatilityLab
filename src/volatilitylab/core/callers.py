"""Where a warning should point, and who may change how warnings are shown."""

import sys
import threading

# The filters of ``warnings`` belong to the whole process. Two threads that change them at the same
# time can leave them changed for good, so each one holds this lock until it has put them back.
FILTERS = threading.RLock()


def caller_level() -> int:
    """Stack level of the first frame outside this package, for readable warnings."""
    level, frame = 1, sys._getframe(1)
    while frame.f_back is not None and frame.f_globals.get("__name__", "").startswith(
        "volatilitylab."
    ):
        level, frame = level + 1, frame.f_back
    return level
