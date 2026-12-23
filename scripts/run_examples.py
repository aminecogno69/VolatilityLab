"""Run the Python examples of the README and of the documentation, and check the output they show.

    uv run scripts/run_examples.py README.md docs/*.md

The examples of one page share their names, in the order of the page. They run in an empty folder,
so they can write files there. A ``text`` block right after an example is the output that it must
print: the words and the whole numbers must be the same, and the decimal numbers may differ by 1%,
because the last digits of an estimate depend on the processor.
"""

import contextlib
import io
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FENCES = re.compile(r"^```(\w*)\n(.*?)^```$", re.DOTALL | re.MULTILINE)
DECIMAL = re.compile(r"-?\d+\.\d+(?:e[-+]?\d+)?")


def same(shown: str, printed: str) -> bool:
    """Tell whether two outputs have the same words and nearly the same decimal numbers."""
    if DECIMAL.sub("#", shown).split() != DECIMAL.sub("#", printed).split():
        return False
    pairs = zip(DECIMAL.findall(shown), DECIMAL.findall(printed), strict=True)
    return all(math.isclose(float(one), float(two), rel_tol=0.01) for one, two in pairs)


def run(page: Path) -> int:
    """Execute every example of a page in one namespace, and compare the output shown after each."""
    names: dict[str, object] = {}
    printed, examples = None, 0
    for kind, block in FENCES.findall(page.read_text(encoding="utf-8")):
        if kind == "python":
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(compile(block, str(page), "exec"), names)
            printed, examples = output.getvalue(), examples + 1
        elif kind == "text" and printed is not None:
            if not same(block, printed):
                raise SystemExit(f"{page} shows:\n{block}\nthe code prints:\n{printed}")
            printed = None
    return examples


def main() -> None:
    """Run the pages given as arguments, or the README."""
    pages = [Path(page).resolve() for page in sys.argv[1:]] or [ROOT / "README.md"]
    total = 0
    for page in pages:
        begun = time.perf_counter()
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
            os.symlink(ROOT / "experiments", "experiments")  # the published scores
            examples = run(page)
        total += examples
        print(f"{page.name}: {examples} examples, {time.perf_counter() - begun:.0f} s")
    if not total:
        raise SystemExit("no Python example found")


if __name__ == "__main__":
    main()
