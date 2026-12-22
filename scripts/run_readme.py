"""Run the Python examples of the README and check the output it shows."""

import contextlib
import io
import re
from pathlib import Path

README = Path(__file__).parents[1] / "README.md"
FENCES = re.compile(r"```(python|text)\n(.*?)```", re.DOTALL)


def main() -> None:
    """Execute every python block in one namespace, then compare any text block after it."""
    blocks = FENCES.findall(README.read_text(encoding="utf-8"))
    if not any(kind == "python" for kind, _ in blocks):
        raise SystemExit("no python example found in the README")
    namespace: dict[str, object] = {}
    printed = ""
    for kind, block in blocks:
        if kind == "text":
            if block != printed:
                raise SystemExit(f"the README shows:\n{block}\nthe code prints:\n{printed}")
            continue
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(block, str(README), "exec"), namespace)
        printed = output.getvalue()


if __name__ == "__main__":
    main()
