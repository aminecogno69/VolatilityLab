"""The script that runs the examples of the documentation must notice a wrong output."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "run_examples.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("run_examples", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def page(folder, *blocks) -> Path:
    path = folder / "page.md"
    fences = [f"```{kind}\n{text}\n```" for kind, text in blocks]
    path.write_text("\n\n".join(fences), encoding="utf-8")
    return path


def test_the_examples_of_a_page_share_their_names(script, tmp_path) -> None:
    made = page(
        tmp_path,
        ("text", "a formula, which is not an output"),
        ("python", "a = 1.0001"),
        ("python", "print('a is', a)"),
        ("text", "a is 1.0"),
        ("text", "another formula"),
    )
    assert script.run(made) == 2


@pytest.mark.parametrize(
    "shown", ["a is 1.02 in 3 days", "b is 1.0 in 3 days", "a is 1.0 in 4 days", "a is 1.0"]
)
def test_a_wrong_output_is_found(script, tmp_path, shown) -> None:
    made = page(tmp_path, ("python", "print('a is 1.0 in 3 days')"), ("text", shown))
    with pytest.raises(SystemExit, match="the code prints"):
        script.run(made)
