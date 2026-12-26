"""A browser draws the demonstration page."""

import html
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from volatilitylab.dashboard import write_dashboard

ROOT = Path(__file__).parents[2]
WORDS = {"title": "A benchmark", "source": "Tests", "limits": ["Not a real market"]}
NAMES = ("google-chrome", "chromium", "chromium-browser", "chrome")
BROWSER = next(filter(None, map(shutil.which, NAMES)), None)

# The CI sets this variable, so that a missing browser is a failure there and not a skipped test.
REQUIRED = os.environ.get("VOLATILITYLAB_BROWSER") == "required"

pytestmark = pytest.mark.skipif(
    BROWSER is None and not REQUIRED, reason="no Chrome or Chromium on this computer"
)

# Choose every option of every menu of the benchmark, as a reader would, and note each cell.
READ_EVERY_VIEW = """
<script>
{
  const section = document.getElementById("benchmark");
  const menus = () => [...section.querySelectorAll("select")];
  const ink = (node) => getComputedStyle(node).backgroundColor;
  const all = (query) => [...section.querySelectorAll(query)];
  const cells = [];
  const views = [];
  const walk = (k) => {
    if (k < menus().length) {
      for (let i = 0; i < menus()[k].options.length; i += 1) {
        const menu = menus()[k];
        menu.selectedIndex = i;
        menu.dispatchEvent(new Event("change"));
        walk(k + 1);
      }
      return;
    }
    const chosen = menus().slice(1).map((menu) => menu.selectedOptions[0].textContent);
    const legend = Object.fromEntries(
      all(".meaning .swatch").map((node) => [node.parentNode.textContent, ink(node)]),
    );
    views.push({
      legend,
      reasons: all("details li").map((node) => node.textContent),
      text: section.querySelector("p.meaning").textContent,
      cells: all("tbody td").length,
      references: all("tbody td").filter((cell) => /reference/.test(cell.textContent)).length,
    });
    const heads = [...section.querySelectorAll("thead th")].map((node) => node.firstChild.data);
    for (const row of section.querySelectorAll("tbody tr")) {
      [...row.cells].slice(1).forEach((cell, column) => cells.push({
        chosen,
        across: heads[column + 1],
        model: row.cells[0].textContent,
        tone: cell.className,
        ink: ink(cell),
        lines: [...cell.childNodes].map((node) => node.textContent),
      }));
    }
  };
  walk(1); // the first menu only turns the table
  const note = document.createElement("pre");
  note.id = "cells";
  all("button").find((node) => node.textContent === "Score").click();
  const scores = all("tbody td").map((cell) => [cell.className, cell.textContent]);
  note.textContent = JSON.stringify({ cells, views, scores });
  document.body.append(note);
}
</script>
"""


def _draw(folder: Path, content: str) -> str:
    """Open a page in a browser, and give what it holds as soon as it is loaded."""
    assert BROWSER, "the CI needs Chrome or Chromium: these tests must not be skipped there"
    page = folder / "page.html"
    page.write_text(content, encoding="utf-8")
    # The page is a local file made by this test, and some computers have no sandbox to offer.
    options = ["--headless", "--no-sandbox", "--disable-gpu", f"--user-data-dir={folder / 'me'}"]
    # No network at all: the page must not need one.
    options += ["--no-proxy-server", "--host-resolver-rules=MAP * ~NOTFOUND", "--no-first-run"]
    return subprocess.run(
        [str(BROWSER), *options, "--window-size=1280,900", "--dump-dom", page.as_uri()],
        check=True,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    ).stdout


@pytest.fixture(scope="module")
def demonstration(tmp_path_factory: pytest.TempPathFactory) -> str:
    page = tmp_path_factory.mktemp("dashboard") / "demo.html"
    subprocess.run([sys.executable, "-m", "volatilitylab.dashboard", str(page)], check=True)
    return page.read_text(encoding="utf-8")


def test_a_browser_draws_the_demonstration(demonstration: str, tmp_path: Path) -> None:
    drawn = _draw(tmp_path, demonstration)

    # The script sets this at its very end, so nothing failed before.
    assert 'data-state="drawn"' in drawn
    body = drawn[drawn.index("<main") : drawn.index("</main>")]
    seen = " ".join(html.unescape(re.sub("<[^>]+>", " ", body)).split())
    for text in (
        "Nothing here is a result on a real market.",
        "How do the models compare with GARCH(1,1)?",
        "5-minute variance, rescaled before each forecast",
        "Forecast and measured volatility",
        "When does the gap with GARCH(1,1) build up?",
        "Volatility regimes",
        "Benchmark results",
        "Every forecast only uses the returns known on its date.",
    ):
        assert text in seen
    assert body.count('<path d="M') >= 4 + 1 + 3 + 1  # forecasts, measures, gaps and regimes
    assert not re.search(r"\b(undefined|NaN|null|Infinity)\b", seen)


def test_the_charts_are_there_when_the_page_says_so(demonstration: str, tmp_path: Path) -> None:
    """Whoever reads or prints the page once it is loaded does not wait for its first frame."""
    never = "<script>window.ResizeObserver = class { observe() {} };</script>"
    drawn = _draw(tmp_path, demonstration.replace("<head>", "<head>" + never, 1))

    assert never in drawn
    assert 'data-state="drawn"' in drawn
    assert drawn.count('<path d="M') >= 4 + 1 + 3 + 1


def _seen(folder: Path, results: pd.DataFrame) -> dict:
    """Every cell and every legend that a reader can see in the tables of a benchmark."""
    page = write_dashboard(folder / "benchmark.html", **WORDS, results=results)
    text = page.read_text(encoding="utf-8").replace("</body>", READ_EVERY_VIEW + "</body>")
    drawn = _draw(folder, text)
    note = re.search(r'<pre id="cells">(.*?)</pre>', drawn, re.DOTALL)
    assert not re.search(r"\b(undefined|NaN|null|Infinity)\b", note[1])
    return json.loads(html.unescape(note[1]))


def test_the_published_benchmark_only_colours_the_gaps_of_compare(tmp_path: Path) -> None:
    """Version 0.3.0 coloured 289 cells with QLIKE and 164 with the MSE, from one p-value."""
    results = pd.read_csv(ROOT / "experiments/volatility_forecasting/published/results.csv")
    seen = _seen(tmp_path, results)
    cells = seen["cells"]
    assert len(cells) == len(results)

    coloured = Counter((each["chosen"][-1], each["tone"]) for each in cells if each["tone"])
    assert coloured == {("QLIKE", "gain"): 52, ("QLIKE", "loss"): 106}
    gaps = results[results["answer"] == "gap"]
    names = ["asset", "estimation", "horizon", "period", "loss", "model"]
    expected = {
        (*map(str, row[:-1]), "gain" if row[-1] < 0 else "loss")
        for row in gaps[[*names, "difference"]].itertuples(index=False, name=None)
    }
    shown = {
        (
            each["across"],
            each["chosen"][0],
            each["chosen"][1].split()[0],
            each["chosen"][2],
            each["chosen"][3].lower(),
            each["model"],
            each["tone"],
        )
        for each in cells
        if each["tone"]
    }
    assert shown == expected
    for each in cells:
        assert bool(each["tone"]) == each["lines"][-1].startswith("gap found")

    # The colours that the browser paints: blue for a lower loss, red for a higher one.
    painted = {(each["tone"], each["ink"]) for each in cells}
    blue, red = "rgb(220, 235, 253)", "rgb(253, 227, 225)"
    assert painted == {("gain", blue), ("loss", red), ("", "rgba(0, 0, 0, 0)")}
    meanings = {
        (words.split(" than ")[0], ink)
        for view in seen["views"]
        for words, ink in view["legend"].items()
    }
    assert meanings == {("Gap found, lower loss", blue), ("Gap found, higher loss", red)}
    for view in seen["views"]:
        count = view["cells"] - view["references"]
        assert f"This view shows {count} of the 1,800 comparisons" in view["text"]
    reasons = [text for view in seen["views"] for text in view["reasons"]]
    assert len(reasons) == (results["answer"] == "not reliable").sum()
    assert not any(tone for tone, _ in seen["scores"])


def test_a_browser_shows_every_verdict_in_words(tmp_path: Path) -> None:
    """The colour is never alone, and a small p-value alone gives none."""
    cases = {
        "lower": (-0.1, 0.01, 2000, "gap", "gap found: lower loss"),
        "higher": (0.1, 0.01, 2000, "gap", "gap found: higher loss"),
        "none": (-0.1, 0.5, 2000, "no gap", "no gap found"),
        "short": (-0.1, 0.0001, 500, "not reliable", "not reliable: too few forecasts"),
        "shorter": (-0.1, 0.0001, 200, "not reliable", "not tested: too few forecasts"),
        "unknown": (-0.1, 0.0001, 2000, "not reliable", "not reliable: reason not given"),
        "unread": (-0.1, 0.0001, 2000, None, "not checked"),
    }
    names = ["difference", "p_value", "forecasts", "answer"]
    rows = [{"case": "same", "horizon": 1, "model": "one", "score": 1.0}]
    for case, (*values, _) in cases.items():
        shared = {"case": case, "horizon": 1}
        rows += [
            shared | {"model": "one", "score": 1.0},
            shared | {"model": "two", "score": 0.9} | dict(zip(names, values, strict=True)),
        ]
    shown = {
        (each["across"], each["model"]): each
        for each in _seen(tmp_path, pd.DataFrame(rows))["cells"]
    }
    assert shown["same", "one"]["lines"] == ["reference"]
    assert shown["same", "two"]["lines"] == ["no score"]
    for case, (_, p_value, _, _, text) in cases.items():
        cell = shown[case, "two"]
        tone = {"lower": "gain", "higher": "loss"}.get(case, "")
        assert (cell["tone"], cell["lines"][-1]) == (tone, text)
        assert cell["lines"][1] == ("p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}")
