"""A browser draws the demonstration page."""

import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

NAMES = ("google-chrome", "chromium", "chromium-browser", "chrome")
BROWSER = next(filter(None, map(shutil.which, NAMES)), None)

pytestmark = pytest.mark.skipif(BROWSER is None, reason="no Chrome or Chromium on this computer")


def _draw(folder: Path, content: str) -> str:
    """Open a page in a browser, and give what it holds as soon as it is loaded."""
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
        "Which model forecasts better than GARCH(1,1)?",
        "5-minute variance, rescaled before each forecast",
        "Forecast and measured volatility",
        "When do the gains over GARCH(1,1) come?",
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
