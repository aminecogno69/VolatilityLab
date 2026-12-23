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


@pytest.mark.skipif(BROWSER is None, reason="no Chrome or Chromium on this computer")
def test_a_browser_draws_the_demonstration(tmp_path: Path) -> None:
    page = tmp_path / "demo.html"
    subprocess.run([sys.executable, "-m", "volatilitylab.dashboard", str(page)], check=True)
    # The page is a local file made by this test, and some computers have no sandbox to offer.
    options = ["--headless", "--no-sandbox", "--disable-gpu", f"--user-data-dir={tmp_path / 'me'}"]
    # No network at all: the page must not need one.
    options += ["--no-proxy-server", "--host-resolver-rules=MAP * ~NOTFOUND", "--no-first-run"]
    drawn = subprocess.run(
        [BROWSER, *options, "--window-size=1280,900", "--dump-dom", page.as_uri()],
        check=True,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    ).stdout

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
