"""The site must show every page, and its pages must agree with each other and with the code.

The strict build of the documentation already checks the links between its pages.
"""

import re
import tomllib
from pathlib import Path

import pytest

import volatilitylab.core
import volatilitylab.dashboard
import volatilitylab.forecasting
import volatilitylab.market_data
import volatilitylab.regimes
import volatilitylab.volatility

ROOT = Path(__file__).parents[2]
DOCS = ROOT / "docs"
MODULES = (
    volatilitylab.core,
    volatilitylab.dashboard,
    volatilitylab.forecasting,
    volatilitylab.market_data,
    volatilitylab.regimes,
    volatilitylab.volatility,
)


def read(name: str) -> str:
    return (DOCS / name).read_text(encoding="utf-8")


def pages(entries: list) -> list[str]:
    """Files of a navigation, whose sections hold other entries."""
    found = []
    for entry in entries:
        for target in entry.values():
            found += pages(target) if isinstance(target, list) else [target]
    return found


def test_the_navigation_has_every_page_once() -> None:
    config = tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))
    shown = pages(config["project"]["nav"])
    assert sorted(shown) == sorted(path.name for path in DOCS.glob("*.md"))


def test_the_api_has_every_public_module() -> None:
    reference = "".join(path.read_text(encoding="utf-8") for path in DOCS.glob("api-*.md"))
    assert sorted(re.findall(r"^::: (\S+)$", reference, re.MULTILINE)) == [
        module.__name__ for module in MODULES
    ]


def test_the_api_overview_names_things_that_exist() -> None:
    public = {name for module in MODULES for name in module.__all__}
    rows = re.findall(r"^\| \[`volatilitylab.*", read("api.md"), re.MULTILINE)
    named = {name for row in rows for name in re.findall(r"`(\w+)`", row.split("|")[3])}
    assert len(rows) == len(MODULES)
    assert named <= public


@pytest.mark.skipif(
    not (ROOT / "benchmarks").exists(), reason="the source package leaves out some linked files"
)
def test_the_links_to_the_repository_lead_to_a_file() -> None:
    link = re.compile(r"github\.com/aminecogno69/VolatilityLab/(?:blob|tree)/main/([^)#\s]+)")
    linked = {path for page in DOCS.glob("*.md") for path in link.findall(page.read_text("utf-8"))}
    assert linked
    assert not [path for path in linked if not (ROOT / path).exists()]


def test_the_limits_quote_the_page_on_the_tests() -> None:
    """The shares of false gaps are those of the table "Usual models"."""
    names = {
        "The level of volatility changes every two years or so": "A level that changes",
        "One level": "One level",
        "Two speeds, one fast and one slow": "Two speeds",
    }
    limits, tests = read("limitations.md"), read("accuracy-tests.md")
    for shown, name in names.items():
        quoted = re.search(rf"^\| {shown} \| (\S+) \| (\S+) \|$", limits, re.MULTILINE)
        assert quoted
        for value, forecasts in zip(quoted.groups(), ("1,000", "4,000"), strict=True):
            row = re.search(rf"^\| {name}, {forecasts} .*$", tests, re.MULTILINE)
            assert row
            assert row.group().split("|")[5].strip() == value

    shared = re.search(
        r"^\| Precise, 139 days +\| (\S+) .*$", tests.split("### Errors that both")[1], re.M
    )
    assert shared
    assert f"halves in 139 days, {shared.group(1)} of its answers" in limits
