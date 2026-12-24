"""The file that says how to cite VolatilityLab must name the version of the package."""

import tomllib
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def citation() -> dict[str, str]:
    lines = (ROOT / "CITATION.cff").read_text(encoding="utf-8").splitlines()
    pairs = (line.partition(": ") for line in lines if line[:1].isalpha())
    return {key: value.strip('"') for key, _, value in pairs}


def test_the_citation_names_the_version_and_the_licence_of_the_package(citation):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert citation["version"] == project["version"]
    assert citation["license"] == project["license"]


def test_the_citation_has_the_month_of_the_changelog(citation):
    released = date.fromisoformat(citation["date-released"])
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"\n## {citation['version']} ({released:%B %Y})\n" in changelog
