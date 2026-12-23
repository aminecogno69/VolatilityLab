"""Checksums and reading of archives with the layout of VOLARE. Every number is invented."""

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volatilitylab.core import DataError

FOLDER = Path(__file__).parents[2] / "experiments/volatility_forecasting"


@pytest.fixture
def scripts(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(FOLDER)
    import intraday_archives
    import intraday_synthetic

    return intraday_archives, intraday_synthetic


@pytest.fixture
def small(scripts, tmp_path: Path):
    """Two invented assets in one archive, with its checksum."""
    _, synthetic = scripts
    assets = [synthetic.Asset(name, 395, 0.01, "2020-01-01", 30) for name in ("AA", "BB")]
    table = pd.concat([synthetic.simulate(asset, seed) for seed, asset in enumerate(assets)])
    path = tmp_path / "realized_variance_stocks_20300101.zip"
    synthetic.pack(path, table.assign(index="INVENTED"))
    return path, hashlib.sha256(path.read_bytes()).hexdigest(), table


def test_each_measure_follows_its_definition(scripts) -> None:
    _, synthetic = scripts
    rng = np.random.default_rng(0)
    prices = np.vstack([np.r_[0, rng.standard_normal(30).cumsum() / 100] for _ in range(3)])
    found = synthetic.measures(prices)
    for day, path in enumerate(prices):
        grids = [np.diff(path[shift::5]) for shift in range(5)]
        returns = grids[0]
        assert found["rv5"][day] == pytest.approx(sum(r * r for r in returns))
        assert found["rv5_ss"][day] == pytest.approx(np.mean([sum(g**2) for g in grids]))
        assert found["rq5"][day] == pytest.approx(len(returns) / 3 * sum(r**4 for r in returns))
        products = [abs(returns[i] * returns[i - 1]) for i in range(1, len(returns))]
        assert found["bv5"][day] == pytest.approx(np.pi / 2 * sum(products))
        assert found["rsp5"][day] + found["rsn5"][day] == pytest.approx(found["rv5"][day])
        assert found["pr"][day] == pytest.approx((max(path) - min(path)) ** 2 / (4 * np.log(2)))
        assert found["close_price"][day] == pytest.approx(np.exp(path[-1]))


def test_an_archive_is_read_by_asset(scripts, small) -> None:
    archives, _ = scripts
    path, digest, table = small
    found = archives.read(path, digest)
    assert sorted(found) == ["AA", "BB"]
    expected = table[table["symbol"] == "BB"]
    np.testing.assert_allclose(found["BB"].table["rv5_ss"], expected["rv5_ss"])
    assert found["BB"].provenance.source_sha256 == digest
    assert "index" not in found["BB"].table


def test_a_changed_archive_is_never_opened(scripts, small, monkeypatch) -> None:
    archives, _ = scripts
    path, digest, _ = small
    path.write_bytes(path.read_bytes() + b" ")
    monkeypatch.setattr(archives.zipfile, "ZipFile", lambda *_: pytest.fail("opened"))
    with pytest.raises(DataError, match="does not match its SHA-256"):
        archives.read(path, digest)


def test_columns_that_the_study_needs_are_required(scripts, small, tmp_path: Path) -> None:
    archives, synthetic = scripts
    path = tmp_path / "other.zip"
    synthetic.pack(path, small[2].drop(columns=["bv5", "rv5_ss"]))
    with pytest.raises(DataError, match=r"missing columns: \['bv5', 'rv5_ss'\]"):
        archives.read(path, hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize("names", [[], ["a.csv", "b.csv"]])
def test_an_archive_has_exactly_one_table(scripts, tmp_path: Path, names: list[str]) -> None:
    archives, _ = scripts
    path = tmp_path / "odd.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("README.txt", "")
        for name in names:
            archive.writestr(name, "date\n")
    with pytest.raises(DataError, match=f"{len(names)} CSV files"):
        archives.read(path, hashlib.sha256(path.read_bytes()).hexdigest())


def test_an_archive_that_grows_too_much_is_refused(scripts, small, monkeypatch) -> None:
    archives, _ = scripts
    monkeypatch.setattr(archives, "LARGEST_TABLE", 100)
    with pytest.raises(DataError, match="larger than"):
        archives.read(*small[:2])


def test_checksums_are_read_from_both_formats(scripts, tmp_path: Path) -> None:
    archives, _ = scripts
    one, two = "a" * 64, "B" * 64
    text = tmp_path / "SHA256SUMS"
    text.write_text(f"{one}  first.zip\n{two} *second.zip\n\n")
    table = tmp_path / "files.csv"
    table.write_text(f"fichier,classe,octets,sha256\nfirst.zip,x,1,{one}\nsecond.zip,y,2,{two}\n")
    expected = {"first.zip": one, "second.zip": two.lower()}
    assert archives.checksums(text) == expected
    assert archives.checksums(table) == expected


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "no checksum"),
        ("abc  first.zip\n", "line 1"),
        (f"{'a' * 64}  x.zip\n{'b' * 64}  x.zip\n", "x.zip is listed twice"),
        (f"{'a' * 64}  ../x.zip\n", "plain file name"),
    ],
)
def test_unclear_checksums_are_refused(scripts, tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "SHA256SUMS"
    path.write_text(text)
    with pytest.raises(DataError, match=message):
        scripts[0].checksums(path)


def test_every_file_gets_a_status(scripts, tmp_path: Path) -> None:
    archives, _ = scripts
    for name in ("good.zip", "changed.zip", "extra.zip"):
        (tmp_path / name).write_text(name)
    good = hashlib.sha256(b"good.zip").hexdigest()
    listed = {"good.zip": good, "changed.zip": "0" * 64, "gone.zip": "1" * 64}
    assert archives.verify(tmp_path, listed) == {
        "good.zip": "ok",
        "changed.zip": "changed",
        "gone.zip": "missing",
        "extra.zip": "not listed",
    }


def test_private_files_stay_out_of_a_git_repository(scripts, tmp_path: Path) -> None:
    archives, _ = scripts
    archives.outside_git(tmp_path / "private")
    (tmp_path / "repository/.git").mkdir(parents=True)
    with pytest.raises(DataError, match="inside a Git repository"):
        archives.outside_git(tmp_path / "repository/data/new")
