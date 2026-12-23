"""Archives with the layout of VOLARE: checksums first, then one table per asset.

The layout is the public one (Cipollini et al., 2026, https://arxiv.org/abs/2602.19732, table 12): a
zip file with a README and a CSV, one row per asset and day. VolatilityLab holds no VOLARE file, and
none may enter its repository.
"""

import csv
import hashlib
import io
import re
import zipfile
from pathlib import Path

import pandas as pd

from volatilitylab import RealizedMeasures
from volatilitylab.core import DataError

PRICES = ("open_price", "high_price", "low_price", "close_price")
NEEDED = {"date", "symbol", *PRICES, "pr", "rv5", "rv5_ss", "bv5", "rq5", "rsp5", "rsn5"}
LARGEST_TABLE = 500_000_000  # bytes, once unpacked
NOTE = "VOLARE, no published licence: private research, no redistribution"


def checksums(path: Path) -> dict[str, str]:
    """SHA-256 of each file, from the output of ``sha256sum`` or a CSV with a sha256 column."""
    lines = path.read_text(encoding="utf-8").splitlines()
    found: dict[str, str] = {}
    if lines and "sha256" in lines[0].lower().split(","):
        rows = [
            (number, row.get("fichier") or row.get("file") or "", row["sha256"] or "")
            for number, row in enumerate(csv.DictReader(lines), start=2)
        ]
    else:
        rows = []
        for number, line in enumerate(lines, start=1):
            if line.strip():
                digest, _, name = line.partition(" ")
                rows.append((number, name[1:] if name[:1] in " *" else name, digest))
    for number, name, digest in rows:
        if not name or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise DataError(f"{path.name}, line {number}: expected a SHA-256 and a file name")
        if Path(name).name != name:
            raise DataError(f"{path.name}, line {number}: {name!r} is not a plain file name")
        if name in found:
            raise DataError(f"{path.name}: {name} is listed twice")
        found[name] = digest.lower()
    if not found:
        raise DataError(f"{path.name} has no checksum")
    return found


def verify(folder: Path, expected: dict[str, str]) -> dict[str, str]:
    """Status of each archive: ``ok``, ``changed``, ``missing`` or ``not listed``."""
    status = {}
    for name, digest in expected.items():
        path = folder / name
        if not path.is_file():
            status[name] = "missing"
        else:
            with path.open("rb") as file:
                same = hashlib.file_digest(file, "sha256").hexdigest() == digest
            status[name] = "ok" if same else "changed"
    extra = sorted(path.name for path in folder.glob("*.zip") if path.name not in expected)
    return status | dict.fromkeys(extra, "not listed")


def read(path: Path, sha256: str) -> dict[str, RealizedMeasures]:
    """Measures of each asset. The bytes that are checked are the bytes that are read."""
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise DataError(f"{path.name} does not match its SHA-256, so it is not read")
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        tables = [item for item in archive.infolist() if item.filename.lower().endswith(".csv")]
        if len(tables) != 1:
            raise DataError(f"{path.name} has {len(tables)} CSV files, expected one")
        if tables[0].file_size > LARGEST_TABLE:
            raise DataError(f"{path.name} holds a table larger than {LARGEST_TABLE:,} bytes")
        # "NA" could be a symbol, so only an empty cell is a missing value.
        frame = pd.read_csv(
            io.BytesIO(archive.read(tables[0])),
            dtype={"symbol": "string", "date": "string"},
            keep_default_na=False,
            na_values=[""],
        )
    missing = sorted(NEEDED - set(frame.columns))
    if missing:
        raise DataError(f"{path.name}, missing columns: {missing}")
    if frame["symbol"].isna().any():
        raise DataError(f"{path.name} has rows without a symbol")
    return {
        str(symbol): RealizedMeasures.from_frame(
            rows,
            license_note=NOTE,
            source="csv",
            request={"file": path.name},
            source_sha256=sha256,
        )
        for symbol, rows in frame.groupby("symbol")
    }


def outside_git(folder: Path) -> None:
    """Raise if a folder is inside a Git repository, where its files could be committed."""
    place = folder.resolve()
    for parent in (place, *place.parents):
        if (parent / ".git").exists():
            raise DataError(f"{folder} is inside a Git repository: keep private data out of it")
