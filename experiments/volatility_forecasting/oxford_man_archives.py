"""Archives of the Oxford-Man realized library: checksums first, then one table per index.

Three public layouts are read, each from a CSV or from a ZIP that holds one:

- 0.3, one row per index and session, with a column ``Symbol``;
- 0.2, one row per date, two title rows, a column ``DateID`` and columns such as ``SPX2.rv``;
- 0.1, one row per date, a column ``Dates`` and columns such as ``SPX_rv``.

The versions do not hold the same measurements, so they are never joined. VolatilityLab holds no
file of this library, and none may enter its repository.
"""

import hashlib
import io
import re
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from volatilitylab import RealizedMeasures
from volatilitylab.core import DataError

LARGEST_TABLE = 500_000_000  # bytes, once unpacked
NOTE = "Oxford-Man Institute's realized library: private research with citation, no redistribution"
VARIANCES = (
    "rv5",
    "rv5_ss",
    "rv10",
    "rv10_ss",
    "bv",
    "bv_ss",
    "medrv",
    "rk_parzen",
    "rk_th2",
    "rk_twoscale",
    "rsv",
    "rsv_ss",
)
OTHERS = ("open_price", "close_price", "open_to_close", "nobs", "open_time", "close_time")
WIDE_02 = {
    "rv": "rv5",
    "rk": "rk_parzen",
    "r": "open_to_close",
    "rv5ss": "rv5_ss",
    "rv10": "rv10",
    "rv10ss": "rv10_ss",
    "bv5": "bv",
    "bv5ss": "bv_ss",
    "medrv": "medrv",
    "rs": "rsv",
    "rs5ss": "rsv_ss",
    "nobs": "nobs",
    "openprice": "open_price",
    "closeprice": "close_price",
}
WIDE_01 = {"r": "return", "rv": "rv5", "rk": "rk_parzen"}
# Spellings of the same measures. A name that is not known is refused, never guessed.
SPELLINGS = {re.sub(r"[^a-z0-9]", "", name): name for name in (*VARIANCES, *OTHERS)}
RENAMED = {"FTSTI": "STI", "FTSEMIB": "FTMIB"}


@dataclass(frozen=True)
class Archive:
    """One version of the library, as one file holds it.

    ``ignored`` names the columns of the layouts 0.1 and 0.2 that were not read.
    """

    name: str
    version: str
    sha256: str
    indices: dict[str, RealizedMeasures]
    ignored: tuple[str, ...] = ()


def checksums(path: Path) -> dict[str, str]:
    """SHA-256 of each file, from the output of ``sha256sum`` or ``shasum -a 256``."""
    found: dict[str, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
        if match is None:
            raise DataError(f"{path.name}, line {number}: expected a SHA-256 and a file name")
        digest, name = match.groups()
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise DataError(f"{path.name}, line {number}: {name!r} leaves the folder")
        if name in found:
            raise DataError(f"{path.name}: {name} is listed twice")
        found[name] = digest.lower()
    if not found:
        raise DataError(f"{path.name} has no checksum")
    return found


def outside_git(folder: Path) -> None:
    """Raise if a folder is inside a Git repository, where its files could be committed."""
    place = folder.resolve()
    for parent in (place, *place.parents):
        if (parent / ".git").exists():
            raise DataError(f"{folder} is inside a Git repository: keep private data out of it")


def read(path: Path, sha256: str, columns: Mapping[str, str] | None = None) -> Archive:
    """Read one file. The bytes that are checked are the bytes that are read.

    Args:
        path: A CSV, or a ZIP with one CSV.
        sha256: Expected hash of the file itself, so of the ZIP when it is one.
        columns: Names to replace, as ``{"name in the file": "expected name"}``. An expected
            name is ``date``, ``Symbol``, or one of ``VARIANCES`` and ``OTHERS``. Only for the
            layout of version 0.3.

    Raises:
        DataError: The file is not the expected one, or its layout is not known.
    """
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != sha256.lower():
        raise DataError(f"{path.name} does not match its SHA-256, so it is not read")
    text = _unpacked(path, content) if path.suffix.lower() == ".zip" else content
    version, table, ignored = _table(path.name, text, columns)
    # The first ten characters name the session. The offset of London that follows some dates must
    # not be applied: midnight in summer would become the day before in UTC.
    table["date"] = (
        table["date"].str.strip().str.replace(r"^(\d{4})(\d\d)(\d\d)$", r"\1-\2-\3", regex=True)
    )
    days = table["date"].str.extract(
        r"^(\d{4}-\d\d-\d\d)(?:[ T]00:00(?::00)?(?:Z|[+-]\d\d:?\d\d)?)?$"
    )
    if days[0].isna().any():
        unread = table["date"][days[0].isna()].iloc[0]
        raise DataError(f"{path.name}: {unread!r} is not the name of a session")
    table["date"] = days[0]
    if table["symbol"].isna().any():
        raise DataError(f"{path.name} has rows without a symbol")
    return Archive(
        name=path.name,
        version=version,
        sha256=sha256.lower(),
        indices={
            str(symbol): RealizedMeasures.from_frame(
                rows,
                license_note=NOTE,
                source="csv",
                request={"file": path.name, "library_version": version},
                source_sha256=sha256.lower(),
            )
            for symbol, rows in table.groupby("symbol")
        },
        ignored=ignored,
    )


def _unpacked(path: Path, content: bytes) -> bytes:
    """The only CSV of a ZIP. The copies that macOS adds are ignored."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            tables = [
                item
                for item in archive.infolist()
                if item.filename.lower().endswith(".csv")
                and not item.filename.startswith("__MACOSX/")
            ]
            if len(tables) != 1:
                raise DataError(f"{path.name} has {len(tables)} CSV files, expected one")
            if tables[0].file_size > LARGEST_TABLE:
                raise DataError(f"{path.name} holds a table larger than {LARGEST_TABLE:,} bytes")
            return archive.read(tables[0])
    except zipfile.BadZipFile as error:
        raise DataError(f"{path.name} is damaged: {error}") from error


def _table(
    name: str, content: bytes, columns: Mapping[str, str] | None
) -> tuple[str, pd.DataFrame, tuple[str, ...]]:
    """Version of the layout, one row per index and session, and the columns not read."""
    lines = [line.decode("utf-8-sig", "replace") for line in content.split(b"\n", 3)[:3]]
    if columns is None and len(lines) == 3 and lines[2].startswith("DateID"):
        return "0.2", *_melted(name, _csv(content, skiprows=2), "DateID", ".", WIDE_02)
    frame = _csv(content)
    frame.columns = [str(column).strip() for column in frame.columns]
    if columns is None and "Dates" in frame:
        return "0.1", *_melted(name, frame, "Dates", "_", WIDE_01)
    return "0.3", _long(name, frame, columns or {}), ()


def _csv(content: bytes, skiprows: int = 0) -> pd.DataFrame:
    # A column of dates or symbols stays text, and "NA" could be a symbol.
    dates = ("DateID", "Dates", " Dates", "Unnamed: 0")
    return pd.read_csv(
        io.BytesIO(content),
        skiprows=skiprows,
        dtype=dict.fromkeys((*dates, "Symbol", "symbol", "date", "Date"), "string"),
        keep_default_na=False,
        na_values=["", "NaN", "nan"],
        low_memory=False,
    )


def _long(name: str, frame: pd.DataFrame, columns: Mapping[str, str]) -> pd.DataFrame:
    """Layout 0.3. The date is the first column, which has no name in the original file."""
    absent = sorted(set(columns) - set(frame.columns))
    if absent:
        raise DataError(f"{name}, columns not found: {absent}")
    names: dict[str, str] = {}
    for column in frame.columns:
        text = columns.get(column, column)
        if text.lower() in ("symbol", "date"):
            names[column] = text.lower()
        elif column == "Unnamed: 0":
            names[column] = "date"
        else:
            names[column] = SPELLINGS.get(re.sub(r"[^a-z0-9]", "", text.lower()), "")
    unknown = sorted(column for column, known in names.items() if not known)
    if unknown:
        raise DataError(f"{name}, unknown columns: {unknown}. Name them with columns=")
    if len(set(names.values())) < len(names):
        raise DataError(f"{name} has two columns for the same measure")
    missing = sorted({"date", "symbol", "rv5"} - set(names.values()))
    if missing:
        raise DataError(f"{name}, missing columns: {missing}")
    table = frame.rename(columns=names)
    return table.assign(
        date=table["date"].astype("string"), symbol=table["symbol"].astype("string")
    )


def _melted(
    name: str, frame: pd.DataFrame, dates: str, separator: str, known: Mapping[str, str]
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Layouts 0.2 and 0.1. A date without any value for an index gives no row."""
    groups: dict[str, dict[str, pd.Series]] = {}
    ignored = []
    for column in frame.columns:
        index, _, measure = column.partition(separator)
        if measure in known:
            groups.setdefault(index, {})[known[measure]] = frame[column]
        elif column != dates:
            ignored.append(column)
    if not groups:
        raise DataError(f"{name} has no column with the name of an index and of a measure")
    parts = []
    for index, series in groups.items():
        rows = pd.DataFrame(series).dropna(how="all")
        # Version 0.2 writes SPX2 for the second generation of the measures of SPX.
        short = index.removesuffix("2") if separator == "." else index
        symbol = "." + RENAMED.get(short, short)
        parts.append(rows.assign(date=frame[dates].loc[rows.index], symbol=symbol))
    return pd.concat(parts, ignore_index=True), tuple(ignored)
