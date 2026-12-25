"""Check copies of the Oxford-Man realized library before any study. No model is run.

uv run experiments/volatility_forecasting/oxford_man_check.py synthetic FOLDER
uv run experiments/volatility_forecasting/oxford_man_check.py check FOLDER --output REPORT

``synthetic`` writes invented copies with known faults. ``check`` reads the files that
``FOLDER/SHA256SUMS`` lists, and writes ``report.md``, ``indices.csv``, ``days.csv`` and
``copies.csv`` in a new folder. Both folders must stay outside any Git repository.
"""

import argparse
import hashlib
import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import oxford_man_quality as quality
import oxford_man_synthetic as synthetic
import pandas as pd
from oxford_man_archives import Archive, checksums, outside_git, read

from volatilitylab.core import DataError

READABLE = (".csv", ".zip")


def load(folder: Path) -> tuple[list[Archive], dict[str, str]]:
    """Archives that can be read, and the status of every listed file."""
    archives, status = [], {}
    for name, digest in checksums(folder / "SHA256SUMS").items():
        path = folder / name
        if not path.is_file():
            status[name] = "missing"
        elif path.suffix.lower() not in READABLE:
            with path.open("rb") as file:
                same = hashlib.file_digest(file, "sha256").hexdigest() == digest
            status[name] = "checksum only" if same else "changed"
        else:
            try:
                archive = read(path, digest)
            except (DataError, UnicodeDecodeError, pd.errors.ParserError) as error:
                status[name] = f"not read: {error}"
            else:
                archives.append(replace(archive, name=name))
                status[name] = f"version {archive.version}, {len(archive.indices)} indices"
                if archive.ignored:
                    status[name] += f", columns not read: {', '.join(archive.ignored)}"
    present = {
        path.relative_to(folder).as_posix()
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in READABLE
    }
    return archives, status | dict.fromkeys(sorted(present - status.keys()), "not listed, not read")


def examine(archive: Archive) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per index, and one row per day to look at."""
    indices, days = [], []
    for symbol, measures in archive.indices.items():
        table = measures.table
        row: dict[str, object] = {
            "file": archive.name,
            "symbol": symbol,
            "first": table.index[0].date(),
            "last": table.index[-1].date(),
            "sessions": len(table),
        }
        found = {}
        if symbol in quality.EXCHANGES:
            found |= quality.calendar_gaps(symbol, table)
            row["calendar"] = "exact" if quality.EXCHANGES[symbol][1] else "approximate"
        filled = quality.filled(table)
        found |= {name: table.index[filled[name]] for name in filled}
        row |= {name: len(where) for name, where in found.items()}
        if "rv5" in table:
            row |= quality.values_to_know(table)
        if {"rv5", "open_price", "close_price"} <= set(table):
            row["unit"] = "; ".join(quality.unit_issues(table)) or "daily variance, decimal"
        else:
            row["unit"] = "not checked, no price"
        row["same_values"] = ", ".join(" = ".join(p) for p in quality.repeated_measures(table))
        indices.append(row)
        days += [
            {"file": archive.name, "symbol": symbol, "session": day.date(), "reason": name}
            for name, where in found.items()
            for day in where
        ]
    columns = ["file", "symbol", "session", "reason"]
    return pd.DataFrame(indices), pd.DataFrame(days, columns=columns)


def markdown(table: pd.DataFrame) -> str:
    """Markdown table of a frame."""
    text = table.astype(object).where(table.notna(), "").astype(str)
    lines = [list(text.columns), ["---"] * text.shape[1], *text.to_numpy().tolist()]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def report(folder: Path, output: Path) -> None:
    """Check every copy and compare them two by two."""
    archives, status = load(folder)
    if not archives:
        raise DataError(f"no archive could be read: {status}")
    checks = [examine(archive) for archive in archives]
    indices = pd.concat([one for one, _ in checks], ignore_index=True)
    days = pd.concat([one for _, one in checks], ignore_index=True)
    pairs, details = [], []
    for first, second in combinations(archives, 2):
        if not first.indices.keys() & second.indices.keys():
            continue
        found = quality.compare(first, second)
        pairs.append(
            {
                "first": first.name,
                "second": second.name,
                "verdict": found.verdict,
                "indices": found.table["symbol"].nunique(),
                "values": found.table["shared"].sum(),
                "different": found.table["different"].sum(),
                "by more than 1%": found.table["clearly_different"].sum(),
                "one day apart": sum(found.one_day_apart.values()),
            }
        )
        details.append(found.table.assign(first=first.name, second=second.name))
    absent = [
        f"- {archive.name}: {', '.join(lost)}"
        for archive in archives
        if (lost := sorted(quality.EXCHANGES.keys() - archive.indices.keys()))
    ]
    text = [
        "# Copies of the Oxford-Man realized library",
        "This report describes private files. Do not publish it.",
        "## Files",
        markdown(pd.DataFrame(status.items(), columns=["file", "status"])),
        "## Indices of the 31 that a file does not hold",
        "\n".join(absent) or "None.",
        "## Each index",
        markdown(indices),
        "## Copies, two by two",
        markdown(pd.DataFrame(pairs)) if pairs else "No two files share an index.",
        "`identical` and `rounded` speak about the period that both files cover. Never join files "
        "of two versions, nor two files that are `revised`.",
    ]
    output.mkdir(parents=True)
    indices.to_csv(output / "indices.csv", index=False)
    days.to_csv(output / "days.csv", index=False)
    if details:
        pd.concat(details, ignore_index=True).to_csv(output / "copies.csv", index=False)
    (output / "report.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")


def main(arguments: list[str] | None = None) -> None:
    """Command line."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("synthetic").add_argument("folder", type=Path)
    check = commands.add_parser("check")
    check.add_argument("folder", type=Path)
    check.add_argument("--output", type=Path, required=True)
    options = parser.parse_args(arguments)
    target = options.folder if options.command == "synthetic" else options.output
    try:
        outside_git(options.folder)
        outside_git(target)
        if target.exists():
            raise DataError(f"{target} exists already, nothing is replaced")
        if options.command == "synthetic":
            target.mkdir(parents=True)
            synthetic.demonstration(target)
        else:
            report(options.folder, target)
    except (DataError, OSError) as error:
        sys.exit(f"Stopped: {error}")
    print(f"Written in {target}")


if __name__ == "__main__":
    main()
