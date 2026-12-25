"""Rehearse the intraday study on invented archives, from the files to the report, then audit it.

    uv run experiments/volatility_forecasting/intraday_rehearsal.py rehearse FOLDER
    uv run experiments/volatility_forecasting/intraday_rehearsal.py audit PRIVATE

``rehearse`` invents archives with as many assets and sessions as the real ones, and faults whose
place is known. It runs the commands of intraday_study.py as a person does, with decisions on some
days, and tries six mistakes that must be refused. FOLDER must be new, or hold the archives of a
rehearsal that was stopped.

``audit`` reads the results of any run, invented or real. It finds the nine conclusions again from
the published tables, with the rules of section 7 of the protocol written a second time, and prints
no value of a single day.
"""

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import intraday_quality as quality
import intraday_study as study
import intraday_synthetic as synthetic
import numpy as np
import pandas as pd

from volatilitylab.core import DataError, TradingCalendar

FIRST = {"stocks": "2015-01-02", "forex": "2009-10-01", "futures": "2009-10-01"}
LAST = "2026-11-30"
MINUTES = {"stocks": 395, "forex": 1440, "futures": 1380}
SYMBOLS = {
    "stocks": [f"STK{n:02}" for n in range(40)],
    "forex": [f"FX{n}" for n in range(5)],
    "futures": ["ES", "CL", "NG", "GC", "C"],
}
FILES = (
    "results.csv",
    "robustness.csv",
    "verdicts.csv",
    "impact.csv",
    "problems.txt",
    "report.md",
    "flags.csv",
    "missing.csv",
    "exclusions.csv",
    "unscored.csv",
    "quality.md",
)
Check = tuple[str, bool, str]  # what is checked, whether it passes, detail
Command = Callable[[Sequence[str]], str]


@dataclass(frozen=True)
class Fault:
    """A fault of an invented asset. ``at`` is the place of its session, from 0 to 1."""

    symbol: str
    kind: str  # a field of synthetic.Faults, or one of the changes of :func:`table`
    at: float
    nature: str  # what the quality rules must call it, once a person has decided
    decision: str = ""  # "error", "corrected" or "event"


FAULTS = (
    Fault("STK00", "crises", 0.55, quality.MARKET),
    Fault("STK00", "jumps", 0.45, quality.MARKET),
    Fault("STK00", "splits", 0.40, "split"),
    Fault("STK01", "sampled_ticks", 0.50, quality.UNCERTAIN),
    Fault("STK02", "sampled_ticks", 0.60, quality.PROVED, "corrected"),
    Fault("STK03", "contradiction", 0.65, quality.IMPOSSIBLE),
    Fault("STK04", "copied", 0.70, quality.UNCERTAIN),
    Fault("FX0", "off_grid_ticks", 0.55, quality.QUOTES),
    Fault("FX0", "brief_ticks", 0.45, quality.QUOTES),
    Fault("FX1", "sampled_ticks", 0.60, quality.PROVED, "error"),
    Fault("FX2", "sampled_ticks", 0.50, quality.REAL, "event"),
    Fault("FX3", "still", 0.65, quality.QUIET),
    Fault("CL", "sampled_ticks", 0.70, quality.QUOTES),
    Fault("GC", "crises", 0.60, quality.MARKET),
)
HOLES = {"STK05": (0.55, 3), "FX0": (0.35, 2), "GC": (0.30, 10)}  # place, number of sessions
LATE = {"STK06": 0.25, "STK07": 0.80}  # assets that start later, the second one too late


@dataclass(frozen=True)
class Size:
    """How large a rehearsal is. The default is the size of the real archives."""

    symbols: dict[str, list[str]] = field(default_factory=lambda: SYMBOLS)
    first: dict[str, str] = field(default_factory=lambda: FIRST)
    minutes: dict[str, int] = field(default_factory=lambda: MINUTES)


# --- archives ------------------------------------------------------------------------------------


def sessions(kind: str, size: Size) -> pd.DatetimeIndex:
    """Sessions of the invented archives: the ones of New York for stocks, else weekdays."""
    if kind == "stocks":
        ends = pd.Timestamp(size.first[kind]), pd.Timestamp(LAST)
        return TradingCalendar("XNYS").sessions(*ends)
    days = pd.bdate_range(size.first[kind], LAST)
    return days[~days.strftime("%m-%d").isin(["01-01", "12-25"])]


def table(kind: str, number: int, size: Size, world: str, seed: int) -> pd.DataFrame:
    """Invented measures of one asset, with its faults, its holes and its late start."""
    symbol = size.symbols[kind][number]
    days = sessions(kind, size)
    faults = synthetic.Faults()
    own = [fault for fault in FAULTS if fault.symbol == symbol]
    for fault in own:
        place = int(fault.at * len(days))
        if fault.kind == "splits":
            faults.splits[place] = 4.0
        elif hasattr(faults, fault.kind):
            getattr(faults, fault.kind).append(place)
    level = {"stocks": 0.012, "forex": 0.005, "futures": 0.012}[kind]
    made = synthetic.simulate(
        synthetic.Asset(
            symbol,
            size.minutes[kind],
            level * (1 + number / 40),
            size.first[kind],
            len(days),
        ),
        seed=10_000 * seed + 1000 * list(SYMBOLS).index(kind) + number,
        world=world,
        faults=faults,
    )
    made["date"] = days.strftime("%Y-%m-%d")
    prices = list(quality.PRICES)
    for fault in own:
        place = int(fault.at * len(days))
        if fault.kind == "contradiction":  # the open is above the high
            made.loc[place, "open_price"] = 1.1 * made.loc[place, "high_price"]
        elif fault.kind == "copied":
            made.loc[place, prices] = made.loc[place - 1, prices].to_numpy()
            made.loc[place, "pr"] = made.loc[place - 1, "pr"]
        elif fault.kind == "still":  # no price moved on that day
            measures = made.columns.difference(["date", "symbol", *prices])
            made.loc[place, prices] = made.loc[place, "open_price"]
            made.loc[place, measures] = 0.0
    if symbol in HOLES:
        at, count = HOLES[symbol]
        first = int(at * len(days))
        made = made.drop(index=range(first, first + count))
    if symbol in LATE:
        made = made[made.index >= int(LATE[symbol] * len(days))]
    if kind == "stocks":  # columns that only the stocks have
        made = made.assign(trades=1000, volume=100_000, index="")
    return made.assign(asset_type=kind)


def write(folder: Path, size: Size, world: str, seed: int, jobs: int | None) -> Path:
    """Write the six archives and the list of their SHA-256, with the columns of the real list."""
    folder.mkdir(parents=True)
    rows = []
    for kind, symbols in size.symbols.items():
        numbers = range(len(symbols))
        given = [[value] * len(symbols) for value in (kind, size, world, seed)]
        arguments = (given[0], numbers, *given[1:])
        if jobs == 1:
            tables = list(map(table, *arguments))
        else:
            with ProcessPoolExecutor(jobs) as pool:
                tables = list(pool.map(table, *arguments))
        pairs = pd.DataFrame(
            {"date": tables[0]["date"], "asset1": symbols[0], "asset2": symbols[0], "rcov": 1e-4}
        )
        for name, content in (("variance", pd.concat(tables)), ("covariance", pairs)):
            path = folder / f"realized_{name}_{kind}_rehearsal.zip"
            synthetic.pack(path, content)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append({"fichier": path.name, "octets": path.stat().st_size, "sha256": digest})
    listed = folder.parent / "fichiers.csv"
    pd.DataFrame(rows).to_csv(listed, index=False)
    return listed


def decide(folder: Path, size: Size, world: str, seed: int) -> list[str]:
    """Write the decisions of a person, and return the options that give them to the study."""
    reviews, corrections, splits = [], [], []
    for fault in FAULTS:
        kind = next((name for name, one in size.symbols.items() if fault.symbol in one), None)
        if kind is None:
            continue
        days = sessions(kind, size)
        place = int(fault.at * len(days))
        day, later, latest = (f"{days[place + more]:%F}" for more in (0, 5, 30))
        if fault.kind == "splits":
            splits.append(
                {"symbol": fault.symbol, "session": day, "ratio": 4.0, "source": "invented notice"}
            )
        if not fault.decision:
            continue
        verdict = "event" if fault.decision == "event" else "error"
        reviews.append(
            {
                "symbol": fault.symbol,
                "session": day,
                "verdict": verdict,
                "source": "invented notice",
                "known_at": later,
            }
        )
        if fault.decision == "corrected":
            right = table_without(fault, kind, size, world, seed).loc[place, quality.CORRECTED]
            corrections.append(
                {"symbol": fault.symbol, "session": day, "known_at": latest, **right.to_dict()}
            )
    options = []
    for name, rows in (("reviews", reviews), ("corrections", corrections), ("splits", splits)):
        if rows:
            path = folder / f"{name}.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            options += [f"--{name}", str(path)]
    return options


def table_without(fault: Fault, kind: str, size: Size, world: str, seed: int) -> pd.DataFrame:
    """The table of an asset without its wrong price: what a published correction would say."""
    symbols = size.symbols[kind]
    number = symbols.index(fault.symbol)
    renamed = [f"{symbol}, without faults" for symbol in symbols]
    clean = Size({**size.symbols, kind: renamed}, size.first, size.minutes)
    return table(kind, number, clean, world, seed)


# --- audit ---------------------------------------------------------------------------------------


def expected(results: pd.DataFrame, checks: pd.DataFrame, protocol: str) -> dict[tuple, str]:
    """The nine conclusions, from the tables and the text of section 7, without the study's code."""

    def setting(name: str) -> float:
        found = re.search(rf"^\| `{name}` \| ([0-9.]+) \|", protocol, re.MULTILINE)
        if found is None:
            raise DataError(f"the protocol does not give {name}")
        return float(found[1])

    classes = ("Equities", "Exchange rates", "Commodity futures")
    cells = [(name, horizon) for name in classes for horizon in (1, 5, 21)]
    answers: dict[str, dict[tuple, str]] = {}
    rows_of = {}
    for analysis in ("main", "without the suspect days"):
        kept = results[
            (results["scenario"] == analysis)
            & (results["target"] == "rv5_ss")
            & (results["loss"] == "qlike")
            & (results["model"] == "HAR(1,5,22) on rv5_ss")
            & results["reference"].isin(["GARCH(1,1)", "HAR(1,5,22) on squared return"])
        ].sort_values("reference")
        raw = dict.fromkeys(cells, 1.0)
        for cell in cells:
            rows = kept[(kept["class"] == cell[0]) & (kept["horizon"] == cell[1])]
            rows_of[analysis, cell] = rows
            if len(rows) == 2 and rows["difference"].prod() > 0:
                raw[cell] = rows["p_value"].max()
        answers[analysis] = {}
        for cell in cells:
            rows = rows_of[analysis, cell]
            if len(rows) < 2:
                continue
            # Holm: each smaller p-value is multiplied by the number of those that are not smaller.
            corrected = max(
                min(1.0, value * sum(other >= value for other in raw.values()))
                for value in raw.values()
                if value <= raw[cell]
            )
            clear = corrected < setting("LEVEL")
            sign = np.sign(rows["difference"].iloc[0])
            near = checks[
                (checks["class"] == cell[0])
                & (checks["horizon"] == cell[1])
                & (checks["scenario"] == analysis)
                & (checks["decides"].astype(str) == "True")
            ]
            passed = [
                not (np.isnan(row.first) or str(row.clearly_worse) == "True")
                if row.check == "squared error"
                else row.first < 0 and row.second < 0
                for row in near.itertuples()
            ]
            if (
                rows["dates"].min() < setting("FEWEST_DATES")
                or rows["memory"].max() > setting("LASTING")
                or (clear and (rows["second"] != sign).any())
                or (clear and (rows["level"] != sign).any())
            ):
                answer = "inference not reliable"
            elif not clear:
                answer = "not established"
            elif sign > 0:
                answer = "worse"
            else:
                answer = "improves, robust" if all(passed) else "improves, fragile"
            answers[analysis][cell] = answer
    found = {}
    for cell in cells:
        one, two = (answers[name].get(cell) for name in answers)
        first, second = (rows_of[name, cell] for name in answers)
        if one is None or two is None:
            found[cell] = "not enough data"
            continue
        inside = all(
            (left["low"].to_numpy() <= right["difference"].to_numpy()).all()
            and (right["difference"].to_numpy() <= left["high"].to_numpy()).all()
            for left, right in ((first, second), (second, first))
        )
        if "inference not reliable" in (one, two):
            found[cell] = "inference not reliable"
        elif one == two == "not established":
            found[cell] = "not established"
        elif one[:5] != two[:5] or not inside:
            found[cell] = "fragile, depends on the suspect days"
        elif one == "worse":
            found[cell] = "worse"
        elif "improves, fragile" in (one, two):
            found[cell] = "improves, fragile"
        else:
            found[cell] = "improves, robust"
    return found


def audit(output: Path) -> list[Check]:
    """Check the results of a run, without any value of a single day in the answer."""
    absent = [name for name in FILES if not (output / name).is_file()]
    if absent:
        return [("Every file is there", False, ", ".join(absent))]
    done: list[Check] = [("Every file is there", True, f"{len(FILES)} files")]
    protocol = study.PROTOCOL.read_bytes()
    report = (output / "report.md").read_text(encoding="utf-8")
    for name, digest in (
        ("protocol", hashlib.sha256(protocol).hexdigest()),
        ("library", study.library()),
    ):
        done.append((f"The report names this {name}", digest in report, digest))
    results, checks, verdicts = (pd.read_csv(output / name) for name in FILES[:3])
    again = expected(results, checks, protocol.decode())
    given = {(row["class"], row["horizon"]): row["conclusion"] for _, row in verdicts.iterrows()}
    wrong = [
        f"{name}, {horizon}"
        for (name, horizon) in again
        if again[name, horizon] != given.get((name, horizon))
    ]
    done.append(
        (
            "The nine conclusions, found again",
            not wrong and len(given) == 9,
            "; ".join(wrong) or "9 of 9",
        )
    )
    flags, out = pd.read_csv(output / "flags.csv"), pd.read_csv(output / "exclusions.csv")
    by_rule = out[out["decided_by"] == "rule"]

    def days(rows: pd.DataFrame) -> set[tuple]:
        return set(rows[["symbol", "session"]].itertuples(index=False, name=None))

    impossible = days(flags[flags["verdict"] == "error"])
    unread = flags["code"].isin(quality.UNREAD)
    suspect = days(flags[(flags["verdict"] == "suspect") & ~unread]) - impossible
    main, second = (
        days(by_rule[by_rule["scenario"] == name]) for name in ("main", "without the suspect days")
    )
    done += [
        (
            "The main analysis leaves out the impossible days only",
            main == impossible,
            f"{len(main)} days",
        ),
        (
            "The second one leaves out the suspect days too",
            second == impossible | suspect,
            f"{len(second)} days",
        ),
        ("Every exclusion has a reason", bool(out["reason"].notna().all()), f"{len(out)} lines"),
    ]
    return done


# --- rehearsal -----------------------------------------------------------------------------------


def command(arguments: Sequence[str]) -> str:
    """Run intraday_study.py as a person does. Return its error message, empty if it worked."""
    script = Path(__file__).with_name("intraday_study.py")
    done = subprocess.run(
        [sys.executable, str(script), *arguments], stderr=subprocess.PIPE, text=True, check=False
    )
    return "" if done.returncode == 0 else done.stderr.strip() or f"code {done.returncode}"


def natures(flags: pd.DataFrame, size: Size) -> list[Check]:
    """Does each known fault have the right nature, and is any other day suspect?"""
    known = {}
    for fault in FAULTS:
        for kind, symbols in size.symbols.items():
            if fault.symbol in symbols:
                days = sessions(kind, size)
                known[fault.symbol, f"{days[int(fault.at * len(days))]:%F}"] = fault.nature
    seen = {
        (row.symbol, str(row.session)[:10]): row.nature
        for row in flags.itertuples()
        if (row.symbol, str(row.session)[:10]) in known
    }
    wrong = [
        f"{symbol} {day}" for (symbol, day), one in known.items() if seen.get((symbol, day)) != one
    ]
    others = flags[flags["verdict"].isin(["error", "suspect"])]
    more = {(row.symbol, str(row.session)[:10]) for row in others.itertuples()} - set(known)
    return [
        (
            "Each invented fault has the right nature",
            not wrong,
            ", ".join(wrong) or f"{len(known)} of {len(known)}",
        ),
        ("No other day is suspect or impossible", not more, f"{len(more)} other days"),
    ]


def rehearse(
    folder: Path,
    *,
    size: Size | None = None,
    world: str = "latent",
    seed: int = 0,
    jobs: int | None = None,
    call: Command = command,
) -> tuple[list[Check], pd.DataFrame]:
    """Go through the whole study, and return the checks and the conclusions."""
    size = size or Size()
    archives, listed = folder / "archives", folder / "fichiers.csv"
    done: list[Check] = []

    def step(name: str, began: float, message: str = "", expect: str = "") -> None:
        passed = expect in message if expect else not message
        shown = (message or f"{time.perf_counter() - began:.0f} s").splitlines()[-1]
        done.append((name, passed, shown.replace(str(folder), "FOLDER")))
        print(f"{'ok ' if passed else 'NO '} {name}: {done[-1][2]}", flush=True)

    began = time.perf_counter()
    if not listed.exists():
        shutil.rmtree(archives, ignore_errors=True)
        write(archives, size, world, seed, jobs)
    step("Invent six archives and the list of their SHA-256", began)
    checksums = ["--checksums", str(listed)]
    began = time.perf_counter()
    first = folder / "check"
    step(
        "`check`, before any decision",
        began,
        call(["check", str(archives), "--output", str(first), *checksums]),
    )
    decisions = decide(folder, size, world, seed)
    output = folder / "output"
    frozen = {
        "--protocol": hashlib.sha256(study.PROTOCOL.read_bytes()).hexdigest(),
        "--library": study.library(),
    }

    def run(where: Path, source: Path = archives, **changed: str) -> list[str]:
        options = frozen | {f"--{name}": value for name, value in changed.items()}
        given = [text for pair in options.items() for text in pair]
        many = [] if jobs is None else ["--jobs", str(jobs)]
        return ["run", str(source), "--output", str(where), *checksums, *decisions, *given, *many]

    damaged = folder / "damaged"
    shutil.rmtree(damaged, ignore_errors=True)
    shutil.copytree(archives, damaged)
    path = damaged / "realized_variance_forex_rehearsal.zip"
    path.write_bytes(path.read_bytes() + b" ")
    refusals = [("an archive with one more byte", run(folder / "refused", damaged), "changed")]
    lost = folder / "lost"
    shutil.rmtree(lost, ignore_errors=True)
    shutil.copytree(archives, lost)
    (lost / path.name).unlink()
    refusals += [
        ("an archive that is missing", run(folder / "refused", lost), "missing"),
        ("another protocol", run(folder / "refused", protocol="0" * 64), "the protocol has"),
        ("another library", run(folder / "refused", library="0" * 64), "the library has"),
        (
            "a private folder inside a Git repository",
            run(Path(__file__).parent / "refused"),
            "inside a Git repository",
        ),
    ]
    for name, arguments, message in refusals:
        began = time.perf_counter()
        step(f"`run` refuses {name}", began, call(arguments), message)
    done.append(("Nothing is written after a refusal", not (folder / "refused").exists(), ""))
    for copy in (damaged, lost):
        shutil.rmtree(copy)
    began = time.perf_counter()
    step("`run`, with the decisions of a person", began, call(run(output)))
    began = time.perf_counter()
    step("`run` refuses to replace results", began, call(run(output)), "already holds results")
    if not (output / "verdicts.csv").exists():
        return done, pd.DataFrame()
    done += natures(pd.read_csv(output / "flags.csv"), size)
    problems = (output / "problems.txt").read_text(encoding="utf-8")
    if "STK07" in size.symbols["stocks"]:
        found = "STK07, main: left out" in problems
        done.append(("An asset that starts too late is left out, and named", found, ""))
    done += audit(output)
    verdicts = pd.read_csv(output / "verdicts.csv")
    unwanted = "worse" if world == "latent" else "improves"
    name = {
        "latent": "A real gain is never called a loss",
        "garch": "No gain where intraday prices bring nothing",
    }[world]
    none = not verdicts["conclusion"].str.startswith(unwanted).any()
    done.append((name, none, ", ".join(sorted(set(verdicts["conclusion"])))))
    return done, verdicts[["class", "horizon", "conclusion"]]


def show(done: Iterable[Check]) -> str:
    """The checks as a table in Markdown."""
    rows = [
        {"Check": name, "Result": "passed" if passed else "**FAILED**", "Detail": detail}
        for name, passed, detail in done
    ]
    return study.markdown(pd.DataFrame(rows))


def main(arguments: Sequence[str] | None = None) -> None:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("rehearse", help="the whole study on invented archives")
    make.add_argument("folder", type=Path)
    make.add_argument("--world", choices=["latent", "garch"], default="latent")
    make.add_argument("--seed", type=int, default=0)
    make.add_argument("--jobs", type=int)
    check = commands.add_parser("audit", help="check the results of a run")
    check.add_argument("output", type=Path)
    options = parser.parse_args(arguments)
    try:
        if options.command == "audit":
            done = audit(options.output)
            print(show(done))
        else:
            study.archives.outside_git(options.folder)
            options.folder.mkdir(parents=True, exist_ok=True)
            began = time.perf_counter()
            done, found = rehearse(
                options.folder, world=options.world, seed=options.seed, jobs=options.jobs
            )
            text = f"{show(done)}\n\n{study.markdown(found)}\n"
            (options.folder / "rehearsal.md").write_text(text, encoding="utf-8")
            print(f"\n{text}\n{time.perf_counter() - began:.0f} s, {options.folder}/rehearsal.md")
    except DataError as error:
        raise SystemExit(str(error)) from error
    failed = sum(not passed for _, passed, _ in done)
    if failed:
        raise SystemExit(f"{failed} checks failed")


if __name__ == "__main__":
    main()
