"""Immutable copies of a dataset, named by their content."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from volatilitylab.core.calendars import TradingCalendar
from volatilitylab.core.errors import SnapshotError
from volatilitylab.market_data.data import MarketData
from volatilitylab.market_data.provenance import Provenance
from volatilitylab.market_data.quality import QualityIssue, QualityReport

FORMAT = 1
TABLES = ("bars", "actions")


class SnapshotStore:
    """Folder of snapshots.

    A snapshot id is the SHA-256 of its manifest, and the manifest holds the SHA-256 of
    each Parquet file. An experiment that records the id pins its data exactly.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def save(self, data: MarketData) -> str:
        """Store a dataset and return its id."""
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.root, prefix=".tmp-") as folder:
            work = Path(folder) / "snapshot"
            work.mkdir()
            data._bars.to_parquet(work / "bars.parquet", index=False)
            data._actions.to_parquet(work / "actions.parquet", index=False)
            manifest = _manifest(data, {name: _sha256(_table(work, name)) for name in TABLES})
            content = json.dumps(manifest, indent=2, sort_keys=True).encode()
            (work / "manifest.json").write_bytes(content)
            snapshot_id = hashlib.sha256(content).hexdigest()
            target = self.root / snapshot_id
            try:
                work.rename(target)
            except OSError:  # it exists, or another process has just stored it
                for path in work.iterdir():
                    stored = target / path.name
                    if not stored.is_file() or _sha256(stored) != _sha256(path):
                        path.replace(stored)
        return snapshot_id

    def load(self, snapshot_id: str) -> MarketData:
        """Read a snapshot after checking every hash."""
        if not re.fullmatch(r"[0-9a-f]{64}", snapshot_id):
            raise SnapshotError(f"invalid snapshot id {snapshot_id!r}")
        folder = self.root / snapshot_id
        if not folder.is_dir():
            raise SnapshotError(f"snapshot {snapshot_id} not found in {self.root}")
        for name in ("manifest.json", *(_table(folder, name).name for name in TABLES)):
            if not (folder / name).is_file():
                raise SnapshotError(f"snapshot {snapshot_id}: {name} is missing")
        content = (folder / "manifest.json").read_bytes()
        if hashlib.sha256(content).hexdigest() != snapshot_id:
            raise SnapshotError(f"snapshot {snapshot_id}: the manifest was modified")
        manifest = json.loads(content)
        if manifest["format"] != FORMAT:
            raise SnapshotError(f"snapshot format {manifest['format']} is not supported")
        for name in TABLES:
            if _sha256(_table(folder, name)) != manifest["sha256"][name]:
                raise SnapshotError(f"snapshot {snapshot_id}: {name}.parquet was modified")
        return _dataset(folder, manifest)


def _table(folder: Path, name: str) -> Path:
    return folder / f"{name}.parquet"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest(data: MarketData, hashes: dict[str, str]) -> dict[str, Any]:
    provenance = asdict(data.provenance)
    provenance["ingested_at"] = data.provenance.ingested_at.isoformat()
    return {
        "format": FORMAT,
        "symbol": data.symbol,
        "calendar": data.calendar.name,
        "provenance": provenance,
        "quality": asdict(data.quality),
        "sha256": hashes,
    }


def _dataset(folder: Path, manifest: dict[str, Any]) -> MarketData:
    origin = manifest["provenance"]
    report = manifest["quality"]
    return MarketData(
        symbol=manifest["symbol"],
        calendar=TradingCalendar(manifest["calendar"]),
        provenance=Provenance(
            source=origin["source"],
            request=tuple((key, value) for key, value in origin["request"]),
            ingested_at=pd.Timestamp(origin["ingested_at"]),
            license_note=origin["license_note"],
            source_sha256=origin["source_sha256"],
            assumptions=tuple(origin["assumptions"]),
        ),
        quality=QualityReport(
            report["rows"],
            tuple(
                QualityIssue(item["code"], item["message"], item["count"], tuple(item["sessions"]))
                for item in report["issues"]
            ),
        ),
        _bars=pd.read_parquet(_table(folder, "bars")),
        _actions=pd.read_parquet(_table(folder, "actions")),
    )
