"""Safe, auditable detection reset.

The command exists so an operator can start a clean YOLO baseline without
destroying records, plate evidence, settings, samples, datasets or weights.
It is deliberately conservative:

* dry-run is the default and never writes anything;
* apply needs the exact ``DETECTION_RESET`` confirmation token;
* an SQLite online backup is taken and integrity-checked before any change;
* only unlinked detections and unlinked ``detection`` evidence are removed;
* files are copied to a timestamped archive and hash-verified before the
  database transaction, then removed from the active folders;
* the combined CSV is regenerated from the remaining rows;
* storage health is checked afterwards.

Record-owned detections/evidence, ANPR plate crops, ROI/camera settings,
samples, datasets, weights, registry and logs are never touched.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ingrav.foundation.storage.backup import backup_database
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.database.sqlite import connect_database
from ingrav.foundation.storage.exporters import StorageExporter
from ingrav.foundation.storage.health import count_files, storage_health
from ingrav.runtime.storage_config import StorageConfig

CONFIRMATION = "DETECTION_RESET"
DETECTION_FOLDERS = ("cars", "trucks", "buses", "motorcycles", "unknown")
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
_MANIFEST = "manifest.json"
_BACKUP_NAME = "industrial_vision.db"


class DetectionResetError(RuntimeError):
    """The reset cannot run safely with the current paths or confirmation."""


@dataclass(frozen=True, slots=True)
class ResetPlan:
    """Everything a dry-run reports and an apply needs."""

    db_path: Path
    evidence_root: Path
    detections_root: Path
    csv_path: Path
    archive_root: Path
    backup_path: Path
    detection_ids: tuple[int, ...]
    evidence_ids: tuple[str, ...]
    active_files: tuple[Path, ...]
    preserved_detection_rows: int
    preserved_evidence_rows: int
    preserved_plate_crops: tuple[Path, ...]
    legacy_detectedstuff: Path | None
    legacy_detectedstuff_files: int
    unassigned_files: int
    source_counts: dict[str, int]

    @property
    def has_changes(self) -> bool:
        return bool(self.detection_ids or self.evidence_ids or self.active_files)

    def summary(self) -> dict[str, object]:
        """JSON-friendly dry-run payload."""
        return {
            "dry_run": True,
            "confirmation_required": CONFIRMATION,
            "has_changes": self.has_changes,
            "database": str(self.db_path),
            "evidence_root": str(self.evidence_root),
            "archive_root": str(self.archive_root),
            "backup_path": str(self.backup_path),
            "would_archive": {
                "files": len(self.active_files),
                "sample": [self._relative(path) for path in self.active_files[:20]],
                "detections_csv_present": self.csv_path.is_file(),
            },
            "would_delete": {
                "detection_rows": len(self.detection_ids),
                "detection_evidence_rows": len(self.evidence_ids),
            },
            "preserved": {
                "detection_rows": self.preserved_detection_rows,
                "evidence_rows": self.preserved_evidence_rows,
                "plate_crop_files": len(self.preserved_plate_crops),
                "record_owned_and_anpr_rows": True,
                "_unassigned_legacy_files": self.unassigned_files,
                "legacy_detectedstuff_files": self.legacy_detectedstuff_files,
            },
            "source_counts": self.source_counts,
            "legacy_note": (
                "data/detectedstuff is reported but never deleted automatically"
                if self.legacy_detectedstuff is not None
                else None
            ),
        }

    def _relative(self, path: Path) -> str:
        try:
            return path.relative_to(self.evidence_root).as_posix()
        except ValueError:
            return str(path)


@dataclass(frozen=True, slots=True)
class ResetReport:
    """Outcome of one applied reset."""

    archive_root: Path
    backup_path: Path
    detections_deleted: int
    evidence_deleted: int
    files_archived: int
    csv_rows: int
    health: dict[str, object]

    @property
    def ok(self) -> bool:
        return bool(self.health.get("ok"))

    def as_dict(self) -> dict[str, object]:
        return {
            "applied": True,
            "confirmation": CONFIRMATION,
            "archive_root": str(self.archive_root),
            "backup_path": str(self.backup_path),
            "detections_deleted": self.detections_deleted,
            "evidence_deleted": self.evidence_deleted,
            "files_archived": self.files_archived,
            "detections_csv_rows": self.csv_rows,
            "health": self.health,
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _table_counts(connection: sqlite3.Connection) -> dict[str, int]:
    counts: dict[str, int] = {}
    for table in ("detections", "evidence_files", "records", "plate_records"):
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
        ).fetchone()
        if exists is None:
            continue
        row = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        counts[table] = int(row[0]) if row else 0
    return counts


def _chunks(values: Sequence[object], size: int = 500) -> Iterable[Sequence[object]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _existing_plate_crops(connection: sqlite3.Connection) -> tuple[Path, ...]:
    exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'plate_records'"
    ).fetchone()
    if exists is None:
        return ()
    paths: set[Path] = set()
    rows = connection.execute(
        "SELECT best_plate_crop, best_vehicle_crop FROM plate_records"
    ).fetchall()
    for row in rows:
        for value in row:
            if value:
                paths.add(Path(str(value)).expanduser().resolve())
    return tuple(sorted(paths))


def _active_images(root: Path, preserved: set[Path]) -> tuple[Path, ...]:
    """Return removable detection images, never following a directory symlink."""
    if not root.is_dir():
        return ()
    files: list[Path] = []
    for folder in root.iterdir():
        if not folder.is_dir() or folder.is_symlink():
            continue
        for path in folder.rglob("*"):
            if path.is_symlink() or not path.is_file():
                continue
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if path.resolve() in preserved:
                continue
            files.append(path.resolve())
    return tuple(sorted(files))


def build_plan(
    storage: StorageConfig,
    *,
    now: datetime | None = None,
) -> ResetPlan:
    """Read the database and folders and describe what an apply would do."""
    db_path = storage.db_path.expanduser()
    if not db_path.is_file():
        raise DetectionResetError(f"database not found: {db_path}")
    evidence_root = storage.evidence_root.expanduser().resolve()
    detections_root = evidence_root / "detections"
    csv_path = detections_root / "detections.csv"
    stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    archive_root = (
        db_path.expanduser().resolve().parent
        / "archive"
        / (f"detection_reset_{stamp:%Y%m%dT%H%M%SZ}")
    )

    connection = connect_database(db_path, read_only=True)
    try:
        detections = connection.execute(
            "SELECT id, record_id, evidence_path FROM detections"
        ).fetchall()
        evidence = connection.execute(
            "SELECT evidence_id, record_id, role, rel_path, detection_id FROM evidence_files"
        ).fetchall()
        source_counts = _table_counts(connection)
        plate_crops = _existing_plate_crops(connection)
    finally:
        connection.close()

    eligible_detection_ids = {int(row["id"]) for row in detections if row["record_id"] is None}
    kept_detection_ids = {int(row["id"]) for row in detections if row["record_id"] is not None}
    eligible_evidence_ids: set[str] = set()
    preserved_paths: set[Path] = set()
    for row in evidence:
        evidence_id = str(row["evidence_id"])
        linked_detection = row["detection_id"]
        preserve = (
            row["record_id"] is not None
            or str(row["role"]) != "detection"
            or (linked_detection is not None and int(linked_detection) in kept_detection_ids)
        )
        if preserve:
            if row["rel_path"]:
                preserved_paths.add((evidence_root / str(row["rel_path"])).resolve())
            continue
        eligible_evidence_ids.add(evidence_id)

    for row in detections:
        if row["record_id"] is None:
            continue
        if row["evidence_path"]:
            preserved_paths.add((evidence_root / str(row["evidence_path"])).resolve())

    preserved_paths.update(plate_crops)
    active_files = _active_images(detections_root, preserved_paths)

    legacy = db_path.expanduser().resolve().parent / "detectedstuff"
    return ResetPlan(
        db_path=db_path.resolve(),
        evidence_root=evidence_root,
        detections_root=detections_root,
        csv_path=csv_path,
        archive_root=archive_root,
        backup_path=archive_root / "database" / _BACKUP_NAME,
        detection_ids=tuple(sorted(eligible_detection_ids)),
        evidence_ids=tuple(sorted(eligible_evidence_ids)),
        active_files=active_files,
        preserved_detection_rows=len(kept_detection_ids),
        preserved_evidence_rows=len(evidence) - len(eligible_evidence_ids),
        preserved_plate_crops=plate_crops,
        legacy_detectedstuff=legacy if legacy.is_dir() else None,
        legacy_detectedstuff_files=count_files(legacy),
        unassigned_files=count_files(evidence_root / "_unassigned"),
        source_counts=source_counts,
    )


def _verify_backup(path: Path, expected: dict[str, int]) -> None:
    connection = connect_database(path, read_only=True)
    try:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()
        if integrity is None or str(integrity[0]).lower() != "ok":
            raise DetectionResetError(f"backup integrity check failed: {integrity}")
        actual = _table_counts(connection)
    finally:
        connection.close()
    for table, count in expected.items():
        if actual.get(table) != count:
            raise DetectionResetError(
                f"backup row count mismatch for {table}: {actual.get(table)} != {count}"
            )


def _archive(plan: ResetPlan) -> tuple[int, list[Path]]:
    """Copy every removable file into the archive and verify its checksum."""
    files_root = plan.archive_root / "files"
    archived: list[Path] = []
    candidates = list(plan.active_files)
    if plan.csv_path.is_file():
        candidates.append(plan.csv_path)
    for source in candidates:
        try:
            relative = source.relative_to(plan.evidence_root)
        except ValueError:
            relative = Path("external") / source.name
        target = files_root / relative
        if target.exists():
            raise DetectionResetError(f"archive target already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if _sha256(source) != _sha256(target):
            raise DetectionResetError(f"archive checksum mismatch: {source}")
        archived.append(source)
    return len(archived), archived


def _delete_rows(db_path: Path, plan: ResetPlan) -> tuple[int, int]:
    connection = connect_database(db_path)
    deleted_detections = 0
    deleted_evidence = 0
    try:
        connection.execute("BEGIN IMMEDIATE")
        try:
            for chunk in _chunks(plan.detection_ids):
                placeholders = ",".join("?" for _ in chunk)
                cursor = connection.execute(
                    f"DELETE FROM detections WHERE record_id IS NULL AND id IN ({placeholders})",
                    list(chunk),
                )
                deleted_detections += int(cursor.rowcount)
            for chunk in _chunks(plan.evidence_ids):
                placeholders = ",".join("?" for _ in chunk)
                cursor = connection.execute(
                    "DELETE FROM evidence_files "
                    "WHERE record_id IS NULL AND role = 'detection' "
                    f"AND evidence_id IN ({placeholders})",
                    list(chunk),
                )
                deleted_evidence += int(cursor.rowcount)
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
    finally:
        connection.close()
    return deleted_detections, deleted_evidence


def _regenerate(plan: ResetPlan) -> int:
    for name in DETECTION_FOLDERS:
        (plan.detections_root / name).mkdir(parents=True, exist_ok=True)
    plan.detections_root.mkdir(parents=True, exist_ok=True)
    store = RecordStore(plan.db_path)
    try:
        exporter = StorageExporter(store, plan.archive_root, evidence_root=plan.evidence_root)
        report = exporter.export_detection_dataset()
        if report.errors:
            raise DetectionResetError("; ".join(report.errors))
        return report.rows
    finally:
        store.close()


def _write_manifest(plan: ResetPlan, payload: dict[str, object]) -> Path:
    path = plan.archive_root / _MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def apply_reset(plan: ResetPlan, *, confirm: str) -> ResetReport:
    """Archive, back up, delete, regenerate and health-check one reset."""
    if confirm != CONFIRMATION:
        raise DetectionResetError(f"apply requires --confirm {CONFIRMATION} (got {confirm!r})")
    if plan.archive_root.exists():
        raise DetectionResetError(f"archive already exists: {plan.archive_root}")
    plan.archive_root.mkdir(parents=True)
    plan.backup_path.parent.mkdir(parents=True, exist_ok=True)
    backup_database(plan.db_path, plan.backup_path)
    _verify_backup(plan.backup_path, plan.source_counts)
    files_archived, archived = _archive(plan)
    manifest: dict[str, object] = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "confirmation": CONFIRMATION,
        "database": str(plan.db_path),
        "backup": str(plan.backup_path),
        "detection_rows_planned": len(plan.detection_ids),
        "evidence_rows_planned": len(plan.evidence_ids),
        "files_planned": files_archived,
        "preserved_detection_rows": plan.preserved_detection_rows,
        "preserved_evidence_rows": plan.preserved_evidence_rows,
        "preserved_plate_crops": len(plan.preserved_plate_crops),
        "legacy_detectedstuff": str(plan.legacy_detectedstuff)
        if plan.legacy_detectedstuff
        else None,
    }
    _write_manifest(plan, manifest)

    detections_deleted, evidence_deleted = _delete_rows(plan.db_path, plan)
    removed = 0
    for source in archived:
        try:
            source.unlink()
            removed += 1
        except FileNotFoundError:  # already gone; archive still has the copy
            removed += 1
    csv_rows = _regenerate(plan)
    health = storage_health(
        StorageConfig(
            db_path=plan.db_path,
            evidence_root=plan.evidence_root,
        )
    )
    report = ResetReport(
        archive_root=plan.archive_root,
        backup_path=plan.backup_path,
        detections_deleted=detections_deleted,
        evidence_deleted=evidence_deleted,
        files_archived=removed,
        csv_rows=csv_rows,
        health=health,
    )
    manifest.update(
        {
            "detection_rows_deleted": detections_deleted,
            "evidence_rows_deleted": evidence_deleted,
            "files_removed_from_active": removed,
            "detections_csv_rows": csv_rows,
            "health": health,
        }
    )
    _write_manifest(plan, manifest)
    return report


__all__ = [
    "CONFIRMATION",
    "DETECTION_FOLDERS",
    "DetectionResetError",
    "ResetPlan",
    "ResetReport",
    "apply_reset",
    "build_plan",
]
