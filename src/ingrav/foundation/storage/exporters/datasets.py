"""Database-driven CSV exports for Module 03 datasets.

The exporter never watches the video loop.  Every file is regenerated from
SQLite with stable headers and an atomic replace, so running an export twice
produces the same rows instead of appending duplicates.  Paths in the evidence
index stay relative to ``STORAGE_EVIDENCE_ROOT`` and are only emitted for a
stored row whose file still exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ingrav.foundation.storage.archive.outbox import ArchiveOutbox
from ingrav.foundation.storage.database.detections import (
    DetectionRepository,
    ModelRunRepository,
)
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.evidence import EvidenceRepository
from ingrav.foundation.storage.exporters.csv import Column, write_csv

DETECTION_DATASET_NAME = "detections.csv"

DETECTION_COLUMNS: tuple[Column, ...] = (
    Column("detection_id", "detection_id"),
    Column("camera_id", "camera_id"),
    Column("frame_id", "frame_id"),
    Column("track_id", "track_id"),
    Column("timestamp", "timestamp"),
    Column("class_name", "class_name"),
    Column("original_class_name", "original_class_name"),
    Column("confidence", "confidence"),
    Column("x1", "x1"),
    Column("y1", "y1"),
    Column("x2", "x2"),
    Column("y2", "y2"),
    Column("model_id", "model_id"),
    Column("model_version", "model_version"),
    Column("backend", "backend"),
    Column("model_run_id", "model_run_id"),
    Column("evidence_id", "evidence_id"),
    Column("evidence_path", "evidence_path"),
    Column("evidence_status", "evidence_status"),
    Column("evidence_file_exists", "evidence_file_exists"),
    Column("evidence_sha256", "evidence_sha256"),
    Column("evidence_size_bytes", "evidence_size_bytes"),
    Column("evidence_width", "evidence_width"),
    Column("evidence_height", "evidence_height"),
    Column("archive_state", "archive_state"),
    Column("archive_drive_file_id", "archive_drive_file_id"),
    Column("archive_verified_at", "archive_verified_at"),
    Column("archive_local_deleted_at", "archive_local_deleted_at"),
    Column("record_id", "record_id"),
)

EVIDENCE_COLUMNS: tuple[Column, ...] = (
    Column("evidence_id", "evidence_id"),
    Column("record_id", "record_id"),
    Column("detection_id", "detection_id"),
    Column("camera_id", "camera_id"),
    Column("class_name", "class_name"),
    Column("evidence_type", "evidence_type"),
    Column("timestamp", "timestamp"),
    Column("file_path", "file_path"),
    Column("sha256", "sha256"),
    Column("size_bytes", "size_bytes"),
    Column("width", "width"),
    Column("height", "height"),
    Column("status", "status"),
    Column("archive_state", "archive_state"),
    Column("archive_drive_file_id", "archive_drive_file_id"),
    Column("archive_verified_at", "archive_verified_at"),
    Column("archive_local_deleted_at", "archive_local_deleted_at"),
)

MODEL_RUN_COLUMNS: tuple[Column, ...] = (
    Column("model_run_id", "model_run_id"),
    Column("model_id", "model_id"),
    Column("backend", "backend"),
    Column("version", "version"),
    Column("sha256", "sha256"),
    Column("device", "device"),
    Column("imgsz", "imgsz"),
    Column("started_at", "started_at"),
    Column("ended_at", "ended_at"),
    Column("config_json", "config_json", format="json"),
)


@dataclass(frozen=True, slots=True)
class ExportResult:
    """Outcome of one CSV regeneration."""

    path: Path
    rows: int
    missing_files: int = 0


@dataclass(frozen=True, slots=True)
class ExportReport:
    """Outcome of a full export run."""

    files: tuple[ExportResult, ...] = ()
    errors: tuple[str, ...] = field(default_factory=tuple)

    @property
    def rows(self) -> int:
        return sum(item.rows for item in self.files)

    @property
    def missing_files(self) -> int:
        return sum(item.missing_files for item in self.files)


def _iso(value: datetime | None) -> str:
    if value is None:
        return ""
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds")


class StorageExporter:
    """Regenerate the detection, evidence and model-run CSVs from SQLite."""

    def __init__(
        self,
        store: RecordStore,
        export_root: str | Path,
        *,
        evidence_root: str | Path,
    ) -> None:
        self.store = store
        self.export_root = Path(export_root)
        self.evidence_root = Path(evidence_root).expanduser().resolve()
        self.detections = DetectionRepository(store)
        self.evidence = EvidenceRepository(store)
        self.model_runs = ModelRunRepository(store)
        self.archive = ArchiveOutbox(store)

    @property
    def detection_dataset_path(self) -> Path:
        """The one combined CSV that sits beside the class folders."""
        return self.evidence_root / "detections" / DETECTION_DATASET_NAME

    def export_detection_dataset(self, path: str | Path | None = None) -> ExportReport:
        """Regenerate only the combined ``detections.csv``; never raise."""
        target = Path(path) if path is not None else self.detection_dataset_path
        try:
            return ExportReport(files=(self.export_detections(target),))
        except Exception as exc:  # fail soft: report and continue
            return ExportReport(errors=(f"{DETECTION_DATASET_NAME}: {type(exc).__name__}: {exc}",))

    def export_all(self) -> ExportReport:
        """Write every supported dataset; one failure does not stop the rest."""
        results: list[ExportResult] = []
        errors: list[str] = []
        for name, exporter in (
            ("detections.csv", self.export_detections),
            ("evidence_index.csv", self.export_evidence_index),
            ("model_runs.csv", self.export_model_runs),
        ):
            try:
                results.append(exporter(self.export_root / name))
            except Exception as exc:  # fail soft: report and continue
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
        return ExportReport(files=tuple(results), errors=tuple(errors))

    def export_detections(self, path: str | Path) -> ExportResult:
        evidence_by_id = {item.evidence_id: item for item in self.evidence.list_all()}
        archive_by_id = {item.evidence_id: item for item in self.archive.list_all()}
        rows = []
        missing = 0
        for row in self.detections.list_all():
            box = row.box
            evidence = evidence_by_id.get(row.evidence_id) if row.evidence_id else None
            archive = archive_by_id.get(row.evidence_id) if row.evidence_id else None
            evidence_path = row.evidence_path or (evidence.rel_path if evidence else None)
            file_exists = ""
            if evidence is not None and evidence.status.value == "stored":
                if (self.evidence_root / evidence.rel_path).is_file():
                    file_exists = "yes"
                else:
                    file_exists = "no"
                    if archive is None or not archive.verified:
                        missing += 1
            rows.append(
                {
                    "detection_id": row.detection_id,
                    "camera_id": row.camera_id,
                    "frame_id": row.frame_id,
                    "track_id": row.track_id,
                    "timestamp": _iso(row.captured_at),
                    "class_name": row.class_name,
                    "original_class_name": row.original_class_name,
                    "confidence": row.confidence,
                    "x1": box.x0 if box else None,
                    "y1": box.y0 if box else None,
                    "x2": box.x1 if box else None,
                    "y2": box.y1 if box else None,
                    "model_id": row.model_id,
                    "model_version": row.model_version,
                    "backend": row.backend,
                    "model_run_id": row.model_run_id,
                    "evidence_id": row.evidence_id,
                    "evidence_path": evidence_path,
                    "evidence_status": row.evidence_status,
                    "evidence_file_exists": file_exists,
                    "evidence_sha256": evidence.sha256 if evidence else None,
                    "evidence_size_bytes": evidence.size if evidence else None,
                    "evidence_width": evidence.width if evidence else None,
                    "evidence_height": evidence.height if evidence else None,
                    "archive_state": archive.status.value if archive else None,
                    "archive_drive_file_id": archive.drive_file_id if archive else None,
                    "archive_verified_at": _iso(archive.verified_at) if archive else "",
                    "archive_local_deleted_at": (_iso(archive.local_deleted_at) if archive else ""),
                    "record_id": row.record_id,
                }
            )
        target = write_csv(path, DETECTION_COLUMNS, rows)
        return ExportResult(path=target, rows=len(rows), missing_files=missing)

    def export_evidence_index(self, path: str | Path) -> ExportResult:
        archive_by_id = {item.evidence_id: item for item in self.archive.list_all()}
        rows = []
        missing = 0
        for item in self.evidence.list_all():
            archive = archive_by_id.get(item.evidence_id)
            file_path = ""
            if item.status.value == "stored":
                candidate = self.evidence_root / item.rel_path
                if candidate.is_file():
                    file_path = item.rel_path
                elif archive is None or not archive.verified:
                    missing += 1
            rows.append(
                {
                    "evidence_id": item.evidence_id,
                    "record_id": item.record_id,
                    "detection_id": item.detection_id,
                    "camera_id": item.camera_id,
                    "class_name": item.class_name,
                    "evidence_type": item.kind,
                    "timestamp": _iso(item.captured_at),
                    "file_path": file_path,
                    "sha256": item.sha256,
                    "size_bytes": item.size,
                    "width": item.width,
                    "height": item.height,
                    "status": item.status.value,
                    "archive_state": archive.status.value if archive else None,
                    "archive_drive_file_id": archive.drive_file_id if archive else None,
                    "archive_verified_at": _iso(archive.verified_at) if archive else "",
                    "archive_local_deleted_at": (_iso(archive.local_deleted_at) if archive else ""),
                }
            )
        target = write_csv(path, EVIDENCE_COLUMNS, rows)
        return ExportResult(path=target, rows=len(rows), missing_files=missing)

    def export_model_runs(self, path: str | Path) -> ExportResult:
        rows = [
            {
                "model_run_id": run.model_run_id,
                "model_id": run.model_id,
                "backend": run.backend,
                "version": run.version,
                "sha256": run.sha256,
                "device": run.device,
                "imgsz": run.imgsz,
                "started_at": _iso(run.started_at),
                "ended_at": _iso(run.ended_at),
                "config_json": dict(run.config or {}),
            }
            for run in self.model_runs.list_all()
        ]
        target = write_csv(path, MODEL_RUN_COLUMNS, rows)
        return ExportResult(path=target, rows=len(rows))


__all__ = [
    "DETECTION_COLUMNS",
    "DETECTION_DATASET_NAME",
    "EVIDENCE_COLUMNS",
    "MODEL_RUN_COLUMNS",
    "ExportReport",
    "ExportResult",
    "StorageExporter",
]
