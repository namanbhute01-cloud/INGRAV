"""Storage facade owning the database connection and repositories."""

from __future__ import annotations

from pathlib import Path

from ingrav.foundation.storage.audit import AuditRepository
from ingrav.foundation.storage.database.detections import (
    DetectionRepository,
    ModelRunRepository,
)
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.evidence.path_manager import PathManager
from ingrav.foundation.storage.evidence.writer import EvidenceRepository, EvidenceWriter


class StorageManager:
    """Open one database/evidence root and expose the repositories."""

    def __init__(
        self,
        database_path: str | Path,
        *,
        evidence_root: str | Path | None = None,
        migrate: bool = True,
        jpeg_quality: int = 90,
        image_format: str = "jpg",
        min_free_gb: float = 0.0,
    ) -> None:
        path = Path(database_path).expanduser()
        self.records = RecordStore(path, migrate=migrate)
        self.detections = DetectionRepository(self.records)
        self.model_runs = ModelRunRepository(self.records)
        self.evidence = EvidenceRepository(self.records)
        self.audit = AuditRepository(self.records)
        root = Path(evidence_root).expanduser() if evidence_root else path.parent / "evidence"
        self.paths = PathManager(root)
        self.evidence_writer = EvidenceWriter(
            self.evidence,
            self.paths,
            jpeg_quality=jpeg_quality,
            image_format=image_format,
            min_free_gb=min_free_gb,
        )

    def close(self) -> None:
        self.records.close()

    def __enter__(self) -> StorageManager:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = ["StorageManager"]
