"""Storage health checks shared by the CLI and the reset command.

The payload never includes plate text or full evidence paths: an operator gets
counts, status names and a small sample of missing relative paths.
"""

from __future__ import annotations

from pathlib import Path

from ingrav.foundation.storage.database.detections import (
    DetectionRepository,
    ModelRunRepository,
)
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.evidence import EvidenceRepository
from ingrav.runtime.storage_config import StorageConfig


def storage_health(storage: StorageConfig) -> dict[str, object]:
    """Return a small, JSON-friendly storage integrity payload."""
    store = RecordStore(storage.db_path)
    try:
        evidence_root = storage.evidence_root.expanduser().resolve()
        evidence = EvidenceRepository(store)
        statuses = evidence.count_by_status()
        missing: list[str] = []
        for item in evidence.list_all():
            if item.status.value != "stored":
                continue
            if not (evidence_root / item.rel_path).is_file():
                missing.append(item.rel_path)
        database = store.health()
        return {
            "ok": bool(database.get("ok")) and not missing,
            "database": database,
            "detections": DetectionRepository(store).count(),
            "model_runs": len(ModelRunRepository(store).list_all()),
            "evidence_status": statuses,
            "missing_files": {
                "count": len(missing),
                "sample": missing[:20],
            },
        }
    finally:
        store.close()


def count_files(root: Path) -> int:
    """Count regular files below *root* without following directory links."""
    if not root.is_dir():
        return 0
    return sum(1 for path in root.rglob("*") if path.is_file())


__all__ = ["count_files", "storage_health"]
