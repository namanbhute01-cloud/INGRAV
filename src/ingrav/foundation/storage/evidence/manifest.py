"""Deterministic evidence manifests built from stored rows."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from ingrav.contracts.records import EvidenceFile
from ingrav.foundation.storage.database.records import utc_now


def build_manifest(
    record_id: str,
    files: Sequence[EvidenceFile],
    *,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    """Build the JSON manifest for one record without touching the filesystem."""
    when = generated_at or utc_now()
    return {
        "record_id": record_id,
        "generated_at": when.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "files": [
            {
                "evidence_id": item.evidence_id,
                "role": item.role,
                "kind": item.kind,
                "camera_id": item.camera_id,
                "captured_at": item.captured_at.isoformat() if item.captured_at else None,
                "width": item.width,
                "height": item.height,
                "sha256": item.sha256,
                "rel_path": item.rel_path,
                "status": item.status.value,
            }
            for item in files
        ],
    }


__all__ = ["build_manifest"]
