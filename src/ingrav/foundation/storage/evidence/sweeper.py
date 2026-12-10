"""Sweep stale pending evidence rows and find orphaned files."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from ingrav.contracts.records import EvidenceStatus
from ingrav.foundation.storage.database.records import utc_now
from ingrav.foundation.storage.evidence.checksum import sha256_bytes
from ingrav.foundation.storage.evidence.path_manager import PathError, PathManager
from ingrav.foundation.storage.evidence.writer import EvidenceRepository


def sweep_pending(
    repository: EvidenceRepository,
    paths: PathManager,
    *,
    stale_minutes: int = 15,
) -> dict[str, int]:
    """Finalise pending rows whose file exists, fail the rest."""
    cutoff = utc_now() - timedelta(minutes=stale_minutes)
    finalised = failed = skipped = 0
    for evidence in repository.list_by_status(EvidenceStatus.PENDING):
        created = evidence.created_at or utc_now()
        if created > cutoff:
            skipped += 1
            continue
        try:
            absolute = paths.resolve(evidence.rel_path)
        except PathError:
            repository.mark_failed(evidence.evidence_id, "invalid relative path")
            failed += 1
            continue
        if not absolute.is_file():
            repository.mark_failed(evidence.evidence_id, "file missing after pending write")
            failed += 1
            continue
        data = absolute.read_bytes()
        repository.mark_stored(
            evidence.evidence_id,
            sha256=sha256_bytes(data),
            size=len(data),
            width=None,
            height=None,
        )
        finalised += 1
    return {"finalised": finalised, "failed": failed, "skipped": skipped}


def find_orphans(repository: EvidenceRepository, root: str | Path) -> list[str]:
    """Return files under the evidence root that no row points at."""
    root_path = Path(root)
    known = {
        evidence.rel_path
        for status in EvidenceStatus
        for evidence in repository.list_by_status(status)
    }
    found: list[str] = []
    if not root_path.is_dir():
        return found
    for path in sorted(root_path.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root_path).as_posix()
        if relative in known or relative.endswith(".partial"):
            continue
        if path.name == "manifest.json":
            continue
        found.append(relative)
    return found


__all__ = ["find_orphans", "sweep_pending"]
