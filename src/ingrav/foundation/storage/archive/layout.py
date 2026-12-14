"""Drive folder layout for archived evidence.

Detection evidence mirrors the local plural class folders.  Record-owned
evidence keeps one folder per record.  The archive root also reserves
``exports`` for future database snapshots.
"""

from __future__ import annotations

from ingrav.contracts.records import EvidenceFile
from ingrav.contracts.taxonomy import DETECTION_FOLDER_ALIASES, detection_folder_name
from ingrav.foundation.storage.evidence.path_manager import safe_component

ARCHIVE_ROOT_NAME = "INGRAV_ARCHIVE"
DETECTIONS_FOLDER = "detections"
RECORDS_FOLDER = "records"
EXPORTS_FOLDER = "exports"
UNASSIGNED_RECORD_FOLDER = "_unassigned"
DETECTION_CLASS_FOLDERS: tuple[str, ...] = tuple(sorted(set(DETECTION_FOLDER_ALIASES.values())))


def evidence_folder_parts(evidence: EvidenceFile) -> tuple[str, ...]:
    """Return the Drive path below the archive root for one evidence row."""
    if evidence.role == "detection":
        raw_class = evidence.class_name or evidence.meta.get("class_name")
        return (DETECTIONS_FOLDER, detection_folder_name(str(raw_class) if raw_class else None))
    if evidence.record_id:
        return (RECORDS_FOLDER, safe_component(evidence.record_id, field="record_id"))
    return (RECORDS_FOLDER, UNASSIGNED_RECORD_FOLDER)


def evidence_remote_name(evidence: EvidenceFile) -> str:
    """Use the unique local filename as the remote filename."""
    return evidence.rel_path.rsplit("/", 1)[-1]


def evidence_remote_path(evidence: EvidenceFile) -> str:
    """Human-readable remote path used in documentation and diagnostics."""
    return "/".join((*evidence_folder_parts(evidence), evidence_remote_name(evidence)))


__all__ = [
    "ARCHIVE_ROOT_NAME",
    "DETECTIONS_FOLDER",
    "DETECTION_CLASS_FOLDERS",
    "EXPORTS_FOLDER",
    "RECORDS_FOLDER",
    "UNASSIGNED_RECORD_FOLDER",
    "evidence_folder_parts",
    "evidence_remote_name",
    "evidence_remote_path",
]
