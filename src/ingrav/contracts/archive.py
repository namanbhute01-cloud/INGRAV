"""Archive outbox contracts for permanent image storage.

The local evidence folder is a staging area.  Google Drive is the permanent
archive.  An :class:`ArchiveRecord` describes one evidence file's durable
upload state without containing credentials or remote paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from ingrav.contracts.records import require_aware


class ArchiveStatus(str, Enum):
    """Durable state of one evidence file in the archive outbox."""

    PENDING = "pending"
    UPLOADING = "uploading"
    RETRY = "retry"
    VERIFIED = "verified"
    LOCAL_DELETED = "local_deleted"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ArchiveRecord:
    """One archive outbox row.

    ``drive_file_id`` may be reserved before the upload starts, so a retry can
    reuse the same Drive file id instead of creating a duplicate.  The state
    tells whether that id has been verified.
    """

    evidence_id: str
    status: ArchiveStatus
    attempts: int
    next_attempt_at: datetime
    created_at: datetime
    updated_at: datetime
    lease_until: datetime | None = None
    drive_file_id: str | None = None
    drive_parent_id: str | None = None
    drive_name: str | None = None
    remote_size: int | None = None
    remote_md5: str | None = None
    last_error: str | None = None
    verified_at: datetime | None = None
    local_deleted_at: datetime | None = None

    def __post_init__(self) -> None:
        if not self.evidence_id:
            raise ValueError("archive evidence_id must not be empty")
        if self.attempts < 0:
            raise ValueError("archive attempts must be >= 0")
        if self.remote_size is not None and self.remote_size < 0:
            raise ValueError("archive remote_size must be >= 0")
        for name in (
            "next_attempt_at",
            "created_at",
            "updated_at",
            "lease_until",
            "verified_at",
            "local_deleted_at",
        ):
            value = getattr(self, name)
            if value is not None:
                require_aware(value, f"ArchiveRecord.{name}")

    @property
    def verified(self) -> bool:
        """Whether a remote copy has been verified."""
        return self.status in {ArchiveStatus.VERIFIED, ArchiveStatus.LOCAL_DELETED}


__all__ = ["ArchiveRecord", "ArchiveStatus"]
