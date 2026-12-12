"""Generic record, log and evidence contracts.

The storage module persists these shapes without knowing what a record means.
A use case owns ``record_type`` and the structure inside ``doc``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from ingrav.contracts.status import VerificationStatus


class EvidenceStatus(str, Enum):
    """Staged-write state of one evidence file."""

    PENDING = "pending"
    STORED = "stored"
    FAILED = "failed"
    ORPHAN = "orphan"


def require_aware(value: datetime, field_name: str) -> None:
    """Raise when a timestamp has no usable UTC offset."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")


@dataclass(frozen=True, slots=True)
class EvidenceFile:
    """One stored pointer to an image on the filesystem."""

    evidence_id: str
    record_id: str | None
    camera_id: str | None
    role: str
    kind: str
    rel_path: str
    status: EvidenceStatus
    sha256: str | None = None
    size: int | None = None
    width: int | None = None
    height: int | None = None
    captured_at: datetime | None = None
    created_at: datetime | None = None
    error: str | None = None
    detection_id: int | None = None
    class_name: str | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.evidence_id:
            raise ValueError("evidence_id must not be empty")
        if not self.role:
            raise ValueError("evidence role must not be empty")
        if not self.rel_path:
            raise ValueError("evidence rel_path must not be empty")
        if self.size is not None and self.size < 0:
            raise ValueError("evidence size must be >= 0")
        for name in ("captured_at", "created_at"):
            value = getattr(self, name)
            if value is not None:
                require_aware(value, f"EvidenceFile.{name}")


@dataclass(frozen=True, slots=True)
class Record:
    """Generic record container; the use case defines the document."""

    record_id: str
    record_type: str
    state: str
    doc: Mapping[str, Any]
    version: int
    created_at: datetime
    updated_at: datetime
    status: VerificationStatus | None = None
    closed_at: datetime | None = None

    def __post_init__(self) -> None:
        if not self.record_id:
            raise ValueError("record_id must not be empty")
        if not self.record_type:
            raise ValueError("record_type must not be empty")
        if self.version < 1:
            raise ValueError("record version must be >= 1")
        require_aware(self.created_at, "Record.created_at")
        require_aware(self.updated_at, "Record.updated_at")
        if self.closed_at is not None:
            require_aware(self.closed_at, "Record.closed_at")


@dataclass(frozen=True, slots=True)
class LogEntry:
    """Append-only statement of what arrived and when."""

    seq: int
    record_id: str | None
    message_id: str
    kind: str
    source: str
    observed_at: datetime
    received_at: datetime
    camera_id: str | None = None
    keys: Mapping[str, Any] = field(default_factory=dict)
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.seq < 0:
            raise ValueError("log seq must be >= 0")
        if not self.message_id:
            raise ValueError("message_id must not be empty")
        require_aware(self.observed_at, "LogEntry.observed_at")
        require_aware(self.received_at, "LogEntry.received_at")


__all__ = [
    "EvidenceFile",
    "EvidenceStatus",
    "LogEntry",
    "Record",
    "require_aware",
]
