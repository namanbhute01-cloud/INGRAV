"""Storage ports.

These protocols are structural: the SQLite implementation and a future memory or
Postgres adapter can satisfy them without inheritance.  Business logic depends on
these names, not on ``sqlite3``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from ingrav.contracts.record import LogEntry, Record
from ingrav.contracts.status import VerificationStatus


@runtime_checkable
class RecordStore(Protocol):
    """Records, optimistic versions, snapshots and the append-only log."""

    def allocate_id(self, namespace: str, template: str, *, period: str | None = None) -> str: ...

    def create_record(
        self, record_type: str, doc: Mapping[str, Any], *, state: str = "open"
    ) -> Record: ...

    def get_record(self, record_id: str) -> Record | None: ...

    def update_record(
        self,
        record_id: str,
        doc: Mapping[str, Any],
        *,
        state: str | None = None,
        status: VerificationStatus | None = None,
        reason: str = "",
        actor: str = "system",
    ) -> Record: ...

    def append_log(self, entry: LogEntry) -> LogEntry: ...

    def verify_chain(self, record_id: str) -> bool: ...


@runtime_checkable
class EvidenceStore(Protocol):
    """Evidence pointers and staged writes."""

    def create_pending(self, **fields: Any) -> Any: ...

    def mark_stored(self, **fields: Any) -> Any: ...

    def mark_failed(self, evidence_id: str, error: str) -> Any: ...

    def list_for_record(self, record_id: str) -> Sequence[Any]: ...


@runtime_checkable
class DetectionStore(Protocol):
    """Policy-gated detection rows and model-run provenance."""

    def append(self, *args: Any, **kwargs: Any) -> Any: ...

    def list_for_record(self, record_id: str, *, limit: int = 10_000) -> Sequence[Any]: ...


@runtime_checkable
class IdService(Protocol):
    """Allocate a formatted ID in the same transaction as the insert."""

    def next(self, namespace: str, template: str, *, period: str | None = None) -> str: ...


@runtime_checkable
class AuditLog(Protocol):
    """Append-only audit of corrections, merges and exports."""

    def record(
        self,
        *,
        entity: str,
        entity_id: str,
        action: str,
        old: Mapping[str, Any] | None = None,
        new: Mapping[str, Any] | None = None,
        reason: str = "",
        actor: str = "system",
        ts: datetime | None = None,
    ) -> None: ...


class ExportService(Protocol):
    """Generate CSV/JSONL/receipts from the database."""

    def export(self, target: str, rows: Iterable[Mapping[str, Any]]) -> Any: ...


__all__ = [
    "AuditLog",
    "DetectionStore",
    "EvidenceStore",
    "ExportService",
    "IdService",
    "RecordStore",
]
