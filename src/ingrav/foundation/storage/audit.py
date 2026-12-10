"""Append-only audit trail for corrections and merges."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from ingrav.foundation.storage.database.records import RecordStore, StorageError, to_json, utc_now


@dataclass(frozen=True, slots=True)
class AuditEntry:
    """One audit row, read back in insertion order."""

    audit_id: int
    entity: str
    entity_id: str
    action: str
    old: dict[str, Any] | None
    new: dict[str, Any] | None
    reason: str
    actor: str
    ts: datetime


class AuditRepository:
    """Write and read the ``audit`` table through the record store connection."""

    def __init__(self, store: RecordStore) -> None:
        self.store = store

    def record(
        self,
        *,
        entity: str,
        entity_id: str,
        action: str,
        old: dict[str, Any] | None = None,
        new: dict[str, Any] | None = None,
        reason: str = "",
        actor: str = "system",
        ts: datetime | None = None,
    ) -> AuditEntry:
        """Append one audit row and return it."""
        if not entity or not entity_id or not action:
            raise ValueError("entity, entity_id and action must not be empty")
        when = ts or utc_now()
        if when.tzinfo is None or when.utcoffset() is None:
            raise ValueError("audit timestamp must be timezone-aware")
        with self.store._lock:
            cursor = self.store.connection.execute(
                """
                INSERT INTO audit (entity, entity_id, action, old_json, new_json, reason, actor, ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entity,
                    entity_id,
                    action,
                    to_json(old) if old is not None else None,
                    to_json(new) if new is not None else None,
                    reason,
                    actor,
                    when.astimezone(timezone.utc)
                    .isoformat(timespec="milliseconds")
                    .replace("+00:00", "Z"),
                ),
            )
            audit_id = int(cursor.lastrowid or 0)
        return AuditEntry(
            audit_id=audit_id,
            entity=entity,
            entity_id=entity_id,
            action=action,
            old=old,
            new=new,
            reason=reason,
            actor=actor,
            ts=when,
        )

    def list_for(self, entity: str, entity_id: str) -> tuple[AuditEntry, ...]:
        """Return audit rows for one entity in insertion order."""
        with self.store._lock:
            rows = self.store.connection.execute(
                "SELECT * FROM audit WHERE entity = ? AND entity_id = ? ORDER BY audit_id",
                (entity, entity_id),
            ).fetchall()
        return tuple(
            AuditEntry(
                audit_id=int(row["audit_id"]),
                entity=str(row["entity"]),
                entity_id=str(row["entity_id"]),
                action=str(row["action"]),
                old=json.loads(str(row["old_json"])) if row["old_json"] is not None else None,
                new=json.loads(str(row["new_json"])) if row["new_json"] is not None else None,
                reason=str(row["reason"] or ""),
                actor=str(row["actor"] or "system"),
                ts=datetime.fromisoformat(str(row["ts"]).replace("Z", "+00:00")),
            )
            for row in rows
        )


def require_audit_table(store: RecordStore) -> None:
    """Fail early when the audit migration has not run."""
    with store._lock:
        row = store.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'audit'"
        ).fetchone()
    if row is None:
        raise StorageError("audit table is missing; run database migrations")


__all__ = ["AuditEntry", "AuditRepository", "require_audit_table"]
