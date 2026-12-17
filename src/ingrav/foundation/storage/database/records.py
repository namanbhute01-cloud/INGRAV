"""Generic record, timeline and snapshot storage.

Module 03 stores records without interpreting their document.  A use case
supplies ``record_type``, the document and its own ID template.  Every update
writes the previous version to ``record_snapshots`` with a SHA-256 chain so a
later ``verify`` can detect edited history.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict, TypeVar

from ingrav.contracts.records import LogEntry, Record
from ingrav.contracts.status import VerificationStatus
from ingrav.foundation.storage.database.migrations import apply_migrations
from ingrav.foundation.storage.database.schema import CORE_MIGRATIONS
from ingrav.foundation.storage.database.sqlite import connect_database

_T = TypeVar("_T")


class RecordCounts(TypedDict):
    """Aggregate counts for one record type."""

    total: int
    by_state: dict[str, int]
    by_status: dict[str, int]


class StorageError(RuntimeError):
    """A record, log entry or snapshot could not be persisted."""


def utc_now() -> datetime:
    """Timezone-aware current UTC time."""
    return datetime.now(timezone.utc)


def to_json(value: object) -> str:
    """Canonical JSON used for documents and hashes."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _record_from_row(row: sqlite3.Row) -> Record:
    status = row["status"]
    return Record(
        record_id=str(row["record_id"]),
        record_type=str(row["record_type"]),
        state=str(row["state"]),
        status=VerificationStatus(status) if status else None,
        doc=json.loads(str(row["doc_json"])),
        version=int(row["version"]),
        created_at=_parse_iso(str(row["created_at"])),
        updated_at=_parse_iso(str(row["updated_at"])),
        closed_at=_parse_iso(str(row["closed_at"])) if row["closed_at"] else None,
    )


def _log_from_row(row: sqlite3.Row) -> LogEntry:
    return LogEntry(
        seq=int(row["seq"]),
        record_id=str(row["record_id"]) if row["record_id"] is not None else None,
        message_id=str(row["message_id"]),
        kind=str(row["kind"]),
        source=str(row["source"]),
        observed_at=_parse_iso(str(row["observed_at"])),
        received_at=_parse_iso(str(row["received_at"])),
        camera_id=str(row["camera_id"]) if row["camera_id"] is not None else None,
        keys=json.loads(str(row["keys_json"] or "{}")),
        payload=json.loads(str(row["payload_json"] or "{}")),
    )


class RecordStore:
    """One SQLite connection guarded by a re-entrant lock."""

    def __init__(self, path: str | Path, *, migrate: bool = True) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._connection = connect_database(self.path)
        if migrate:
            apply_migrations(self._connection, CORE_MIGRATIONS, namespace="core")
        self._closed = False

    @property
    def connection(self) -> sqlite3.Connection:
        """Borrow the connection; callers must hold the store lock."""
        if self._closed:
            raise StorageError("record store is closed")
        return self._connection

    def close(self) -> None:
        """Close the connection; safe to call twice."""
        with self._lock:
            if not self._closed:
                self._connection.close()
                self._closed = True

    def __enter__(self) -> RecordStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _run(self, operation: Callable[[], _T]) -> _T:
        with self._lock:
            return operation()

    def allocate_id(
        self,
        namespace: str,
        template: str,
        *,
        period: str | None = None,
        start: int = 1,
    ) -> str:
        """Allocate the next value from a namespaced counter."""
        with self._lock:
            connection = self.connection
            connection.execute("BEGIN IMMEDIATE")
            try:
                value = self._allocate_locked(connection, namespace, period, start)
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
            return template.format(year=period or "", seq=value, value=value)

    def _allocate_locked(
        self,
        connection: sqlite3.Connection,
        namespace: str,
        period: str | None,
        start: int,
    ) -> int:
        key = period or "all"
        row = connection.execute(
            "SELECT last_seq FROM counters WHERE namespace = ? AND period = ?",
            (namespace, key),
        ).fetchone()
        value = start if row is None else int(row["last_seq"]) + 1
        connection.execute(
            """
            INSERT INTO counters (namespace, period, last_seq) VALUES (?, ?, ?)
            ON CONFLICT(namespace, period) DO UPDATE SET last_seq = excluded.last_seq
            """,
            (namespace, key, value),
        )
        return value

    def create_record(
        self,
        record_type: str,
        doc: Mapping[str, Any],
        *,
        record_id: str | None = None,
        state: str = "open",
        status: VerificationStatus | None = None,
        tags: Mapping[str, Any] | None = None,
    ) -> Record:
        """Insert a record, optionally allocating its ID in the same transaction."""

        def operation() -> Record:
            connection = self.connection
            now = utc_now()
            connection.execute("BEGIN IMMEDIATE")
            try:
                identifier = record_id
                if identifier is None:
                    allocated = self._allocate_locked(connection, "records", None, 1)
                    identifier = f"REC-{allocated:08d}"
                if not identifier:
                    raise StorageError("record_id must not be empty")
                connection.execute(
                    """
                    INSERT INTO records (
                      record_id, record_type, state, status, doc_json, version,
                      tags_json, created_at, updated_at, closed_at
                    ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                    """,
                    (
                        identifier,
                        record_type,
                        state,
                        status.value if status else None,
                        to_json(doc),
                        to_json(tags) if tags is not None else None,
                        _iso(now),
                        _iso(now),
                        _iso(now) if state == "closed" else None,
                    ),
                )
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
            row = connection.execute(
                "SELECT * FROM records WHERE record_id = ?", (identifier,)
            ).fetchone()
            if row is None:  # pragma: no cover - insert just succeeded
                raise StorageError("record disappeared after insert")
            return _record_from_row(row)

        return self._run(operation)

    def get_record(self, record_id: str) -> Record | None:
        """Return one record or ``None``."""

        def operation() -> Record | None:
            row = self.connection.execute(
                "SELECT * FROM records WHERE record_id = ?", (record_id,)
            ).fetchone()
            return _record_from_row(row) if row else None

        return self._run(operation)

    def record_counts(self, record_type: str) -> RecordCounts:
        """Aggregate one record type by lifecycle state and verification status."""
        with self._lock:
            total_row = self.connection.execute(
                "SELECT COUNT(*) FROM records WHERE record_type = ?", (record_type,)
            ).fetchone()
            state_rows = self.connection.execute(
                "SELECT state, COUNT(*) FROM records WHERE record_type = ? "
                "GROUP BY state ORDER BY state",
                (record_type,),
            ).fetchall()
            status_rows = self.connection.execute(
                "SELECT status, COUNT(*) FROM records WHERE record_type = ? "
                "GROUP BY status ORDER BY status",
                (record_type,),
            ).fetchall()
        return {
            "total": int(total_row[0]) if total_row else 0,
            "by_state": {str(row[0] or "unknown"): int(row[1]) for row in state_rows},
            "by_status": {str(row[0] or "unknown"): int(row[1]) for row in status_rows},
        }

    def list_records(
        self,
        *,
        record_type: str | None = None,
        state: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Record]:
        """List newest records first."""
        if limit <= 0:
            raise ValueError("limit must be > 0")
        if offset < 0:
            raise ValueError("offset must be >= 0")

        def operation() -> list[Record]:
            clauses: list[str] = []
            params: list[object] = []
            if record_type is not None:
                clauses.append("record_type = ?")
                params.append(record_type)
            if state is not None:
                clauses.append("state = ?")
                params.append(state)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            params.extend([limit, offset])
            rows = self.connection.execute(
                f"SELECT * FROM records {where} ORDER BY updated_at DESC, record_id DESC LIMIT ? OFFSET ?",
                params,
            ).fetchall()
            return [_record_from_row(row) for row in rows]

        return self._run(operation)

    def update_record(
        self,
        record_id: str,
        doc: Mapping[str, Any],
        *,
        state: str | None = None,
        status: VerificationStatus | None = None,
        expected_version: int | None = None,
        reason: str | None = None,
        actor: str | None = None,
    ) -> Record:
        """Replace the document and snapshot the previous version atomically."""

        def operation() -> Record:
            connection = self.connection
            connection.execute("BEGIN IMMEDIATE")
            try:
                row = connection.execute(
                    "SELECT * FROM records WHERE record_id = ?", (record_id,)
                ).fetchone()
                if row is None:
                    raise KeyError(record_id)
                current = _record_from_row(row)
                if expected_version is not None and current.version != expected_version:
                    raise StorageError(
                        f"record {record_id} changed: expected version "
                        f"{expected_version}, found {current.version}"
                    )
                previous_hash = connection.execute(
                    """
                    SELECT sha256 FROM record_snapshots
                    WHERE record_id = ? ORDER BY version DESC LIMIT 1
                    """,
                    (record_id,),
                ).fetchone()
                snapshot_hash = hashlib.sha256(to_json(dict(current.doc)).encode()).hexdigest()
                connection.execute(
                    """
                    INSERT INTO record_snapshots (
                      record_id, version, doc_json, sha256, prev_hash, reason, actor, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record_id,
                        current.version,
                        to_json(dict(current.doc)),
                        snapshot_hash,
                        str(previous_hash["sha256"]) if previous_hash else None,
                        reason,
                        actor,
                        _iso(utc_now()),
                    ),
                )
                new_state = state or current.state
                new_status = status if status is not None else current.status
                closed_at = current.closed_at
                if new_state == "closed" and closed_at is None:
                    closed_at = utc_now()
                connection.execute(
                    """
                    UPDATE records
                    SET doc_json = ?, version = ?, state = ?, status = ?,
                        updated_at = ?, closed_at = ?
                    WHERE record_id = ?
                    """,
                    (
                        to_json(doc),
                        current.version + 1,
                        new_state,
                        new_status.value if new_status else None,
                        _iso(utc_now()),
                        _iso(closed_at) if closed_at else None,
                        record_id,
                    ),
                )
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
            updated = connection.execute(
                "SELECT * FROM records WHERE record_id = ?", (record_id,)
            ).fetchone()
            if updated is None:  # pragma: no cover
                raise StorageError("record disappeared after update")
            return _record_from_row(updated)

        return self._run(operation)

    def append_log(
        self,
        *,
        message_id: str,
        kind: str,
        source: str,
        observed_at: datetime,
        received_at: datetime,
        record_id: str | None = None,
        camera_id: str | None = None,
        keys: Mapping[str, Any] | None = None,
        payload: Mapping[str, Any] | None = None,
        link_decision: str | None = None,
        link_confidence: float | None = None,
    ) -> LogEntry:
        """Append one timeline entry; duplicate ``message_id`` returns the first."""
        with self._lock:
            connection = self.connection
            connection.execute(
                """
                INSERT OR IGNORE INTO record_log (
                  record_id, message_id, kind, source, observed_at, received_at,
                  camera_id, keys_json, payload_json, link_decision, link_confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    message_id,
                    kind,
                    source,
                    _iso(observed_at),
                    _iso(received_at),
                    camera_id,
                    to_json(keys or {}),
                    to_json(payload or {}),
                    link_decision,
                    link_confidence,
                ),
            )
            row = connection.execute(
                "SELECT * FROM record_log WHERE message_id = ?", (message_id,)
            ).fetchone()
            if row is None:  # pragma: no cover
                raise StorageError("log entry disappeared after insert")
            return _log_from_row(row)

    def list_log(self, record_id: str | None = None, *, limit: int = 1000) -> list[LogEntry]:
        """Return log entries oldest first."""

        def operation() -> list[LogEntry]:
            if record_id is None:
                rows = self.connection.execute(
                    "SELECT * FROM record_log ORDER BY seq LIMIT ?", (limit,)
                ).fetchall()
            else:
                rows = self.connection.execute(
                    "SELECT * FROM record_log WHERE record_id = ? ORDER BY seq LIMIT ?",
                    (record_id, limit),
                ).fetchall()
            return [_log_from_row(row) for row in rows]

        return self._run(operation)

    def list_recent_log(self, *, limit: int = 50) -> list[LogEntry]:
        """Return newest log entries first, for the operator dashboard."""
        if limit <= 0:
            raise ValueError("limit must be > 0")
        with self._lock:
            rows = self.connection.execute(
                "SELECT * FROM record_log ORDER BY seq DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_log_from_row(row) for row in rows]

    def snapshots(self, record_id: str) -> list[dict[str, Any]]:
        """Return snapshot metadata oldest first."""

        def operation() -> list[dict[str, Any]]:
            rows = self.connection.execute(
                """
                SELECT version, sha256, prev_hash, reason, actor, created_at
                FROM record_snapshots WHERE record_id = ? ORDER BY version
                """,
                (record_id,),
            ).fetchall()
            return [dict(row) for row in rows]

        return self._run(operation)

    def verify_chain(self, record_id: str) -> bool:
        """Verify each snapshot hash and its link to the previous snapshot."""

        def operation() -> bool:
            rows = self.connection.execute(
                "SELECT version, doc_json, sha256, prev_hash FROM record_snapshots "
                "WHERE record_id = ? ORDER BY version",
                (record_id,),
            ).fetchall()
            previous: str | None = None
            for row in rows:
                digest = hashlib.sha256(str(row["doc_json"]).encode()).hexdigest()
                if digest != row["sha256"] or row["prev_hash"] != previous:
                    return False
                previous = str(row["sha256"])
            return True

        return self._run(operation)

    def health(self) -> dict[str, object]:
        """Small health payload for the API."""
        with self._lock:
            try:
                records = int(self.connection.execute("SELECT COUNT(*) FROM records").fetchone()[0])
                evidence = int(
                    self.connection.execute("SELECT COUNT(*) FROM evidence_files").fetchone()[0]
                )
                return {"ok": True, "records": records, "evidence": evidence}
            except sqlite3.Error as exc:
                return {"ok": False, "error": type(exc).__name__}

    def record_ids(self) -> Sequence[str]:
        """Return all record IDs, newest first (small helper for exporters)."""
        with self._lock:
            rows = self.connection.execute(
                "SELECT record_id FROM records ORDER BY updated_at DESC"
            ).fetchall()
            return [str(row["record_id"]) for row in rows]


__all__ = ["RecordStore", "StorageError", "to_json", "utc_now"]
