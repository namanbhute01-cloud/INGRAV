"""Durable SQLite outbox for permanent evidence uploads.

The outbox is independent of the inference and storage workers.  A row is
enqueued only after evidence is marked ``stored``; the uploader claims work
with a lease, records every attempt, and never deletes a local file until the
remote copy has been verified.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone

from ingrav.contracts.archive import ArchiveRecord, ArchiveStatus
from ingrav.foundation.storage.database.records import RecordStore, utc_now

_ERROR_LIMIT = 500


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse_iso(value: str | None) -> datetime | None:
    if value is None:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _record_from_row(row: sqlite3.Row) -> ArchiveRecord:
    return ArchiveRecord(
        evidence_id=str(row["evidence_id"]),
        status=ArchiveStatus(str(row["state"])),
        attempts=int(row["attempts"]),
        next_attempt_at=_parse_iso(str(row["next_attempt_at"])) or utc_now(),
        lease_until=_parse_iso(row["lease_until"]),
        drive_file_id=str(row["drive_file_id"]) if row["drive_file_id"] else None,
        drive_parent_id=str(row["drive_parent_id"]) if row["drive_parent_id"] else None,
        drive_name=str(row["drive_name"]) if row["drive_name"] else None,
        remote_size=int(row["remote_size"]) if row["remote_size"] is not None else None,
        remote_md5=str(row["remote_md5"]) if row["remote_md5"] else None,
        last_error=str(row["last_error"]) if row["last_error"] else None,
        created_at=_parse_iso(str(row["created_at"])) or utc_now(),
        updated_at=_parse_iso(str(row["updated_at"])) or utc_now(),
        verified_at=_parse_iso(row["verified_at"]),
        local_deleted_at=_parse_iso(row["local_deleted_at"]),
    )


class ArchiveOutbox:
    """Repository for ``archive_outbox`` using the record store's connection."""

    def __init__(self, store: RecordStore) -> None:
        self.store = store

    def enqueue(self, evidence_id: str, *, now: datetime | None = None) -> ArchiveRecord | None:
        """Add one stored evidence row to the archive queue, idempotently."""
        when = now or utc_now()
        with self.store._lock:
            connection = self.store.connection
            evidence = connection.execute(
                "SELECT status FROM evidence_files WHERE evidence_id = ?",
                (evidence_id,),
            ).fetchone()
            if evidence is None or str(evidence["status"]) != "stored":
                return None
            connection.execute(
                """
                INSERT INTO archive_outbox (
                  evidence_id, state, attempts, next_attempt_at, created_at, updated_at
                ) VALUES (?, 'pending', 0, ?, ?, ?)
                ON CONFLICT(evidence_id) DO NOTHING
                """,
                (evidence_id, _iso(when), _iso(when), _iso(when)),
            )
            row = connection.execute(
                "SELECT * FROM archive_outbox WHERE evidence_id = ?",
                (evidence_id,),
            ).fetchone()
            return _record_from_row(row) if row else None

    def enqueue_missing(self, *, limit: int = 10_000, now: datetime | None = None) -> int:
        """Queue stored evidence that predates the archive or lost its row."""
        if limit < 1:
            raise ValueError("limit must be >= 1")
        when = now or utc_now()
        with self.store._lock:
            cursor = self.store.connection.execute(
                """
                INSERT OR IGNORE INTO archive_outbox (
                  evidence_id, state, attempts, next_attempt_at, created_at, updated_at
                )
                SELECT evidence_id, 'pending', 0, ?, ?, ?
                FROM evidence_files
                WHERE status = 'stored'
                  AND evidence_id NOT IN (SELECT evidence_id FROM archive_outbox)
                ORDER BY created_at, evidence_id
                LIMIT ?
                """,
                (_iso(when), _iso(when), _iso(when), limit),
            )
            return max(0, int(cursor.rowcount))

    def get(self, evidence_id: str) -> ArchiveRecord | None:
        with self.store._lock:
            row = self.store.connection.execute(
                "SELECT * FROM archive_outbox WHERE evidence_id = ?",
                (evidence_id,),
            ).fetchone()
            return _record_from_row(row) if row else None

    def list_all(self, *, limit: int = 1_000_000) -> list[ArchiveRecord]:
        """Return every archive row oldest first, for exports and health."""
        with self.store._lock:
            rows = self.store.connection.execute(
                "SELECT * FROM archive_outbox ORDER BY archive_id LIMIT ?",
                (limit,),
            ).fetchall()
            return [_record_from_row(row) for row in rows]

    def list_by_state(
        self,
        status: ArchiveStatus,
        *,
        limit: int = 1_000,
    ) -> list[ArchiveRecord]:
        with self.store._lock:
            rows = self.store.connection.execute(
                """
                SELECT * FROM archive_outbox
                WHERE state = ? ORDER BY updated_at, archive_id LIMIT ?
                """,
                (status.value, limit),
            ).fetchall()
            return [_record_from_row(row) for row in rows]

    def list_by_states(
        self,
        statuses: Sequence[ArchiveStatus],
        *,
        limit: int = 1_000,
    ) -> list[ArchiveRecord]:
        if not statuses or limit < 1:
            return []
        placeholders = ",".join("?" for _ in statuses)
        with self.store._lock:
            rows = self.store.connection.execute(
                f"""
                SELECT * FROM archive_outbox
                WHERE state IN ({placeholders})
                ORDER BY updated_at, archive_id LIMIT ?
                """,
                [status.value for status in statuses] + [limit],
            ).fetchall()
            return [_record_from_row(row) for row in rows]

    def claim(
        self,
        *,
        limit: int,
        lease_s: float,
        max_attempts: int,
        now: datetime | None = None,
    ) -> list[ArchiveRecord]:
        """Lease due rows for one uploader; only one process can claim them."""
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if lease_s <= 0:
            raise ValueError("lease_s must be > 0")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        when = now or utc_now()
        lease_until = when + timedelta(seconds=lease_s)
        with self.store._lock:
            connection = self.store.connection
            connection.execute("BEGIN IMMEDIATE")
            try:
                due = connection.execute(
                    """
                    SELECT evidence_id FROM archive_outbox
                    WHERE state IN ('pending', 'retry')
                      AND next_attempt_at <= ?
                      AND attempts < ?
                    ORDER BY next_attempt_at, archive_id
                    LIMIT ?
                    """,
                    (_iso(when), max_attempts, limit),
                ).fetchall()
                claimed = [str(row["evidence_id"]) for row in due]
                for evidence_id in claimed:
                    connection.execute(
                        """
                        UPDATE archive_outbox
                        SET state = 'uploading', attempts = attempts + 1,
                            lease_until = ?, updated_at = ?, last_error = NULL
                        WHERE evidence_id = ? AND state IN ('pending', 'retry')
                        """,
                        (_iso(lease_until), _iso(when), evidence_id),
                    )
                if claimed:
                    placeholders = ",".join("?" for _ in claimed)
                    rows = connection.execute(
                        f"""
                        SELECT * FROM archive_outbox
                        WHERE evidence_id IN ({placeholders})
                          AND state = 'uploading' AND lease_until = ?
                        ORDER BY archive_id
                        """,
                        [*claimed, _iso(lease_until)],
                    ).fetchall()
                else:
                    rows = []
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
            return [_record_from_row(row) for row in rows]

    def recover_stale(self, *, now: datetime | None = None) -> int:
        """Return expired upload leases to ``retry`` without losing the row."""
        when = now or utc_now()
        with self.store._lock:
            cursor = self.store.connection.execute(
                """
                UPDATE archive_outbox
                SET state = 'retry', lease_until = NULL, next_attempt_at = ?,
                    updated_at = ?,
                    last_error = COALESCE(last_error, 'upload lease expired')
                WHERE state = 'uploading'
                  AND (lease_until IS NULL OR lease_until <= ?)
                """,
                (_iso(when), _iso(when), _iso(when)),
            )
            return int(cursor.rowcount)

    def fail_exhausted(self, *, max_attempts: int, now: datetime | None = None) -> int:
        """Mark retry rows that have no attempts left as permanently failed."""
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        when = now or utc_now()
        with self.store._lock:
            cursor = self.store.connection.execute(
                """
                UPDATE archive_outbox
                SET state = 'failed', lease_until = NULL, updated_at = ?,
                    last_error = COALESCE(last_error, 'maximum upload attempts reached')
                WHERE state = 'retry' AND attempts >= ?
                """,
                (_iso(when), max_attempts),
            )
            return int(cursor.rowcount)

    def reserve_drive_id(
        self,
        evidence_id: str,
        drive_file_id: str,
        *,
        now: datetime | None = None,
    ) -> ArchiveRecord | None:
        """Store a pre-generated Drive file id so retries cannot duplicate it."""
        if not drive_file_id:
            raise ValueError("drive_file_id must not be empty")
        when = now or utc_now()
        with self.store._lock:
            self.store.connection.execute(
                """
                UPDATE archive_outbox
                SET drive_file_id = COALESCE(drive_file_id, ?), updated_at = ?
                WHERE evidence_id = ?
                """,
                (drive_file_id, _iso(when), evidence_id),
            )
            row = self.store.connection.execute(
                "SELECT * FROM archive_outbox WHERE evidence_id = ?",
                (evidence_id,),
            ).fetchone()
            return _record_from_row(row) if row else None

    def adopt_remote(
        self,
        evidence_id: str,
        *,
        drive_file_id: str,
        drive_parent_id: str,
        drive_name: str,
        now: datetime | None = None,
    ) -> ArchiveRecord | None:
        """Record a remote file found by evidence id before uploading again."""
        when = now or utc_now()
        with self.store._lock:
            self.store.connection.execute(
                """
                UPDATE archive_outbox
                SET drive_file_id = COALESCE(drive_file_id, ?),
                    drive_parent_id = COALESCE(drive_parent_id, ?),
                    drive_name = COALESCE(drive_name, ?),
                    updated_at = ?
                WHERE evidence_id = ?
                """,
                (drive_file_id, drive_parent_id, drive_name, _iso(when), evidence_id),
            )
            row = self.store.connection.execute(
                "SELECT * FROM archive_outbox WHERE evidence_id = ?",
                (evidence_id,),
            ).fetchone()
            return _record_from_row(row) if row else None

    def mark_verified(
        self,
        evidence_id: str,
        *,
        drive_file_id: str,
        drive_parent_id: str,
        drive_name: str,
        remote_size: int,
        remote_md5: str | None,
        now: datetime | None = None,
    ) -> ArchiveRecord:
        when = now or utc_now()
        with self.store._lock:
            self.store.connection.execute(
                """
                UPDATE archive_outbox
                SET state = 'verified', lease_until = NULL, drive_file_id = ?,
                    drive_parent_id = ?, drive_name = ?, remote_size = ?,
                    remote_md5 = ?, last_error = NULL, verified_at = ?,
                    updated_at = ?
                WHERE evidence_id = ?
                """,
                (
                    drive_file_id,
                    drive_parent_id,
                    drive_name,
                    remote_size,
                    remote_md5,
                    _iso(when),
                    _iso(when),
                    evidence_id,
                ),
            )
            return self.require(evidence_id)

    def mark_retry(
        self,
        evidence_id: str,
        *,
        error: str,
        next_attempt_at: datetime,
        now: datetime | None = None,
    ) -> ArchiveRecord:
        when = now or utc_now()
        with self.store._lock:
            self.store.connection.execute(
                """
                UPDATE archive_outbox
                SET state = 'retry', lease_until = NULL, next_attempt_at = ?,
                    last_error = ?, updated_at = ?
                WHERE evidence_id = ?
                """,
                (_iso(next_attempt_at), error[:_ERROR_LIMIT], _iso(when), evidence_id),
            )
            return self.require(evidence_id)

    def release(
        self,
        evidence_id: str,
        *,
        error: str,
        next_attempt_at: datetime,
        now: datetime | None = None,
    ) -> ArchiveRecord:
        """Return a claimed row without counting an attempt.

        Authentication and configuration failures happen before an upload is
        possible, so consuming the bounded retry budget would exhaust a queue
        while the operator is still completing OAuth setup.
        """
        when = now or utc_now()
        with self.store._lock:
            self.store.connection.execute(
                """
                UPDATE archive_outbox
                SET state = 'retry', lease_until = NULL, next_attempt_at = ?,
                    attempts = MAX(attempts - 1, 0), last_error = ?, updated_at = ?
                WHERE evidence_id = ?
                """,
                (_iso(next_attempt_at), error[:_ERROR_LIMIT], _iso(when), evidence_id),
            )
            return self.require(evidence_id)

    def mark_failed(
        self,
        evidence_id: str,
        *,
        error: str,
        now: datetime | None = None,
    ) -> ArchiveRecord:
        when = now or utc_now()
        with self.store._lock:
            self.store.connection.execute(
                """
                UPDATE archive_outbox
                SET state = 'failed', lease_until = NULL, last_error = ?, updated_at = ?
                WHERE evidence_id = ?
                """,
                (error[:_ERROR_LIMIT], _iso(when), evidence_id),
            )
            return self.require(evidence_id)

    def mark_local_deleted(
        self,
        evidence_id: str,
        *,
        now: datetime | None = None,
    ) -> ArchiveRecord:
        when = now or utc_now()
        with self.store._lock:
            self.store.connection.execute(
                """
                UPDATE archive_outbox
                SET state = 'local_deleted', local_deleted_at = ?, updated_at = ?
                WHERE evidence_id = ? AND state IN ('verified', 'local_deleted')
                """,
                (_iso(when), _iso(when), evidence_id),
            )
            return self.require(evidence_id)

    def retry_failed(self, *, limit: int = 100, now: datetime | None = None) -> int:
        """Explicit operator retry for rows that exhausted their attempts."""
        if limit < 1:
            raise ValueError("limit must be >= 1")
        when = now or utc_now()
        with self.store._lock:
            cursor = self.store.connection.execute(
                """
                UPDATE archive_outbox
                SET state = 'retry', attempts = 0, next_attempt_at = ?,
                    lease_until = NULL, updated_at = ?
                WHERE archive_id IN (
                  SELECT archive_id FROM archive_outbox
                  WHERE state = 'failed' ORDER BY updated_at, archive_id LIMIT ?
                )
                """,
                (_iso(when), _iso(when), limit),
            )
            return int(cursor.rowcount)

    def count_by_state(self) -> dict[str, int]:
        with self.store._lock:
            rows = self.store.connection.execute(
                "SELECT state, COUNT(*) FROM archive_outbox GROUP BY state"
            ).fetchall()
        return {str(row[0]): int(row[1]) for row in rows}

    def require(self, evidence_id: str) -> ArchiveRecord:
        value = self.get(evidence_id)
        if value is None:
            raise KeyError(evidence_id)
        return value


__all__ = ["ArchiveOutbox"]
