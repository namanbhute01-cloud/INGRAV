"""Vehicle visit identity and cross-camera association evidence.

A *visit* is the visit-scoped global identity of one truck: one gate-entry
tracklet, one `INV-` record and any later camera tracklets an operator (or a
strict auto policy) links to it.  It is deliberately not called a
vehicle-forever identity: plate-confirmed re-identification across visits is a
separate, later concern.

This module stores decisions and candidates, never a hidden merge.  A candidate
row is evidence that two camera-local tracklets *might* be the same truck; only
an explicit accept, or a validated `auto_strict` policy, creates a link.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from ingrav.contracts.records import require_aware
from ingrav.foundation.storage.database.records import RecordStore, StorageError, to_json, utc_now

_DEFAULT_LIMIT = 500
_MAX_LIMIT = 5_000
_LINK_STATUSES = ("entry", "auto", "accepted")
_CANDIDATE_STATUSES = ("pending", "accepted", "rejected", "auto")


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse(value: object) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(timezone.utc)


def _optional_str(value: object) -> str | None:
    return str(value) if value is not None else None


@dataclass(frozen=True, slots=True)
class VisitRow:
    """One visit-scoped global identity backed by one inbound record."""

    visit_id: str
    record_id: str
    entry_tracklet_id: str
    gate_camera_id: str
    entry_at: datetime
    last_seen: datetime
    status: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class VisitTrackletRow:
    """One camera-local tracklet linked to a visit."""

    tracklet_id: str
    visit_id: str
    camera_id: str
    link_status: str
    linked_at: datetime


@dataclass(frozen=True, slots=True)
class AssociationCandidateRow:
    """One ranked suggestion that a new tracklet belongs to a prior visit."""

    candidate_id: int
    new_tracklet_id: str
    prior_tracklet_id: str
    prior_visit_id: str | None
    score: float
    travel_s: float | None
    reasons: tuple[str, ...]
    ambiguous: bool
    auto_linked: bool
    status: str
    created_at: datetime
    decided_at: datetime | None
    decided_by: str | None


def _visit(row: sqlite3.Row) -> VisitRow:
    return VisitRow(
        visit_id=str(row["visit_id"]),
        record_id=str(row["record_id"]),
        entry_tracklet_id=str(row["entry_tracklet_id"]),
        gate_camera_id=str(row["gate_camera_id"]),
        entry_at=_parse(row["entry_at"]),
        last_seen=_parse(row["last_seen"]),
        status=str(row["status"]),
        created_at=_parse(row["created_at"]),
        updated_at=_parse(row["updated_at"]),
    )


def _visit_tracklet(row: sqlite3.Row) -> VisitTrackletRow:
    return VisitTrackletRow(
        tracklet_id=str(row["tracklet_id"]),
        visit_id=str(row["visit_id"]),
        camera_id=str(row["camera_id"]),
        link_status=str(row["link_status"]),
        linked_at=_parse(row["linked_at"]),
    )


def _candidate(row: sqlite3.Row) -> AssociationCandidateRow:
    return AssociationCandidateRow(
        candidate_id=int(row["candidate_id"]),
        new_tracklet_id=str(row["new_tracklet_id"]),
        prior_tracklet_id=str(row["prior_tracklet_id"]),
        prior_visit_id=_optional_str(row["prior_visit_id"]),
        score=float(row["score"]),
        travel_s=float(row["travel_s"]) if row["travel_s"] is not None else None,
        reasons=tuple(str(item) for item in json.loads(str(row["reasons_json"]))),
        ambiguous=bool(row["ambiguous"]),
        auto_linked=bool(row["auto_linked"]),
        status=str(row["status"]),
        created_at=_parse(row["created_at"]),
        decided_at=_parse(row["decided_at"]) if row["decided_at"] is not None else None,
        decided_by=_optional_str(row["decided_by"]),
    )


class VisitRepository:
    """Visits and their linked camera-local tracklets."""

    def __init__(self, store: RecordStore) -> None:
        self.store = store

    def create(
        self,
        *,
        record_id: str,
        entry_tracklet_id: str,
        gate_camera_id: str,
        entry_at: datetime,
        visit_id: str | None = None,
    ) -> VisitRow:
        """Create one open visit and link its gate tracklet in one transaction."""
        if not record_id.strip():
            raise ValueError("record_id must not be empty")
        if not entry_tracklet_id.strip():
            raise ValueError("entry_tracklet_id must not be empty")
        if not gate_camera_id.strip():
            raise ValueError("gate_camera_id must not be empty")
        require_aware(entry_at, "VisitRow.entry_at")
        identifier = visit_id or f"VIS-{uuid.uuid4().hex[:12]}"
        now = utc_now()
        with self.store._lock:
            connection = self.store.connection
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    """
                    INSERT INTO vehicle_visits (
                      visit_id, record_id, entry_tracklet_id, gate_camera_id,
                      entry_at, last_seen, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'open', ?, ?)
                    """,
                    (
                        identifier,
                        record_id,
                        entry_tracklet_id,
                        gate_camera_id,
                        _iso(entry_at),
                        _iso(entry_at),
                        _iso(now),
                        _iso(now),
                    ),
                )
                connection.execute(
                    """
                    INSERT INTO visit_tracklets (
                      tracklet_id, visit_id, camera_id, link_status, linked_at
                    ) VALUES (?, ?, ?, 'entry', ?)
                    """,
                    (entry_tracklet_id, identifier, gate_camera_id, _iso(entry_at)),
                )
                connection.execute("COMMIT")
            except sqlite3.IntegrityError as exc:
                connection.execute("ROLLBACK")
                raise StorageError(f"visit already exists: {exc}") from exc
            except Exception:
                connection.execute("ROLLBACK")
                raise
            row = connection.execute(
                "SELECT * FROM vehicle_visits WHERE visit_id = ?", (identifier,)
            ).fetchone()
        if row is None:  # pragma: no cover
            raise StorageError("visit row disappeared after insert")
        return _visit(row)

    def get(self, visit_id: str) -> VisitRow | None:
        with self.store._lock:
            row = self.store.connection.execute(
                "SELECT * FROM vehicle_visits WHERE visit_id = ?", (visit_id,)
            ).fetchone()
        return _visit(row) if row else None

    def for_record(self, record_id: str) -> VisitRow | None:
        with self.store._lock:
            row = self.store.connection.execute(
                "SELECT * FROM vehicle_visits WHERE record_id = ?", (record_id,)
            ).fetchone()
        return _visit(row) if row else None

    def for_tracklet(self, tracklet_id: str) -> VisitRow | None:
        with self.store._lock:
            row = self.store.connection.execute(
                """
                SELECT v.* FROM vehicle_visits v
                JOIN visit_tracklets t ON t.visit_id = v.visit_id
                WHERE t.tracklet_id = ?
                """,
                (tracklet_id,),
            ).fetchone()
        return _visit(row) if row else None

    def add_tracklet(
        self,
        visit_id: str,
        tracklet_id: str,
        camera_id: str,
        *,
        link_status: str,
        linked_at: datetime | None = None,
    ) -> VisitTrackletRow:
        """Link one tracklet to a visit; a different existing visit is refused."""
        if link_status not in _LINK_STATUSES:
            raise ValueError(f"unknown link_status: {link_status}")
        if not tracklet_id.strip() or not camera_id.strip():
            raise ValueError("tracklet_id and camera_id must not be empty")
        when = linked_at or utc_now()
        require_aware(when, "VisitTrackletRow.linked_at")
        with self.store._lock:
            connection = self.store.connection
            existing = connection.execute(
                "SELECT * FROM visit_tracklets WHERE tracklet_id = ?", (tracklet_id,)
            ).fetchone()
            if existing is not None:
                if str(existing["visit_id"]) != visit_id:
                    raise StorageError("tracklet is already linked to another visit")
                return _visit_tracklet(existing)
            connection.execute(
                """
                INSERT INTO visit_tracklets (
                  tracklet_id, visit_id, camera_id, link_status, linked_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (tracklet_id, visit_id, camera_id, link_status, _iso(when)),
            )
            connection.execute(
                "UPDATE vehicle_visits SET last_seen = CASE WHEN last_seen < ? THEN ? "
                "ELSE last_seen END, updated_at = ? WHERE visit_id = ?",
                (_iso(when), _iso(when), _iso(utc_now()), visit_id),
            )
            row = connection.execute(
                "SELECT * FROM visit_tracklets WHERE tracklet_id = ?", (tracklet_id,)
            ).fetchone()
        if row is None:  # pragma: no cover
            raise StorageError("visit tracklet row disappeared after insert")
        return _visit_tracklet(row)

    def tracklets(self, visit_id: str) -> tuple[VisitTrackletRow, ...]:
        with self.store._lock:
            rows = self.store.connection.execute(
                "SELECT * FROM visit_tracklets WHERE visit_id = ? ORDER BY linked_at",
                (visit_id,),
            ).fetchall()
        return tuple(_visit_tracklet(row) for row in rows)

    def touch(self, visit_id: str, seen_at: datetime) -> VisitRow:
        """Advance a visit's ``last_seen`` without rewriting its entry time."""
        require_aware(seen_at, "seen_at")
        with self.store._lock:
            connection = self.store.connection
            connection.execute(
                """
                UPDATE vehicle_visits
                SET last_seen = CASE WHEN last_seen < ? THEN ? ELSE last_seen END,
                    updated_at = ?
                WHERE visit_id = ?
                """,
                (_iso(seen_at), _iso(seen_at), _iso(utc_now()), visit_id),
            )
            row = connection.execute(
                "SELECT * FROM vehicle_visits WHERE visit_id = ?", (visit_id,)
            ).fetchone()
        if row is None:
            raise StorageError(f"visit not found: {visit_id}")
        return _visit(row)

    def open_visits(self, *, limit: int = 100) -> tuple[VisitRow, ...]:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        with self.store._lock:
            rows = self.store.connection.execute(
                "SELECT * FROM vehicle_visits WHERE status = 'open' "
                "ORDER BY last_seen DESC LIMIT ?",
                (min(limit, _MAX_LIMIT),),
            ).fetchall()
        return tuple(_visit(row) for row in rows)

    def close(self, visit_id: str, *, now: datetime | None = None) -> VisitRow:
        """Mark one visit closed without inventing an exit time or verification."""
        when = now or utc_now()
        require_aware(when, "VisitRepository.close(now)")
        with self.store._lock:
            connection = self.store.connection
            connection.execute(
                "UPDATE vehicle_visits SET status = 'closed', updated_at = ? "
                "WHERE visit_id = ? AND status = 'open'",
                (_iso(when), visit_id),
            )
            row = connection.execute(
                "SELECT * FROM vehicle_visits WHERE visit_id = ?", (visit_id,)
            ).fetchone()
        if row is None:
            raise StorageError(f"visit not found: {visit_id}")
        return _visit(row)

    def count(self, *, status: str | None = None) -> int:
        with self.store._lock:
            if status is None:
                row = self.store.connection.execute(
                    "SELECT COUNT(*) FROM vehicle_visits"
                ).fetchone()
            else:
                row = self.store.connection.execute(
                    "SELECT COUNT(*) FROM vehicle_visits WHERE status = ?", (status,)
                ).fetchone()
        return int(row[0]) if row is not None else 0


class AssociationCandidateRepository:
    """Append-only suggestions with an explicit decision row."""

    def __init__(self, store: RecordStore) -> None:
        self.store = store

    def append(
        self,
        *,
        new_tracklet_id: str,
        prior_tracklet_id: str,
        score: float,
        reasons: Sequence[str],
        prior_visit_id: str | None = None,
        travel_s: float | None = None,
        ambiguous: bool = False,
        auto_linked: bool = False,
        status: str = "pending",
    ) -> AssociationCandidateRow:
        if not new_tracklet_id.strip() or not prior_tracklet_id.strip():
            raise ValueError("tracklet ids must not be empty")
        if not 0.0 <= score <= 1.0:
            raise ValueError("score must be in [0, 1]")
        if status not in _CANDIDATE_STATUSES:
            raise ValueError(f"unknown candidate status: {status}")
        if auto_linked and (ambiguous or status != "auto"):
            raise ValueError("an auto-linked candidate must be unambiguous")
        with self.store._lock:
            connection = self.store.connection
            connection.execute(
                """
                INSERT INTO association_candidates (
                  new_tracklet_id, prior_tracklet_id, prior_visit_id, score,
                  travel_s, reasons_json, ambiguous, auto_linked, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(new_tracklet_id, prior_tracklet_id) DO NOTHING
                """,
                (
                    new_tracklet_id,
                    prior_tracklet_id,
                    prior_visit_id,
                    score,
                    travel_s,
                    to_json(list(reasons)),
                    int(ambiguous),
                    int(auto_linked),
                    status,
                    _iso(utc_now()),
                ),
            )
            row = connection.execute(
                "SELECT * FROM association_candidates "
                "WHERE new_tracklet_id = ? AND prior_tracklet_id = ?",
                (new_tracklet_id, prior_tracklet_id),
            ).fetchone()
        if row is None:  # pragma: no cover
            raise StorageError("candidate row disappeared after insert")
        return _candidate(row)

    def get(self, candidate_id: int) -> AssociationCandidateRow | None:
        with self.store._lock:
            row = self.store.connection.execute(
                "SELECT * FROM association_candidates WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
        return _candidate(row) if row else None

    def for_tracklet(
        self,
        new_tracklet_id: str,
        *,
        status: str | None = None,
    ) -> tuple[AssociationCandidateRow, ...]:
        with self.store._lock:
            if status is None:
                rows = self.store.connection.execute(
                    "SELECT * FROM association_candidates WHERE new_tracklet_id = ? "
                    "ORDER BY score DESC, candidate_id",
                    (new_tracklet_id,),
                ).fetchall()
            else:
                rows = self.store.connection.execute(
                    "SELECT * FROM association_candidates "
                    "WHERE new_tracklet_id = ? AND status = ? "
                    "ORDER BY score DESC, candidate_id",
                    (new_tracklet_id, status),
                ).fetchall()
        return tuple(_candidate(row) for row in rows)

    def decide(
        self,
        candidate_id: int,
        status: str,
        *,
        actor: str | None = None,
    ) -> AssociationCandidateRow:
        """Accept or reject a pending candidate exactly once."""
        if status not in ("accepted", "rejected"):
            raise ValueError("decision status must be accepted or rejected")
        with self.store._lock:
            cursor = self.store.connection.execute(
                """
                UPDATE association_candidates
                SET status = ?, decided_at = ?, decided_by = ?
                WHERE candidate_id = ? AND status = 'pending'
                """,
                (status, _iso(utc_now()), actor, candidate_id),
            )
            if cursor.rowcount == 0:
                raise StorageError(f"candidate is not pending: {candidate_id}")
            row = self.store.connection.execute(
                "SELECT * FROM association_candidates WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
        if row is None:  # pragma: no cover
            raise StorageError(f"candidate not found: {candidate_id}")
        return _candidate(row)

    def reject_others(
        self,
        new_tracklet_id: str,
        *,
        keep_candidate_id: int,
        actor: str | None = None,
    ) -> int:
        """Reject every other pending candidate for a now-decided tracklet."""
        with self.store._lock:
            cursor = self.store.connection.execute(
                """
                UPDATE association_candidates
                SET status = 'rejected', decided_at = ?, decided_by = ?
                WHERE new_tracklet_id = ? AND candidate_id != ? AND status = 'pending'
                """,
                (_iso(utc_now()), actor, new_tracklet_id, keep_candidate_id),
            )
        return int(cursor.rowcount)

    def count(self, *, status: str | None = None) -> int:
        with self.store._lock:
            if status is None:
                row = self.store.connection.execute(
                    "SELECT COUNT(*) FROM association_candidates"
                ).fetchone()
            else:
                row = self.store.connection.execute(
                    "SELECT COUNT(*) FROM association_candidates WHERE status = ?",
                    (status,),
                ).fetchone()
        return int(row[0]) if row is not None else 0


__all__ = [
    "AssociationCandidateRepository",
    "AssociationCandidateRow",
    "VisitRepository",
    "VisitRow",
    "VisitTrackletRow",
]
