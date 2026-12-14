"""Persistence for camera-local vehicle tracklets.

A tracklet is one segment of a track on one camera: the unit the cross-camera
association service compares.  Storage receives a closed tracklet from the
capability layer and never invents a class, confidence, plate or timestamp.

The table is deliberately narrow.  A row records only what the tracker and,
optionally, a plate read observed.  Global visit identity and transaction links
are later, separate additions, so an old row stays readable when they arrive.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from ingrav.contracts.records import require_aware
from ingrav.foundation.storage.database.records import RecordStore, StorageError, utc_now

# A caller asking for "recent history" gets a bounded slice, never the table.
_DEFAULT_RECENT = 500
_MAX_RECENT = 5_000


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse(value: object) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(timezone.utc)


def _optional_str(value: object) -> str | None:
    return str(value) if value is not None else None


def _optional_float(value: Any) -> float | None:
    return float(value) if value is not None else None


@dataclass(frozen=True, slots=True)
class TrackletRow:
    """One persisted camera-local track segment."""

    tracklet_id: str
    camera_id: str
    local_track_id: int
    vehicle_class: str
    first_seen: datetime
    last_seen: datetime
    class_confidence: float | None = None
    zone_id: str | None = None
    direction: str | None = None
    plate_text: str | None = None
    plate_confidence: float | None = None
    created_at: datetime | None = None


def _row(row: sqlite3.Row) -> TrackletRow:
    return TrackletRow(
        tracklet_id=str(row["tracklet_id"]),
        camera_id=str(row["camera_id"]),
        local_track_id=int(row["local_track_id"]),
        vehicle_class=str(row["vehicle_class"]),
        first_seen=_parse(row["first_seen"]),
        last_seen=_parse(row["last_seen"]),
        class_confidence=_optional_float(row["class_confidence"]),
        zone_id=_optional_str(row["zone_id"]),
        direction=_optional_str(row["direction"]),
        plate_text=_optional_str(row["plate_text"]),
        plate_confidence=_optional_float(row["plate_confidence"]),
        created_at=_parse(row["created_at"]),
    )


class TrackletRepository:
    """Append-only tracklet rows on the shared record-store connection.

    ``append`` is idempotent for an identical ``tracklet_id``: a retry after a
    crash keeps the first stored values instead of rewriting evidence.  Use
    :meth:`prune_keep_latest` explicitly when a retention policy is chosen; no
    automatic deletion happens here.
    """

    def __init__(self, store: RecordStore) -> None:
        self.store = store

    def append(
        self,
        *,
        tracklet_id: str,
        camera_id: str,
        local_track_id: int,
        vehicle_class: str,
        first_seen: datetime,
        last_seen: datetime,
        class_confidence: float | None = None,
        zone_id: str | None = None,
        direction: str | None = None,
        plate_text: str | None = None,
        plate_confidence: float | None = None,
    ) -> TrackletRow:
        """Insert one closed tracklet and return the stored shape."""
        if not tracklet_id.strip():
            raise ValueError("tracklet_id must not be empty")
        if not camera_id.strip():
            raise ValueError("camera_id must not be empty")
        if local_track_id < 0:
            raise ValueError("local_track_id must be >= 0")
        if not vehicle_class.strip():
            raise ValueError("vehicle_class must not be empty")
        require_aware(first_seen, "TrackletRow.first_seen")
        require_aware(last_seen, "TrackletRow.last_seen")
        if last_seen < first_seen:
            raise ValueError("last_seen must be >= first_seen")
        for name, value in (
            ("class_confidence", class_confidence),
            ("plate_confidence", plate_confidence),
        ):
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if plate_text is not None and not plate_text.strip():
            # An empty read is "unknown", never a plate with empty text.
            plate_text = None
            plate_confidence = None

        with self.store._lock:
            self.store.connection.execute(
                """
                INSERT INTO tracklets (
                  tracklet_id, camera_id, local_track_id, vehicle_class,
                  class_confidence, first_seen, last_seen, zone_id, direction,
                  plate_text, plate_confidence, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tracklet_id) DO NOTHING
                """,
                (
                    tracklet_id,
                    camera_id,
                    local_track_id,
                    vehicle_class,
                    class_confidence,
                    _iso(first_seen),
                    _iso(last_seen),
                    zone_id,
                    direction,
                    plate_text,
                    plate_confidence,
                    _iso(utc_now()),
                ),
            )
            row = self.store.connection.execute(
                "SELECT * FROM tracklets WHERE tracklet_id = ?", (tracklet_id,)
            ).fetchone()
        if row is None:  # pragma: no cover - insert or conflict always leaves a row
            raise StorageError("tracklet row disappeared after insert")
        return _row(row)

    def get(self, tracklet_id: str) -> TrackletRow | None:
        """Return one tracklet or ``None``."""
        with self.store._lock:
            row = self.store.connection.execute(
                "SELECT * FROM tracklets WHERE tracklet_id = ?", (tracklet_id,)
            ).fetchone()
        return _row(row) if row else None

    def recent(
        self,
        *,
        limit: int = _DEFAULT_RECENT,
        camera_id: str | None = None,
    ) -> list[TrackletRow]:
        """Return the newest closed tracklets first.

        The result is bounded by ``limit``.  The association service supplies
        its own candidate cap; this query only prevents unbounded history
        reads from a long-running site database.
        """
        if limit < 1:
            raise ValueError("limit must be >= 1")
        capped = min(limit, _MAX_RECENT)
        if camera_id is None:
            sql = "SELECT * FROM tracklets ORDER BY last_seen DESC, tracklet_id DESC LIMIT ?"
            params: tuple[object, ...] = (capped,)
        else:
            sql = (
                "SELECT * FROM tracklets WHERE camera_id = ? "
                "ORDER BY last_seen DESC, tracklet_id DESC LIMIT ?"
            )
            params = (camera_id, capped)
        with self.store._lock:
            rows = self.store.connection.execute(sql, params).fetchall()
        return [_row(row) for row in rows]

    def count(self, *, camera_id: str | None = None) -> int:
        """Count stored tracklets, optionally for one camera."""
        with self.store._lock:
            if camera_id is None:
                row = self.store.connection.execute("SELECT COUNT(*) FROM tracklets").fetchone()
            else:
                row = self.store.connection.execute(
                    "SELECT COUNT(*) FROM tracklets WHERE camera_id = ?", (camera_id,)
                ).fetchone()
        return int(row[0]) if row is not None else 0

    def prune_keep_latest(self, keep: int) -> int:
        """Delete all but the ``keep`` newest tracklets and return the count.

        This is an explicit retention action, never a background job.  The
        cross-camera history is capped by :meth:`recent` until an owner decides
        a retention period.
        """
        if keep < 0:
            raise ValueError("keep must be >= 0")
        with self.store._lock:
            connection = self.store.connection
            connection.execute("BEGIN IMMEDIATE")
            try:
                cursor = connection.execute(
                    """
                    DELETE FROM tracklets
                    WHERE tracklet_id NOT IN (
                      SELECT tracklet_id FROM tracklets
                      ORDER BY last_seen DESC, tracklet_id DESC
                      LIMIT ?
                    )
                    """,
                    (keep,),
                )
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        return int(cursor.rowcount)


__all__ = ["TrackletRepository", "TrackletRow"]
