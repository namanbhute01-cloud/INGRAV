"""Persist closed tracklets and read bounded history for association.

The in-memory :class:`~ingrav.capabilities.tracking.tracklets.TrackletBuilder`
decides when a camera-local track ends.  This journal is the bridge from those
closed values to Module 03 storage and back: the association service compares
:class:`VehicleTracklet` values, not SQLite rows.

The journal invents nothing.  A value the tracker did not observe stays
``None``; an unknown plate is absent, not an empty string.  Retention is an
explicit call, never a background purge.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from ingrav.capabilities.tracking.association import VehicleTracklet
from ingrav.foundation.storage.database.records import RecordStore
from ingrav.foundation.storage.database.tracklets import (
    TrackletRepository,
    TrackletRow,
)

_DEFAULT_HISTORY = 500
_MAX_HISTORY = 5_000


def _from_row(row: TrackletRow) -> VehicleTracklet:
    return VehicleTracklet(
        tracklet_id=row.tracklet_id,
        camera_id=row.camera_id,
        local_track_id=row.local_track_id,
        vehicle_class=row.vehicle_class,
        first_seen=row.first_seen,
        last_seen=row.last_seen,
        plate_text=row.plate_text,
        plate_confidence=row.plate_confidence,
        class_confidence=row.class_confidence,
        zone_id=row.zone_id,
        direction=row.direction,
    )


class TrackletJournal:
    """Append closed tracklets and return bounded history for association."""

    def __init__(self, store: RecordStore) -> None:
        self._repository = TrackletRepository(store)

    @property
    def repository(self) -> TrackletRepository:
        """The underlying append-only repository."""
        return self._repository

    def record(self, tracklets: Iterable[VehicleTracklet]) -> int:
        """Persist closed tracklets, return how many rows were newly written.

        ``append`` is idempotent per ``tracklet_id``, so replaying a closed
        tracklet after a retry cannot duplicate or overwrite it.
        """
        written = 0
        for tracklet in tracklets:
            before = self._repository.get(tracklet.tracklet_id)
            self._repository.append(
                tracklet_id=tracklet.tracklet_id,
                camera_id=tracklet.camera_id,
                local_track_id=tracklet.local_track_id,
                vehicle_class=tracklet.vehicle_class,
                first_seen=tracklet.first_seen,
                last_seen=tracklet.last_seen,
                class_confidence=tracklet.class_confidence,
                zone_id=tracklet.zone_id,
                direction=tracklet.direction,
                plate_text=tracklet.plate_text,
                plate_confidence=tracklet.plate_confidence,
            )
            if before is None:
                written += 1
        return written

    def history(
        self,
        *,
        limit: int = _DEFAULT_HISTORY,
        exclude_tracklet_id: str | None = None,
    ) -> tuple[VehicleTracklet, ...]:
        """Return newest-first closed tracklets, optionally without one id."""
        capped = min(max(limit, 1), _MAX_HISTORY)
        # One extra row keeps the result complete when the newest row is the
        # excluded one; the repository still bounds the query.
        rows = self._repository.recent(limit=capped + (1 if exclude_tracklet_id else 0))
        return tuple(_from_row(row) for row in rows if row.tracklet_id != exclude_tracklet_id)[
            :capped
        ]

    def history_for(
        self,
        tracklets: Sequence[VehicleTracklet],
    ) -> dict[str, tuple[VehicleTracklet, ...]]:
        """Return bounded history for each new tracklet, excluding itself."""
        return {
            tracklet.tracklet_id: self.history(exclude_tracklet_id=tracklet.tracklet_id)
            for tracklet in tracklets
        }

    def prune_keep_latest(self, keep: int) -> int:
        """Explicit retention: keep only the newest ``keep`` tracklets."""
        return self._repository.prune_keep_latest(keep)

    def count(self) -> int:
        """Count persisted tracklets."""
        return self._repository.count()


__all__ = ["TrackletJournal"]
