"""Turn camera-local tracker output into closed vehicle tracklets.

The local tracker owns association between frames and reuses integer ids.  A
tracklet is the *segment* a track existed for, with a first/last timestamp and
one dominant class.  Tracklets are the unit the cross-camera association service
compares.

The builder is in-memory and bounded:

* at most ``max_open`` tracks are kept; the oldest is force-closed on overflow;
* at most ``max_history`` closed tracklets are retained for association;
* a track that disappears is closed once ``now - last_seen >= close_after_s``;
* a new segment always gets a fresh tracklet id, so a tracker reset that reuses
  ``track_id=1`` cannot merge two visits;
* the dominant class is the class with the highest observed confidence; a
  lower-confidence flip never rewrites it and no bus/truck heuristic is used.

No I/O, clock or model imports: callers pass timestamps and detections in.
"""

from __future__ import annotations

import math
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime

from ingrav.capabilities.tracking.association import VehicleTracklet
from ingrav.capabilities.tracking.iou import TrackedDetection


def _require_aware(ts: datetime, field_name: str) -> None:
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")


@dataclass(frozen=True, slots=True)
class TrackletBuilderSettings:
    """Bounds for the in-memory tracklet builder.

    ``close_after_s`` should be at least the tracker buffer in seconds so a
    short detection gap does not split one visit into two tracklets.
    """

    close_after_s: float = 4.0
    max_open: int = 200
    max_history: int = 500

    def __post_init__(self) -> None:
        if not math.isfinite(self.close_after_s) or self.close_after_s <= 0:
            raise ValueError("close_after_s must be > 0")
        if self.max_open < 1:
            raise ValueError("max_open must be >= 1")
        if self.max_history < 1:
            raise ValueError("max_history must be >= 1")


@dataclass(slots=True)
class _OpenTrack:
    tracklet_id: str
    camera_id: str
    local_track_id: int
    first_seen: datetime
    last_seen: datetime
    vehicle_class: str
    class_confidence: float
    zone_id: str | None = None
    direction: str | None = None


class TrackletBuilder:
    """Accumulate per-camera tracks and emit closed :class:`VehicleTracklet`s."""

    def __init__(self, settings: TrackletBuilderSettings | None = None) -> None:
        self._settings = settings or TrackletBuilderSettings()
        self._lock = threading.Lock()
        self._open: OrderedDict[tuple[str, int], _OpenTrack] = OrderedDict()
        self._history: list[VehicleTracklet] = []

    @property
    def settings(self) -> TrackletBuilderSettings:
        return self._settings

    @property
    def open_count(self) -> int:
        with self._lock:
            return len(self._open)

    def history(self) -> tuple[VehicleTracklet, ...]:
        """Return the bounded closed-tracklet history, oldest first."""
        with self._lock:
            return tuple(self._history)

    def observe(
        self,
        camera_id: str,
        detections: tuple[TrackedDetection, ...] | list[TrackedDetection],
        ts: datetime,
    ) -> tuple[VehicleTracklet, ...]:
        """Add one sampled frame and return tracklets closed by this update.

        Callers must pass the frame's capture timestamp, not the wall clock.
        """
        if not camera_id.strip():
            raise ValueError("camera_id must not be blank")
        _require_aware(ts, "ts")
        closed: list[VehicleTracklet] = []
        with self._lock:
            closed.extend(self._close_stale(ts))
            for tracked in detections:
                closed.extend(self._update(camera_id, tracked, ts))
            closed.extend(self._enforce_open_cap())
            self._remember(closed)
        return tuple(closed)

    def flush(self) -> tuple[VehicleTracklet, ...]:
        """Close every open track (shutdown, ROI change or camera reset)."""
        with self._lock:
            closed = [self._finish(track) for track in self._open.values()]
            self._open.clear()
            self._remember(closed)
        return tuple(closed)

    def flush_camera(self, camera_id: str) -> tuple[VehicleTracklet, ...]:
        """Close the open tracks for one camera after a tracker reset."""
        if not camera_id.strip():
            raise ValueError("camera_id must not be blank")
        with self._lock:
            keys = [key for key in self._open if key[0] == camera_id]
            closed = [self._finish(self._open.pop(key)) for key in keys]
            self._remember(closed)
        return tuple(closed)

    def _update(
        self,
        camera_id: str,
        tracked: TrackedDetection,
        ts: datetime,
    ) -> list[VehicleTracklet]:
        key = (camera_id, tracked.track_id)
        confidence = tracked.detection.conf
        class_name = tracked.detection.class_name
        current = self._open.get(key)
        if current is None:
            self._open[key] = _OpenTrack(
                tracklet_id=f"TRK-{uuid.uuid4().hex[:12]}",
                camera_id=camera_id,
                local_track_id=tracked.track_id,
                first_seen=ts,
                last_seen=ts,
                vehicle_class=class_name,
                class_confidence=confidence,
            )
            return []
        current.last_seen = max(current.last_seen, ts)
        if confidence > current.class_confidence:
            # Keep the strongest observation; never infer one class from another.
            current.vehicle_class = class_name
            current.class_confidence = confidence
        return []

    def _close_stale(self, ts: datetime) -> list[VehicleTracklet]:
        stale = [
            key
            for key, track in self._open.items()
            if (ts - track.last_seen).total_seconds() >= self._settings.close_after_s
        ]
        closed: list[VehicleTracklet] = []
        for key in stale:
            closed.append(self._finish(self._open.pop(key)))
        return closed

    def _enforce_open_cap(self) -> list[VehicleTracklet]:
        closed: list[VehicleTracklet] = []
        while len(self._open) > self._settings.max_open:
            _, track = self._open.popitem(last=False)
            closed.append(self._finish(track))
        return closed

    def _remember(self, closed: list[VehicleTracklet]) -> None:
        self._history.extend(closed)
        overflow = len(self._history) - self._settings.max_history
        if overflow > 0:
            del self._history[:overflow]

    @staticmethod
    def _finish(track: _OpenTrack) -> VehicleTracklet:
        return VehicleTracklet(
            tracklet_id=track.tracklet_id,
            camera_id=track.camera_id,
            local_track_id=track.local_track_id,
            vehicle_class=track.vehicle_class,
            first_seen=track.first_seen,
            last_seen=track.last_seen,
            class_confidence=track.class_confidence,
            zone_id=track.zone_id,
            direction=track.direction,
        )


__all__ = ["TrackletBuilder", "TrackletBuilderSettings"]
