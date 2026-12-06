"""Plate ↔ vehicle association.

A plate belongs to the vehicle whose box contains its centre.  When no box
contains it, the nearest active vehicle is accepted only within a tolerance
that grows with the plate size.  Unmatched plates are held in a bounded buffer
for at most one second and retried on later frames; after that they are dropped
and counted by the pipeline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime

import numpy as np
from numpy.typing import NDArray

from ingrav_contracts.geometry import box_center_inside
from ingrav_contracts.types import PlateDetection, PRect, TrackedVehicle


@dataclass(frozen=True, slots=True)
class AssociationPolicy:
    """Near-match tolerance and bounded retry window."""

    retry_window_s: float = 1.0
    nearest_tolerance_px: float = 24.0
    nearest_scale: float = 0.5
    buffer_cap: int = 32

    def __post_init__(self) -> None:
        if self.retry_window_s < 0:
            raise ValueError("retry_window_s must be >= 0")
        if self.nearest_tolerance_px < 0:
            raise ValueError("nearest_tolerance_px must be >= 0")
        if self.nearest_scale < 0:
            raise ValueError("nearest_scale must be >= 0")
        if self.buffer_cap < 1:
            raise ValueError("buffer_cap must be >= 1")


@dataclass(frozen=True, slots=True)
class AssociationResult:
    """Where a plate was assigned, and why."""

    track_id: int | None
    reason: str
    distance_px: float = 0.0

    def __post_init__(self) -> None:
        if self.reason not in {"inside", "near", "unassociated"}:
            raise ValueError(f"unknown association reason {self.reason!r}")
        if self.reason == "unassociated" and self.track_id is not None:
            raise ValueError("unassociated result cannot name a track")
        if self.reason != "unassociated" and self.track_id is None:
            raise ValueError("a matched result requires track_id")
        if self.distance_px < 0 or not math.isfinite(self.distance_px):
            raise ValueError("distance_px must be finite and >= 0")


def _require_aware(ts: datetime) -> None:
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError("association timestamps must be timezone-aware")


def point_to_rect_distance(point: tuple[float, float], rect: PRect) -> float:
    """Euclidean distance from a point to the nearest point of a rectangle."""
    x, y = point
    dx = max(rect.x0 - x, 0.0, x - rect.x1)
    dy = max(rect.y0 - y, 0.0, y - rect.y1)
    return math.hypot(dx, dy)


def associate_plate(
    plate_box: PRect,
    vehicles: list[TrackedVehicle] | tuple[TrackedVehicle, ...],
    *,
    policy: AssociationPolicy | None = None,
) -> AssociationResult:
    """Assign a plate box to an active vehicle track."""
    if plate_box.w <= 0 or plate_box.h <= 0:
        raise ValueError("plate box must have positive area")
    active = policy or AssociationPolicy()
    if not vehicles:
        return AssociationResult(track_id=None, reason="unassociated")

    centre = plate_box.center
    containing = [vehicle for vehicle in vehicles if box_center_inside(plate_box, vehicle.box)]
    if containing:
        owner = min(containing, key=lambda vehicle: (vehicle.box.area, vehicle.track_id))
        return AssociationResult(track_id=owner.track_id, reason="inside")

    nearest: tuple[float, int] | None = None
    for vehicle in vehicles:
        distance = point_to_rect_distance(centre, vehicle.box)
        if (
            nearest is None
            or distance < nearest[0]
            or (distance == nearest[0] and vehicle.track_id < nearest[1])
        ):
            nearest = (distance, vehicle.track_id)
    assert nearest is not None
    tolerance = max(
        active.nearest_tolerance_px,
        active.nearest_scale * max(plate_box.w, plate_box.h),
    )
    if nearest[0] <= tolerance:
        return AssociationResult(
            track_id=nearest[1],
            reason="near",
            distance_px=nearest[0],
        )
    return AssociationResult(
        track_id=None,
        reason="unassociated",
        distance_px=nearest[0],
    )


@dataclass(frozen=True, slots=True)
class PendingPlate:
    """An unassociated detection waiting briefly for its vehicle."""

    detection: PlateDetection
    plate_bgr: NDArray[np.uint8]
    frame_seq: int
    first_ts: datetime
    attempts: int = 0

    def __post_init__(self) -> None:
        _require_aware(self.first_ts)
        if self.frame_seq < 0:
            raise ValueError("frame_seq must be >= 0")
        if self.attempts < 0:
            raise ValueError("attempts must be >= 0")
        if self.plate_bgr.ndim != 3 or self.plate_bgr.shape[2] != 3:
            raise ValueError("pending plate crop must be (H, W, 3)")
        if self.plate_bgr.dtype != np.uint8:
            raise ValueError("pending plate crop must be uint8")


@dataclass(frozen=True, slots=True)
class PendingMatch:
    """A buffered plate that now has a vehicle."""

    track_id: int
    pending: PendingPlate


@dataclass(slots=True)
class AssociationBuffer:
    """Bounded, time-limited retry buffer for unassociated plates."""

    policy: AssociationPolicy = field(default_factory=AssociationPolicy)
    _pending: list[PendingPlate] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self._pending)

    @property
    def pending(self) -> tuple[PendingPlate, ...]:
        return tuple(self._pending)

    def add(self, pending: PendingPlate) -> int:
        """Add one pending plate; return how many oldest entries were evicted."""
        _require_aware(pending.first_ts)
        self._pending.append(pending)
        evicted = 0
        while len(self._pending) > self.policy.buffer_cap:
            self._pending.pop(0)
            evicted += 1
        return evicted

    def expire(self, now: datetime) -> int:
        """Drop entries older than the retry window; return the count."""
        _require_aware(now)
        keep: list[PendingPlate] = []
        expired = 0
        for pending in self._pending:
            age = (now - pending.first_ts).total_seconds()
            if age <= self.policy.retry_window_s:
                keep.append(pending)
            else:
                expired += 1
        self._pending = keep
        return expired

    def resolve(
        self,
        vehicles: list[TrackedVehicle] | tuple[TrackedVehicle, ...],
        now: datetime,
    ) -> tuple[PendingMatch, ...]:
        """Try every buffered plate again and keep the ones still unmatched."""
        _require_aware(now)
        matches: list[PendingMatch] = []
        remaining: list[PendingPlate] = []
        for pending in self._pending:
            result = associate_plate(pending.detection.box, vehicles, policy=self.policy)
            if result.track_id is None:
                remaining.append(replace(pending, attempts=pending.attempts + 1))
            else:
                matches.append(PendingMatch(track_id=result.track_id, pending=pending))
        self._pending = remaining
        return tuple(matches)

    def clear(self) -> None:
        self._pending.clear()
