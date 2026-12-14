"""Observe capture timestamps for sanity, not for clock-sync claims.

Every observation here is a host capture timestamp supplied by the frame
source.  INGRAV cannot prove that an IP camera's internal clock is
synchronised, so this monitor never reports a camera as "synchronised": it only
counts detectable anomalies that would make travel-time association unsafe.

The monitor is pure and bounded: one small state per configured camera, no I/O,
no clock reads by itself.  A regression or a timestamp beyond the future
tolerance is counted and exposed; the caller decides what to do about it.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum

from ingrav.contracts.records import require_aware

_DEFAULT_MAX_CAMERAS = 64


class ClockAnomaly(str, Enum):
    """A capture timestamp that cannot be trusted for travel-time matching."""

    BACKWARDS = "backwards"
    FUTURE = "future"


@dataclass(slots=True)
class _CameraClock:
    observations: int = 0
    anomalies: int = 0
    backwards: int = 0
    future: int = 0
    last_seen: datetime | None = None
    last_anomaly: ClockAnomaly | None = None
    last_anomaly_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class CameraClockHealth:
    """One camera's timestamp sanity counters."""

    camera_id: str
    observations: int
    anomalies: int
    backwards: int
    future: int
    last_seen: datetime | None
    last_anomaly: ClockAnomaly | None
    last_anomaly_at: datetime | None


class ClockMonitor:
    """Count backwards and future capture timestamps per camera.

    ``future_tolerance_s`` is provisional.  It absorbs ordinary capture
    latency, not a camera clock error.  The monitor never rewrites a timestamp
    and never declares a camera synchronised.
    """

    def __init__(
        self,
        *,
        future_tolerance_s: float = 2.0,
        max_cameras: int = _DEFAULT_MAX_CAMERAS,
    ) -> None:
        if not math.isfinite(future_tolerance_s) or future_tolerance_s < 0.0:
            raise ValueError("future_tolerance_s must be >= 0")
        if max_cameras < 1:
            raise ValueError("max_cameras must be >= 1")
        self._future_tolerance_s = future_tolerance_s
        self._max_cameras = max_cameras
        self._cameras: OrderedDict[str, _CameraClock] = OrderedDict()

    def observe(
        self,
        camera_id: str,
        captured_at: datetime,
        *,
        now: datetime,
    ) -> ClockAnomaly | None:
        """Record one capture timestamp and return its anomaly, if any."""
        if not camera_id.strip():
            raise ValueError("camera_id must not be blank")
        require_aware(captured_at, "captured_at")
        require_aware(now, "now")

        state = self._state(camera_id)
        state.observations += 1
        anomaly: ClockAnomaly | None = None
        if captured_at > now + timedelta(seconds=self._future_tolerance_s):
            anomaly = ClockAnomaly.FUTURE
            state.future += 1
        elif state.last_seen is not None and captured_at < state.last_seen:
            anomaly = ClockAnomaly.BACKWARDS
            state.backwards += 1

        state.last_seen = (
            captured_at
            if state.last_seen is None or captured_at > state.last_seen
            else state.last_seen
        )
        if anomaly is not None:
            state.anomalies += 1
            state.last_anomaly = anomaly
            state.last_anomaly_at = captured_at
        return anomaly

    def health(self, camera_id: str) -> CameraClockHealth | None:
        """Return one camera's counters, or ``None`` when unseen."""
        state = self._cameras.get(camera_id)
        if state is None:
            return None
        return CameraClockHealth(
            camera_id=camera_id,
            observations=state.observations,
            anomalies=state.anomalies,
            backwards=state.backwards,
            future=state.future,
            last_seen=state.last_seen,
            last_anomaly=state.last_anomaly,
            last_anomaly_at=state.last_anomaly_at,
        )

    def all_health(self) -> tuple[CameraClockHealth, ...]:
        """Return counters for every camera seen, insertion order."""
        return tuple(
            CameraClockHealth(
                camera_id=camera_id,
                observations=state.observations,
                anomalies=state.anomalies,
                backwards=state.backwards,
                future=state.future,
                last_seen=state.last_seen,
                last_anomaly=state.last_anomaly,
                last_anomaly_at=state.last_anomaly_at,
            )
            for camera_id, state in self._cameras.items()
        )

    def reset(self, camera_id: str) -> None:
        """Forget one camera's counters (operator action, not a clock fix)."""
        self._cameras.pop(camera_id, None)

    def _state(self, camera_id: str) -> _CameraClock:
        state = self._cameras.get(camera_id)
        if state is not None:
            self._cameras.move_to_end(camera_id)
            return state
        state = _CameraClock()
        self._cameras[camera_id] = state
        while len(self._cameras) > self._max_cameras:
            self._cameras.popitem(last=False)
        return state


__all__ = [
    "CameraClockHealth",
    "ClockAnomaly",
    "ClockMonitor",
]
