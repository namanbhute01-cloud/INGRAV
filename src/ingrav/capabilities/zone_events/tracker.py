"""Backend-independent zone lifecycle for tracked detections.

The tracker is the missing link between live detection and use-case records:
it confirms that a track stayed in the zone long enough to be a real visit and
emits one enter/exit pair instead of one event per sampled frame.  It never
creates a record, reads a plate or invents an identity.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from ingrav.contracts.interfaces.events import TrackedObject
from ingrav.contracts.records import require_aware
from ingrav.contracts.types import PRect


class ZoneEventKind(str, Enum):
    """Lifecycle transitions emitted for one track."""

    ENTERED = "entered"
    EXITED = "exited"


@dataclass(frozen=True, slots=True)
class ZoneEvent:
    """One confirmed entry or one exit of a tracked object."""

    kind: ZoneEventKind
    camera_id: str
    track_id: int
    class_name: str
    box: PRect
    confidence: float
    first_seen: datetime
    last_seen: datetime
    hits: int
    reason: str | None = None


@dataclass(slots=True)
class _TrackState:
    track_id: int
    class_name: str
    first_seen: datetime
    last_seen: datetime
    last_box: PRect
    best_conf: float
    hits: int = 1
    updates: int = 1
    missed: int = 0
    entered: bool = False


class ZoneTracker:
    """Confirm entries and exits with hit/exit hysteresis.

    ``confirm_hits`` of ``confirm_window`` consecutive sampled updates confirm
    an entry.  ``exit_frames`` consecutive misses or ``lost_timeout_s`` since
    the last sighting close it.  Unconfirmed candidates are discarded and
    counted as rejected rather than reported as visits.
    """

    def __init__(
        self,
        *,
        confirm_hits: int = 3,
        confirm_window: int = 5,
        confirm_timeout_s: float = 2.0,
        exit_frames: int = 3,
        lost_timeout_s: float = 3.0,
        min_confidence: float = 0.0,
    ) -> None:
        if confirm_hits < 1:
            raise ValueError("confirm_hits must be >= 1")
        if confirm_window < confirm_hits:
            raise ValueError("confirm_window must be >= confirm_hits")
        if confirm_timeout_s <= 0.0:
            raise ValueError("confirm_timeout_s must be > 0")
        if exit_frames < 1:
            raise ValueError("exit_frames must be >= 1")
        if lost_timeout_s <= 0.0:
            raise ValueError("lost_timeout_s must be > 0")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        self.confirm_hits = confirm_hits
        self.confirm_window = confirm_window
        self.confirm_timeout_s = confirm_timeout_s
        self.exit_frames = exit_frames
        self.lost_timeout_s = lost_timeout_s
        self.min_confidence = min_confidence
        self._tracks: dict[tuple[str, int], _TrackState] = {}
        self._entered = 0
        self._exited = 0
        self._rejected = 0

    def update(
        self,
        camera_id: str,
        tracked: Sequence[TrackedObject],
        *,
        now: datetime,
    ) -> list[ZoneEvent]:
        """Feed one sampled frame and return lifecycle transitions."""
        require_aware(now, "ZoneTracker.update(now)")
        if not camera_id:
            raise ValueError("camera_id must not be empty")
        events: list[ZoneEvent] = []
        seen: set[tuple[str, int]] = set()

        for key, state in self._tracks.items():
            if key[0] == camera_id:
                state.updates += 1

        for item in tracked:
            if item.detection.conf < self.min_confidence:
                continue
            key = (camera_id, item.track_id)
            seen.add(key)
            state = self._tracks.get(key)  # type: ignore[assignment]
            if state is None:
                state = _TrackState(
                    track_id=item.track_id,
                    class_name=item.detection.class_name,
                    first_seen=now,
                    last_seen=now,
                    last_box=item.detection.box,
                    best_conf=item.detection.conf,
                )
                self._tracks[key] = state
            else:
                state.hits += 1
                state.last_seen = now
                state.last_box = item.detection.box
                state.class_name = item.detection.class_name
                state.best_conf = max(state.best_conf, item.detection.conf)
                state.missed = 0
            if not state.entered:
                if state.hits >= self.confirm_hits and state.updates <= self.confirm_window:
                    state.entered = True
                    self._entered += 1
                    events.append(self._event(ZoneEventKind.ENTERED, camera_id, state))
                elif state.updates > self.confirm_window:
                    self._rejected += 1
                    del self._tracks[key]

        for key, state in list(self._tracks.items()):
            if key[0] != camera_id or key in seen:
                continue
            state.missed += 1
            if state.entered:
                by_frames = state.missed >= self.exit_frames
                by_time = (now - state.last_seen).total_seconds() >= self.lost_timeout_s
                if by_frames or by_time:
                    reason = "exit_frames" if by_frames else "lost_timeout"
                    events.append(
                        self._event(ZoneEventKind.EXITED, camera_id, state, reason=reason)
                    )
                    self._exited += 1
                    del self._tracks[key]
            elif (
                state.updates >= self.confirm_window
                or (now - state.first_seen).total_seconds() >= self.confirm_timeout_s
            ):
                self._rejected += 1
                del self._tracks[key]

        return events

    def close_all(self, *, now: datetime, reason: str = "shutdown") -> list[ZoneEvent]:
        """Emit exits for every confirmed track and clear all state."""
        require_aware(now, "ZoneTracker.close_all(now)")
        events = [
            self._event(ZoneEventKind.EXITED, key[0], state, reason=reason)
            for key, state in self._tracks.items()
            if state.entered
        ]
        self._exited += len(events)
        self._tracks.clear()
        return events

    def active(self, camera_id: str | None = None) -> int:
        """Number of confirmed tracks still inside the zone."""
        return sum(
            1
            for (camera, _track_id), state in self._tracks.items()
            if state.entered and (camera_id is None or camera == camera_id)
        )

    def counters(self) -> dict[str, int]:
        """Small health payload; no plate text or camera secrets."""
        return {
            "entered": self._entered,
            "exited": self._exited,
            "rejected": self._rejected,
            "active": self.active(),
        }

    @staticmethod
    def _event(
        kind: ZoneEventKind,
        camera_id: str,
        state: _TrackState,
        *,
        reason: str | None = None,
    ) -> ZoneEvent:
        return ZoneEvent(
            kind=kind,
            camera_id=camera_id,
            track_id=state.track_id,
            class_name=state.class_name,
            box=state.last_box,
            confidence=state.best_conf,
            first_seen=state.first_seen,
            last_seen=state.last_seen,
            hits=state.hits,
            reason=reason,
        )


__all__ = ["ZoneEvent", "ZoneEventKind", "ZoneTracker"]
