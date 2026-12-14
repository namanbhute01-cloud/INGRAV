"""Constant-velocity Kalman tracker with two-stage association.

This is INGRAV's own tracker, written from first principles and free of
AGPL tracker code.  It is *ByteTrack-inspired* (high-confidence detections are
matched first, then lower-confidence detections recover missed tracks) but it
is not Ultralytics ByteTrack and must not be described as such.

Every track keeps a constant-velocity Kalman filter for the box centre and
size.  State is advanced to the current sample before association, so an
unmatched track keeps a corrected motion estimate instead of double-counting
the same time gap.  The buffer is counted in **sampled updates**, matching the
live worker's ``sample_fps`` clock instead of a 25-30 fps video clock.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ingrav.capabilities.tracking.config import TrackingSettings
from ingrav.capabilities.tracking.iou import TrackedDetection
from ingrav.contracts.geometry import iou
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.types import Detection

_Q_POS = 1.0
_R_MEASURE = 1.0
_MIN_SIZE_PX = 1.0


@dataclass(slots=True)
class _Axis:
    """One coordinate with a 2x2 covariance (position, velocity)."""

    pos: float
    vel: float = 0.0
    p00: float = 1.0
    p01: float = 0.0
    p11: float = 1.0

    def predict(self, dt: float, *, q_vel: float) -> None:
        """Advance the state by ``dt`` seconds and grow the covariance."""
        if dt <= 0.0:
            return
        self.pos += self.vel * dt
        p00 = self.p00 + dt * (2.0 * self.p01 + dt * self.p11) + _Q_POS * dt
        p01 = self.p01 + dt * self.p11
        p11 = self.p11 + q_vel * dt
        self.p00, self.p01, self.p11 = p00, p01, p11

    def update(self, measurement: float) -> None:
        """Correct the prediction with one measured coordinate."""
        innovation = measurement - self.pos
        denom = self.p00 + _R_MEASURE
        if denom <= 0.0:
            self.pos = measurement
            self.vel = 0.0
            self.p00, self.p01, self.p11 = _R_MEASURE, 0.0, 1.0
            return
        k0 = self.p00 / denom
        k1 = self.p01 / denom
        self.pos += k0 * innovation
        self.vel += k1 * innovation
        p00 = (1.0 - k0) * self.p00
        p01 = (1.0 - k0) * self.p01
        p11 = self.p11 - k1 * self.p01
        self.p00, self.p01, self.p11 = max(p00, 1e-6), p01, max(p11, 1e-6)


@dataclass(slots=True)
class _KalmanTrack:
    track_id: int
    class_name: str
    cx: _Axis
    cy: _Axis
    width: _Axis
    height: _Axis
    last_seen_s: float
    predicted_at_s: float
    hits: int = 1
    misses: int = 0

    @classmethod
    def from_detection(cls, track_id: int, detection: Detection, *, now_s: float) -> _KalmanTrack:
        cx, cy = detection.box.center
        return cls(
            track_id=track_id,
            class_name=detection.class_name,
            cx=_Axis(cx),
            cy=_Axis(cy),
            width=_Axis(float(max(detection.box.w, _MIN_SIZE_PX))),
            height=_Axis(float(max(detection.box.h, _MIN_SIZE_PX))),
            last_seen_s=now_s,
            predicted_at_s=now_s,
        )

    def predict_to(self, now_s: float, *, q_vel: float) -> None:
        """Advance the filter to ``now_s`` exactly once."""
        dt = max(0.0, now_s - self.predicted_at_s)
        if dt <= 0.0:
            return
        for axis in (self.cx, self.cy, self.width, self.height):
            axis.predict(dt, q_vel=q_vel)
        self.predicted_at_s = now_s

    def predict_box(self) -> PRect:
        """Current box estimate as integer pixel coordinates."""
        width = max(self.width.pos, _MIN_SIZE_PX)
        height = max(self.height.pos, _MIN_SIZE_PX)
        x0 = round(self.cx.pos - width / 2.0)
        y0 = round(self.cy.pos - height / 2.0)
        x1 = max(x0, round(self.cx.pos + width / 2.0))
        y1 = max(y0, round(self.cy.pos + height / 2.0))
        return PRect(x0=x0, y0=y0, x1=x1, y1=y1)

    def update(self, detection: Detection, *, now_s: float) -> None:
        cx, cy = detection.box.center
        width = float(max(detection.box.w, _MIN_SIZE_PX))
        height = float(max(detection.box.h, _MIN_SIZE_PX))
        dt = max(0.0, now_s - self.last_seen_s)
        if self.hits == 1 and dt > 0.0:
            # Seed the filter with a finite-difference velocity on the second
            # measurement.  Without this, a cold Kalman gain converges too
            # slowly to bridge a dropped sample on a moving truck.
            self.cx.vel = (cx - self.cx.pos) / dt
            self.cy.vel = (cy - self.cy.pos) / dt
            self.width.vel = (width - self.width.pos) / dt
            self.height.vel = (height - self.height.pos) / dt
        self.cx.update(cx)
        self.cy.update(cy)
        self.width.update(width)
        self.height.update(height)
        self.class_name = detection.class_name
        self.last_seen_s = now_s
        self.hits += 1
        self.misses = 0


class KalmanIouTracker:
    """Two-stage, class-aware IoU tracker with a constant-velocity Kalman filter.

    Stage 1 matches detections at or above ``high_conf``.  Stage 2 lets
    remaining detections recover tracks that were missed in stage 1.  An
    unmatched track survives ``track_buffer_frames`` sampled updates, then is
    deleted.  A class flip never forces a new id; same-class pairs simply sort
    ahead of cross-class pairs at equal overlap.
    """

    def __init__(self, settings: TrackingSettings | None = None) -> None:
        self._settings = settings or TrackingSettings()
        self._tracks: dict[int, _KalmanTrack] = {}
        self._next_id = 1

    @property
    def settings(self) -> TrackingSettings:
        """Active immutable settings."""
        return self._settings

    @property
    def tracks(self) -> tuple[int, ...]:
        """Active track ids, sorted, for health reporting."""
        return tuple(sorted(self._tracks))

    def reset(self) -> None:
        """Forget every track; the next detection starts at id 1."""
        self._tracks.clear()
        self._next_id = 1

    def update(
        self, detections: Sequence[Detection], *, now_s: float
    ) -> tuple[TrackedDetection, ...]:
        """Match ``detections`` to tracks and return one result per detection."""
        q_vel = max(1e-6, self._settings.process_noise)
        active = dict(self._tracks)
        for track in active.values():
            track.predict_to(now_s, q_vel=q_vel)
        predicted = {track_id: track.predict_box() for track_id, track in active.items()}

        assignments: dict[int, int] = {}
        used_tracks: set[int] = set()

        def match_stage(detection_indices: Sequence[int], *, threshold: float) -> None:
            candidates: list[tuple[int, float, int, int]] = []
            for detection_index in detection_indices:
                detection = detections[detection_index]
                for track_id, track in active.items():
                    if track_id in used_tracks:
                        continue
                    overlap = iou(detection.box, predicted[track_id])
                    if overlap < threshold:
                        continue
                    same_class = int(detection.class_name == track.class_name)
                    candidates.append((same_class, overlap, detection_index, track_id))
            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for _same_class, _overlap, detection_index, track_id in candidates:
                if detection_index in assignments or track_id in used_tracks:
                    continue
                assignments[detection_index] = track_id
                used_tracks.add(track_id)

        high_conf = self._settings.high_conf
        high_indices = [
            index for index, detection in enumerate(detections) if detection.conf >= high_conf
        ]
        low_indices = [
            index for index, detection in enumerate(detections) if detection.conf < high_conf
        ]
        match_stage(high_indices, threshold=self._settings.iou_threshold)
        match_stage(low_indices, threshold=self._settings.low_iou_threshold)

        result: list[TrackedDetection] = []
        for detection_index, detection in enumerate(detections):
            matched_id = assignments.get(detection_index)
            if matched_id is None:
                if detection.conf < self._settings.new_track_threshold:
                    continue
                matched_id = self._next_id
                self._next_id += 1
                active[matched_id] = _KalmanTrack.from_detection(matched_id, detection, now_s=now_s)
            else:
                active[matched_id].update(detection, now_s=now_s)
            result.append(TrackedDetection(track_id=matched_id, detection=detection))

        for track_id in list(active):
            if track_id in used_tracks or track_id not in self._tracks:
                continue
            track = active[track_id]
            track.misses += 1
            expired = track.misses > self._settings.track_buffer_frames
            stale = now_s - track.last_seen_s > self._settings.max_age_s
            if expired or stale:
                del active[track_id]

        self._tracks = active
        return tuple(result)
