"""Small IoU tracker for live detections.

Mirage names and boxes objects per image; it does not carry identity across
time.  This tracker keeps a stable id for detections whose boxes overlap the
previous result, which is what the live overlay and monitoring list need.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ingrav.contracts.geometry import iou
from ingrav.foundation.detection.types import Detection


@dataclass(frozen=True, slots=True)
class TrackedDetection:
    """A detection plus its stable, tracker-assigned id."""

    track_id: int
    detection: Detection


@dataclass(slots=True)
class _Track:
    track_id: int
    detection: Detection
    last_seen_s: float


class IouTracker:
    """Greedy IoU tracker with class-aware preference.

    Tracks are matched to new detections by box overlap.  A same-class match
    wins over a different-class match at equal IoU, but a class flip from
    Mirage does not force a new id.  Unmatched tracks stay in memory for
    ``max_age_s`` so an object that is missed in one slow inference can keep
    its id when it reappears.
    """

    def __init__(self, *, iou_threshold: float = 0.30, max_age_s: float = 120.0) -> None:
        if not 0.0 < iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be in (0, 1]")
        if max_age_s <= 0.0:
            raise ValueError("max_age_s must be > 0")
        self._iou_threshold = iou_threshold
        self._max_age_s = max_age_s
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1

    def reset(self) -> None:
        """Forget every track; the next detection starts at id 1."""
        self._tracks.clear()
        self._next_id = 1

    def update(
        self, detections: Sequence[Detection], *, now_s: float
    ) -> tuple[TrackedDetection, ...]:
        """Match ``detections`` to existing tracks and return current results."""
        active = {
            track_id: track
            for track_id, track in self._tracks.items()
            if now_s - track.last_seen_s <= self._max_age_s
        }

        candidates: list[tuple[int, float, int, int]] = []
        for detection_index, detection in enumerate(detections):
            for track_id, track in active.items():
                overlap = iou(detection.box, track.detection.box)
                if overlap < self._iou_threshold:
                    continue
                same_class = int(detection.class_name == track.detection.class_name)
                candidates.append((same_class, overlap, detection_index, track_id))
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

        assigned_detection: dict[int, int] = {}
        used_tracks: set[int] = set()
        for _same_class, _overlap, detection_index, track_id in candidates:
            if detection_index in assigned_detection or track_id in used_tracks:
                continue
            assigned_detection[detection_index] = track_id
            used_tracks.add(track_id)

        result: list[TrackedDetection] = []
        for detection_index, detection in enumerate(detections):
            matched_id = assigned_detection.get(detection_index)
            if matched_id is None:
                matched_id = self._next_id
                self._next_id += 1
            active[matched_id] = _Track(
                track_id=matched_id,
                detection=detection,
                last_seen_s=now_s,
            )
            result.append(TrackedDetection(track_id=matched_id, detection=detection))

        self._tracks = active
        return tuple(result)
