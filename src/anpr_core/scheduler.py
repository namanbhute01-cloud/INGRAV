"""Pure OCR scheduling policy.

The scheduler decides *when* to spend compute, never *how* to run a model.  A
bounded rolling buffer keeps the best-quality crops; OCR takes the best one
instead of the latest frame.  Time is supplied by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from ingrav_contracts.types import PlateObservation, PlateQuality


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return min(max(value, low), high)


def _require_aware(ts: datetime) -> None:
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError("scheduler timestamps must be timezone-aware")


@dataclass(frozen=True, slots=True)
class SchedulePolicy:
    """Detector cadence and OCR budget."""

    detect_every_n_samples: int = 1
    ocr_min_interval_s: float = 0.3
    max_ocr_per_track: int = 15
    buffer_cap: int = 40
    sharpness_ref: float = 100.0

    def __post_init__(self) -> None:
        if self.detect_every_n_samples < 1:
            raise ValueError("detect_every_n_samples must be >= 1")
        if self.ocr_min_interval_s < 0:
            raise ValueError("ocr_min_interval_s must be >= 0")
        if self.max_ocr_per_track < 1:
            raise ValueError("max_ocr_per_track must be >= 1")
        if self.buffer_cap < 1:
            raise ValueError("buffer_cap must be >= 1")
        if self.sharpness_ref <= 0:
            raise ValueError("sharpness_ref must be > 0")


def crop_quality_score(
    quality: PlateQuality,
    *,
    sharpness_ref: float = 100.0,
) -> float:
    """Pre-OCR crop score: size, sharpness and a mid-brightness preference."""
    if sharpness_ref <= 0:
        raise ValueError("sharpness_ref must be > 0")
    width = _clamp(quality.width_px / 120.0)
    sharpness = _clamp(quality.sharpness / sharpness_ref)
    brightness = _clamp(1.0 - abs(quality.brightness - 128.0) / 128.0)
    return width * sharpness * brightness


@dataclass
class _TrackSchedule:
    track_id: int
    sample_count: int = 0
    candidates: list[PlateObservation] = field(default_factory=list)
    ocr_attempts: int = 0
    last_ocr_ts: datetime | None = None


class OcrScheduler:
    """Per-track detector cadence, OCR interval, budget and crop buffer."""

    def __init__(self, policy: SchedulePolicy) -> None:
        self._policy = policy
        self._tracks: dict[int, _TrackSchedule] = {}

    def _state(self, track_id: int) -> _TrackSchedule:
        if track_id < 0:
            raise ValueError("track_id must be >= 0")
        return self._tracks.setdefault(track_id, _TrackSchedule(track_id=track_id))

    def should_detect(self, track_id: int, ts: datetime) -> bool:
        """True on the configured detector cadence for this sampled track."""
        _require_aware(ts)
        state = self._state(track_id)
        index = state.sample_count
        state.sample_count += 1
        return index % self._policy.detect_every_n_samples == 0

    def offer_candidate(self, track_id: int, observation: PlateObservation) -> bool:
        """Buffer a quality-passed crop; return False when it was rejected."""
        _require_aware(observation.ts)
        if observation.track_id not in (None, track_id):
            raise ValueError("observation belongs to a different track")
        if not observation.quality.passed:
            return False
        state = self._state(track_id)
        state.candidates.append(observation)
        self._trim(state)
        return True

    def next_ocr(
        self, track_id: int, ts: datetime, *, stop: bool = False
    ) -> PlateObservation | None:
        """Take the best buffered crop when interval and budget allow it.

        A returned crop counts as an OCR attempt immediately, so a failing OCR
        backend cannot create an unbounded retry loop.
        """
        _require_aware(ts)
        state = self._tracks.get(track_id)
        if state is None or stop or not state.candidates:
            return None
        if state.ocr_attempts >= self._policy.max_ocr_per_track:
            return None
        if state.last_ocr_ts is not None:
            elapsed = (ts - state.last_ocr_ts).total_seconds()
            if elapsed < self._policy.ocr_min_interval_s:
                return None

        index = max(
            range(len(state.candidates)),
            key=lambda i: (
                crop_quality_score(
                    state.candidates[i].quality,
                    sharpness_ref=self._policy.sharpness_ref,
                ),
                state.candidates[i].frame_seq,
            ),
        )
        observation = state.candidates.pop(index)
        state.ocr_attempts += 1
        state.last_ocr_ts = ts
        return observation

    def pending(self, track_id: int) -> int:
        """Number of buffered, not-yet-OCR'd crops."""
        state = self._tracks.get(track_id)
        return len(state.candidates) if state is not None else 0

    def attempts(self, track_id: int) -> int:
        """OCR attempts already spent on the track."""
        state = self._tracks.get(track_id)
        return state.ocr_attempts if state is not None else 0

    def reset(self, track_id: int) -> None:
        self._tracks.pop(track_id, None)

    def reset_all(self) -> None:
        self._tracks.clear()

    def _trim(self, state: _TrackSchedule) -> None:
        while len(state.candidates) > self._policy.buffer_cap:
            index = min(
                range(len(state.candidates)),
                key=lambda i: (
                    crop_quality_score(
                        state.candidates[i].quality,
                        sharpness_ref=self._policy.sharpness_ref,
                    ),
                    state.candidates[i].ts,
                    i,
                ),
            )
            del state.candidates[index]
