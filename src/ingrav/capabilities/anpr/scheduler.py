"""Pure OCR scheduling policy.

The scheduler decides *when* to spend compute, never *how* to run a model.  A
bounded rolling buffer keeps the best-quality crops; OCR takes the best one
instead of the latest frame.  Time is supplied by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Generic, Protocol, TypeVar

from ingrav.capabilities.anpr.quality.metrics import crop_score
from ingrav.contracts.types import PlateQuality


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


class CandidateLike(Protocol):
    """Anything the scheduler may buffer (observation or observation + image)."""

    @property
    def quality(self) -> PlateQuality: ...

    @property
    def frame_seq(self) -> int: ...

    @property
    def ts(self) -> datetime: ...

    @property
    def track_id(self) -> int | None: ...


T = TypeVar("T", bound=CandidateLike)


def crop_quality_score(quality: PlateQuality, *, sharpness_ref: float = 100.0) -> float:
    """Backwards-compatible alias for :func:`ingrav.capabilities.anpr.quality.metrics.crop_score`."""
    return crop_score(quality, sharpness_ref=sharpness_ref)


@dataclass
class _TrackSchedule(Generic[T]):
    track_id: int
    sample_count: int = 0
    candidates: list[T] = field(default_factory=list)
    ocr_attempts: int = 0
    last_ocr_ts: datetime | None = None


class OcrScheduler(Generic[T]):
    """Per-track detector cadence, OCR interval, budget and crop buffer."""

    def __init__(self, policy: SchedulePolicy) -> None:
        self._policy = policy
        self._tracks: dict[int, _TrackSchedule[T]] = {}

    def _state(self, track_id: int) -> _TrackSchedule[T]:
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

    def offer_candidate(self, track_id: int, candidate: T) -> bool:
        """Buffer a quality-passed crop; return False when it was rejected."""
        _require_aware(candidate.ts)
        if candidate.track_id not in (None, track_id):
            raise ValueError("observation belongs to a different track")
        if not candidate.quality.passed:
            return False
        state = self._state(track_id)
        state.candidates.append(candidate)
        self._trim(state)
        return True

    def next_ocr(self, track_id: int, ts: datetime, *, stop: bool = False) -> T | None:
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
        candidate = state.candidates.pop(index)
        state.ocr_attempts += 1
        state.last_ocr_ts = ts
        return candidate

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

    def _trim(self, state: _TrackSchedule[T]) -> None:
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
