"""Clock abstraction.

All event and state-machine timestamps come from an injected :class:`Clock`.
Wall time is used for live sources; a video clock makes replay deterministic.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone


class Clock(ABC):
    """Source of UTC timestamps for the pipeline."""

    @abstractmethod
    def now(self) -> datetime:
        """Return the current timezone-aware UTC timestamp."""


class WallClock(Clock):
    """Live wall clock in UTC."""

    def now(self) -> datetime:
        return datetime.now(timezone.utc)


class VideoClock(Clock):
    """Deterministic clock derived from a frame index and a frame rate."""

    def __init__(self, fps: float, start_time: datetime | None = None) -> None:
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("VideoClock fps must be finite and > 0")
        if start_time is None:
            start_time = datetime(1970, 1, 1, tzinfo=timezone.utc)
        if start_time.tzinfo is None:
            start_time = start_time.replace(tzinfo=timezone.utc)
        self._fps = float(fps)
        self._start_time = start_time.astimezone(timezone.utc)
        self._frame_index = 0

    @property
    def fps(self) -> float:
        """Configured frame rate."""
        return self._fps

    @property
    def start_time(self) -> datetime:
        """UTC timestamp corresponding to frame zero."""
        return self._start_time

    @property
    def frame_index(self) -> int:
        """Most recently selected frame index."""
        return self._frame_index

    def time_at(self, frame_index: int) -> datetime:
        """Return the timestamp for an arbitrary frame index."""
        if frame_index < 0:
            raise ValueError("frame_index must be >= 0")
        return self._start_time + timedelta(seconds=frame_index / self._fps)

    def set_frame(self, frame_index: int) -> datetime:
        """Select a frame index and return its timestamp."""
        timestamp = self.time_at(frame_index)
        self._frame_index = frame_index
        return timestamp

    def advance(self, frames: int = 1) -> datetime:
        """Advance by a positive number of frames and return the new timestamp."""
        if frames <= 0:
            raise ValueError("frames must be > 0")
        return self.set_frame(self._frame_index + frames)

    def now(self) -> datetime:
        """Timestamp of the most recently selected frame."""
        return self.time_at(self._frame_index)
