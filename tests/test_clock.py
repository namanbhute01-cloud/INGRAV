"""Clock abstraction tests."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from industrial_vision.core.clock import VideoClock, WallClock


def test_wall_clock_is_aware_utc() -> None:
    before = datetime.now(timezone.utc)
    now = WallClock().now()
    after = datetime.now(timezone.utc)
    assert now.tzinfo is not None
    assert now.utcoffset() == timedelta(0)
    assert before <= now <= after


def test_video_clock_time_at() -> None:
    start = datetime(2026, 11, 11, 9, 0, 0, tzinfo=timezone.utc)
    clock = VideoClock(25.0, start)
    assert clock.time_at(0) == start
    assert clock.time_at(25) == start + timedelta(seconds=1)
    assert clock.time_at(50) == start + timedelta(seconds=2)


def test_video_clock_fractional_fps() -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    clock = VideoClock(2.5, start)
    assert clock.time_at(5) == start + timedelta(seconds=2)


def test_video_clock_set_frame_advance_and_now() -> None:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    clock = VideoClock(10.0, start)
    assert clock.frame_index == 0
    assert clock.now() == start
    assert clock.set_frame(15) == start + timedelta(seconds=1.5)
    assert clock.now() == start + timedelta(seconds=1.5)
    assert clock.advance(5) == start + timedelta(seconds=2.0)
    assert clock.frame_index == 20


def test_video_clock_naive_start_is_utc() -> None:
    clock = VideoClock(1.0, datetime(2026, 1, 1))
    assert clock.start_time == datetime(2026, 1, 1, tzinfo=timezone.utc)
    assert clock.time_at(0).tzinfo is timezone.utc


def test_video_clock_default_start() -> None:
    clock = VideoClock(1.0)
    assert clock.time_at(0) == datetime(1970, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize("fps", [0.0, -1.0, math.inf, math.nan])
def test_video_clock_rejects_invalid_fps(fps: float) -> None:
    with pytest.raises(ValueError):
        VideoClock(fps)


def test_video_clock_rejects_negative_frame_and_non_positive_advance() -> None:
    clock = VideoClock(5.0)
    with pytest.raises(ValueError):
        clock.time_at(-1)
    with pytest.raises(ValueError):
        clock.advance(0)
    with pytest.raises(ValueError):
        clock.advance(-1)
