"""Bounded tracklet builder: segmentation, closing and class honesty."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from ingrav.capabilities.tracking import TrackedDetection
from ingrav.capabilities.tracking.tracklets import (
    TrackletBuilder,
    TrackletBuilderSettings,
)
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.types import Detection

BASE = datetime(2026, 12, 14, 11, 0, tzinfo=timezone.utc)


def _tracked(
    track_id: int = 1,
    *,
    conf: float = 0.9,
    class_name: str = "truck",
) -> TrackedDetection:
    return TrackedDetection(
        track_id=track_id,
        detection=Detection(
            box=PRect(10, 10, 40, 40),
            conf=conf,
            class_name=class_name,
        ),
    )


def _builder(**kwargs: float | int) -> TrackletBuilder:
    return TrackletBuilder(TrackletBuilderSettings(**kwargs))


def test_active_track_is_not_closed_until_the_gap_exceeds_the_limit() -> None:
    builder = _builder(close_after_s=3.0)
    assert builder.observe("C01", [_tracked()], BASE) == ()
    assert builder.observe("C01", [_tracked()], BASE + timedelta(seconds=1)) == ()
    assert builder.observe("C01", [_tracked()], BASE + timedelta(seconds=2)) == ()
    assert builder.open_count == 1

    closed = builder.observe("C01", [], BASE + timedelta(seconds=5))
    assert len(closed) == 1
    tracklet = closed[0]
    assert tracklet.camera_id == "C01"
    assert tracklet.local_track_id == 1
    assert tracklet.vehicle_class == "truck"
    assert tracklet.first_seen == BASE
    assert tracklet.last_seen == BASE + timedelta(seconds=2)
    assert builder.open_count == 0
    assert builder.history() == (tracklet,)


def test_reused_track_id_after_a_reset_is_a_new_tracklet() -> None:
    builder = _builder(close_after_s=1.0)
    builder.observe("C01", [_tracked(track_id=1)], BASE)
    first = builder.observe("C01", [], BASE + timedelta(seconds=2))[0]
    builder.observe("C01", [_tracked(track_id=1)], BASE + timedelta(seconds=3))
    second = builder.observe("C01", [], BASE + timedelta(seconds=5))[0]
    assert first.tracklet_id != second.tracklet_id


def test_flush_closes_open_tracks_and_is_idempotent() -> None:
    builder = _builder()
    builder.observe("C01", [_tracked()], BASE)
    closed = builder.flush()
    assert len(closed) == 1
    assert closed[0].last_seen == BASE
    assert builder.flush() == ()
    assert builder.open_count == 0


def test_strongest_confidence_owns_the_class() -> None:
    builder = _builder()
    builder.observe("C01", [_tracked(conf=0.40, class_name="truck")], BASE)
    builder.observe(
        "C01",
        [_tracked(conf=0.95, class_name="bus")],
        BASE + timedelta(seconds=1),
    )
    builder.observe(
        "C01",
        [_tracked(conf=0.20, class_name="truck")],
        BASE + timedelta(seconds=2),
    )
    tracklet = builder.flush()[0]
    assert tracklet.vehicle_class == "bus"
    assert tracklet.class_confidence == pytest.approx(0.95)


def test_open_map_and_history_are_bounded() -> None:
    builder = _builder(close_after_s=1.0, max_open=2, max_history=2)
    builder.observe("C01", [_tracked(track_id=1)], BASE)
    builder.observe("C01", [_tracked(track_id=2)], BASE)
    # A third track exceeds max_open; the oldest is force-closed.
    closed = builder.observe("C01", [_tracked(track_id=3)], BASE)
    assert [item.local_track_id for item in closed] == [1]
    assert builder.open_count == 2

    builder.flush()
    assert len(builder.history()) == 2
    # The oldest closed tracklet was dropped to keep the history bounded.
    assert builder.history()[-1].local_track_id == 3


def test_cameras_are_independent_and_ids_are_unique() -> None:
    builder = _builder()
    builder.observe("C01", [_tracked(track_id=7)], BASE)
    builder.observe("C03", [_tracked(track_id=7)], BASE)
    assert builder.open_count == 2
    closed = builder.flush()
    assert len(closed) == 2
    assert len({item.tracklet_id for item in closed}) == 2
    assert {item.camera_id for item in closed} == {"C01", "C03"}


def test_builder_validates_inputs() -> None:
    with pytest.raises(ValueError, match="close_after_s"):
        TrackletBuilderSettings(close_after_s=0)
    with pytest.raises(ValueError, match="max_open"):
        TrackletBuilderSettings(max_open=0)
    with pytest.raises(ValueError, match="max_history"):
        TrackletBuilderSettings(max_history=0)
    builder = _builder()
    with pytest.raises(ValueError, match="camera_id"):
        builder.observe(" ", [_tracked()], BASE)
    with pytest.raises(ValueError, match="timezone-aware"):
        builder.observe("C01", [_tracked()], datetime(2026, 12, 14, 11, 0))
