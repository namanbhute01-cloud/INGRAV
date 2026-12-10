"""Zone lifecycle: confirmation hysteresis, exits and honesty counters."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from ingrav.capabilities.tracking.iou import TrackedDetection
from ingrav.capabilities.zone_events import ZoneEventKind, ZoneTracker
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.types import Detection

BASE = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)


def _tracked(
    track_id: int = 1,
    *,
    conf: float = 0.9,
    class_name: str = "truck",
    box: PRect | None = None,
) -> TrackedDetection:
    return TrackedDetection(
        track_id=track_id,
        detection=Detection(
            box=box or PRect(10, 10, 60, 70),
            conf=conf,
            class_name=class_name,
        ),
    )


def test_entry_is_emitted_once_after_confirmation() -> None:
    tracker = ZoneTracker(confirm_hits=3, confirm_window=5)
    assert tracker.update("CAM_01", [_tracked()], now=BASE) == []
    assert tracker.update("CAM_01", [_tracked()], now=BASE + timedelta(seconds=0.1)) == []
    events = tracker.update("CAM_01", [_tracked()], now=BASE + timedelta(seconds=0.2))
    assert [event.kind for event in events] == [ZoneEventKind.ENTERED]
    entered = events[0]
    assert entered.camera_id == "CAM_01"
    assert entered.track_id == 1
    assert entered.class_name == "truck"
    assert entered.hits == 3
    assert entered.confidence == pytest.approx(0.9)
    assert entered.first_seen == BASE
    assert entered.last_seen == BASE + timedelta(seconds=0.2)
    assert tracker.update("CAM_01", [_tracked()], now=BASE + timedelta(seconds=0.3)) == []
    assert tracker.active() == 1
    assert tracker.counters() == {"entered": 1, "exited": 0, "rejected": 0, "active": 1}


def test_exit_after_consecutive_misses() -> None:
    tracker = ZoneTracker(confirm_hits=1, confirm_window=2, exit_frames=3, lost_timeout_s=10.0)
    assert tracker.update("CAM_01", [_tracked()], now=BASE)[0].kind is ZoneEventKind.ENTERED
    assert tracker.update("CAM_01", [], now=BASE + timedelta(seconds=0.1)) == []
    assert tracker.update("CAM_01", [], now=BASE + timedelta(seconds=0.2)) == []
    events = tracker.update("CAM_01", [], now=BASE + timedelta(seconds=0.3))
    assert [event.kind for event in events] == [ZoneEventKind.EXITED]
    assert events[0].reason == "exit_frames"
    assert events[0].last_seen == BASE
    assert tracker.active() == 0
    assert tracker.counters()["exited"] == 1


def test_lost_timeout_exits_even_before_the_frame_count() -> None:
    tracker = ZoneTracker(confirm_hits=1, confirm_window=2, exit_frames=10, lost_timeout_s=0.5)
    tracker.update("CAM_01", [_tracked()], now=BASE)
    assert (
        tracker.update("CAM_01", [], now=BASE + timedelta(seconds=0.6))[0].reason == "lost_timeout"
    )


def test_unconfirmed_candidate_is_rejected_not_reported() -> None:
    tracker = ZoneTracker(confirm_hits=3, confirm_window=5)
    tracker.update("CAM_01", [_tracked()], now=BASE)
    tracker.update("CAM_01", [_tracked()], now=BASE + timedelta(seconds=0.1))
    assert tracker.update("CAM_01", [], now=BASE + timedelta(seconds=0.2)) == []
    assert tracker.update("CAM_01", [], now=BASE + timedelta(seconds=0.3)) == []
    assert tracker.update("CAM_01", [], now=BASE + timedelta(seconds=0.4)) == []
    assert tracker.update("CAM_01", [], now=BASE + timedelta(seconds=0.5)) == []
    counters = tracker.counters()
    assert counters == {"entered": 0, "exited": 0, "rejected": 1, "active": 0}


def test_confirmation_window_rejects_a_slow_candidate() -> None:
    tracker = ZoneTracker(confirm_hits=3, confirm_window=3)
    tracker.update("CAM_01", [_tracked()], now=BASE)
    tracker.update("CAM_01", [], now=BASE + timedelta(seconds=0.1))
    tracker.update("CAM_01", [_tracked()], now=BASE + timedelta(seconds=0.2))
    assert tracker.update("CAM_01", [_tracked()], now=BASE + timedelta(seconds=0.3)) == []
    assert tracker.counters()["rejected"] == 1
    assert tracker.active() == 0


def test_low_confidence_detections_are_ignored() -> None:
    tracker = ZoneTracker(confirm_hits=1, min_confidence=0.5)
    assert tracker.update("CAM_01", [_tracked(conf=0.2)], now=BASE) == []
    assert tracker.active() == 0


def test_cameras_keep_independent_track_namespaces() -> None:
    tracker = ZoneTracker(confirm_hits=1, confirm_window=2)
    first = tracker.update("CAM_01", [_tracked(track_id=1)], now=BASE)
    second = tracker.update("CAM_02", [_tracked(track_id=1)], now=BASE)
    assert [event.camera_id for event in first + second] == ["CAM_01", "CAM_02"]
    assert tracker.active("CAM_01") == 1
    assert tracker.active("CAM_02") == 1
    assert tracker.active() == 2


def test_class_and_box_follow_the_latest_sighting() -> None:
    tracker = ZoneTracker(confirm_hits=2, confirm_window=3)
    tracker.update("CAM_01", [_tracked(class_name="truck")], now=BASE)
    second = PRect(20, 20, 80, 90)
    entered = tracker.update(
        "CAM_01",
        [_tracked(class_name="bus", box=second)],
        now=BASE + timedelta(seconds=0.1),
    )
    assert [event.kind for event in entered] == [ZoneEventKind.ENTERED]
    events = tracker.close_all(now=BASE + timedelta(seconds=0.3), reason="roi_changed")
    assert events[0].class_name == "bus"
    assert events[0].box == second
    assert events[0].reason == "roi_changed"
    assert events[0].kind is ZoneEventKind.EXITED


def test_close_all_clears_state_and_reports_only_confirmed_tracks() -> None:
    tracker = ZoneTracker(confirm_hits=1, confirm_window=2)
    tracker.update("CAM_01", [_tracked(track_id=1)], now=BASE)
    tracker.update("CAM_02", [_tracked(track_id=2)], now=BASE)
    events = tracker.close_all(now=BASE + timedelta(seconds=1.0))
    assert {(event.camera_id, event.track_id, event.reason) for event in events} == {
        ("CAM_01", 1, "shutdown"),
        ("CAM_02", 2, "shutdown"),
    }
    assert tracker.active() == 0
    assert tracker.close_all(now=BASE + timedelta(seconds=2.0)) == []


def test_update_requires_an_aware_timestamp() -> None:
    tracker = ZoneTracker()
    with pytest.raises(ValueError, match="timezone-aware"):
        tracker.update("CAM_01", [], now=datetime(2026, 6, 1, 12, 0))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"confirm_hits": 0},
        {"confirm_hits": 4, "confirm_window": 3},
        {"confirm_timeout_s": 0},
        {"exit_frames": 0},
        {"lost_timeout_s": 0},
        {"min_confidence": 1.5},
    ],
)
def test_invalid_configuration_is_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ZoneTracker(**kwargs)  # type: ignore[arg-type]
