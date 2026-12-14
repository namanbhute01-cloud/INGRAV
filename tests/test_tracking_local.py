"""Local tracker configuration and association behaviour."""

from __future__ import annotations

from pathlib import Path

import pytest

from ingrav.capabilities.tracking import (
    IouTracker,
    KalmanIouTracker,
    TrackerConfigError,
    TrackingSettings,
    create_local_tracker,
    load_tracking_settings,
    parse_tracking_settings,
)
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.types import Detection

REPO_ROOT = Path(__file__).resolve().parents[1]


def _detection(
    *,
    x0: int = 0,
    y0: int = 0,
    x1: int = 20,
    y1: int = 20,
    conf: float = 0.9,
    class_name: str = "truck",
) -> Detection:
    return Detection(box=PRect(x0, y0, x1, y1), conf=conf, class_name=class_name)


def test_shipped_tracker_config_is_valid() -> None:
    settings = load_tracking_settings(REPO_ROOT / "config" / "tracker_v01.yaml")
    assert settings.kind == "kalman_iou"
    assert settings.track_buffer_frames == 15
    assert 0.0 < settings.low_iou_threshold <= settings.iou_threshold <= 1.0


def test_parse_tracking_settings_accepts_explicit_values() -> None:
    settings = parse_tracking_settings(
        {
            "kind": "iou",
            "iou_threshold": 0.4,
            "low_iou_threshold": 0.2,
            "high_conf": 0.6,
            "new_track_threshold": 0.3,
            "track_buffer_frames": 10,
            "max_age_s": 30.0,
            "process_noise": 0.02,
        }
    )
    assert settings == TrackingSettings(
        kind="iou",
        iou_threshold=0.4,
        low_iou_threshold=0.2,
        high_conf=0.6,
        new_track_threshold=0.3,
        track_buffer_frames=10,
        max_age_s=30.0,
        process_noise=0.02,
    )


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (["not", "a", "mapping"], "must be a mapping"),
        ({"unknown": 1}, "unknown tracker keys"),
        ({"kind": "byteTrack"}, "kind must be"),
        ({"iou_threshold": True}, "must be a number"),
        ({"track_buffer_frames": 1.5}, "must be an integer"),
        ({"track_buffer_frames": 0}, "track_buffer_frames"),
        ({"low_iou_threshold": 0.9}, "low_iou_threshold"),
        ({"process_noise": 0.0}, "process_noise"),
    ],
)
def test_parse_tracking_settings_rejects_invalid_values(raw: object, match: str) -> None:
    with pytest.raises(TrackerConfigError, match=match):
        parse_tracking_settings(raw)


def test_empty_tracker_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "tracker.yaml"
    path.write_text("", encoding="utf-8")
    with pytest.raises(TrackerConfigError, match="empty"):
        load_tracking_settings(path)


def test_missing_tracker_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(TrackerConfigError, match="cannot read"):
        load_tracking_settings(tmp_path / "missing.yaml")


def test_factory_builds_configured_tracker_kind() -> None:
    assert isinstance(create_local_tracker(TrackingSettings(kind="iou")), IouTracker)
    assert isinstance(create_local_tracker(TrackingSettings(kind="kalman_iou")), KalmanIouTracker)


def test_tracker_keeps_id_for_overlapping_boxes() -> None:
    tracker = KalmanIouTracker(TrackingSettings())
    first = tracker.update([_detection()], now_s=0.0)
    second = tracker.update([_detection(x0=2, y0=2, x1=22, y1=22)], now_s=0.2)
    assert [item.track_id for item in first] == [1]
    assert [item.track_id for item in second] == [1]


def test_low_confidence_detection_recovers_a_missed_track() -> None:
    tracker = KalmanIouTracker(TrackingSettings(high_conf=0.6, new_track_threshold=0.5))
    assert tracker.update([_detection(conf=0.9)], now_s=0.0)[0].track_id == 1
    recovered = tracker.update([_detection(conf=0.3, x0=2, y0=2, x1=22, y1=22)], now_s=0.2)
    assert [item.track_id for item in recovered] == [1]


def test_detection_below_new_track_threshold_does_not_create_a_track() -> None:
    tracker = KalmanIouTracker(TrackingSettings(high_conf=0.6, new_track_threshold=0.5))
    assert tracker.update([_detection(conf=0.2)], now_s=0.0) == ()


def test_motion_prediction_bridges_one_missed_sample() -> None:
    tracker = KalmanIouTracker(TrackingSettings(track_buffer_frames=5))
    tracker.update([_detection(x0=0, y0=0, x1=20, y1=20)], now_s=0.0)
    tracker.update([_detection(x0=6, y0=0, x1=26, y1=20)], now_s=0.2)
    tracker.update([_detection(x0=12, y0=0, x1=32, y1=20)], now_s=0.4)
    # No detection at t=0.6; the track predicts 18 px forward.
    assert tracker.update([], now_s=0.6) == ()
    continued = tracker.update([_detection(x0=24, y0=0, x1=44, y1=20)], now_s=0.8)
    assert [item.track_id for item in continued] == [1]


def test_track_expires_after_the_sample_buffer() -> None:
    tracker = KalmanIouTracker(TrackingSettings(track_buffer_frames=2))
    assert tracker.update([_detection()], now_s=0.0)[0].track_id == 1
    assert tracker.update([], now_s=0.2) == ()
    assert tracker.update([], now_s=0.4) == ()
    assert tracker.update([], now_s=0.6) == ()
    replacement = tracker.update([_detection()], now_s=0.8)
    assert [item.track_id for item in replacement] == [2]


def test_reset_restarts_ids() -> None:
    tracker = KalmanIouTracker()
    assert tracker.update([_detection()], now_s=0.0)[0].track_id == 1
    tracker.reset()
    assert tracker.tracks == ()
    assert tracker.update([_detection()], now_s=0.0)[0].track_id == 1


def test_class_flip_keeps_the_track_id() -> None:
    tracker = KalmanIouTracker()
    assert tracker.update([_detection(class_name="truck")], now_s=0.0)[0].track_id == 1
    flipped = tracker.update([_detection(class_name="bus")], now_s=0.2)
    assert [item.track_id for item in flipped] == [1]
