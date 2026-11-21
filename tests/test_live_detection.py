"""Live detection behaviour: monitoring filter and IoU tracker policy."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from detection_core.types import Detection
from industrial_vision.core.types import PRect
from industrial_vision.detection.live import filter_detections
from industrial_vision.detection.settings import MonitorConfig
from industrial_vision.detection.tracker import IouTracker


def _detection(
    *,
    x0: int = 0,
    y0: int = 0,
    x1: int = 10,
    y1: int = 10,
    conf: float = 0.8,
    class_name: str = "truck",
) -> Detection:
    return Detection(box=PRect(x0, y0, x1, y1), conf=conf, class_name=class_name)


def test_tracker_keeps_stable_ids_for_overlapping_boxes() -> None:
    tracker = IouTracker(iou_threshold=0.3)
    first = tracker.update([_detection(x0=0, y0=0, x1=20, y1=20)], now_s=0.0)
    assert [item.track_id for item in first] == [1]

    second = tracker.update([_detection(x0=2, y0=2, x1=22, y1=22)], now_s=0.05)
    assert [item.track_id for item in second] == [1]

    third = tracker.update([_detection(x0=60, y0=60, x1=70, y1=70, class_name="car")], now_s=0.1)
    assert [item.track_id for item in third] == [2]


def test_tracker_reset_clears_history() -> None:
    tracker = IouTracker()
    assert tracker.update([_detection()], now_s=0.0)[0].track_id == 1
    tracker.reset()
    assert tracker.update([_detection()], now_s=0.0)[0].track_id == 1


def test_filter_detections_applies_monitor_policy() -> None:
    monitor = MonitorConfig(classes=["truck", "bus", "car"], conf=0.4)
    detections: Sequence[Detection] = [
        _detection(conf=0.9, class_name="truck"),
        _detection(conf=0.2, class_name="truck"),
        _detection(conf=0.9, class_name="bus"),
        _detection(conf=0.8, class_name="lorry"),
    ]
    kept = filter_detections(list(detections), monitor)
    assert [(item.class_name, item.conf) for item in kept] == [
        ("truck", pytest.approx(0.9)),
        ("bus", pytest.approx(0.9)),
        ("truck", pytest.approx(0.8)),
    ]


def test_filter_detections_with_empty_class_list_keeps_all_names() -> None:
    monitor = MonitorConfig(classes=[], conf=0.4)
    kept = filter_detections([_detection(conf=0.5, class_name="person")], monitor)
    assert len(kept) == 1
    assert kept[0].class_name == "person"
