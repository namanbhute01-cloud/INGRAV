"""Contract-conformance skeleton.

Every detector backend must accept a crop, never raise on black/tiny input, and
return boxes inside the crop.  Real backends are exercised only when their
optional runtime/weights are present; the fake backend always runs.
"""

from __future__ import annotations

import numpy as np
import pytest

from detection_core.detection.fake import FakeBackend
from detection_core.detection.registry import create_backend
from detection_core.types import Detection
from ingrav_contracts.interfaces import Detector
from ingrav_contracts.types import Box, PRect


def _fake_backend() -> FakeBackend:
    return FakeBackend(
        detections=[Detection(box=PRect(2, 2, 20, 20), conf=0.9, class_name="truck")]
    )


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(_fake_backend, id="fake"),
        pytest.param(
            lambda: create_backend("fake", fake_detections=[]),
            id="factory-fake",
        ),
    ],
)
def test_detector_protocol_and_safe_input(backend: object) -> None:
    detector = backend() if callable(backend) else backend
    assert isinstance(detector, Detector)
    detector.load()
    try:
        tiny = np.zeros((1, 1, 3), dtype=np.uint8)
        black = np.zeros((64, 64, 3), dtype=np.uint8)
        assert isinstance(detector.detect(tiny, imgsz=320), list)
        for detection in detector.detect(black, imgsz=320):
            assert 0 <= detection.box.x0 <= detection.box.x1 <= black.shape[1]
            assert 0 <= detection.box.y0 <= detection.box.y1 <= black.shape[0]
            assert 0.0 <= detection.conf <= 1.0
    finally:
        detector.unload()
        assert detector.loaded is False


def test_box_round_trip_and_detection_alias() -> None:
    rect = PRect(10, 20, 30, 60)
    box = Box.from_prect(rect)
    assert box.to_prect() == rect
    assert box.center == (20.0, 40.0)
    detection = Detection(box=rect, conf=0.5, class_name="car")
    assert detection.confidence == detection.conf
