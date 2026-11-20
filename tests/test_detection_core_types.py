"""Value objects and validation for Module 01."""

from __future__ import annotations

import numpy as np
import pytest

from detection_core.types import (
    CropResult,
    Detection,
    DetectionResult,
    ROIConfig,
    ensure_bgr,
)
from industrial_vision.core.types import PRect


def test_roi_default_is_full_frame() -> None:
    roi = ROIConfig()
    assert roi.to_dict() == {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0, "pad_pct": 0.0}
    assert roi.to_pixels(640, 480) == PRect(0, 0, 640, 480)


def test_roi_pixels_round_and_clamp() -> None:
    roi = ROIConfig(x=0.25, y=0.25, w=0.5, h=0.5)
    assert roi.to_pixels(100, 80) == PRect(25, 20, 75, 60)
    edge = ROIConfig(x=0.9, y=0.9, w=0.09, h=0.09)
    assert edge.to_pixels(100, 100) == PRect(90, 90, 99, 99)


def test_roi_padding_is_even_and_clamped() -> None:
    roi = ROIConfig(x=0.25, y=0.25, w=0.5, h=0.5, pad_pct=0.1)
    assert roi.padded_box(100, 100) == PRect(20, 20, 80, 80)
    corner = ROIConfig(x=0.0, y=0.0, w=0.31, h=0.31, pad_pct=0.5)
    box = corner.padded_box(100, 100)
    assert box.x0 == 0
    assert box.y0 == 0
    assert box.w % 2 == 0
    assert box.h % 2 == 0


@pytest.mark.parametrize(
    "values",
    [
        {"x": -0.1, "y": 0.0, "w": 0.5, "h": 0.5},
        {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.5},
        {"x": 0.6, "y": 0.0, "w": 0.5, "h": 0.5},
        {"x": 0.0, "y": 0.0, "w": 0.5, "h": 0.5, "pad_pct": -0.1},
        {"x": 0.0, "y": 0.0, "w": 0.5, "h": 0.5, "pad_pct": 1.1},
        {"x": float("nan"), "y": 0.0, "w": 0.5, "h": 0.5},
    ],
)
def test_roi_rejects_invalid_values(values: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        ROIConfig(**values)


def test_roi_from_dict_ignores_unknown_keys() -> None:
    roi = ROIConfig.from_dict(
        {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4, "camera": "front", "enabled": True}
    )
    assert roi == ROIConfig(x=0.1, y=0.2, w=0.3, h=0.4)


def test_roi_frame_size_must_be_positive() -> None:
    with pytest.raises(ValueError):
        ROIConfig().to_pixels(0, 100)


def test_detection_validation_and_label() -> None:
    detection = Detection(box=PRect(10, 20, 110, 220), conf=0.82, class_name="truck")
    assert detection.label == "truck 0.82"
    assert detection.translated(5, -5).box == PRect(15, 15, 115, 215)
    with pytest.raises(ValueError):
        Detection(box=PRect(10, 10, 20, 20), conf=1.2, class_name="truck")
    with pytest.raises(ValueError):
        Detection(box=PRect(10, 10, 20, 20), conf=0.5, class_name="")
    with pytest.raises(ValueError):
        Detection(box=PRect(10, 10, 10, 20), conf=0.5, class_name="truck")


def test_detection_translation_preserves_metadata() -> None:
    detection = Detection(
        box=PRect(0, 0, 10, 10),
        conf=0.4,
        class_name="bus",
        class_id=5,
        raw_name="coach",
        raw={"id": 7},
    )
    moved = detection.translated(3, 4)
    assert moved.class_id == 5
    assert moved.raw_name == "coach"
    assert moved.raw == {"id": 7}


def test_crop_result_exposes_size_and_offset() -> None:
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    crop = CropResult(image=image, box=PRect(5, 6, 25, 20), frame_w=100, frame_h=80)
    assert crop.width == 20
    assert crop.height == 14
    assert crop.offset == (5, 6)


def test_detection_result_counts_classes() -> None:
    result = DetectionResult(
        backend="fake",
        detections=(
            Detection(PRect(0, 0, 10, 10), 0.9, "truck"),
            Detection(PRect(10, 0, 20, 10), 0.8, "truck"),
            Detection(PRect(20, 0, 30, 10), 0.7, "car"),
        ),
        latency_ms=12.5,
        imgsz=320,
        crop_box=PRect(0, 0, 100, 100),
    )
    assert result.count == 3
    assert result.class_counts == {"truck": 2, "car": 1}


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
    ],
)
def test_ensure_bgr_rejects_bad_arrays(image: np.ndarray) -> None:
    with pytest.raises(ValueError):
        ensure_bgr(image)


def test_ensure_bgr_accepts_uint8_colour() -> None:
    ensure_bgr(np.zeros((10, 10, 3), dtype=np.uint8))
