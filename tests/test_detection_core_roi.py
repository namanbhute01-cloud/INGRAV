"""ROI crop, coordinate mapping, config files and editor geometry."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from detection_core.detection.mirage_backend import map_mirage_bbox
from detection_core.roi import (
    crop_frame,
    drag_rect,
    load_roi,
    map_box_to_frame,
    map_detection_to_frame,
    map_detections_to_frame,
    roi_from_pixels,
    save_roi,
)
from detection_core.types import CropResult, Detection, ROIConfig
from industrial_vision.core.types import PRect


def _frame() -> np.ndarray:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[:, :] = (10, 20, 30)
    return frame


def test_crop_returns_copy_and_exact_bounds() -> None:
    frame = _frame()
    roi = ROIConfig(x=0.1, y=0.1, w=0.5, h=0.5)
    crop = crop_frame(frame, roi)
    assert crop.box == PRect(10, 10, 60, 60)
    assert crop.image.shape == (50, 50, 3)
    assert crop.offset == (10, 10)
    crop.image[0, 0] = (255, 255, 255)
    assert tuple(frame[10, 10]) == (10, 20, 30)


def test_crop_with_padding_can_include_zone_context() -> None:
    frame = _frame()
    crop = crop_frame(frame, ROIConfig(x=0.4, y=0.4, w=0.2, h=0.2, pad_pct=0.5))
    assert crop.box == PRect(30, 30, 70, 70)


def test_crop_rejects_bad_frame() -> None:
    with pytest.raises(ValueError):
        crop_frame(np.zeros((100, 100), dtype=np.uint8), ROIConfig())


def test_map_box_to_frame_adds_crop_offset() -> None:
    crop = CropResult(
        image=np.zeros((50, 50, 3), dtype=np.uint8),
        box=PRect(10, 20, 60, 70),
        frame_w=100,
        frame_h=100,
    )
    assert map_box_to_frame(PRect(2, 3, 12, 13), crop) == PRect(12, 23, 22, 33)


def test_map_box_to_frame_clamps_to_frame() -> None:
    crop = CropResult(
        image=np.zeros((50, 50, 3), dtype=np.uint8),
        box=PRect(40, 40, 90, 90),
        frame_w=100,
        frame_h=100,
    )
    assert map_box_to_frame(PRect(-10, -10, 70, 70), crop) == PRect(30, 30, 100, 100)


def test_map_detections_drops_boxes_outside_frame() -> None:
    crop = CropResult(
        image=np.zeros((20, 20, 3), dtype=np.uint8),
        box=PRect(40, 40, 60, 60),
        frame_w=50,
        frame_h=50,
    )
    inside = Detection(PRect(0, 0, 10, 10), 0.9, "truck")
    outside = Detection(PRect(20, 20, 30, 30), 0.8, "truck")
    mapped = map_detections_to_frame([inside, outside], crop)
    assert len(mapped) == 1
    assert mapped[0].box == PRect(40, 40, 50, 50)


def test_map_detection_raises_when_box_falls_outside() -> None:
    crop = CropResult(
        image=np.zeros((10, 10, 3), dtype=np.uint8),
        box=PRect(10, 10, 20, 20),
        frame_w=20,
        frame_h=20,
    )
    with pytest.raises(ValueError):
        map_detection_to_frame(Detection(PRect(15, 15, 25, 25), 0.9, "truck"), crop)


def test_roi_from_pixels_round_trip() -> None:
    roi = roi_from_pixels(PRect(10, 20, 60, 80), 100, 100)
    assert roi == ROIConfig(x=0.1, y=0.2, w=0.5, h=0.6)
    with pytest.raises(ValueError):
        roi_from_pixels(PRect(10, 10, 10, 20), 100, 100)


def test_mirage_bbox_conversion() -> None:
    assert map_mirage_bbox([0, 0, 1000, 1000], 320, 240) == PRect(0, 0, 320, 240)
    assert map_mirage_bbox([500, 250, 750, 750], 320, 240) == PRect(160, 60, 240, 180)


@pytest.mark.parametrize(
    ("bbox", "expected"),
    [
        ([-10, -10, 1200, 1200], PRect(0, 0, 100, 100)),
        ([100, 100, 100, 200], None),
        ([100, 100, 200], None),
        ([200, 100, 100, 300], None),
        ([0, 0, 0, 0], None),
    ],
)
def test_mirage_bbox_edge_cases(bbox: list[float], expected: PRect | None) -> None:
    assert map_mirage_bbox(bbox, 100, 100) == expected


def test_mirage_bbox_rejects_bad_dimensions() -> None:
    assert map_mirage_bbox([0, 0, 1000, 1000], 0, 100) is None


def test_roi_json_round_trip(tmp_path: Path) -> None:
    roi = ROIConfig(x=0.1, y=0.2, w=0.3, h=0.4, pad_pct=0.05)
    target = save_roi(tmp_path / "roi.json", roi)
    assert load_roi(target) == roi
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["roi"]["x"] == 0.1


def test_roi_yaml_round_trip(tmp_path: Path) -> None:
    roi = ROIConfig(x=0.2, y=0.2, w=0.6, h=0.6)
    target = save_roi(tmp_path / "roi.yaml", roi)
    assert load_roi(target) == roi


def test_roi_file_accepts_bare_mapping(tmp_path: Path) -> None:
    target = tmp_path / "bare.json"
    target.write_text('{"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5}', encoding="utf-8")
    assert load_roi(target) == ROIConfig(x=0.1, y=0.1, w=0.5, h=0.5)


@pytest.mark.parametrize(
    "text",
    [
        "{}",
        '{"roi": []}',
        '{"roi": {"x": 0.9, "y": 0.0, "w": 0.5, "h": 0.5}}',
        "not json",
    ],
)
def test_roi_file_rejects_invalid_content(tmp_path: Path, text: str) -> None:
    target = tmp_path / "bad.json"
    target.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_roi(target)


def test_roi_file_missing() -> None:
    with pytest.raises(FileNotFoundError):
        load_roi("/no/such/roi.json")


def test_drag_rect_handles_reverse_drag() -> None:
    assert drag_rect((80, 70), (20, 10), 100, 100) == PRect(20, 10, 80, 70)


def test_drag_rect_clamps_and_ignores_clicks() -> None:
    assert drag_rect((-10, -20), (150, 200), 100, 100) == PRect(0, 0, 100, 100)
    assert drag_rect((10, 10), (10, 50), 100, 100) is None
    with pytest.raises(ValueError):
        drag_rect((0, 0), (10, 10), 0, 100)
