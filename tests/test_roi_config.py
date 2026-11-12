"""T-02: normalised ROI validation and boundary behaviour."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from industrial_vision.core.types import NRect, PRect
from industrial_vision.roi.roi_config import ROIConfig


def valid_roi(**overrides: object) -> ROIConfig:
    values: dict[str, object] = {"x": 0.30, "y": 0.40, "w": 0.40, "h": 0.40}
    values.update(overrides)
    return ROIConfig.model_validate(values)


def test_defaults() -> None:
    roi = valid_roi()
    assert roi.pad_pct == 0.15
    assert roi.enter_box_overlap == 0.10
    assert roi.enter_zone_cover == 0.25
    assert roi.exit_box_overlap == 0.02
    assert roi.exit_zone_cover == 0.02
    assert roi.enabled is True
    assert roi.shape == "rect"
    assert roi.nrect == NRect(0.30, 0.40, 0.40, 0.40)


@pytest.mark.parametrize(
    "values",
    [
        {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0},
        {"x": 0.95, "y": 0.95, "w": 0.05, "h": 0.05},
        {"x": 0.0, "y": 0.0, "w": 0.05, "h": 0.05},
        {"x": 0.70, "y": 0.70, "w": 0.30, "h": 0.30},
        {"pad_pct": 0.0},
        {"pad_pct": 1.0},
        {"enter_box_overlap": 0.0, "exit_box_overlap": 0.0},
        {"enter_box_overlap": 1.0, "exit_box_overlap": 1.0},
        {"enter_zone_cover": 1.0, "exit_zone_cover": 1.0},
        {"enabled": False},
    ],
)
def test_accepts_boundary_values(values: dict[str, object]) -> None:
    assert valid_roi(**values)


@pytest.mark.parametrize(
    "values",
    [
        {"x": -0.01},
        {"y": -0.01},
        {"x": 1.0},
        {"y": 1.0},
        {"w": 0.049},
        {"h": 0.049},
        {"w": -0.1},
        {"h": -0.1},
        {"x": 0.90, "w": 0.20},
        {"y": 0.90, "h": 0.20},
        {"pad_pct": -0.1},
        {"pad_pct": 1.1},
        {"enter_box_overlap": -0.1},
        {"enter_box_overlap": 1.1},
        {"enter_zone_cover": -0.1},
        {"enter_zone_cover": 1.1},
        {"exit_box_overlap": -0.1},
        {"exit_zone_cover": 1.1},
        {"enter_box_overlap": 0.1, "exit_box_overlap": 0.2},
        {"enter_zone_cover": 0.25, "exit_zone_cover": 0.3},
        {"shape": "polygon"},
        {"unknown": 1},
    ],
)
def test_rejects_invalid_values(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        valid_roi(**values)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_rejects_non_finite_numbers(value: float) -> None:
    with pytest.raises(ValidationError):
        valid_roi(x=value)


def test_accepts_floating_point_boundary_sum() -> None:
    roi = valid_roi(x=0.7, w=0.3, y=0.1, h=0.9)
    assert roi.x + roi.w == pytest.approx(1.0)
    assert roi.y + roi.h == pytest.approx(1.0)


def test_frozen_model_rejects_assignment() -> None:
    roi = valid_roi()
    with pytest.raises(ValidationError):
        roi.x = 0.5  # type: ignore[misc]


def test_to_pixels() -> None:
    roi = valid_roi(x=0.25, y=0.5, w=0.5, h=0.25)
    assert roi.to_pixels(800, 600) == PRect(200, 300, 600, 450)


def test_from_nrect() -> None:
    roi = ROIConfig.from_nrect(NRect(0.1, 0.2, 0.3, 0.4), pad_pct=0.2)
    assert (roi.x, roi.y, roi.w, roi.h) == (0.1, 0.2, 0.3, 0.4)
    assert roi.pad_pct == 0.2


def test_model_dump_round_trip() -> None:
    roi = valid_roi()
    assert ROIConfig.model_validate(roi.model_dump()) == roi
