"""T-01: geometry, overlap, crop and imgsz selection."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from industrial_vision.core.geometry import (
    bottom_center_inside,
    box_center_inside,
    ceil_to_multiple,
    choose_imgsz,
    clamp_to_frame,
    intersection,
    intersection_area,
    iou,
    is_inside,
    is_outside,
    normalised_to_pixels,
    overlap_metrics,
    padded_crop,
    pixels_to_normalised,
    snap_even,
    translate,
)
from industrial_vision.core.types import NRect, OverlapMetrics, PRect


def test_intersection_none_partial_contained_and_touching() -> None:
    base = PRect(0, 0, 10, 10)

    assert intersection(base, PRect(20, 20, 30, 30)) is None
    assert intersection(base, PRect(5, 5, 15, 15)) == PRect(5, 5, 10, 10)
    assert intersection(base, PRect(2, 2, 8, 8)) == PRect(2, 2, 8, 8)
    assert intersection(base, PRect(10, 0, 20, 10)) is None
    assert intersection(base, PRect(10, 10, 20, 20)) is None


def test_intersection_area() -> None:
    assert intersection_area(PRect(0, 0, 10, 10), PRect(5, 5, 15, 15)) == 25
    assert intersection_area(PRect(0, 0, 10, 10), PRect(10, 0, 20, 10)) == 0
    assert intersection_area(PRect(0, 0, 10, 10), PRect(0, 0, 10, 10)) == 100


def test_iou() -> None:
    assert iou(PRect(0, 0, 10, 10), PRect(0, 0, 10, 10)) == 1.0
    assert iou(PRect(0, 0, 10, 10), PRect(20, 20, 30, 30)) == 0.0
    assert iou(PRect(0, 0, 10, 10), PRect(5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_overlap_metrics_partial() -> None:
    metrics = overlap_metrics(PRect(0, 0, 100, 100), PRect(50, 50, 150, 150))
    assert metrics.inter_area == 2500
    assert metrics.box_area == 10000
    assert metrics.zone_area == 10000
    assert metrics.box_in == pytest.approx(0.25)
    assert metrics.zone_cov == pytest.approx(0.25)


def test_large_box_small_zone_triggers_on_zone_coverage() -> None:
    metrics = overlap_metrics(PRect(0, 0, 200, 200), PRect(90, 90, 100, 100))
    assert metrics.box_in == pytest.approx(0.0025)
    assert metrics.zone_cov == pytest.approx(1.0)
    assert is_inside(metrics)
    assert not is_outside(metrics)


def test_small_box_large_zone_triggers_on_box_overlap() -> None:
    metrics = overlap_metrics(PRect(95, 95, 100, 100), PRect(0, 0, 200, 200))
    assert metrics.box_in == pytest.approx(1.0)
    assert metrics.zone_cov == pytest.approx(25 / 40000)
    assert is_inside(metrics)
    assert not is_outside(metrics)


def test_disjoint_box_is_outside() -> None:
    metrics = overlap_metrics(PRect(200, 200, 300, 300), PRect(0, 0, 100, 100))
    assert metrics.box_in == 0.0
    assert metrics.zone_cov == 0.0
    assert not is_inside(metrics)
    assert is_outside(metrics)


def test_hysteresis_boundaries() -> None:
    assert is_inside(OverlapMetrics(0.10, 0.25, 1, 1, 1))
    assert is_inside(OverlapMetrics(0.10, 0.0, 1, 1, 1))
    assert is_inside(OverlapMetrics(0.0, 0.25, 1, 1, 1))
    assert is_outside(OverlapMetrics(0.02, 0.02, 0, 1, 1))
    assert not is_outside(OverlapMetrics(0.0200001, 0.02, 0, 1, 1))

    hovering = OverlapMetrics(0.05, 0.10, 5, 100, 100)
    assert not is_inside(hovering)
    assert not is_outside(hovering)


def test_centres() -> None:
    zone = PRect(40, 40, 60, 60)
    assert box_center_inside(PRect(0, 0, 100, 100), zone)
    assert not box_center_inside(PRect(0, 0, 20, 20), zone)
    assert bottom_center_inside(PRect(0, 90, 100, 100), PRect(0, 95, 200, 120))
    assert not bottom_center_inside(PRect(0, 0, 100, 90), PRect(0, 95, 200, 120))


def test_translate() -> None:
    assert translate(PRect(1, 2, 3, 4), 10, 20) == PRect(11, 22, 13, 24)


@pytest.mark.parametrize(
    ("zone", "frame_w", "frame_h", "pad_pct", "expected"),
    [
        (PRect(100, 100, 300, 300), 640, 480, 0.15, PRect(70, 70, 330, 330)),
        (PRect(0, 100, 200, 300), 640, 480, 0.15, PRect(0, 70, 230, 330)),
        (PRect(440, 100, 640, 300), 640, 480, 0.15, PRect(410, 70, 640, 330)),
        (PRect(100, 0, 300, 200), 640, 480, 0.15, PRect(70, 0, 330, 230)),
        (PRect(100, 280, 300, 480), 640, 480, 0.15, PRect(70, 250, 330, 480)),
        (PRect(0, 0, 641, 481), 641, 481, 0.0, PRect(0, 0, 640, 480)),
        (PRect(60, 40, 101, 99), 101, 99, 0.0, PRect(59, 39, 101, 99)),
        (PRect(0, 0, 100, 100), 100, 100, 0.0, PRect(0, 0, 100, 100)),
    ],
)
def test_padded_crop_edges(
    zone: PRect, frame_w: int, frame_h: int, pad_pct: float, expected: PRect
) -> None:
    crop = padded_crop(zone, frame_w, frame_h, pad_pct=pad_pct)
    assert crop == expected
    assert crop.w % 2 == 0
    assert crop.h % 2 == 0
    assert crop.x0 >= 0 and crop.y0 >= 0
    assert crop.x1 <= frame_w and crop.y1 <= frame_h


@pytest.mark.parametrize(
    ("zone", "frame_w", "frame_h"),
    [
        (PRect(100, 100, 300, 300), 640, 480),
        (PRect(0, 100, 200, 300), 640, 480),
        (PRect(440, 100, 640, 300), 640, 480),
        (PRect(100, 0, 300, 200), 640, 480),
        (PRect(100, 280, 300, 480), 640, 480),
        (PRect(37, 41, 313, 477), 640, 480),
    ],
)
def test_padded_crop_contains_zone(zone: PRect, frame_w: int, frame_h: int) -> None:
    crop = padded_crop(zone, frame_w, frame_h, 0.15)
    assert crop.x0 <= zone.x0
    assert crop.y0 <= zone.y0
    assert crop.x1 >= zone.x1
    assert crop.y1 >= zone.y1


def test_padded_crop_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        padded_crop(PRect(0, 0, 10, 10), 0, 100, 0.1)
    with pytest.raises(ValueError):
        padded_crop(PRect(0, 0, 10, 10), 100, 100, -0.1)
    with pytest.raises(ValueError):
        padded_crop(PRect(0, 0, 0, 10), 100, 100, 0.1)


def test_padded_crop_fully_outside_frame_returns_empty() -> None:
    assert padded_crop(PRect(200, 200, 300, 300), 100, 100, 0.1) == PRect(100, 100, 100, 100)


def test_snap_even() -> None:
    assert snap_even(PRect(0, 0, 101, 51)) == PRect(0, 0, 102, 52)
    assert snap_even(PRect(50, 50, 101, 81), 101, 81) == PRect(49, 49, 101, 81)
    assert snap_even(PRect(0, 0, 100, 50)) == PRect(0, 0, 100, 50)


def test_clamp_to_frame() -> None:
    assert clamp_to_frame(PRect(-10, -10, 20, 20), 100, 100) == PRect(0, 0, 20, 20)
    assert clamp_to_frame(PRect(90, 90, 120, 120), 100, 100) == PRect(90, 90, 100, 100)
    assert clamp_to_frame(PRect(200, 200, 300, 300), 100, 100) == PRect(100, 100, 100, 100)


@pytest.mark.parametrize(
    ("side", "expected"),
    [
        (0, 320),
        (100, 320),
        (200, 320),
        (300, 320),
        (321, 352),
        (640, 640),
        (641, 672),
        (960, 960),
        (2000, 960),
    ],
)
def test_choose_imgsz(side: int, expected: int) -> None:
    assert choose_imgsz(PRect(0, 0, side, 10)) == expected


def test_choose_imgsz_uses_longest_side_and_custom_bounds() -> None:
    assert choose_imgsz(PRect(0, 0, 100, 700)) == 704
    assert choose_imgsz(PRect(0, 0, 100, 700), imgsz_min=64, imgsz_max=512) == 512
    assert choose_imgsz(PRect(0, 0, 10, 10), imgsz_min=320, imgsz_max=960) == 320


def test_choose_imgsz_rejects_invalid_bounds() -> None:
    with pytest.raises(ValueError):
        choose_imgsz(PRect(0, 0, 100, 100), 0, 960)
    with pytest.raises(ValueError):
        choose_imgsz(PRect(0, 0, 100, 100), 960, 320)


def test_ceil_to_multiple() -> None:
    assert ceil_to_multiple(0, 32) == 0
    assert ceil_to_multiple(1, 32) == 32
    assert ceil_to_multiple(32, 32) == 32
    assert ceil_to_multiple(33, 32) == 64
    with pytest.raises(ValueError):
        ceil_to_multiple(10, 0)
    with pytest.raises(ValueError):
        ceil_to_multiple(math.inf, 32)


def test_normalised_to_pixels_known_values() -> None:
    assert normalised_to_pixels(NRect(0.25, 0.5, 0.5, 0.25), 800, 600) == PRect(200, 300, 600, 450)


def test_pixels_to_normalised_known_values() -> None:
    normalised = pixels_to_normalised(PRect(200, 300, 600, 450), 800, 600)
    assert normalised.x == pytest.approx(0.25)
    assert normalised.y == pytest.approx(0.5)
    assert normalised.w == pytest.approx(0.5)
    assert normalised.h == pytest.approx(0.25)


@pytest.mark.parametrize(("frame_w", "frame_h"), [(1280, 720), (1920, 1080), (3840, 2160)])
@settings(max_examples=60, deadline=None)
@given(
    w=st.floats(min_value=0.05, max_value=1.0),
    h=st.floats(min_value=0.05, max_value=1.0),
    x_factor=st.floats(min_value=0.0, max_value=1.0),
    y_factor=st.floats(min_value=0.0, max_value=1.0),
)
def test_normalised_pixel_round_trip(
    frame_w: int,
    frame_h: int,
    w: float,
    h: float,
    x_factor: float,
    y_factor: float,
) -> None:
    original = NRect(
        x=x_factor * (1.0 - w),
        y=y_factor * (1.0 - h),
        w=w,
        h=h,
    )
    pixels = normalised_to_pixels(original, frame_w, frame_h)
    round_trip = pixels_to_normalised(pixels, frame_w, frame_h)

    assert pixels.x0 >= 0 and pixels.y0 >= 0
    assert pixels.x1 <= frame_w and pixels.y1 <= frame_h
    assert abs(round_trip.x - original.x) <= 2.0 / frame_w + 1e-12
    assert abs(round_trip.y - original.y) <= 2.0 / frame_h + 1e-12
    assert abs(round_trip.w - original.w) <= 2.0 / frame_w + 1e-12
    assert abs(round_trip.h - original.h) <= 2.0 / frame_h + 1e-12


def test_normalised_pixel_invalid_frame() -> None:
    with pytest.raises(ValueError):
        normalised_to_pixels(NRect(0, 0, 1, 1), 0, 100)
    with pytest.raises(ValueError):
        pixels_to_normalised(PRect(0, 0, 1, 1), 100, -1)
