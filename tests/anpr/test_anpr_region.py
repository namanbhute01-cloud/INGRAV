"""A-11: search-region maths, ROI clamp, imgsz and pixel back-mapping."""

from __future__ import annotations

import numpy as np
import pytest

from anpr_core.search.region import (
    SearchPolicy,
    SearchRegion,
    clip_region_box,
    frame_box_to_region,
    region_box_to_frame,
    search_region,
    vehicle_search_box,
)
from ingrav_contracts.geometry import ceil_to_multiple
from ingrav_contracts.types import PRect

FRAME_W = 1280
FRAME_H = 720
FULL_ROI = PRect(0, 0, FRAME_W, FRAME_H)


def _region(
    box: PRect,
    roi: PRect = FULL_ROI,
    *,
    policy: SearchPolicy | None = None,
) -> SearchRegion | None:
    return search_region(
        box,
        roi,
        frame_w=FRAME_W,
        frame_h=FRAME_H,
        policy=policy,
    )


def test_region_is_clamped_at_all_four_frame_edges() -> None:
    left = _region(PRect(0, 200, 120, 400))
    right = _region(PRect(1160, 200, 1280, 400))
    top = _region(PRect(400, 0, 700, 120))
    bottom = _region(PRect(400, 600, 700, 720))
    for region in (left, right, top, bottom):
        assert region is not None
        assert region.rect.x0 >= 0
        assert region.rect.y0 >= 0
        assert region.rect.x1 <= FRAME_W
        assert region.rect.y1 <= FRAME_H
    assert left is not None and left.rect.x0 == 0
    assert right is not None and right.rect.x1 == FRAME_W
    assert top is not None and top.rect.y0 == 0
    assert bottom is not None and bottom.rect.y1 == FRAME_H


def test_region_is_intersected_with_padded_roi() -> None:
    roi = PRect(300, 100, 700, 500)
    region = _region(PRect(200, 200, 500, 400), roi)
    assert region is not None
    assert roi.x0 <= region.rect.x0
    assert roi.y0 <= region.rect.y0
    assert region.rect.x1 <= roi.x1
    assert region.rect.y1 <= roi.y1

    outside = _region(PRect(800, 100, 1000, 300), roi)
    assert outside is None


def test_imgsz_follows_region_size_with_clamps() -> None:
    small = _region(PRect(10, 10, 50, 40))
    assert small is not None
    assert small.imgsz == 320

    medium = _region(PRect(100, 100, 540, 500))
    assert medium is not None
    expected = min(
        max(ceil_to_multiple(max(medium.rect.w, medium.rect.h), 32), 320),
        640,
    )
    assert medium.imgsz == expected

    large = _region(PRect(0, 0, 1280, 720))
    assert large is not None
    assert large.imgsz == 640


def test_vertical_band_restricts_search_to_lower_vehicle() -> None:
    policy = SearchPolicy(vehicle_pad_pct=0.0, vertical_band=(0.5, 1.0))
    region = _region(PRect(400, 100, 600, 300), policy=policy)
    assert region is not None
    assert region.rect.y0 == 200
    assert region.rect.y1 == 300


def test_region_crop_is_native_and_back_mapping_round_trips() -> None:
    vehicle = PRect(400, 300, 900, 700)
    region = _region(vehicle)
    assert region is not None
    frame_image = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    crop = region.crop(frame_image)
    assert crop.shape == (region.rect.h, region.rect.w, 3)

    local = PRect(10, 20, 110, 60)
    full = region_box_to_frame(local, region)
    assert full.x0 == region.rect.x0 + 10
    assert full.y0 == region.rect.y0 + 20
    assert frame_box_to_region(full, region) == local

    # A detection that leaves the region is clipped, not trusted.
    clipped = clip_region_box(
        PRect(-50, -50, 100, 100),
        region,
        frame_w=FRAME_W,
        frame_h=FRAME_H,
    )
    assert clipped == PRect(
        region.rect.x0, region.rect.y0, region.rect.x0 + 100, region.rect.y0 + 100
    )
    assert (
        clip_region_box(
            PRect(-500, -500, -10, -10),
            region,
            frame_w=FRAME_W,
            frame_h=FRAME_H,
        )
        is None
    )


def test_vehicle_search_box_validation() -> None:
    with pytest.raises(ValueError, match="positive area"):
        vehicle_search_box(
            PRect(10, 10, 10, 20),
            policy=SearchPolicy(),
            frame_w=FRAME_W,
            frame_h=FRAME_H,
        )
    with pytest.raises(ValueError, match="overlap the frame"):
        vehicle_search_box(
            PRect(-500, -500, -400, -400),
            policy=SearchPolicy(),
            frame_w=FRAME_W,
            frame_h=FRAME_H,
        )
    with pytest.raises(ValueError, match="frame dimensions"):
        vehicle_search_box(
            PRect(0, 0, 10, 10),
            policy=SearchPolicy(),
            frame_w=0,
            frame_h=10,
        )


def test_policy_and_region_invariants() -> None:
    with pytest.raises(ValueError, match="vehicle_pad_pct"):
        SearchPolicy(vehicle_pad_pct=0.6)
    with pytest.raises(ValueError, match="vertical_band"):
        SearchPolicy(vertical_band=(0.8, 0.2))
    with pytest.raises(ValueError, match="imgsz_min"):
        SearchPolicy(imgsz_min=16)
    with pytest.raises(ValueError, match="imgsz_min"):
        SearchPolicy(imgsz_min=640, imgsz_max=320)

    with pytest.raises(ValueError, match="positive area"):
        SearchRegion(rect=PRect(0, 0, 0, 10), imgsz=320)
    with pytest.raises(ValueError, match="imgsz"):
        SearchRegion(rect=PRect(0, 0, 10, 10), imgsz=16)

    region = SearchRegion(rect=PRect(0, 0, 100, 100), imgsz=320)
    with pytest.raises(ValueError, match="outside the frame"):
        region.crop(np.zeros((50, 50, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="positive area"):
        region_box_to_frame(PRect(0, 0, 0, 10), region)
    with pytest.raises(ValueError, match="positive area"):
        frame_box_to_region(PRect(0, 0, 0, 10), region)
    with pytest.raises(ValueError, match="padded ROI"):
        search_region(
            PRect(0, 0, 10, 10),
            PRect(0, 0, 0, 10),
            frame_w=100,
            frame_h=100,
        )
