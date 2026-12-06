"""Search-region maths: the only pixels the plate detector may ever see.

A region is the vehicle box expanded by a small padding, optionally restricted
to a vertical band, then intersected with the operator's padded ROI crop and
the frame.  The region is always taken from the native full-resolution frame;
it is never an upscaled low-resolution crop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ingrav_contracts.geometry import (
    choose_imgsz,
    clamp_to_frame,
    intersection,
    translate,
)
from ingrav_contracts.types import PRect

_GRID = 32


@dataclass(frozen=True, slots=True)
class SearchPolicy:
    """Vehicle padding, optional vertical prior and detector image size."""

    vehicle_pad_pct: float = 0.05
    vertical_band: tuple[float, float] | None = None
    imgsz_min: int = 320
    imgsz_max: int = 640

    def __post_init__(self) -> None:
        if not 0.0 <= self.vehicle_pad_pct <= 0.5:
            raise ValueError("vehicle_pad_pct must be in [0, 0.5]")
        if self.vertical_band is not None:
            low, high = self.vertical_band
            if not 0.0 <= low < high <= 1.0:
                raise ValueError("vertical_band must satisfy 0 <= low < high <= 1")
        if self.imgsz_min < _GRID or self.imgsz_max < self.imgsz_min:
            raise ValueError(f"imgsz_min/max must satisfy {_GRID} <= min <= max")


@dataclass(frozen=True, slots=True)
class SearchRegion:
    """A full-frame rectangle plus the detector size chosen for it."""

    rect: PRect
    imgsz: int

    def __post_init__(self) -> None:
        if self.rect.w <= 0 or self.rect.h <= 0:
            raise ValueError("search region must have positive area")
        if self.imgsz < _GRID:
            raise ValueError(f"imgsz must be >= {_GRID}")

    def crop(self, frame_bgr: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Return the native-resolution region view from a full frame."""
        height, width = frame_bgr.shape[:2]
        rect = self.rect
        if rect.x0 < 0 or rect.y0 < 0 or rect.x1 > width or rect.y1 > height:
            raise ValueError("search region lies outside the frame")
        return frame_bgr[rect.y0 : rect.y1, rect.x0 : rect.x1]


def _require_frame(frame_w: int, frame_h: int) -> None:
    if frame_w <= 0 or frame_h <= 0:
        raise ValueError("frame dimensions must be > 0")


def _expand_box(box: PRect, pad_pct: float) -> PRect:
    pad_x = pad_pct * box.w
    pad_y = pad_pct * box.h
    return PRect(
        round(box.x0 - pad_x),
        round(box.y0 - pad_y),
        round(box.x1 + pad_x),
        round(box.y1 + pad_y),
    )


def _apply_vertical_band(box: PRect, band: tuple[float, float] | None) -> PRect:
    if band is None:
        return box
    low, high = band
    return PRect(
        box.x0,
        round(box.y0 + low * box.h),
        box.x1,
        round(box.y0 + high * box.h),
    )


def vehicle_search_box(
    vehicle_box: PRect,
    *,
    policy: SearchPolicy,
    frame_w: int,
    frame_h: int,
) -> PRect:
    """Vehicle box + padding + optional vertical prior, clamped to the frame."""
    _require_frame(frame_w, frame_h)
    if vehicle_box.w <= 0 or vehicle_box.h <= 0:
        raise ValueError("vehicle box must have positive area")
    expanded = _expand_box(vehicle_box, policy.vehicle_pad_pct)
    banded = _apply_vertical_band(expanded, policy.vertical_band)
    clamped = clamp_to_frame(banded, frame_w, frame_h)
    if clamped.w <= 0 or clamped.h <= 0:
        raise ValueError("vehicle box does not overlap the frame")
    return clamped


def search_region(
    vehicle_box: PRect,
    padded_roi: PRect,
    *,
    frame_w: int,
    frame_h: int,
    policy: SearchPolicy | None = None,
) -> SearchRegion | None:
    """Return the detector input region, or ``None`` when it is empty.

    The result is guaranteed to lie inside both the padded ROI and the frame,
    so inference can never run outside the operator's box.
    """
    active_policy = policy or SearchPolicy()
    _require_frame(frame_w, frame_h)
    if padded_roi.w <= 0 or padded_roi.h <= 0:
        raise ValueError("padded ROI must have positive area")

    candidate = vehicle_search_box(
        vehicle_box,
        policy=active_policy,
        frame_w=frame_w,
        frame_h=frame_h,
    )
    overlap = intersection(candidate, padded_roi)
    if overlap is None or overlap.w <= 0 or overlap.h <= 0:
        return None
    rect = clamp_to_frame(overlap, frame_w, frame_h)
    if rect.w <= 0 or rect.h <= 0:
        return None
    return SearchRegion(
        rect=rect,
        imgsz=choose_imgsz(rect, active_policy.imgsz_min, active_policy.imgsz_max),
    )


def region_box_to_frame(box: PRect, region: SearchRegion) -> PRect:
    """Map a detector box in region pixels to full-frame pixels."""
    if box.w <= 0 or box.h <= 0:
        raise ValueError("region box must have positive area")
    return translate(box, region.rect.x0, region.rect.y0)


def frame_box_to_region(box: PRect, region: SearchRegion) -> PRect:
    """Map a full-frame box into region pixel coordinates."""
    if box.w <= 0 or box.h <= 0:
        raise ValueError("frame box must have positive area")
    return translate(box, -region.rect.x0, -region.rect.y0)


def clip_region_box(
    box: PRect,
    region: SearchRegion,
    *,
    frame_w: int,
    frame_h: int,
) -> PRect | None:
    """Clamp a raw detector box to the region and return full-frame pixels.

    Detector outputs are not trusted: boxes that fall completely outside the
    region, or that collapse after clipping, are dropped.
    """
    region_rect = PRect(0, 0, region.rect.w, region.rect.h)
    clipped = intersection(box, region_rect)
    if clipped is None or clipped.w <= 0 or clipped.h <= 0:
        return None
    return clamp_to_frame(
        region_box_to_frame(clipped, region),
        frame_w,
        frame_h,
    )
