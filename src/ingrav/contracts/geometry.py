"""Pure geometry for ROI triggering, padded crops and model input sizing.

Coordinates are axis-aligned rectangles.  ``NRect`` values are normalised to
the frame (0-1); ``PRect`` values are integer pixels in the current frame.
Nothing in this module performs I/O or reads a clock.
"""

from __future__ import annotations

import math

from .types import Box, NRect, OverlapMetrics, PRect


def _require_frame(frame_w: int, frame_h: int) -> None:
    if frame_w <= 0 or frame_h <= 0:
        raise ValueError("frame dimensions must be > 0")


def _round_half_up(value: float) -> int:
    # Frame coordinates are non-negative, so floor(v + 0.5) is unambiguous.
    return math.floor(value + 0.5)


def normalised_to_pixels(rect: NRect, frame_w: int, frame_h: int) -> PRect:
    """Convert a normalised rectangle to integer pixels in a frame.

    Values are rounded to the nearest pixel and clamped to the frame.
    """
    _require_frame(frame_w, frame_h)
    pixel = PRect(
        _round_half_up(rect.x * frame_w),
        _round_half_up(rect.y * frame_h),
        _round_half_up(rect.x1 * frame_w),
        _round_half_up(rect.y1 * frame_h),
    )
    return clamp_to_frame(pixel, frame_w, frame_h)


def pixels_to_normalised(rect: PRect, frame_w: int, frame_h: int) -> NRect:
    """Convert a pixel rectangle to normalised coordinates of a frame."""
    _require_frame(frame_w, frame_h)
    clamped = clamp_to_frame(rect, frame_w, frame_h)
    return NRect(
        clamped.x0 / frame_w,
        clamped.y0 / frame_h,
        clamped.w / frame_w,
        clamped.h / frame_h,
    )


def clamp_to_frame(rect: PRect, frame_w: int, frame_h: int) -> PRect:
    """Clamp a pixel rectangle to ``[0, frame_w] x [0, frame_h]``."""
    _require_frame(frame_w, frame_h)
    x0 = min(max(rect.x0, 0), frame_w)
    y0 = min(max(rect.y0, 0), frame_h)
    x1 = min(max(rect.x1, 0), frame_w)
    y1 = min(max(rect.y1, 0), frame_h)
    return PRect(x0, y0, x1, y1)


def clamp_box(rect: Box, frame_w: int, frame_h: int) -> Box:
    """Clamp a floating-point box to ``[0, frame_w] x [0, frame_h]``."""
    _require_frame(frame_w, frame_h)
    return Box(
        min(max(rect.x0, 0.0), float(frame_w)),
        min(max(rect.y0, 0.0), float(frame_h)),
        min(max(rect.x1, 0.0), float(frame_w)),
        min(max(rect.y1, 0.0), float(frame_h)),
    )


def snap_even(rect: PRect, frame_w: int | None = None, frame_h: int | None = None) -> PRect:
    """Make width and height even while containing the original rectangle.

    When a frame size is supplied the result is clamped after snapping.  At a
    frame edge the rectangle is shifted inwards; if the whole frame has an odd
    dimension, the far edge is reduced by one pixel instead.
    """
    x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1

    if (x1 - x0) % 2:
        if frame_w is None or x1 < frame_w:
            x1 += 1
        elif x0 > 0:
            x0 -= 1
        else:
            x1 -= 1

    if (y1 - y0) % 2:
        if frame_h is None or y1 < frame_h:
            y1 += 1
        elif y0 > 0:
            y0 -= 1
        else:
            y1 -= 1

    snapped = PRect(x0, y0, x1, y1)
    if frame_w is not None and frame_h is not None:
        return clamp_to_frame(snapped, frame_w, frame_h)
    return snapped


def padded_crop(zone: PRect, frame_w: int, frame_h: int, pad_pct: float) -> PRect:
    """Return the inference crop: the zone plus padding, clamped and even-sized."""
    _require_frame(frame_w, frame_h)
    if not math.isfinite(pad_pct) or pad_pct < 0:
        raise ValueError("pad_pct must be finite and >= 0")
    if zone.w <= 0 or zone.h <= 0:
        raise ValueError("zone must have positive area")

    pad_x = pad_pct * zone.w
    pad_y = pad_pct * zone.h
    expanded = PRect(
        math.floor(zone.x0 - pad_x),
        math.floor(zone.y0 - pad_y),
        math.ceil(zone.x1 + pad_x),
        math.ceil(zone.y1 + pad_y),
    )
    clamped = clamp_to_frame(expanded, frame_w, frame_h)
    if clamped.w == 0 or clamped.h == 0:
        return clamped
    return snap_even(clamped, frame_w, frame_h)


def ceil_to_multiple(value: float, multiple: int = 32) -> int:
    """Round ``value`` up to the next integer multiple of ``multiple``."""
    if multiple <= 0:
        raise ValueError("multiple must be > 0")
    if not math.isfinite(value):
        raise ValueError("value must be finite")
    return int(math.ceil(value / multiple) * multiple)


def choose_imgsz(crop: PRect, imgsz_min: int = 320, imgsz_max: int = 960) -> int:
    """Choose a model input size that preserves the crop's native pixel scale."""
    if imgsz_min <= 0 or imgsz_max < imgsz_min:
        raise ValueError("invalid imgsz bounds")
    side = max(crop.w, crop.h)
    return int(min(max(ceil_to_multiple(side, 32), imgsz_min), imgsz_max))


def intersection(a: PRect, b: PRect) -> PRect | None:
    """Return the positive-area intersection, or ``None`` when they only touch."""
    x0 = max(a.x0, b.x0)
    y0 = max(a.y0, b.y0)
    x1 = min(a.x1, b.x1)
    y1 = min(a.y1, b.y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return PRect(x0, y0, x1, y1)


def intersection_area(a: PRect, b: PRect) -> int:
    """Area of the intersection; zero when disjoint or touching."""
    overlap = intersection(a, b)
    return overlap.area if overlap is not None else 0


def iou(a: PRect, b: PRect) -> float:
    """Intersection over union, in ``[0, 1]``."""
    inter = intersection_area(a, b)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def overlap_metrics(box: PRect, zone: PRect) -> OverlapMetrics:
    """Compute both overlap fractions used by the trigger."""
    inter = intersection_area(box, zone)
    box_area = box.area
    zone_area = zone.area
    box_in = min(max(inter / box_area, 0.0), 1.0) if box_area > 0 else 0.0
    zone_cov = min(max(inter / zone_area, 0.0), 1.0) if zone_area > 0 else 0.0
    return OverlapMetrics(
        box_in=box_in,
        zone_cov=zone_cov,
        inter_area=inter,
        box_area=box_area,
        zone_area=zone_area,
    )


def is_inside(
    metrics: OverlapMetrics,
    enter_box_overlap: float = 0.10,
    enter_zone_cover: float = 0.25,
) -> bool:
    """Enter condition: either overlap fraction reaches its enter threshold."""
    return metrics.box_in >= enter_box_overlap or metrics.zone_cov >= enter_zone_cover


def is_outside(
    metrics: OverlapMetrics,
    exit_box_overlap: float = 0.02,
    exit_zone_cover: float = 0.02,
) -> bool:
    """Exit condition: both overlap fractions are at or below exit thresholds."""
    return metrics.box_in <= exit_box_overlap and metrics.zone_cov <= exit_zone_cover


def box_center_inside(box: PRect, zone: PRect) -> bool:
    """True when the box centre lies inside the zone (inclusive edges)."""
    cx, cy = box.center
    return zone.x0 <= cx <= zone.x1 and zone.y0 <= cy <= zone.y1


def bottom_center_inside(box: PRect, zone: PRect) -> bool:
    """True when the box's bottom-centre lies inside the zone (inclusive edges)."""
    cx = (box.x0 + box.x1) / 2.0
    cy = float(box.y1)
    return zone.x0 <= cx <= zone.x1 and zone.y0 <= cy <= zone.y1


def translate(rect: PRect, dx: int, dy: int) -> PRect:
    """Translate a pixel rectangle (used to map crop boxes to full-frame boxes)."""
    return PRect(rect.x0 + dx, rect.y0 + dy, rect.x1 + dx, rect.y1 + dy)
