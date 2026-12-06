"""Compatibility shim for pure geometry.

The implementation moved to :mod:`ingrav_contracts.geometry` in Phase 0.  This
module re-exports the public names so existing application, Module 01 and test
imports keep working unchanged.
"""

from __future__ import annotations

from ingrav_contracts.geometry import (
    bottom_center_inside,
    box_center_inside,
    ceil_to_multiple,
    choose_imgsz,
    clamp_box,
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

__all__ = [
    "bottom_center_inside",
    "box_center_inside",
    "ceil_to_multiple",
    "choose_imgsz",
    "clamp_box",
    "clamp_to_frame",
    "intersection",
    "intersection_area",
    "iou",
    "is_inside",
    "is_outside",
    "normalised_to_pixels",
    "overlap_metrics",
    "padded_crop",
    "pixels_to_normalised",
    "snap_even",
    "translate",
]
