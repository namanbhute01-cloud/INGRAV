"""ROI cropping for the detection preprocess stage.

The detector only ever sees the padded crop.  Backends return boxes in crop
pixels; :mod:`ingrav.foundation.detection.postprocess.coords` translates them
back to full-frame coordinates.
"""

from __future__ import annotations

from ingrav.contracts.geometry import clamp_to_frame
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.types import (
    CropResult,
    FrameImage,
    ROIConfig,
    ensure_bgr,
)


def crop_frame(frame: FrameImage, roi: ROIConfig) -> CropResult:
    """Cut the padded ROI crop from a BGR frame.

    The returned image is a copy, so callers can annotate or resize it without
    mutating the source frame.
    """
    ensure_bgr(frame)
    height, width = frame.shape[:2]
    box = roi.padded_box(width, height)
    if box.w <= 0 or box.h <= 0:
        raise ValueError("ROI crop has zero area; check the ROI and padding")
    image = frame[box.y0 : box.y1, box.x0 : box.x1].copy()
    return CropResult(image=image, box=box, frame_w=width, frame_h=height)


def roi_from_pixels(box: PRect, frame_w: int, frame_h: int) -> ROIConfig:
    """Build a normalised ROI from a full-frame pixel rectangle."""
    if frame_w <= 0 or frame_h <= 0:
        raise ValueError("frame dimensions must be > 0")
    clamped = clamp_to_frame(box, frame_w, frame_h)
    if clamped.w <= 0 or clamped.h <= 0:
        raise ValueError("pixel ROI has zero area")
    return ROIConfig(
        x=clamped.x0 / frame_w,
        y=clamped.y0 / frame_h,
        w=clamped.w / frame_w,
        h=clamped.h / frame_h,
        pad_pct=0.0,
    )


__all__ = ["crop_frame", "roi_from_pixels"]
