"""ROI cropping and model-box mapping.

The detector only ever sees the padded crop.  Backends return boxes in crop
pixels; this module is the single place that translates them back to the
full-frame coordinate system used by the renderer and later event layers.
"""

from __future__ import annotations

from ingrav.contracts.geometry import clamp_to_frame
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.types import (
    CropResult,
    Detection,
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


def map_box_to_frame(box: PRect, crop: CropResult) -> PRect:
    """Translate a box in crop pixels to full-frame pixels and clamp it."""
    return clamp_to_frame(
        PRect(
            box.x0 + crop.box.x0,
            box.y0 + crop.box.y0,
            box.x1 + crop.box.x0,
            box.y1 + crop.box.y0,
        ),
        crop.frame_w,
        crop.frame_h,
    )


def map_detection_to_frame(detection: Detection, crop: CropResult) -> Detection:
    """Translate one crop-local detection to full-frame coordinates."""
    box = map_box_to_frame(detection.box, crop)
    if box.w <= 0 or box.h <= 0:
        raise ValueError(f"detection {detection.class_name!r} falls outside the frame")
    return Detection(
        box=box,
        conf=detection.conf,
        class_name=detection.class_name,
        class_id=detection.class_id,
        raw_name=detection.raw_name,
        mask=detection.mask,
        raw=detection.raw,
    )


def map_detections_to_frame(
    detections: list[Detection] | tuple[Detection, ...], crop: CropResult
) -> tuple[Detection, ...]:
    """Translate and filter a batch of crop-local detections."""
    mapped: list[Detection] = []
    for detection in detections:
        try:
            mapped.append(map_detection_to_frame(detection, crop))
        except ValueError:
            continue
    return tuple(mapped)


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
