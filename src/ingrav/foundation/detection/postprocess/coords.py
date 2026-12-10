"""Coordinate translation from crop pixels to full-frame pixels."""

from __future__ import annotations

from ingrav.contracts.geometry import clamp_to_frame
from ingrav.contracts.types import PRect
from ingrav.foundation.detection.types import CropResult, Detection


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


__all__ = ["map_box_to_frame", "map_detection_to_frame", "map_detections_to_frame"]
