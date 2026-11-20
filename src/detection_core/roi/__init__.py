"""ROI configuration, cropping and interactive editing for Module 01."""

from __future__ import annotations

from detection_core.roi.config import load_roi, save_roi
from detection_core.roi.cropper import (
    crop_frame,
    map_box_to_frame,
    map_detection_to_frame,
    map_detections_to_frame,
    roi_from_pixels,
)
from detection_core.roi.editor import drag_rect, interactive_edit
from detection_core.types import ROIConfig

__all__ = [
    "ROIConfig",
    "crop_frame",
    "drag_rect",
    "interactive_edit",
    "load_roi",
    "map_box_to_frame",
    "map_detection_to_frame",
    "map_detections_to_frame",
    "roi_from_pixels",
    "save_roi",
]
