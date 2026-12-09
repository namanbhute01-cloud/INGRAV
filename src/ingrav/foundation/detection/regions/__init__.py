"""ROI configuration, cropping and interactive editing for Module 01."""

from __future__ import annotations

from ingrav.foundation.detection.regions.config import load_roi, save_roi
from ingrav.foundation.detection.regions.cropper import (
    crop_frame,
    map_box_to_frame,
    map_detection_to_frame,
    map_detections_to_frame,
    roi_from_pixels,
)
from ingrav.foundation.detection.regions.editor import drag_rect, interactive_edit
from ingrav.foundation.detection.types import ROIConfig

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
