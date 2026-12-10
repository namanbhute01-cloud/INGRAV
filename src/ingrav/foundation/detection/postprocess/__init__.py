"""Detection postprocess stage: class mapping, filters and coordinates."""

from __future__ import annotations

from ingrav.foundation.detection.postprocess.classmap import CLASS_ALIASES, canonical_class
from ingrav.foundation.detection.postprocess.coords import (
    map_box_to_frame,
    map_detection_to_frame,
    map_detections_to_frame,
)
from ingrav.foundation.detection.postprocess.filters import filter_detections

__all__ = [
    "CLASS_ALIASES",
    "canonical_class",
    "filter_detections",
    "map_box_to_frame",
    "map_detection_to_frame",
    "map_detections_to_frame",
]
