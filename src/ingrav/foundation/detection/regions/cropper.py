"""Deprecated import path for ROI cropping and coordinate mapping.

Use :mod:`ingrav.foundation.detection.preprocess.region` and
:mod:`ingrav.foundation.detection.postprocess.coords` instead.
"""

from __future__ import annotations

import warnings

from ingrav.foundation.detection.postprocess.coords import (
    map_box_to_frame,
    map_detection_to_frame,
    map_detections_to_frame,
)
from ingrav.foundation.detection.preprocess.region import crop_frame, roi_from_pixels

warnings.warn(
    "ingrav.foundation.detection.regions.cropper moved to "
    "preprocess.region/postprocess.coords; import from the new modules",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "crop_frame",
    "map_box_to_frame",
    "map_detection_to_frame",
    "map_detections_to_frame",
    "roi_from_pixels",
]
