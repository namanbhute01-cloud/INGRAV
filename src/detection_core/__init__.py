"""Module 01 — Universal Detection Core.

A self-contained video → ROI crop → detection pipeline with interchangeable
Mirage and YOLO backends, shared metrics and a benchmark harness.  The module
depends only on the pure value objects in ``industrial_vision.core``; it does
not import the web app, SQLite store or event pipeline.
"""

from __future__ import annotations

from detection_core.pipeline import DetectionPipeline, PipelineConfig
from detection_core.roi import (
    ROIConfig,
    crop_frame,
    map_box_to_frame,
    map_detections_to_frame,
    roi_from_pixels,
)
from detection_core.types import (
    CropResult,
    Detection,
    DetectionResult,
    FrameImage,
    FramePacket,
)

__version__ = "0.1.0"

__all__ = [
    "CropResult",
    "Detection",
    "DetectionPipeline",
    "DetectionResult",
    "FrameImage",
    "FramePacket",
    "PipelineConfig",
    "ROIConfig",
    "__version__",
    "crop_frame",
    "map_box_to_frame",
    "map_detections_to_frame",
    "roi_from_pixels",
]
