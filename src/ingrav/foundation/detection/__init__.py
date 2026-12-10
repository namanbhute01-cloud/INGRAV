"""Module 01 — Universal Detection Core.

A self-contained video → ROI crop → detection pipeline with interchangeable
Mirage and YOLO backends, shared metrics and a benchmark harness.  The module
depends only on the pure value objects in ``ingrav.contracts``; it does
not import the web app, SQLite store or event pipeline.
"""

from __future__ import annotations

from ingrav.foundation.detection.engine import DetectionPipeline, PipelineConfig
from ingrav.foundation.detection.gate import FrameGate, GateDecision, GatePolicy
from ingrav.foundation.detection.regions import (
    ROIConfig,
    crop_frame,
    map_box_to_frame,
    map_detections_to_frame,
    roi_from_pixels,
)
from ingrav.foundation.detection.service import (
    DetectionService,
    DetectionServiceBusy,
    DetectionServiceError,
)
from ingrav.foundation.detection.types import (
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
    "DetectionService",
    "DetectionServiceBusy",
    "DetectionServiceError",
    "FrameGate",
    "FrameImage",
    "FramePacket",
    "GateDecision",
    "GatePolicy",
    "PipelineConfig",
    "ROIConfig",
    "__version__",
    "crop_frame",
    "map_box_to_frame",
    "map_detections_to_frame",
    "roi_from_pixels",
]
