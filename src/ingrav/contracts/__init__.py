"""INGRAV shared contracts.

Pure value objects, geometry, clocks and interfaces shared by every module and
by the application.  This package imports **only** the standard library and
NumPy; it must never import an application package or a module package.
"""

from __future__ import annotations

from .clock import Clock, VideoClock, WallClock
from .detection import DetectionFrame, ModelInfo, RawDetection, RegionSpec
from .frames import FrameImage, FramePacket, MaskImage
from .geometry import (
    bottom_center_inside,
    box_center_inside,
    ceil_to_multiple,
    choose_imgsz,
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
from .records import EvidenceFile, EvidenceStatus, LogEntry, Record
from .status import VerificationStatus, glyph, is_verified
from .types import (
    Box,
    CloseReason,
    Detection,
    Event,
    EventStatus,
    FrameRef,
    NRect,
    OcrResult,
    OverlapMetrics,
    PlateDetection,
    PlateObservation,
    PlateQuality,
    PlateReading,
    PlateRecord,
    PlateStatus,
    PRect,
    TrackedVehicle,
    TrackObs,
)

__version__ = "0.1.0"

__all__ = [
    "Box",
    "Clock",
    "CloseReason",
    "Detection",
    "DetectionFrame",
    "Event",
    "EventStatus",
    "EvidenceFile",
    "EvidenceStatus",
    "FrameImage",
    "FramePacket",
    "FrameRef",
    "LogEntry",
    "MaskImage",
    "ModelInfo",
    "NRect",
    "OcrResult",
    "OverlapMetrics",
    "PRect",
    "PlateDetection",
    "PlateObservation",
    "PlateQuality",
    "PlateReading",
    "PlateRecord",
    "PlateStatus",
    "RawDetection",
    "Record",
    "RegionSpec",
    "TrackObs",
    "TrackedVehicle",
    "VerificationStatus",
    "VideoClock",
    "WallClock",
    "bottom_center_inside",
    "box_center_inside",
    "ceil_to_multiple",
    "choose_imgsz",
    "clamp_to_frame",
    "glyph",
    "intersection",
    "intersection_area",
    "iou",
    "is_inside",
    "is_outside",
    "is_verified",
    "normalised_to_pixels",
    "overlap_metrics",
    "padded_crop",
    "pixels_to_normalised",
    "snap_even",
    "translate",
]
