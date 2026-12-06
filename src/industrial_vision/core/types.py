"""Compatibility shim for the pure contracts.

The implementation moved to :mod:`ingrav_contracts.types` in Phase 0.  This
module re-exports the public names so existing application and test imports
keep working unchanged.
"""

from __future__ import annotations

from ingrav_contracts.types import (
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

__all__ = [
    "Box",
    "CloseReason",
    "Detection",
    "Event",
    "EventStatus",
    "FrameRef",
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
    "TrackObs",
    "TrackedVehicle",
]
