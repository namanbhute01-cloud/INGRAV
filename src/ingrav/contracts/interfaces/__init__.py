"""Interface definitions shared by INGRAV modules.

Heavy runtimes (Ultralytics, Cactus, ONNX Runtime, Paddle) are imported only by
the implementation files that need them, never by this package.
"""

from __future__ import annotations

from .anpr import PlateDetector, PlateOcr
from .detection import DetectionBackend, Detector
from .events import EventSink
from .storage import (
    AuditLog,
    DetectionStore,
    EvidenceStore,
    ExportService,
    IdService,
    RecordStore,
)
from .tracking import VehicleTracker

__all__ = [
    "AuditLog",
    "DetectionBackend",
    "DetectionStore",
    "Detector",
    "EventSink",
    "EvidenceStore",
    "ExportService",
    "IdService",
    "PlateDetector",
    "PlateOcr",
    "RecordStore",
    "VehicleTracker",
]
