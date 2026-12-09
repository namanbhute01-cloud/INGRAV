"""Interface definitions shared by INGRAV modules.

Heavy runtimes (Ultralytics, Cactus, ONNX Runtime, Paddle) are imported only by
the implementation files that need them, never by this package.
"""

from __future__ import annotations

from .anpr import PlateDetector, PlateOcr
from .detection import DetectionBackend, Detector
from .events import EventSink
from .tracking import VehicleTracker

__all__ = [
    "DetectionBackend",
    "Detector",
    "EventSink",
    "PlateDetector",
    "PlateOcr",
    "VehicleTracker",
]
