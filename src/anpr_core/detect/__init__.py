"""Plate detection backends."""

from __future__ import annotations

from .base import DetectorError, PlateDetector
from .fake import FakePlateDetector
from .registry import available_plate_detectors, create_plate_detector

__all__ = [
    "DetectorError",
    "FakePlateDetector",
    "PlateDetector",
    "available_plate_detectors",
    "create_plate_detector",
]
