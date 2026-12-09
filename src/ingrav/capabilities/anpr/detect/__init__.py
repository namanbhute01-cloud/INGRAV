"""Plate detection backends."""

from __future__ import annotations

from .base import DetectorError, PlateDetector
from .fake import FakePlateDetector
from .fast_alpr import FastAlprPlateDetector
from .mirage_plate import MiragePlateDetector
from .registry import available_plate_detectors, create_plate_detector

__all__ = [
    "DetectorError",
    "FakePlateDetector",
    "FastAlprPlateDetector",
    "MiragePlateDetector",
    "PlateDetector",
    "available_plate_detectors",
    "create_plate_detector",
]
