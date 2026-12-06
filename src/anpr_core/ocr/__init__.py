"""Plate OCR backends."""

from __future__ import annotations

from .base import OcrError, OcrResult, PlateOcr
from .fake import FakePlateOcr
from .registry import available_plate_ocr, create_plate_ocr

__all__ = [
    "FakePlateOcr",
    "OcrError",
    "OcrResult",
    "PlateOcr",
    "available_plate_ocr",
    "create_plate_ocr",
]
