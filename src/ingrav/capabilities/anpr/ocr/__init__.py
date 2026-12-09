"""Plate OCR backends."""

from __future__ import annotations

from .base import OcrError, OcrResult, PlateOcr
from .fake import FakePlateOcr
from .fast_plate import FastPlateOcr
from .rapidocr import RapidOcrEngine
from .registry import available_plate_ocr, create_plate_ocr

__all__ = [
    "FakePlateOcr",
    "FastPlateOcr",
    "OcrError",
    "OcrResult",
    "PlateOcr",
    "RapidOcrEngine",
    "available_plate_ocr",
    "create_plate_ocr",
]
