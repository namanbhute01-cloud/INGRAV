"""Plate OCR interface re-exported for Module 02 backends."""

from __future__ import annotations

from ingrav.capabilities.anpr.errors import OcrError
from ingrav.contracts.interfaces import PlateOcr
from ingrav.contracts.types import OcrResult

__all__ = ["OcrError", "OcrResult", "PlateOcr"]
