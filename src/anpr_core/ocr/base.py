"""Plate OCR interface re-exported for Module 02 backends."""

from __future__ import annotations

from anpr_core.errors import OcrError
from ingrav_contracts.interfaces import PlateOcr
from ingrav_contracts.types import OcrResult

__all__ = ["OcrError", "OcrResult", "PlateOcr"]
