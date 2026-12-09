"""Plate detector interface re-exported for Module 02 backends."""

from __future__ import annotations

from ingrav.capabilities.anpr.errors import DetectorError
from ingrav.contracts.interfaces import PlateDetector

__all__ = ["DetectorError", "PlateDetector"]
