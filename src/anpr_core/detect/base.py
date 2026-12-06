"""Plate detector interface re-exported for Module 02 backends."""

from __future__ import annotations

from anpr_core.errors import DetectorError
from ingrav_contracts.interfaces import PlateDetector

__all__ = ["DetectorError", "PlateDetector"]
