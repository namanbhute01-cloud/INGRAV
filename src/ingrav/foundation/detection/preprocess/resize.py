"""Input-size selection for the padded ROI crop.

``choose_imgsz`` already lives in the pure contracts layer because the
benchmark and the event pipeline share it.  This module is the Module 02
preprocess import surface and keeps the "crop keeps native pixel scale" rule
discoverable next to :mod:`region`.
"""

from __future__ import annotations

from ingrav.contracts.geometry import ceil_to_multiple, choose_imgsz
from ingrav.contracts.types import PRect

__all__ = ["adaptive_imgsz", "ceil_to_multiple", "choose_imgsz"]


def adaptive_imgsz(
    crop_w: int,
    crop_h: int,
    *,
    imgsz_min: int = 320,
    imgsz_max: int = 960,
) -> int:
    """Return the inference size for a crop, snapped to a multiple of 32."""
    if crop_w <= 0 or crop_h <= 0:
        raise ValueError("crop dimensions must be > 0")
    return choose_imgsz(PRect(0, 0, crop_w, crop_h), imgsz_min, imgsz_max)
