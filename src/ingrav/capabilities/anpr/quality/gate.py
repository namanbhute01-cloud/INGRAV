"""Pure plate-quality gate.

Rejection reasons are a fixed, countable vocabulary so the API and benchmark
report can show *why* crops were dropped.  ``too_small`` is a camera/ROI
placement signal, not an OCR failure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ingrav.contracts.types import PlateQuality

from .metrics import PlateMetrics, measure_plate

REASONS = ("too_small", "blurry", "dark", "bright", "aspect")


@dataclass(frozen=True, slots=True)
class QualityThresholds:
    """Operator-tunable quality limits."""

    min_width_px: int = 64
    min_height_px: int = 16
    min_sharpness: float = 40.0
    min_brightness: float = 40.0
    max_brightness: float = 220.0
    min_aspect: float = 1.5
    max_aspect: float = 6.5

    def __post_init__(self) -> None:
        if self.min_width_px < 1 or self.min_height_px < 1:
            raise ValueError("minimum plate dimensions must be >= 1")
        if self.min_sharpness < 0 or not np.isfinite(self.min_sharpness):
            raise ValueError("min_sharpness must be finite and >= 0")
        if not 0 <= self.min_brightness < self.max_brightness <= 255:
            raise ValueError("brightness range must satisfy 0 <= min < max <= 255")
        if not 0 < self.min_aspect <= self.max_aspect:
            raise ValueError("aspect range must satisfy 0 < min <= max")


def evaluate(metrics: PlateMetrics, thresholds: QualityThresholds) -> PlateQuality:
    """Apply the gate to already-measured crop metrics."""
    reasons: list[str] = []
    if metrics.width_px < thresholds.min_width_px or metrics.height_px < thresholds.min_height_px:
        reasons.append("too_small")
    if metrics.sharpness < thresholds.min_sharpness:
        reasons.append("blurry")
    if metrics.brightness < thresholds.min_brightness:
        reasons.append("dark")
    elif metrics.brightness > thresholds.max_brightness:
        reasons.append("bright")
    if not thresholds.min_aspect <= metrics.aspect <= thresholds.max_aspect:
        reasons.append("aspect")
    return PlateQuality(
        width_px=metrics.width_px,
        height_px=metrics.height_px,
        sharpness=metrics.sharpness,
        brightness=metrics.brightness,
        aspect=metrics.aspect,
        passed=not reasons,
        reasons=tuple(reasons),
    )


def gate_crop(
    image_bgr: NDArray[np.uint8],
    thresholds: QualityThresholds,
) -> PlateQuality:
    """Measure one BGR crop and return the gate decision."""
    return evaluate(measure_plate(image_bgr), thresholds)


def default_thresholds() -> QualityThresholds:
    """The documented defaults (provisional calibration; see config/anpr.yaml)."""
    return QualityThresholds()
