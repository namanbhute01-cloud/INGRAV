"""Pure image-quality measurements for plate crops.

These functions use NumPy only: no OpenCV, no model runtime, no I/O.  The
Laplacian variance is the four-neighbour discrete Laplacian computed on the
interior pixels; it is a stable relative sharpness signal, not a calibrated
camera metric.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ingrav.contracts.types import PlateQuality


@dataclass(frozen=True, slots=True)
class PlateMetrics:
    """Raw measurements for one plate crop."""

    width_px: int
    height_px: int
    sharpness: float
    brightness: float
    aspect: float

    def __post_init__(self) -> None:
        if self.width_px < 0 or self.height_px < 0:
            raise ValueError("plate dimensions must be >= 0")
        if self.sharpness < 0 or not np.isfinite(self.sharpness):
            raise ValueError("sharpness must be finite and >= 0")
        if not 0.0 <= self.brightness <= 255.0:
            raise ValueError("brightness must be in [0, 255]")
        if self.aspect < 0 or not np.isfinite(self.aspect):
            raise ValueError("aspect must be finite and >= 0")


def _validate(image_bgr: NDArray[np.uint8]) -> None:
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"image must be (H, W, 3), got {image_bgr.shape}")
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got {image_bgr.dtype}")
    if image_bgr.shape[0] <= 0 or image_bgr.shape[1] <= 0:
        raise ValueError("image dimensions must be > 0")


def to_gray(image_bgr: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Return ITU-R 601 luminance in ``[0, 255]`` as ``float64``."""
    _validate(image_bgr)
    blue, green, red = image_bgr[..., 0], image_bgr[..., 1], image_bgr[..., 2]
    return (
        0.114 * blue.astype(np.float64)
        + 0.587 * green.astype(np.float64)
        + 0.299 * red.astype(np.float64)
    )


def laplacian_variance(image_bgr: NDArray[np.uint8]) -> float:
    """Variance of the four-neighbour Laplacian on the grayscale interior.

    A flat crop (and any crop smaller than 3x3) has zero sharpness.  The
    threshold in the quality gate is calibrated by the operator, not here.
    """
    gray = to_gray(image_bgr)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    interior = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(interior))


def mean_brightness(image_bgr: NDArray[np.uint8]) -> float:
    """Mean luminance in ``[0, 255]``."""
    return float(np.mean(to_gray(image_bgr)))


def measure_plate(image_bgr: NDArray[np.uint8]) -> PlateMetrics:
    """Measure size, sharpness, brightness and aspect of a plate crop."""
    _validate(image_bgr)
    height, width = image_bgr.shape[:2]
    return PlateMetrics(
        width_px=width,
        height_px=height,
        sharpness=laplacian_variance(image_bgr),
        brightness=mean_brightness(image_bgr),
        aspect=width / height,
    )


def crop_score(quality: PlateQuality, *, sharpness_ref: float = 100.0) -> float:
    """Pre-OCR crop score: size, sharpness and a mid-brightness preference."""
    if sharpness_ref <= 0:
        raise ValueError("sharpness_ref must be > 0")
    width = min(max(quality.width_px / 120.0, 0.0), 1.0)
    sharpness = min(max(quality.sharpness / sharpness_ref, 0.0), 1.0)
    brightness = min(max(1.0 - abs(quality.brightness - 128.0) / 128.0, 0.0), 1.0)
    return width * sharpness * brightness
