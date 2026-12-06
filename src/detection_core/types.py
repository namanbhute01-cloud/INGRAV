"""Shared value objects for Module 01 — Universal Detection Core.

The module is deliberately independent of the web application.  It depends only
on ``industrial_vision.core`` for the tested pixel geometry primitives, so the
same crop/coordinate logic is shared by the dashboard and the benchmark tools.

Coordinates in public outputs are always full-frame pixels.  Model boxes are
converted from their native input-crop coordinates before they leave a backend.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ingrav_contracts.geometry import normalised_to_pixels, padded_crop
from ingrav_contracts.types import NRect, PRect

FrameImage = NDArray[np.uint8]
MaskImage = NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class ROIConfig:
    """Normalised region of interest plus padding for the inference crop."""

    x: float = 0.0
    y: float = 0.0
    w: float = 1.0
    h: float = 1.0
    pad_pct: float = 0.0

    def __post_init__(self) -> None:
        values = (self.x, self.y, self.w, self.h, self.pad_pct)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("ROI values must be finite")
        if not 0.0 <= self.x < 1.0 or not 0.0 <= self.y < 1.0:
            raise ValueError("ROI x and y must be in [0, 1)")
        if not 0.0 < self.w <= 1.0 or not 0.0 < self.h <= 1.0:
            raise ValueError("ROI width and height must be in (0, 1]")
        if self.x + self.w > 1.0 + 1e-9 or self.y + self.h > 1.0 + 1e-9:
            raise ValueError("ROI must lie inside the frame")
        if not 0.0 <= self.pad_pct <= 1.0:
            raise ValueError("ROI pad_pct must be in [0, 1]")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ROIConfig:
        """Build from a JSON/YAML mapping, ignoring unknown keys."""
        allowed = {key: values[key] for key in ("x", "y", "w", "h", "pad_pct") if key in values}
        return cls(**allowed)

    def to_dict(self) -> dict[str, float]:
        """Serialise the ROI without importing a model or touching a frame."""
        return {
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "pad_pct": self.pad_pct,
        }

    def to_pixels(self, frame_w: int, frame_h: int) -> PRect:
        """Convert the zone (without padding) to integer frame pixels."""
        if frame_w <= 0 or frame_h <= 0:
            raise ValueError("frame dimensions must be > 0")
        return normalised_to_pixels(
            NRect(self.x, self.y, self.w, self.h),
            frame_w,
            frame_h,
        )

    def padded_box(self, frame_w: int, frame_h: int) -> PRect:
        """Return the padded, clamped, even-sized inference crop."""
        zone = self.to_pixels(frame_w, frame_h)
        if zone.w <= 0 or zone.h <= 0:
            raise ValueError("ROI has zero area in this frame")
        return padded_crop(zone, frame_w, frame_h, self.pad_pct)


@dataclass(frozen=True, slots=True)
class CropResult:
    """One crop cut from a BGR frame, with its full-frame pixel bounds."""

    image: FrameImage
    box: PRect
    frame_w: int
    frame_h: int

    @property
    def width(self) -> int:
        """Crop width in pixels."""
        return self.box.w

    @property
    def height(self) -> int:
        """Crop height in pixels."""
        return self.box.h

    @property
    def offset(self) -> tuple[int, int]:
        """Top-left offset of the crop in the full frame."""
        return self.box.x0, self.box.y0


@dataclass(frozen=True, slots=True)
class Detection:
    """One backend detection in full-frame pixel coordinates."""

    box: PRect
    conf: float
    class_name: str
    class_id: int | None = None
    raw_name: str | None = None
    mask: MaskImage | None = None
    raw: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.conf) or not 0.0 <= self.conf <= 1.0:
            raise ValueError("Detection confidence must be a finite fraction in [0, 1]")
        if not self.class_name:
            raise ValueError("Detection class_name must not be empty")
        if self.box.w <= 0 or self.box.h <= 0:
            raise ValueError("Detection box must have positive area")

    @property
    def label(self) -> str:
        """Short UI label, e.g. ``truck 0.82``."""
        return f"{self.class_name} {self.conf:.2f}"

    @property
    def confidence(self) -> float:
        """Alias used by the shared detection contract."""
        return self.conf

    def translated(self, dx: int, dy: int) -> Detection:
        """Return a copy shifted by ``(dx, dy)`` pixels."""
        return Detection(
            box=PRect(self.box.x0 + dx, self.box.y0 + dy, self.box.x1 + dx, self.box.y1 + dy),
            conf=self.conf,
            class_name=self.class_name,
            class_id=self.class_id,
            raw_name=self.raw_name,
            mask=self.mask,
            raw=self.raw,
        )


@dataclass(frozen=True, slots=True)
class FramePacket:
    """A decoded BGR frame and its position in the source."""

    index: int
    image: FrameImage
    media_time_s: float | None = None


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """All detections for one sampled frame, in full-frame pixels."""

    backend: str
    detections: tuple[Detection, ...]
    latency_ms: float
    imgsz: int
    crop_box: PRect
    raw: dict[str, Any] | None = None

    @property
    def count(self) -> int:
        """Number of detections in this result."""
        return len(self.detections)

    @property
    def class_counts(self) -> dict[str, int]:
        """Detections grouped by canonical class name."""
        counts: dict[str, int] = {}
        for detection in self.detections:
            counts[detection.class_name] = counts.get(detection.class_name, 0) + 1
        return counts


def ensure_bgr(image: FrameImage) -> None:
    """Validate the minimum shape expected of a decoded BGR frame."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected a BGR image with shape (H, W, 3), got {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"expected uint8 image, got {image.dtype}")
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("image dimensions must be > 0")
