"""Deterministic fake plate detector for tests and CI.

The fake draws one plausible plate-shaped box in the lower middle of every
region.  It never reads the image content, so the same input always produces
the same output, and black or tiny images are handled without raising.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ingrav.capabilities.anpr.detect.base import PlateDetector
from ingrav.contracts.types import PlateDetection, PRect

# x0, y0, x1, y1 as fractions of the region.
_DEFAULT_BOX = (0.325, 0.58, 0.675, 0.70)


def _as_fraction(value: float) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError("fake detector fractions must be in [0, 1]")
    return value


class FakePlateDetector(PlateDetector):
    """One-class detector with optional scripted boxes."""

    name = "fake"

    def __init__(
        self,
        *,
        boxes: Sequence[tuple[float, float, float, float]] | None = None,
        confidence: float = 0.9,
        empty: bool = False,
    ) -> None:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("fake detector confidence must be in [0, 1]")
        fractions = tuple(boxes) if boxes is not None else (_DEFAULT_BOX,)
        for x0, y0, x1, y1 in fractions:
            _as_fraction(x0)
            _as_fraction(y0)
            _as_fraction(x1)
            _as_fraction(y1)
            if not x0 < x1 or not y0 < y1:
                raise ValueError("fake detector boxes must have x0 < x1 and y0 < y1")
        self._boxes = fractions
        self._confidence = confidence
        self._empty = empty
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    @property
    def info(self) -> dict[str, object]:
        return {"name": self.name, "kind": "deterministic-fake", "boxes": len(self._boxes)}

    def detect(
        self,
        image_bgr: NDArray[np.uint8],
        *,
        imgsz: int | None = None,
    ) -> list[PlateDetection]:
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(f"fake detector expects (H, W, 3), got {image_bgr.shape}")
        if image_bgr.dtype != np.uint8:
            raise ValueError(f"fake detector expects uint8, got {image_bgr.dtype}")
        height, width = image_bgr.shape[:2]
        if self._empty or width < 8 or height < 8:
            return []

        detections: list[PlateDetection] = []
        for x0, y0, x1, y1 in self._boxes:
            left = round(x0 * width)
            top = round(y0 * height)
            right = round(x1 * width)
            bottom = round(y1 * height)
            left = min(max(left, 0), width - 1)
            top = min(max(top, 0), height - 1)
            right = min(max(right, left + 1), width)
            bottom = min(max(bottom, top + 1), height)
            if right - left < 2 or bottom - top < 2:
                continue
            detections.append(
                PlateDetection(
                    box=PRect(left, top, right, bottom),
                    confidence=self._confidence,
                )
            )
        return detections
