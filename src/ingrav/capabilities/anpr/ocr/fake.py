"""Deterministic fake plate OCR for tests and CI.

The fake returns a configured string for every crop.  It can be told to raise
a typed :class:`OcrError` so the pipeline's degraded path is exercised.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ingrav.capabilities.anpr.errors import OcrError
from ingrav.capabilities.anpr.ocr.base import OcrResult, PlateOcr


class FakePlateOcr(PlateOcr):
    """Fixed-text OCR engine with optional failure injection."""

    name = "fake"

    def __init__(
        self,
        *,
        text: str = "MH12AB1234",
        confidence: float = 0.9,
        char_confidences: tuple[float, ...] = (),
        fail: bool = False,
    ) -> None:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("fake OCR confidence must be in [0, 1]")
        if any(not 0.0 <= value <= 1.0 for value in char_confidences):
            raise ValueError("fake OCR character confidences must be in [0, 1]")
        self._text = text
        self._confidence = confidence
        self._char_confidences = char_confidences
        self._fail = fail
        self._loaded = False

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        if self._fail:
            raise OcrError("fake OCR is configured to fail on load")
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    @property
    def info(self) -> dict[str, object]:
        return {"name": self.name, "kind": "deterministic-fake"}

    def recognize(self, plate_bgr: NDArray[np.uint8]) -> OcrResult:
        if plate_bgr.ndim != 3 or plate_bgr.shape[2] != 3:
            raise ValueError(f"fake OCR expects (H, W, 3), got {plate_bgr.shape}")
        if plate_bgr.dtype != np.uint8:
            raise ValueError(f"fake OCR expects uint8, got {plate_bgr.dtype}")
        if self._fail:
            raise OcrError("fake OCR is configured to fail")
        return OcrResult(
            text=self._text,
            confidence=self._confidence,
            char_confidences=self._char_confidences,
        )
