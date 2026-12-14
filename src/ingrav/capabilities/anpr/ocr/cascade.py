"""Confidence-gated OCR cascade.

A plate-specific OCR engine is fast and usually better on clean crops, but it
can return a short or low-confidence reading on an unusual plate.  The cascade
lets the pipeline ask a second engine only in that case.

Rules, chosen for auditability:

* the primary result is preferred whenever it is non-empty and confident
  enough;
* the fallback runs only when the primary is empty, raises, or scores below
  ``trigger_below``;
* the fallback is accepted only when it is non-empty, at least
  ``fallback_min_conf``, and not less confident than the primary;
* the two texts are never merged or voted together.

Failures of the optional fallback (missing package, broken runtime) never stop
the primary engine: the cascade logs a warning and keeps working.
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import NDArray

from ingrav.capabilities.anpr.ocr.base import OcrResult, PlateOcr

LOGGER = logging.getLogger(__name__)


class CascadePlateOcr(PlateOcr):
    """Run a second OCR engine when the primary reading is weak."""

    name = "cascade"

    def __init__(
        self,
        primary: PlateOcr,
        fallback: PlateOcr,
        *,
        trigger_below: float = 0.55,
        fallback_min_conf: float = 0.30,
    ) -> None:
        if primary is fallback:
            raise ValueError("cascade primary and fallback must be different engines")
        if not 0.0 <= fallback_min_conf <= trigger_below <= 1.0:
            raise ValueError("cascade thresholds must satisfy 0 <= min <= trigger <= 1")
        self._primary = primary
        self._fallback = fallback
        self._trigger_below = trigger_below
        self._fallback_min_conf = fallback_min_conf
        self._fallback_ready = False

    @property
    def loaded(self) -> bool:
        return self._primary.loaded

    @property
    def trigger_below(self) -> float:
        """Primary confidence below which the fallback is consulted."""
        return self._trigger_below

    def load(self) -> None:
        """Load the primary; a fallback failure is logged, not raised."""
        self._primary.load()
        try:
            self._fallback.load()
        except Exception as exc:  # optional comparison engine must not stop ANPR
            self._fallback_ready = False
            LOGGER.warning(
                "OCR fallback unavailable: backend=%s error=%s",
                self._fallback.name,
                type(exc).__name__,
            )
            return
        self._fallback_ready = True

    def recognize(self, plate_bgr: NDArray[np.uint8]) -> OcrResult:
        if plate_bgr.ndim != 3 or plate_bgr.shape[2] != 3:
            raise ValueError(f"cascade OCR expects (H, W, 3), got {plate_bgr.shape}")
        if plate_bgr.dtype != np.uint8:
            raise ValueError(f"cascade OCR expects uint8, got {plate_bgr.dtype}")

        primary_result: OcrResult | None = None
        primary_error: Exception | None = None
        try:
            primary_result = self._primary.recognize(plate_bgr)
        except Exception as exc:  # try the fallback before reporting a failure
            primary_error = exc

        needs_fallback = (
            primary_result is None
            or not primary_result.text
            or primary_result.confidence < self._trigger_below
        )
        if needs_fallback and self._fallback_ready:
            fallback_result = self._try_fallback(plate_bgr)
            if fallback_result is not None and self._accept(primary_result, fallback_result):
                return fallback_result

        if primary_result is None:
            if primary_error is None:
                raise RuntimeError("primary OCR returned no result")
            raise primary_error
        return primary_result

    def _try_fallback(self, plate_bgr: NDArray[np.uint8]) -> OcrResult | None:
        try:
            return self._fallback.recognize(plate_bgr)
        except Exception as exc:
            LOGGER.warning(
                "OCR fallback failed: backend=%s error=%s",
                self._fallback.name,
                type(exc).__name__,
            )
            return None

    def _accept(self, primary: OcrResult | None, fallback: OcrResult) -> bool:
        if not fallback.text or fallback.confidence < self._fallback_min_conf:
            return False
        # A less confident fallback is not an improvement, even when the
        # primary sat below the trigger.
        return primary is None or fallback.confidence >= primary.confidence

    def unload(self) -> None:
        for backend in (self._fallback, self._primary):
            try:
                backend.unload()
            except Exception:
                continue
        self._fallback_ready = False

    @property
    def info(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": "confidence-gated-ocr-cascade",
            "primary": self._primary.info,
            "fallback": self._fallback.info,
            "trigger_below": self._trigger_below,
            "fallback_min_conf": self._fallback_min_conf,
            "fallback_ready": self._fallback_ready,
            "merges_text": False,
        }

    def __repr__(self) -> str:
        return f"CascadePlateOcr(primary={self._primary.name!r}, fallback={self._fallback.name!r})"
