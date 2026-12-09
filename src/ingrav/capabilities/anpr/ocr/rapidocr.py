"""RapidOCR comparison backend (Apache-2.0, general scene text).

RapidOCR normally detects text boxes first.  For a plate crop the detector is
unnecessary, so this adapter calls the recogniser directly on the crop.  It is
general scene text, not plate-specific: useful as a comparison candidate, not
as an accuracy claim.

The import is lazy and runtime failures become typed ``OcrError``s.
"""

from __future__ import annotations

import math
from importlib import metadata
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ingrav.capabilities.anpr.errors import OcrError
from ingrav.capabilities.anpr.ocr.base import OcrResult, PlateOcr

_MIN_SIDE = 4


def _version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "unknown"


class RapidOcrEngine(PlateOcr):
    """Recognition-only RapidOCR adapter for a single plate crop."""

    name = "rapidocr"

    def __init__(self, *, text_score: float = 0.30) -> None:
        if not 0.0 <= text_score <= 1.0:
            raise ValueError("rapidocr text_score must be in [0, 1]")
        self._text_score = text_score
        self._engine: Any | None = None
        self._version = _version("rapidocr-onnxruntime")

    @property
    def loaded(self) -> bool:
        return self._engine is not None

    def load(self) -> None:
        if self._engine is not None:
            return
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise OcrError('RapidOCR is not installed; run pip install -e ".[anpr-rapid]"') from exc
        try:
            self._engine = RapidOCR()
        except Exception as exc:
            raise OcrError(f"cannot load RapidOCR: {exc}") from exc

    def recognize(self, plate_bgr: NDArray[np.uint8]) -> OcrResult:
        if plate_bgr.ndim != 3 or plate_bgr.shape[2] != 3:
            raise ValueError(f"RapidOCR expects (H, W, 3), got {plate_bgr.shape}")
        if plate_bgr.dtype != np.uint8:
            raise ValueError(f"RapidOCR expects uint8, got {plate_bgr.dtype}")
        engine = self._engine
        if engine is None:
            raise OcrError("RapidOCR is not loaded")
        height, width = plate_bgr.shape[:2]
        if min(width, height) < _MIN_SIDE:
            return OcrResult(text="", confidence=0.0)

        try:
            result, _timing = engine(
                plate_bgr,
                use_det=False,
                use_cls=False,
                use_rec=True,
            )
        except Exception as exc:
            raise OcrError(f"RapidOCR inference failed: {exc}") from exc

        if not result:
            return OcrResult(text="", confidence=0.0)
        best_text = ""
        best_score = 0.0
        for item in result:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            try:
                text = str(item[0] or "").strip()
                score = float(item[1])
            except (TypeError, ValueError):
                continue
            if not text or not math.isfinite(score) or not 0.0 <= score <= 1.0:
                continue
            if score < self._text_score:
                continue
            if score > best_score:
                best_text = text
                best_score = score
        return OcrResult(text=best_text, confidence=best_score)

    def unload(self) -> None:
        self._engine = None

    @property
    def info(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": "general-scene-text-ocr",
            "model": "RapidOCR default recognition model",
            "runtime": "rapidocr-onnxruntime",
            "runtime_version": self._version,
            "text_score": self._text_score,
            "detection": False,
            "licence": "Apache-2.0",
            "weights_committed": False,
        }
