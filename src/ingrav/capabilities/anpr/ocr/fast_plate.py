"""fast-plate-ocr backend (compact plate-specific ONNX OCR).

The runtime expects RGB crops and resizes them to the model's 64 x 128 input,
so the adapter converts from the pipeline's BGR and returns the raw decoded
text; normalisation and confusable correction stay in the pure text layer.

The import is lazy and every runtime failure becomes a typed ``OcrError``.
Weights are downloaded by the library into its cache and never committed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from importlib import metadata
from typing import Any, Literal, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from ingrav.capabilities.anpr.errors import OcrError
from ingrav.capabilities.anpr.ocr.base import OcrResult, PlateOcr

DEFAULT_VARIANT = "cct-xs-v2-global-model"

_MIN_SIDE = 4


def _version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "unknown"


class FastPlateOcr(PlateOcr):
    """Plate-specific ONNX OCR from the fast-plate-ocr family."""

    name = "fast_plate_ocr"

    def __init__(
        self,
        *,
        variant: str | None = None,
        device: Literal["cpu", "cuda", "auto"] = "cpu",
        providers: Sequence[str] | None = None,
        onnx_model_path: str | None = None,
        plate_config_path: str | None = None,
    ) -> None:
        if variant is not None and not variant.strip():
            raise ValueError("fast-plate-ocr variant must be a non-empty name or None")
        if (onnx_model_path is None) != (plate_config_path is None):
            raise ValueError("fast-plate-ocr requires both onnx_model_path and plate_config_path")
        if device not in {"cpu", "cuda", "auto"}:
            raise ValueError("fast-plate-ocr device must be cpu, cuda or auto")
        self._variant = variant or DEFAULT_VARIANT
        self._device = device
        self._providers = tuple(providers) if providers is not None else None
        self._onnx_model_path = onnx_model_path
        self._plate_config_path = plate_config_path
        self._recognizer: Any | None = None
        self._version = _version("fast-plate-ocr")

    @property
    def loaded(self) -> bool:
        return self._recognizer is not None

    def load(self) -> None:
        if self._recognizer is not None:
            return
        try:
            from fast_plate_ocr import LicensePlateRecognizer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise OcrError(
                'fast-plate-ocr is not installed; run pip install -e ".[anpr-fast]"'
            ) from exc

        try:
            if self._onnx_model_path and self._plate_config_path:
                self._recognizer = LicensePlateRecognizer(
                    onnx_model_path=self._onnx_model_path,
                    plate_config_path=self._plate_config_path,
                    device=self._device,
                    providers=self._providers,
                )
            else:
                self._recognizer = LicensePlateRecognizer(
                    hub_ocr_model=cast(Any, self._variant),
                    device=self._device,
                    providers=self._providers,
                )
        except Exception as exc:
            raise OcrError(f"cannot load fast-plate-ocr: {exc}") from exc

    def recognize(self, plate_bgr: NDArray[np.uint8]) -> OcrResult:
        if plate_bgr.ndim != 3 or plate_bgr.shape[2] != 3:
            raise ValueError(f"fast-plate-ocr expects (H, W, 3), got {plate_bgr.shape}")
        if plate_bgr.dtype != np.uint8:
            raise ValueError(f"fast-plate-ocr expects uint8, got {plate_bgr.dtype}")
        recognizer = self._recognizer
        if recognizer is None:
            raise OcrError("fast-plate-ocr is not loaded")
        height, width = plate_bgr.shape[:2]
        if min(width, height) < _MIN_SIDE:
            return OcrResult(text="", confidence=0.0)

        rgb = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB)
        try:
            prediction = recognizer.run_one(rgb, return_confidence=True)
        except Exception as exc:
            raise OcrError(f"fast-plate-ocr inference failed: {exc}") from exc

        text = str(getattr(prediction, "plate", "") or "").strip()
        raw_probs = getattr(prediction, "char_probs", None)
        char_confidences: tuple[float, ...] = ()
        confidence = 0.0
        if text and raw_probs is not None:
            values = [float(value) for value in np.asarray(raw_probs).reshape(-1)[: len(text)]]
            if len(values) == len(text) and all(
                math.isfinite(value) and 0.0 <= value <= 1.0 for value in values
            ):
                char_confidences = tuple(values)
                confidence = sum(values) / len(values)
        return OcrResult(
            text=text,
            confidence=confidence,
            char_confidences=char_confidences,
        )

    def unload(self) -> None:
        self._recognizer = None

    @property
    def info(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": "plate-specific-onnx-ocr",
            "model": self._variant,
            "runtime": "fast-plate-ocr",
            "runtime_version": self._version,
            "device": self._device,
            "providers": list(self._providers) if self._providers else None,
            "input": {"height": 64, "width": 128, "colour": "RGB"},
            "licence": "MIT (code); model card licence to be recorded before default",
            "weights_committed": False,
        }
