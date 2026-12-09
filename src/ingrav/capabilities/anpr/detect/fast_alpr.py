"""fast-alpr ONNX plate detector backend.

The detector comes from the MIT-licensed *fast-alpr* ecosystem and runs on
ONNX Runtime (CPU by default).  Weights are downloaded and cached by the
runtime, never committed to the repository; this module therefore records the
version but no local file hash.

The import is deliberately lazy: importing :mod:`ingrav.capabilities.anpr.detect` must work
without ONNX Runtime installed.  Any runtime failure is converted into a typed
:class:`~ingrav.capabilities.anpr.errors.DetectorError` so the frame pipeline can degrade and
count it instead of crashing.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from importlib import metadata
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from ingrav.capabilities.anpr.detect.base import PlateDetector
from ingrav.capabilities.anpr.errors import DetectorError
from ingrav.contracts.types import PlateDetection, PRect

DEFAULT_MODEL = "yolo-v9-t-384-license-plate-end2end"

# Below this side length the model cannot produce a meaningful plate box.
_MIN_SIDE = 8


def _version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "unknown"


def map_detection_box(box: object, width: int, height: int) -> PRect | None:
    """Convert a detector box to clamped integer pixels.

    ``open-image-models`` returns a ``BoundingBox(x1, y1, x2, y2)`` named tuple
    on the input image's pixel scale.  Malformed, non-finite or degenerate
    boxes return ``None``; valid boxes are clamped to the image so a model box
    can never escape the inference region.
    """
    if width <= 0 or height <= 0:
        return None
    raw = cast(Any, box)
    try:
        x1 = float(raw.x1)
        y1 = float(raw.y1)
        x2 = float(raw.x2)
        y2 = float(raw.y2)
    except (AttributeError, TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        return None
    px0 = min(max(round(x1), 0), width)
    py0 = min(max(round(y1), 0), height)
    px1 = min(max(round(x2), 0), width)
    py1 = min(max(round(y2), 0), height)
    if px1 <= px0 or py1 <= py0:
        return None
    return PRect(px0, py0, px1, py1)


def _validate_image(image_bgr: NDArray[np.uint8], backend: str) -> None:
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"{backend} expects (H, W, 3), got {image_bgr.shape}")
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"{backend} expects uint8, got {image_bgr.dtype}")


class FastAlprPlateDetector(PlateDetector):
    """One-class plate detector backed by an ONNX plate model."""

    name = "fast_alpr"

    def __init__(
        self,
        *,
        model: str | None = None,
        conf_thresh: float = 0.30,
        providers: Sequence[str] | None = None,
    ) -> None:
        if not 0.0 <= conf_thresh <= 1.0:
            raise ValueError("fast-alpr conf_thresh must be in [0, 1]")
        if model is not None and not model.strip():
            raise ValueError("fast-alpr model must be a non-empty name or path")
        self._model = model or DEFAULT_MODEL
        self._conf_thresh = conf_thresh
        self._providers = tuple(providers) if providers is not None else None
        self._detector: Any | None = None
        self._runtime_version = "unknown"
        self._engine_version = "unknown"

    @property
    def loaded(self) -> bool:
        return self._detector is not None

    def load(self) -> None:
        if self._detector is not None:
            return
        try:
            import open_image_models
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise DetectorError(
                'fast-alpr is not installed; run pip install -e ".[anpr-fast]"'
            ) from exc

        self._runtime_version = _version("open-image-models")
        self._engine_version = _version("fast-alpr")
        try:
            self._detector = open_image_models.create_detector(
                self._model,
                conf_thresh=self._conf_thresh,
                providers=self._providers,
            )
        except Exception as exc:
            raise DetectorError(f"cannot load fast-alpr plate detector: {exc}") from exc

    def detect(
        self,
        image_bgr: NDArray[np.uint8],
        *,
        imgsz: int | None = None,
    ) -> list[PlateDetection]:
        del imgsz  # The ONNX model has a fixed input resolution.
        _validate_image(image_bgr, "fast-alpr detector")
        detector = self._detector
        if detector is None:
            raise DetectorError("fast-alpr detector is not loaded")
        height, width = image_bgr.shape[:2]
        if min(width, height) < _MIN_SIDE:
            return []
        try:
            results = detector.predict(image_bgr)
        except Exception as exc:
            raise DetectorError(f"fast-alpr inference failed: {exc}") from exc

        detections: list[PlateDetection] = []
        for result in results or []:
            box = map_detection_box(getattr(result, "bounding_box", None), width, height)
            if box is None:
                continue
            try:
                confidence = float(result.confidence)
            except (AttributeError, TypeError, ValueError):
                continue
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                continue
            label = str(getattr(result, "label", "plate") or "plate")
            detections.append(PlateDetection(box=box, confidence=confidence, label=label))
        return detections

    def unload(self) -> None:
        self._detector = None

    @property
    def info(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": "onnx-plate-detector",
            "model": self._model,
            "runtime": "open-image-models",
            "runtime_version": self._runtime_version,
            "engine": "fast-alpr",
            "engine_version": self._engine_version,
            "conf_thresh": self._conf_thresh,
            "providers": list(self._providers) if self._providers else None,
            "licence": "MIT (code); model card licence to be recorded before default",
            "weights_committed": False,
        }
