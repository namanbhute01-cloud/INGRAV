"""Mirage open-vocabulary plate detector (zero-training baseline).

Mirage is a local vision model exposed by the Cactus runtime.  It returns
objects on a 0-1000 crop-relative scale, which this adapter converts to region
pixels.  The plate class is selected from the model's open-vocabulary labels;
no plate weights are trained or downloaded here.

The runtime is slow on CPU (tens of seconds per crop on the development
laptop), so this backend is a comparison baseline, not the default.  Install
it with ``pip install -e ".[mirage]"``.
"""

from __future__ import annotations

import math
from importlib import metadata
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from ingrav.capabilities.anpr.detect.base import PlateDetector
from ingrav.capabilities.anpr.errors import DetectorError
from ingrav.contracts.types import PlateDetection, PRect

MIN_SIDE = 8

_PLATE_LABELS = frozenset(
    {
        "license plate",
        "licence plate",
        "licensing plate",
        "number plate",
        "registration plate",
        "plate",
    }
)


def _version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "unknown"


def is_plate_label(name: object) -> bool:
    """True when an open-vocabulary label names a plate.

    Separators and case are ignored so ``license_plate``, ``Number-Plate`` and
    ``number plate`` all match.  Unknown labels such as ``car`` or ``bumper``
    are rejected.
    """
    text = " ".join(str(name).strip().lower().replace("_", " ").replace("-", " ").split())
    return text in _PLATE_LABELS


def map_mirage_bbox(
    bbox: object,
    width: int,
    height: int,
) -> PRect | None:
    """Convert a Mirage 0-1000 box to clamped integer region pixels."""
    if width <= 0 or height <= 0 or not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
        return None
    px0 = round(min(max(x0, 0.0), 1000.0) * width / 1000.0)
    py0 = round(min(max(y0, 0.0), 1000.0) * height / 1000.0)
    px1 = round(min(max(x1, 0.0), 1000.0) * width / 1000.0)
    py1 = round(min(max(y1, 0.0), 1000.0) * height / 1000.0)
    if px1 <= px0 or py1 <= py0:
        return None
    return PRect(px0, py0, px1, py1)


def _validate_image(image_bgr: NDArray[np.uint8], backend: str) -> None:
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"{backend} expects (H, W, 3), got {image_bgr.shape}")
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"{backend} expects uint8, got {image_bgr.dtype}")


class MiragePlateDetector(PlateDetector):
    """Open-vocabulary plate detector using Cactus Mirage."""

    name = "mirage"

    def __init__(
        self,
        *,
        conf: float = 0.10,
        max_objects: int = 20,
        weights: str | None = None,
    ) -> None:
        if not 0.0 <= conf <= 1.0:
            raise ValueError("Mirage conf must be in [0, 1]")
        if not 1 <= max_objects <= 500:
            raise ValueError("Mirage max_objects must be in [1, 500]")
        if weights is not None and not weights.strip():
            raise ValueError("Mirage weights must be a non-empty path or None")
        self._conf = conf
        self._max_objects = max_objects
        self._weights = weights
        self._vision: Any | None = None
        self._version = _version("cactus-compute")

    @property
    def loaded(self) -> bool:
        return self._vision is not None

    def load(self) -> None:
        if self._vision is not None:
            return
        try:
            import cactus
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise DetectorError('Mirage is not installed; run pip install -e ".[mirage]"') from exc

        self._version = str(getattr(cactus, "__version__", self._version))
        try:
            self._vision = (
                cactus.Mirage(weights=self._weights) if self._weights else cactus.Mirage()
            )
        except Exception as exc:
            raise DetectorError(f"cannot load Mirage plate detector: {exc}") from exc

    def detect(
        self,
        image_bgr: NDArray[np.uint8],
        *,
        imgsz: int | None = None,
    ) -> list[PlateDetection]:
        del imgsz  # Mirage uses its own fixed vision encoder resolution.
        _validate_image(image_bgr, "Mirage plate detector")
        vision = self._vision
        if vision is None:
            raise DetectorError("Mirage plate detector is not loaded")
        height, width = image_bgr.shape[:2]
        if min(width, height) < MIN_SIDE:
            return []

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        options = {
            "sections": ["objects"],
            "fields": ["bbox", "score"],
            "conf": self._conf,
            "max_objects": self._max_objects,
        }
        try:
            result = vision.describe(rgb, options=options)
        except Exception as exc:
            raise DetectorError(f"Mirage plate inference failed: {exc}") from exc

        raw_objects = result.get("objects", []) if isinstance(result, dict) else []
        detections: list[PlateDetection] = []
        for item in raw_objects or []:
            if not isinstance(item, dict) or not is_plate_label(item.get("name")):
                continue
            box = map_mirage_bbox(item.get("bbox"), width, height)
            if box is None:
                continue
            try:
                confidence = float(item.get("score", 0.0))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                continue
            detections.append(PlateDetection(box=box, confidence=confidence, label="plate"))
        return detections

    def unload(self) -> None:
        self._vision = None

    @property
    def info(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": "open-vocabulary-plate-detector",
            "model": "Cactus-Compute/mirage",
            "runtime": "cactus-compute",
            "runtime_version": self._version,
            "conf": self._conf,
            "max_objects": self._max_objects,
            "weights": self._weights,
            "licence": "Apache-2.0 (runtime); model card to be recorded before default",
            "weights_committed": False,
            "unmeasured_accuracy": True,
        }
