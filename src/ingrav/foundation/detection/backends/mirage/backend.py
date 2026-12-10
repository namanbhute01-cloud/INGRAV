"""Cactus Compute Mirage backend.

Mirage is an open-vocabulary vision model.  Boxes come back on a 0-1000
coordinate scale relative to the input crop; this backend converts them to
crop pixels so the shared pipeline can map them to the full frame.

Install the optional runtime with ``pip install -e ".[mirage]"``.
"""

from __future__ import annotations

import logging
from typing import Any

import cv2

from ingrav.contracts.types import PRect
from ingrav.foundation.detection.backends.base import (
    BackendError,
    BackendInfo,
    BackendUnavailableError,
    DetectionBackend,
    canonical_class,
)
from ingrav.foundation.detection.types import Detection, FrameImage

LOGGER = logging.getLogger(__name__)


def map_mirage_bbox(
    bbox: list[float] | tuple[float, ...],
    width: int,
    height: int,
) -> PRect | None:
    """Convert a Mirage 0-1000 box to integer crop pixels.

    Returns ``None`` for malformed or degenerate boxes.  Coordinates are
    clamped to the crop, so a model box touching an edge cannot escape the
    inference area.
    """
    if len(bbox) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    px0 = round(min(max(x0, 0.0), 1000.0) * width / 1000.0)
    py0 = round(min(max(y0, 0.0), 1000.0) * height / 1000.0)
    px1 = round(min(max(x1, 0.0), 1000.0) * width / 1000.0)
    py1 = round(min(max(y1, 0.0), 1000.0) * height / 1000.0)
    if px1 <= px0 or py1 <= py0:
        return None
    return PRect(px0, py0, px1, py1)


class MirageBackend(DetectionBackend):
    """Local Mirage detector using Cactus's Python runtime."""

    name = "mirage"

    def __init__(
        self,
        *,
        classes: tuple[str, ...] = ("truck", "bus", "car"),
        conf: float = 0.10,
        max_objects: int = 50,
        include_masks: bool = False,
        mask_format: str = "polygons",
        weights: str | None = None,
    ) -> None:
        if not 0.0 <= conf <= 1.0:
            raise ValueError("conf must be in [0, 1]")
        if not 1 <= max_objects <= 500:
            raise ValueError("max_objects must be in [1, 500]")
        self._classes = tuple(name.strip().lower() for name in classes)
        self._conf = conf
        self._max_objects = max_objects
        self._include_masks = include_masks
        self._mask_format = mask_format
        self._weights = weights
        self._cactus: Any | None = None
        self._vision: Any | None = None
        self._version = "unknown"

    @property
    def loaded(self) -> bool:
        return self._vision is not None

    @property
    def info(self) -> BackendInfo:
        return BackendInfo(
            name=self.name,
            model="Cactus-Compute/mirage",
            device="cpu",
            classes=self._classes,
            extra={
                "cactus_compute": self._version,
                "conf": self._conf,
                "max_objects": self._max_objects,
                "masks": self._include_masks,
                "weights": self._weights,
            },
        )

    def load(self) -> None:
        if self._vision is not None:
            return
        try:
            import cactus
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise BackendUnavailableError(
                'cactus-compute is not installed; run pip install -e ".[mirage]"'
            ) from exc

        self._version = str(getattr(cactus, "__version__", "unknown"))
        try:
            vision = cactus.Mirage(weights=self._weights) if self._weights else cactus.Mirage()
        except Exception as exc:
            raise BackendError(f"cannot load Mirage weights: {exc}") from exc
        self._cactus = cactus
        self._vision = vision
        LOGGER.info(
            "Mirage loaded: version=%s classes=%s conf=%.2f max_objects=%d",
            self._version,
            self._classes,
            self._conf,
            self._max_objects,
        )

    def detect(self, image_bgr: FrameImage, *, imgsz: int | None = None) -> list[Detection]:
        del imgsz  # Mirage uses its own fixed vision encoder resolution.
        vision = self._vision
        if vision is None:
            raise BackendError("Mirage backend is not loaded")
        height, width = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        fields = ["bbox", "score"]
        if self._include_masks:
            fields.append("mask")
        options: dict[str, Any] = {
            "sections": ["objects"],
            "fields": fields,
            "conf": self._conf,
            "max_objects": self._max_objects,
        }
        if self._include_masks:
            options["mask_format"] = self._mask_format
        try:
            result = vision.describe(rgb, **options)
        except Exception as exc:
            raise BackendError(f"Mirage inference failed: {exc}") from exc

        detections: list[Detection] = []
        for item in result.get("objects", []) or []:
            if not isinstance(item, dict):
                continue
            raw_name = str(item.get("name", "")).strip()
            if not raw_name:
                continue
            canonical = canonical_class(raw_name, self._classes)
            if canonical is None:
                continue
            box = map_mirage_bbox(item.get("bbox", []), width, height)
            if box is None:
                continue
            try:
                score = float(item.get("score", 0.0))
            except (TypeError, ValueError):
                continue
            if not 0.0 <= score <= 1.0:
                continue
            detections.append(
                Detection(
                    box=box,
                    conf=score,
                    class_name=canonical,
                    raw_name=raw_name,
                    raw=item,
                )
            )
        return detections

    def unload(self) -> None:
        self._vision = None
        self._cactus = None
