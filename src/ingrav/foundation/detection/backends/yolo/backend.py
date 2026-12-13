"""Ultralytics YOLO26n backend.

Ultralytics is imported lazily so the rest of Module 01 (and every unit test)
runs without PyTorch.  Install it with ``pip install -e ".[detect]"``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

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


def _normalise_names(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    if isinstance(names, (list, tuple)):
        return {index: str(value) for index, value in enumerate(names)}
    raise BackendError(f"unsupported model.names type: {type(names).__name__}")


class YoloBackend(DetectionBackend):
    """YOLO detector that runs only on the supplied ROI crop."""

    name = "yolo"

    def __init__(
        self,
        model_path: str | Path = "models/weights/vehicle_yolo26n.pt",
        *,
        classes: tuple[str, ...] = ("truck", "bus", "car"),
        conf: float = 0.35,
        iou: float = 0.50,
        max_det: int = 300,
        imgsz: int = 640,
        device: str = "auto",
    ) -> None:
        if not classes:
            raise ValueError("at least one class name is required")
        if not 0.0 < conf <= 1.0:
            raise ValueError("conf must be in (0, 1]")
        if not 0.0 < iou <= 1.0:
            raise ValueError("iou must be in (0, 1]")
        if not 0 < max_det <= 10_000:
            raise ValueError("max_det must be in [1, 10000]")
        if imgsz <= 0 or imgsz % 32:
            raise ValueError("imgsz must be a positive multiple of 32")
        self._model_path = str(model_path)
        self._classes = tuple(name.strip().lower() for name in classes)
        self._conf = conf
        self._iou = iou
        self._max_det = max_det
        self._imgsz = imgsz
        self._device = device
        self._model: Any | None = None
        self._class_ids: dict[int, str] = {}
        self._package_version = "unknown"
        self._model_task: str | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def info(self) -> BackendInfo:
        return BackendInfo(
            name=self.name,
            model=self._model_path,
            device=self._device,
            classes=self._classes,
            extra={
                "ultralytics": self._package_version,
                "task": self._model_task,
                "conf": self._conf,
                "iou": self._iou,
                "max_det": self._max_det,
                "imgsz": self._imgsz,
                "resolved_class_ids": dict(self._class_ids),
            },
        )

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import ultralytics
            from ultralytics import YOLO  # type: ignore[attr-defined]
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise BackendUnavailableError(
                'ultralytics is not installed; run pip install -e ".[detect]"'
            ) from exc

        self._package_version = str(getattr(ultralytics, "__version__", "unknown"))
        try:
            model = YOLO(self._model_path)
        except Exception as exc:
            raise BackendError(f"cannot load YOLO model {self._model_path}: {exc}") from exc
        task = getattr(model, "task", None)
        self._model_task = str(task) if task is not None else None
        if self._model_task is not None and self._model_task != "detect":
            raise BackendError(
                f"YOLO model {self._model_path} has task {self._model_task!r}; "
                "the vehicle detector requires task 'detect'"
            )
        names = _normalise_names(getattr(model, "names", {}))
        self._class_ids = self._resolve_class_ids(names)
        self._model = model
        LOGGER.info(
            "YOLO loaded: model=%s version=%s task=%s classes=%s device=%s "
            "conf=%.3f iou=%.3f max_det=%d imgsz=%d",
            self._model_path,
            self._package_version,
            self._model_task,
            self._class_ids,
            self._device,
            self._conf,
            self._iou,
            self._max_det,
            self._imgsz,
        )

    def _resolve_class_ids(self, names: dict[int, str]) -> dict[int, str]:
        resolved: dict[int, str] = {}
        lookup = {value.strip().lower(): key for key, value in names.items()}
        missing: list[str] = []
        for target in self._classes:
            class_id = lookup.get(target)
            if class_id is None:
                missing.append(target)
                continue
            resolved[class_id] = target
        if missing:
            LOGGER.warning("YOLO model has no class(es) %s; available=%s", missing, names)
        if not resolved:
            raise BackendError(
                f"none of the configured classes {self._classes} exist in model.names"
            )
        return resolved

    def detect(self, image_bgr: FrameImage, *, imgsz: int | None = None) -> list[Detection]:
        model = self._model
        if model is None:
            raise BackendError("YOLO backend is not loaded")
        size = imgsz or self._imgsz
        device = None if self._device == "auto" else self._device
        try:
            results = model.predict(
                source=image_bgr,
                imgsz=size,
                conf=self._conf,
                iou=self._iou,
                max_det=self._max_det,
                classes=sorted(self._class_ids),
                device=device,
                verbose=False,
            )
        except Exception as exc:
            raise BackendError(f"YOLO inference failed: {exc}") from exc

        detections: list[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            class_ids = boxes.cls.cpu().numpy().astype(int)
            for raw_box, score, class_id in zip(xyxy, confs, class_ids, strict=True):
                raw_name = self._class_ids.get(int(class_id), str(class_id))
                canonical = canonical_class(raw_name, self._classes)
                if canonical is None:
                    continue
                x0, y0, x1, y1 = (round(float(value)) for value in raw_box)
                if x1 <= x0 or y1 <= y0:
                    continue
                detections.append(
                    Detection(
                        box=PRect(x0, y0, x1, y1),
                        conf=float(score),
                        class_name=canonical,
                        class_id=int(class_id),
                        raw_name=raw_name,
                    )
                )
        return detections

    def unload(self) -> None:
        self._model = None
        self._class_ids = {}
