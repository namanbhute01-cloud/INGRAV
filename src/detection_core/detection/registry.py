"""Backend factory so the pipeline never imports a model package directly."""

from __future__ import annotations

from pathlib import Path

from detection_core.detection.base import BackendError, DetectionBackend
from detection_core.detection.fake import FakeBackend
from detection_core.detection.mirage_backend import MirageBackend
from detection_core.detection.yolo_backend import YoloBackend
from detection_core.types import Detection

BackendName = str


def create_backend(
    name: BackendName,
    *,
    model: str | Path = "yolo26n.pt",
    classes: tuple[str, ...] = ("truck", "bus", "car"),
    conf: float | None = None,
    imgsz: int = 640,
    device: str = "auto",
    mirage_weights: str | None = None,
    mirage_max_objects: int = 50,
    include_masks: bool = False,
    fake_detections: list[Detection] | None = None,
) -> DetectionBackend:
    """Build a backend by name.

    ``fake`` is intentionally available in the production factory: the CLI and
    downstream modules use it for deterministic pipeline tests.
    """
    key = name.strip().lower()
    if key == "yolo":
        return YoloBackend(
            model_path=model,
            classes=classes,
            conf=0.35 if conf is None else conf,
            imgsz=imgsz,
            device=device,
        )
    if key == "mirage":
        return MirageBackend(
            classes=classes,
            conf=0.10 if conf is None else conf,
            max_objects=mirage_max_objects,
            include_masks=include_masks,
            weights=mirage_weights,
        )
    if key == "fake":
        return FakeBackend(detections=fake_detections)
    raise BackendError(f"unknown detection backend: {name!r} (expected yolo, mirage or fake)")
