"""Build a backend from one model-registry entry.

Selection stays in the registry; this module owns the translation from registry
fields to backend constructor arguments so the app and CLI share one loader.
"""

from __future__ import annotations

from ingrav.foundation.detection.backends.base import DetectionBackend
from ingrav.foundation.detection.backends.registry import create_backend
from ingrav.foundation.detection.registry import ModelEntry
from ingrav.foundation.detection.types import Detection


def backend_for_entry(
    entry: ModelEntry,
    *,
    classes: tuple[str, ...] | None = None,
    conf: float | None = None,
    iou: float | None = None,
    max_det: int | None = None,
    imgsz: int | None = None,
    device: str | None = None,
    fake_detections: list[Detection] | None = None,
) -> DetectionBackend:
    """Instantiate the backend named by *entry* with explicit overrides.

    Mirage is open-vocabulary, so it receives no class list; the live worker
    applies the monitoring policy after inference.  YOLO receives the registry
    classes (or its prompts as a fallback).
    """
    if entry.backend == "mirage":
        return create_backend(
            "mirage",
            classes=(),
            conf=entry.conf if conf is None else conf,
            imgsz=imgsz or entry.imgsz or entry.imgsz_max or 640,
            device=device or entry.device or "auto",
            mirage_weights=entry.weights,
        )
    if entry.backend == "fake":
        return create_backend("fake", fake_detections=fake_detections)
    selected = tuple(classes) if classes is not None else entry.classes_or_prompts
    if entry.iou is None or entry.max_det is None:
        raise ValueError(f"model {entry.model_id!r} requires iou and max_det for the yolo backend")
    return create_backend(
        entry.backend,
        model=entry.weights or "models/weights/vehicle_yolo26n.pt",
        classes=selected,
        conf=entry.conf if conf is None else conf,
        iou=entry.iou,
        max_det=entry.max_det,
        imgsz=imgsz or entry.imgsz or entry.imgsz_max or 640,
        device=device or entry.device or "auto",
    )


__all__ = ["backend_for_entry"]
