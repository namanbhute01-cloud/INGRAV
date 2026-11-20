"""Detection backends and the shared backend contract."""

from __future__ import annotations

from detection_core.detection.base import (
    BackendError,
    BackendInfo,
    BackendUnavailableError,
    DetectionBackend,
    canonical_class,
)
from detection_core.detection.fake import FakeBackend
from detection_core.detection.mirage_backend import MirageBackend
from detection_core.detection.registry import create_backend
from detection_core.detection.yolo_backend import YoloBackend

__all__ = [
    "BackendError",
    "BackendInfo",
    "BackendUnavailableError",
    "DetectionBackend",
    "FakeBackend",
    "MirageBackend",
    "YoloBackend",
    "canonical_class",
    "create_backend",
]
