"""Detection backends and the shared backend contract."""

from __future__ import annotations

from ingrav.foundation.detection.backends.base import (
    BackendError,
    BackendInfo,
    BackendUnavailableError,
    DetectionBackend,
    canonical_class,
)
from ingrav.foundation.detection.backends.fake import FakeBackend
from ingrav.foundation.detection.backends.mirage_backend import MirageBackend
from ingrav.foundation.detection.backends.registry import create_backend
from ingrav.foundation.detection.backends.yolo_backend import YoloBackend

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
