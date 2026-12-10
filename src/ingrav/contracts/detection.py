"""Detection contracts shared across module boundaries.

The implemented Module 01/02 path uses :class:`ingrav.contracts.types.Detection`
with full-frame pixel boxes.  :class:`DetectionFrame`, :class:`ModelInfo` and
:class:`RawDetection` are the target provenance shapes for the shared detection
service; they are pure data and import no backend.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime

from ingrav.contracts.region import Box, RegionSpec
from ingrav.contracts.types import Detection

DetectionStatus = str  # "ok" | "skipped_by_gate" | "degraded" | "error"


@dataclass(frozen=True, slots=True)
class RawDetection:
    """A backend-native detection in crop pixels; never leaves postprocess."""

    raw_class: str
    confidence: float
    box: Box

    def __post_init__(self) -> None:
        if not self.raw_class:
            raise ValueError("RawDetection.raw_class must not be empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("RawDetection.confidence must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """Reproducibility metadata for one loaded model."""

    model_id: str
    backend: str
    version: str = ""
    sha256: str | None = None
    device: str = "auto"
    imgsz: int = 0

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ValueError("ModelInfo.model_id must not be empty")
        if not self.backend:
            raise ValueError("ModelInfo.backend must not be empty")


@dataclass(frozen=True, slots=True)
class DetectionFrame:
    """One frame of detections with provenance and timing."""

    camera_id: str
    frame_id: int
    captured_at: datetime
    frame_size: tuple[int, int]
    detections: tuple[Detection, ...]
    model: ModelInfo
    regions: tuple[RegionSpec, ...] = ()
    timing_ms: Mapping[str, float] = field(default_factory=dict)
    status: DetectionStatus = "ok"
    error: str | None = None

    def __post_init__(self) -> None:
        if self.captured_at.tzinfo is None or self.captured_at.utcoffset() is None:
            raise ValueError("DetectionFrame.captured_at must be timezone-aware")
        if self.frame_size[0] <= 0 or self.frame_size[1] <= 0:
            raise ValueError("DetectionFrame.frame_size must be positive")


__all__ = [
    "Box",
    "Detection",
    "DetectionFrame",
    "DetectionStatus",
    "ModelInfo",
    "RawDetection",
    "RegionSpec",
]
