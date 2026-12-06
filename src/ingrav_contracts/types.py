"""Pure shared value objects for INGRAV.

Coordinates are full-frame pixels unless a type says otherwise.  All
timestamps are timezone-aware UTC timestamps.  Nothing in this module performs
I/O, reads a clock or imports a model/runtime package.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class NRect:
    """Normalised rectangle: fractions of the frame, origin at top-left."""

    x: float
    y: float
    w: float
    h: float

    def __post_init__(self) -> None:
        values = (self.x, self.y, self.w, self.h)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("NRect values must be finite")
        if self.w < 0 or self.h < 0:
            raise ValueError("NRect width and height must be non-negative")

    @property
    def x1(self) -> float:
        """Right edge (exclusive)."""
        return self.x + self.w

    @property
    def y1(self) -> float:
        """Bottom edge (exclusive)."""
        return self.y + self.h


@dataclass(frozen=True, slots=True)
class PRect:
    """Integer pixel rectangle in the current frame, origin at top-left."""

    x0: int
    y0: int
    x1: int
    y1: int

    def __post_init__(self) -> None:
        if not all(isinstance(value, int) for value in (self.x0, self.y0, self.x1, self.y1)):
            raise TypeError("PRect coordinates must be integers")
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("PRect requires x1 >= x0 and y1 >= y0")

    @property
    def w(self) -> int:
        """Width in pixels."""
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        """Height in pixels."""
        return self.y1 - self.y0

    @property
    def area(self) -> int:
        """Area in square pixels."""
        return self.w * self.h

    @property
    def center(self) -> tuple[float, float]:
        """Centre point as floating-point pixel coordinates."""
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)


@dataclass(frozen=True, slots=True)
class Box:
    """Floating-point full-frame box used by cross-module contracts.

    Module code may keep using :class:`PRect` internally; this type exists for
    contracts that must not depend on an integer pixel grid.
    """

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        values = (self.x0, self.y0, self.x1, self.y1)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Box values must be finite")
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("Box requires x1 >= x0 and y1 >= y0")

    @property
    def width(self) -> float:
        """Box width."""
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        """Box height."""
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        """Box area."""
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        """Centre point."""
        return ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    @classmethod
    def from_prect(cls, rect: PRect) -> Box:
        """Convert an integer pixel rectangle."""
        return cls(float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))

    def to_prect(self) -> PRect:
        """Round to the nearest integer pixel rectangle."""
        return PRect(
            round(self.x0),
            round(self.y0),
            round(self.x1),
            round(self.y1),
        )


@dataclass(frozen=True, slots=True)
class OverlapMetrics:
    """Overlap between a detection box and the trigger zone."""

    box_in: float
    zone_cov: float
    inter_area: int
    box_area: int
    zone_area: int

    def __post_init__(self) -> None:
        for name, value in (("box_in", self.box_in), ("zone_cov", self.zone_cov)):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a finite fraction in [0, 1]")


@dataclass(frozen=True, slots=True)
class Detection:
    """One detector output mapped to full-frame coordinates."""

    box: PRect
    conf: float
    class_name: str
    class_id: int | None = None
    track_id: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.conf) or not 0.0 <= self.conf <= 1.0:
            raise ValueError("Detection.conf must be a finite fraction in [0, 1]")
        if not self.class_name:
            raise ValueError("Detection.class_name must not be empty")

    @property
    def confidence(self) -> float:
        """Alias used by the cross-module contract."""
        return self.conf

    def to_box(self) -> Box:
        """Return the floating-point contract box."""
        return Box.from_prect(self.box)


@dataclass(frozen=True, slots=True)
class TrackObs:
    """A tracked observation handed to the per-track state machine."""

    track_id: int
    box: PRect
    conf: float
    class_name: str
    metrics: OverlapMetrics


class EventStatus(str, Enum):
    """Lifecycle state stored with an event row."""

    OPEN = "open"
    CLOSED = "closed"


class CloseReason(str, Enum):
    """Why an event was finalised."""

    EXITED = "exited"
    LOST = "lost"
    ROI_CHANGED = "roi_changed"
    SOURCE_DISCONNECTED = "source_disconnected"
    SHUTDOWN = "shutdown"


@dataclass(slots=True)
class Event:
    """In-memory event record; persisted by the M04 event manager."""

    camera_id: str
    track_id: int
    class_name: str
    t_enter: datetime
    roi_version: int
    event_id: int | None = None
    t_confirmed: datetime | None = None
    t_exit: datetime | None = None
    dwell_s: float | None = None
    max_conf: float = 0.0
    inside_frames: int = 0
    bbox_best: PRect | None = None
    status: EventStatus = EventStatus.OPEN
    close_reason: CloseReason | None = None
    snapshots: dict[str, str] = field(default_factory=dict)
    plate: str | None = None


def _require_aware(ts: datetime, field_name: str) -> None:
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")


@dataclass(frozen=True, slots=True)
class TrackedVehicle:
    """A vehicle with a stable track id (M01 stopgap or M03 output)."""

    camera_id: str
    frame_seq: int
    ts: datetime
    track_id: int
    class_name: str
    confidence: float
    box: PRect

    def __post_init__(self) -> None:
        if not self.camera_id:
            raise ValueError("TrackedVehicle.camera_id must not be empty")
        if self.frame_seq < 0:
            raise ValueError("TrackedVehicle.frame_seq must be >= 0")
        _require_aware(self.ts, "TrackedVehicle.ts")
        if self.track_id < 0:
            raise ValueError("TrackedVehicle.track_id must be >= 0")
        if not self.class_name:
            raise ValueError("TrackedVehicle.class_name must not be empty")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("TrackedVehicle.confidence must be in [0, 1]")
        if self.box.w <= 0 or self.box.h <= 0:
            raise ValueError("TrackedVehicle.box must have positive area")


@dataclass(frozen=True, slots=True, eq=False)
class FrameRef:
    """Handle to a full-resolution frame.

    ``image_bgr`` is a read-only view; modules must not mutate it.  Holding a
    frame keeps its memory alive, so queues that carry ``FrameRef`` must be
    bounded (the app uses a small drop-oldest queue).
    """

    camera_id: str
    frame_seq: int
    ts: datetime
    image_bgr: NDArray[np.uint8]

    def __post_init__(self) -> None:
        if not self.camera_id:
            raise ValueError("FrameRef.camera_id must not be empty")
        if self.frame_seq < 0:
            raise ValueError("FrameRef.frame_seq must be >= 0")
        _require_aware(self.ts, "FrameRef.ts")
        image = self.image_bgr
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"FrameRef image must be (H, W, 3), got {image.shape}")
        if image.dtype != np.uint8:
            raise ValueError(f"FrameRef image must be uint8, got {image.dtype}")
        if image.shape[0] <= 0 or image.shape[1] <= 0:
            raise ValueError("FrameRef image dimensions must be > 0")


class PlateStatus(str, Enum):
    """Lifecycle of a plate reading or registry record."""

    CONFIRMED = "confirmed"
    PROVISIONAL = "provisional"
    UNREADABLE = "unreadable"
    MANUAL = "manual"


@dataclass(frozen=True, slots=True)
class PlateQuality:
    """Measured quality of one plate crop plus the gate decision."""

    width_px: int
    height_px: int
    sharpness: float
    brightness: float
    aspect: float
    passed: bool
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.width_px < 0 or self.height_px < 0:
            raise ValueError("plate dimensions must be >= 0")
        if not math.isfinite(self.sharpness) or self.sharpness < 0.0:
            raise ValueError("sharpness must be finite and >= 0")
        if not math.isfinite(self.brightness) or not 0.0 <= self.brightness <= 255.0:
            raise ValueError("brightness must be in [0, 255]")
        if not math.isfinite(self.aspect) or self.aspect < 0.0:
            raise ValueError("aspect must be finite and >= 0")
        if self.passed and self.reasons:
            raise ValueError("a passed quality cannot carry rejection reasons")
        if not self.passed and not self.reasons:
            raise ValueError("a rejected quality must carry at least one reason")


@dataclass(frozen=True, slots=True)
class PlateDetection:
    """One plate detector output in region/full-frame pixels."""

    box: PRect
    confidence: float
    label: str = "plate"

    def __post_init__(self) -> None:
        if self.box.w <= 0 or self.box.h <= 0:
            raise ValueError("PlateDetection.box must have positive area")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("PlateDetection.confidence must be in [0, 1]")
        if not self.label:
            raise ValueError("PlateDetection.label must not be empty")


@dataclass(frozen=True, slots=True)
class OcrResult:
    """One OCR result for a plate crop."""

    text: str
    confidence: float
    char_confidences: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("OcrResult.confidence must be in [0, 1]")
        if any(not 0.0 <= value <= 1.0 for value in self.char_confidences):
            raise ValueError("OcrResult.char_confidences must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class PlateObservation:
    """One per-frame plate observation for a vehicle track."""

    camera_id: str
    frame_seq: int
    ts: datetime
    track_id: int | None
    plate_box: PRect
    det_confidence: float
    text_raw: str
    text_norm: str
    ocr_confidence: float
    quality: PlateQuality
    crop_ref: str | None = None
    valid_format: str = "none"

    def __post_init__(self) -> None:
        if not self.camera_id:
            raise ValueError("PlateObservation.camera_id must not be empty")
        if self.frame_seq < 0:
            raise ValueError("PlateObservation.frame_seq must be >= 0")
        _require_aware(self.ts, "PlateObservation.ts")
        if self.plate_box.w <= 0 or self.plate_box.h <= 0:
            raise ValueError("PlateObservation.plate_box must have positive area")
        for name, value in (
            ("det_confidence", self.det_confidence),
            ("ocr_confidence", self.ocr_confidence),
        ):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"PlateObservation.{name} must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class PlateReading:
    """Aggregated best answer for one vehicle track."""

    track_id: int
    text_final: str | None
    confidence: float
    status: PlateStatus
    valid_format: str
    frames_used: int
    agreement: float
    alternatives: tuple[tuple[str, float], ...] = ()
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    best_plate_crop: str | None = None
    best_vehicle_crop: str | None = None

    def __post_init__(self) -> None:
        if self.track_id < 0:
            raise ValueError("PlateReading.track_id must be >= 0")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("PlateReading.confidence must be in [0, 1]")
        if not math.isfinite(self.agreement) or not 0.0 <= self.agreement <= 1.0:
            raise ValueError("PlateReading.agreement must be in [0, 1]")
        if self.frames_used < 0:
            raise ValueError("PlateReading.frames_used must be >= 0")
        if self.first_seen is not None:
            _require_aware(self.first_seen, "PlateReading.first_seen")
        if self.last_seen is not None:
            _require_aware(self.last_seen, "PlateReading.last_seen")


@dataclass(frozen=True, slots=True)
class PlateRecord:
    """One row in the plate registry (the operator's plate list)."""

    plate_id: int
    camera_id: str
    text_auto: str | None
    text_final: str | None
    status: PlateStatus
    confidence: float
    sightings: int
    track_ids: tuple[int, ...]
    first_seen: datetime
    last_seen: datetime
    vehicle_class: str | None = None
    event_id: int | None = None
    alternatives: tuple[tuple[str, float], ...] = ()
    best_plate_crop: str | None = None
    best_vehicle_crop: str | None = None
    possible_duplicate_of: int | None = None
    corrected_by: str | None = None
    corrected_at: datetime | None = None
    merged_into: int | None = None

    def __post_init__(self) -> None:
        if self.plate_id < 0:
            raise ValueError("PlateRecord.plate_id must be >= 0")
        if not self.camera_id:
            raise ValueError("PlateRecord.camera_id must not be empty")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("PlateRecord.confidence must be in [0, 1]")
        if self.sightings < 1:
            raise ValueError("PlateRecord.sightings must be >= 1")
        _require_aware(self.first_seen, "PlateRecord.first_seen")
        _require_aware(self.last_seen, "PlateRecord.last_seen")
        if self.corrected_at is not None:
            _require_aware(self.corrected_at, "PlateRecord.corrected_at")
