"""Shared immutable value objects for the V0.1 pipeline.

The classes in this module are deliberately free of I/O, clocks and model
imports so they can be used from pure logic and from the inference loop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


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
    """In-memory event record; persisted by the S4 event manager."""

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
