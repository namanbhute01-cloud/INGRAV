"""In-process event-bus interface used by the application and modules."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from ingrav.contracts.types import PRect


class DetectedBox(Protocol):
    """The detection fields the zone lifecycle needs."""

    @property
    def box(self) -> PRect:
        """Full-frame box in pixels."""
        ...

    @property
    def conf(self) -> float:
        """Detector confidence in [0, 1]."""
        ...

    @property
    def class_name(self) -> str:
        """Detector class name as reported."""
        ...


class TrackedObject(Protocol):
    """A tracker result, structurally compatible with each tracker module."""

    @property
    def track_id(self) -> int:
        """Stable id assigned by the tracker."""
        ...

    @property
    def detection(self) -> DetectedBox:
        """Latest detection for the track."""
        ...


class EventSink(Protocol):
    """Publish a standard event on a topic.

    Topics used by INGRAV: ``vehicle.entered``, ``vehicle.exited``,
    ``plate.updated``, ``plate.confirmed``, ``cargo.observed``, ``event.closed``.
    MQTT can implement the same interface later.
    """

    def publish(self, topic: str, payload: Mapping[str, Any]) -> None:
        """Publish one event without blocking the caller indefinitely."""
        ...
