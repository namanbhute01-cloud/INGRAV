"""In-process event-bus interface used by the application and modules."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol


class EventSink(Protocol):
    """Publish a standard event on a topic.

    Topics used by INGRAV: ``vehicle.entered``, ``vehicle.exited``,
    ``plate.updated``, ``plate.confirmed``, ``cargo.observed``, ``event.closed``.
    MQTT can implement the same interface later.
    """

    def publish(self, topic: str, payload: Mapping[str, Any]) -> None:
        """Publish one event without blocking the caller indefinitely."""
        ...
