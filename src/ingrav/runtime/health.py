"""Health aggregation for modules, cameras and storage.

A component reports a small state string; this module never hides a failure.
The API can expose the raw components as well as the aggregate.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

OK = "ok"
DEGRADED = "degraded"
FAILED = "failed"
STARTING = "starting"
STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class ComponentHealth:
    """One component's last known state."""

    name: str
    state: str
    detail: str | None = None
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "detail": self.detail,
            "updated_at": self.updated_at.isoformat(),
        }


def aggregate_status(states: Mapping[str, str] | list[str]) -> str:
    """Return ``failed``, ``degraded`` or ``ok`` from component states."""
    values = states.values() if isinstance(states, Mapping) else states
    lowered = {str(value).lower() for value in values}
    if lowered & {FAILED, "down", "error"}:
        return FAILED
    if lowered & {DEGRADED, STARTING, "reconnecting", "connecting", STOPPED}:
        return DEGRADED
    return OK


class HealthRegistry:
    """Thread-safe registry of component health."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._components: dict[str, ComponentHealth] = {}

    def set(self, name: str, state: str, detail: str | None = None) -> None:
        if not name:
            raise ValueError("component name must not be empty")
        with self._lock:
            self._components[name] = ComponentHealth(name=name, state=state, detail=detail)

    def get(self, name: str) -> ComponentHealth | None:
        with self._lock:
            return self._components.get(name)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            components = dict(self._components)
        return {
            "status": aggregate_status({key: item.state for key, item in components.items()}),
            "components": {key: item.to_dict() for key, item in components.items()},
        }

    def remove(self, name: str) -> None:
        with self._lock:
            self._components.pop(name, None)


__all__ = [
    "DEGRADED",
    "FAILED",
    "OK",
    "STARTING",
    "STOPPED",
    "ComponentHealth",
    "HealthRegistry",
    "aggregate_status",
]
