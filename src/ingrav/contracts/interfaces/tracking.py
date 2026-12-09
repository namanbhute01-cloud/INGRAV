"""Vehicle tracker interface (M03 will provide the production implementation)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any, Protocol

from ..types import TrackedVehicle


class VehicleTracker(Protocol):
    """Backend-agnostic tracker returning stable vehicle ids."""

    def update(
        self,
        detections: Sequence[Any],
        *,
        ts: datetime,
    ) -> list[TrackedVehicle]:
        """Associate detections with tracks and return tracked vehicles."""
        ...

    def reset(self) -> None:
        """Forget every track."""
        ...
