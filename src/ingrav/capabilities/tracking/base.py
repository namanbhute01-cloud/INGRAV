"""Local tracker interface shared by camera workers.

A local tracker assigns ids inside one camera only.  It never compares
observations across cameras; global identity is a separate capability.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from ingrav.capabilities.tracking.iou import TrackedDetection
from ingrav.foundation.detection.types import Detection


@runtime_checkable
class LocalTracker(Protocol):
    """Camera-local tracker contract.

    ``now_s`` is a monotonic timestamp from the same process clock for every
    call.  Implementations must be deterministic for the same inputs and must
    never create an id from a detection that is not returned.
    """

    def update(
        self, detections: Sequence[Detection], *, now_s: float
    ) -> tuple[TrackedDetection, ...]:
        """Match detections to tracks and return one result per detection."""
        ...

    def reset(self) -> None:
        """Forget every track and restart ids at 1."""
        ...
