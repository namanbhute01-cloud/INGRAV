"""Create the configured camera-local tracker.

The factory is intentionally tiny: selection is configuration, never a
side-effect of importing the tracking package.
"""

from __future__ import annotations

from ingrav.capabilities.tracking.base import LocalTracker
from ingrav.capabilities.tracking.config import TrackingSettings
from ingrav.capabilities.tracking.iou import IouTracker
from ingrav.capabilities.tracking.iou_kalman import KalmanIouTracker


def create_local_tracker(settings: TrackingSettings) -> LocalTracker:
    """Build the tracker named by ``settings.kind``.

    ``iou`` keeps the legacy stopgap for comparison runs.  ``kalman_iou`` is
    the production tracker.  Both are per-camera: sharing one instance across
    cameras would mix their ids.
    """
    if settings.kind == "iou":
        return IouTracker(
            iou_threshold=settings.iou_threshold,
            max_age_s=settings.max_age_s,
        )
    return KalmanIouTracker(settings)


__all__ = ["create_local_tracker"]
