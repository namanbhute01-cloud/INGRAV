"""Backend-independent vehicle tracking: local trackers and association."""

from ingrav.capabilities.tracking.association import (
    AssociationCandidate,
    AssociationMode,
    AssociationPolicy,
    AssociationService,
    CameraTopology,
    CameraTransition,
    VehicleTracklet,
    edit_distance,
    normalize_plate,
)
from ingrav.capabilities.tracking.base import LocalTracker
from ingrav.capabilities.tracking.config import (
    TrackerConfigError,
    TrackingSettings,
    load_tracking_settings,
    parse_tracking_settings,
)
from ingrav.capabilities.tracking.factory import create_local_tracker
from ingrav.capabilities.tracking.health import ClockAnomaly, ClockMonitor
from ingrav.capabilities.tracking.iou import IouTracker, TrackedDetection
from ingrav.capabilities.tracking.iou_kalman import KalmanIouTracker
from ingrav.capabilities.tracking.journal import TrackletJournal
from ingrav.capabilities.tracking.tracklets import (
    TrackletBuilder,
    TrackletBuilderSettings,
)

__all__ = [
    "AssociationCandidate",
    "AssociationMode",
    "AssociationPolicy",
    "AssociationService",
    "CameraTopology",
    "CameraTransition",
    "ClockAnomaly",
    "ClockMonitor",
    "IouTracker",
    "KalmanIouTracker",
    "LocalTracker",
    "TrackedDetection",
    "TrackerConfigError",
    "TrackingSettings",
    "TrackletBuilder",
    "TrackletBuilderSettings",
    "TrackletJournal",
    "VehicleTracklet",
    "create_local_tracker",
    "edit_distance",
    "load_tracking_settings",
    "normalize_plate",
    "parse_tracking_settings",
]
