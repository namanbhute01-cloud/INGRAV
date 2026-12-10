"""Deprecated import path for detection/model-run repositories.

Use :mod:`ingrav.foundation.storage.database.detections` instead.
"""

from __future__ import annotations

import warnings

from ingrav.foundation.storage.database.detections import (
    DetectionRepository,
    DetectionRow,
    ModelRun,
    ModelRunRepository,
)

warnings.warn(
    "ingrav.foundation.storage.detections moved to "
    "ingrav.foundation.storage.database.detections; import from the database package",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["DetectionRepository", "DetectionRow", "ModelRun", "ModelRunRepository"]
