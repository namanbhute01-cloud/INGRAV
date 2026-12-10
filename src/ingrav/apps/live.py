"""Deprecated import path for the live detection helpers.

Use :mod:`ingrav.apps.cli.live` instead.
"""

from __future__ import annotations

import warnings

from ingrav.apps.cli.live import (
    LiveDetectionState,
    LiveDetectionWorker,
    filter_detections,
)

warnings.warn(
    "ingrav.apps.live moved to ingrav.apps.cli.live; import from the cli package",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["LiveDetectionState", "LiveDetectionWorker", "filter_detections"]
