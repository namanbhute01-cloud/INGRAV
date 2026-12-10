"""Deprecated import path for the YOLO backend.

Use :mod:`ingrav.foundation.detection.backends.yolo` instead.
"""

from __future__ import annotations

import warnings

from ingrav.foundation.detection.backends.yolo.backend import YoloBackend

warnings.warn(
    "ingrav.foundation.detection.backends.yolo_backend moved to "
    "ingrav.foundation.detection.backends.yolo; import from the package",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["YoloBackend"]
