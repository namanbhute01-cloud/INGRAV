"""Deprecated import path for the Mirage backend.

Use :mod:`ingrav.foundation.detection.backends.mirage` instead.
"""

from __future__ import annotations

import warnings

from ingrav.foundation.detection.backends.mirage.backend import MirageBackend, map_mirage_bbox

warnings.warn(
    "ingrav.foundation.detection.backends.mirage_backend moved to "
    "ingrav.foundation.detection.backends.mirage; import from the package",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["MirageBackend", "map_mirage_bbox"]
