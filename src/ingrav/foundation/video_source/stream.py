"""Deprecated import path for source adapters.

Use :mod:`ingrav.foundation.video_source.adapters` (or the narrow per-type
modules) instead.  This alias stays for one release.
"""

from __future__ import annotations

import warnings

from ingrav.foundation.video_source.adapters.base import (
    FrameImage,
    FrameSource,
    FrameSourceError,
)
from ingrav.foundation.video_source.adapters.opencv import (
    ImageDirectoryFrameSource,
    OpenCVFrameSource,
    PushFrameSource,
    create_source,
)

warnings.warn(
    "ingrav.foundation.video_source.stream moved to "
    "ingrav.foundation.video_source.adapters; import from the adapters package",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "FrameImage",
    "FrameSource",
    "FrameSourceError",
    "ImageDirectoryFrameSource",
    "OpenCVFrameSource",
    "PushFrameSource",
    "create_source",
]
