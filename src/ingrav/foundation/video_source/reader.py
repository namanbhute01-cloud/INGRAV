"""Deprecated import path for the threaded frame reader.

Use :mod:`ingrav.foundation.video_source.manager` instead.  This alias stays
for one release.
"""

from __future__ import annotations

import warnings

from ingrav.foundation.video_source.manager import (
    FramePacket,
    FrameReader,
    ReaderHealth,
    ReaderState,
)
from ingrav.foundation.video_source.reconnect import DEFAULT_BACKOFF_S

warnings.warn(
    "ingrav.foundation.video_source.reader moved to "
    "ingrav.foundation.video_source.manager; import from manager",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "DEFAULT_BACKOFF_S",
    "FramePacket",
    "FrameReader",
    "ReaderHealth",
    "ReaderState",
]
