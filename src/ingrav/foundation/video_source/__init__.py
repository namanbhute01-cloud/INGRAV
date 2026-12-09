"""Module 01 — video acquisition only.

Sources deliver frames; this package never imports a detector, storage or the
application.  Both the low-level one-shot reader and the threaded latest-frame
reader are exported here so other layers have one stable import surface.
"""

from __future__ import annotations

from ingrav.foundation.video_source.core import (
    OpenCVVideoSource,
    RTSPSource,
    VideoFileSource,
    VideoSource,
    VideoSourceError,
    WebcamSource,
)
from ingrav.foundation.video_source.reader import (
    FramePacket,
    FrameReader,
    ReaderHealth,
    ReaderState,
)
from ingrav.foundation.video_source.stream import (
    FrameImage,
    FrameSource,
    FrameSourceError,
    ImageDirectoryFrameSource,
    OpenCVFrameSource,
    PushFrameSource,
    create_source,
)

__all__ = [
    "FrameImage",
    "FramePacket",
    "FrameReader",
    "FrameSource",
    "FrameSourceError",
    "ImageDirectoryFrameSource",
    "OpenCVFrameSource",
    "OpenCVVideoSource",
    "PushFrameSource",
    "RTSPSource",
    "ReaderHealth",
    "ReaderState",
    "VideoFileSource",
    "VideoSource",
    "VideoSourceError",
    "WebcamSource",
    "create_source",
]
