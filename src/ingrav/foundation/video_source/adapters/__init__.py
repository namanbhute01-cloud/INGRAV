"""Source adapters implemented on top of :mod:`cv2.VideoCapture`.

The same implementation serves webcam, RTSP, URL, file and image-directory
inputs; per-type modules re-export it so call sites can depend on the narrow
name they use while the OpenCV capture logic stays in one place.
"""

from __future__ import annotations

from ingrav.foundation.video_source.adapters.base import FrameImage, FrameSource, FrameSourceError
from ingrav.foundation.video_source.adapters.opencv import (
    ImageDirectoryFrameSource,
    OpenCVFrameSource,
    PushFrameSource,
    create_source,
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
