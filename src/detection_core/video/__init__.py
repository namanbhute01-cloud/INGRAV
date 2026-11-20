"""Video sources: RTSP, IP cameras, webcams and recorded files."""

from __future__ import annotations

from detection_core.types import FramePacket
from detection_core.video.rtsp import RTSPSource
from detection_core.video.source import (
    OpenCVVideoSource,
    SourceKind,
    VideoSource,
    VideoSourceError,
    mask_source,
    open_source,
)
from detection_core.video.video_file import VideoFileSource
from detection_core.video.webcam import WebcamSource

__all__ = [
    "FramePacket",
    "OpenCVVideoSource",
    "RTSPSource",
    "SourceKind",
    "VideoFileSource",
    "VideoSource",
    "VideoSourceError",
    "WebcamSource",
    "mask_source",
    "open_source",
]
