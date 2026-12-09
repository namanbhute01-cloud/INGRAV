"""Video sources: RTSP, IP cameras, webcams and recorded files."""

from __future__ import annotations

from ingrav.contracts.frames import FramePacket
from ingrav.foundation.video_source.core.rtsp import RTSPSource
from ingrav.foundation.video_source.core.source import (
    OpenCVVideoSource,
    SourceKind,
    VideoSource,
    VideoSourceError,
    mask_source,
    open_source,
)
from ingrav.foundation.video_source.core.video_file import VideoFileSource
from ingrav.foundation.video_source.core.webcam import WebcamSource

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
