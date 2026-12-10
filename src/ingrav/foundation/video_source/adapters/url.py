"""HTTP(S)/MJPEG/HLS/RTMP URL source adapter."""

from __future__ import annotations

from ingrav.foundation.video_source.adapters.opencv import OpenCVFrameSource

URLFrameSource = OpenCVFrameSource

__all__ = ["URLFrameSource"]
