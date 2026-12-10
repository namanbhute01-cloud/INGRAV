"""OpenCV/FFmpeg capture engine.

All shipped adapters currently share this engine.  Keeping the import surface
here lets an optional PyAV or GStreamer engine be added without moving source
configuration or the threaded manager.
"""

from __future__ import annotations

from ingrav.foundation.video_source.adapters.opencv import (
    OpenCVFrameSource,
    create_source,
)
from ingrav.foundation.video_source.core.source import OpenCVVideoSource

OpenCVEngineSource = OpenCVFrameSource

__all__ = ["OpenCVEngineSource", "OpenCVFrameSource", "OpenCVVideoSource", "create_source"]
