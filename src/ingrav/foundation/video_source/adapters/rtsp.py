"""RTSP source adapter.

The current capture implementation is shared with every ``cv2.VideoCapture``
source; this module names the RTSP use case so upstream code can depend on it
directly.
"""

from __future__ import annotations

from ingrav.foundation.video_source.adapters.opencv import OpenCVFrameSource

RTSPFrameSource = OpenCVFrameSource

__all__ = ["RTSPFrameSource"]
