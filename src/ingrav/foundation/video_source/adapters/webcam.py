"""Webcam source adapter (OpenCV backend per operating system)."""

from __future__ import annotations

from ingrav.foundation.video_source.adapters.opencv import OpenCVFrameSource

WebcamFrameSource = OpenCVFrameSource

__all__ = ["WebcamFrameSource"]
