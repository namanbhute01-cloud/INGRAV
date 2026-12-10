"""Recorded video-file source adapter."""

from __future__ import annotations

from ingrav.foundation.video_source.adapters.opencv import OpenCVFrameSource

FileFrameSource = OpenCVFrameSource

__all__ = ["FileFrameSource"]
