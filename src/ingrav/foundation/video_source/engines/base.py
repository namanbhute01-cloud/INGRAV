"""Capture-engine interface for Module 01.

An engine turns bytes into pixels (OpenCV/FFmpeg today, optional PyAV or
GStreamer later).  The source adapters own open/read policy; the engine only
abstracts the decoder.
"""

from __future__ import annotations

from ingrav.contracts.interfaces.video_source import CaptureEngine

__all__ = ["CaptureEngine"]
