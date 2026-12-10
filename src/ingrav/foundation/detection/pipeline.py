"""Deprecated import path for the detection engine.

Use :mod:`ingrav.foundation.detection.engine` instead.  This alias stays for
one release.
"""

from __future__ import annotations

import warnings

from ingrav.foundation.detection.engine import DetectionPipeline, FrameSource, PipelineConfig

warnings.warn(
    "ingrav.foundation.detection.pipeline moved to "
    "ingrav.foundation.detection.engine; import from engine",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["DetectionPipeline", "FrameSource", "PipelineConfig"]
