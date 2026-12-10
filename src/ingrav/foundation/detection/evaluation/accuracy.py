"""Deprecated import path for accuracy helpers.

Use :mod:`ingrav.foundation.detection.evaluation.metrics` instead.
"""

from __future__ import annotations

import warnings

from ingrav.foundation.detection.evaluation.metrics import (
    AccuracyAccumulator,
    AccuracyReport,
    FrameMatch,
    GroundTruth,
    match_frame,
    parse_ground_truth,
)

warnings.warn(
    "ingrav.foundation.detection.evaluation.accuracy moved to "
    "ingrav.foundation.detection.evaluation.metrics; import from metrics",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "AccuracyAccumulator",
    "AccuracyReport",
    "FrameMatch",
    "GroundTruth",
    "match_frame",
    "parse_ground_truth",
]
