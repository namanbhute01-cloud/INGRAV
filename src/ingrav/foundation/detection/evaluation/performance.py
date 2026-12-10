"""Deprecated import path for latency/process sampling.

Use :mod:`ingrav.foundation.detection.evaluation.benchmark` instead.
"""

from __future__ import annotations

import warnings

from ingrav.foundation.detection.evaluation.benchmark import (
    LatencyStats,
    cpu_seconds,
    finite_or_zero,
    peak_rss_mb,
    rss_mb,
)

warnings.warn(
    "ingrav.foundation.detection.evaluation.performance moved to "
    "ingrav.foundation.detection.evaluation.benchmark; import from benchmark",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "LatencyStats",
    "cpu_seconds",
    "finite_or_zero",
    "peak_rss_mb",
    "rss_mb",
]
