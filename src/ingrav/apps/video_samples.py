"""Deprecated import path for video sample loading.

Use :mod:`ingrav.apps.cli.video_samples` instead.
"""

from __future__ import annotations

import warnings

from ingrav.apps.cli.video_samples import load_video_samples

warnings.warn(
    "ingrav.apps.video_samples moved to ingrav.apps.cli.video_samples; import from the cli package",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["load_video_samples"]
