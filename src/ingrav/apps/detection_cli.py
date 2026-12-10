"""Deprecated import path for the detection CLI.

Use :mod:`ingrav.apps.cli.detection_cli` instead.
"""

from __future__ import annotations

import warnings

from ingrav.apps.cli.detection_cli import build_parser, main

warnings.warn(
    "ingrav.apps.detection_cli moved to ingrav.apps.cli.detection_cli; import from the cli package",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["build_parser", "main"]
