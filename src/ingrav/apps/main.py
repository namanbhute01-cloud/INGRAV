"""Deprecated import path for the main CLI entry point.

Use :mod:`ingrav.apps.cli.main` instead.
"""

from __future__ import annotations

import warnings

from ingrav.apps.cli.main import build_parser, main

warnings.warn(
    "ingrav.apps.main moved to ingrav.apps.cli.main; import from the cli package",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["build_parser", "main"]
