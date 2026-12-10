"""Deprecated import path for the inbound-goods CLI.

Use :mod:`ingrav.apps.cli.inbound_cli` instead.
"""

from __future__ import annotations

import warnings

from ingrav.apps.cli.inbound_cli import build_parser, main

warnings.warn(
    "ingrav.apps.inbound_cli moved to ingrav.apps.cli.inbound_cli; import from the cli package",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["build_parser", "main"]
