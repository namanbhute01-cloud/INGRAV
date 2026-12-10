"""Deprecated import path for the migration runner.

Use :mod:`ingrav.foundation.storage.database.migrations` instead.
"""

from __future__ import annotations

import warnings

from ingrav.foundation.storage.database.migrations import (
    DEFAULT_NAMESPACE,
    Migration,
    apply_migrations,
)

warnings.warn(
    "ingrav.foundation.storage.migrations moved to "
    "ingrav.foundation.storage.database.migrations; import from the database package",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["DEFAULT_NAMESPACE", "Migration", "apply_migrations"]
