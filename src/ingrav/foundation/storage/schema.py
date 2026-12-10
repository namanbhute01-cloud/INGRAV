"""Deprecated import path for the SQL schema constants.

Use :mod:`ingrav.foundation.storage.database.schema` instead.
"""

from __future__ import annotations

import warnings

from ingrav.foundation.storage.database.schema import (
    CORE_MIGRATIONS,
    MIGRATIONS,
    PLATE_MIGRATIONS,
)

warnings.warn(
    "ingrav.foundation.storage.schema moved to "
    "ingrav.foundation.storage.database.schema; import from the database package",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["CORE_MIGRATIONS", "MIGRATIONS", "PLATE_MIGRATIONS"]
