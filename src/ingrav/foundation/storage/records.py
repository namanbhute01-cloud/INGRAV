"""Deprecated import path for the generic record store.

Use :mod:`ingrav.foundation.storage.database.records` instead.
"""

from __future__ import annotations

import warnings

from ingrav.foundation.storage.database.records import (
    RecordStore,
    StorageError,
    to_json,
    utc_now,
)

warnings.warn(
    "ingrav.foundation.storage.records moved to "
    "ingrav.foundation.storage.database.records; import from the database package",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["RecordStore", "StorageError", "to_json", "utc_now"]
