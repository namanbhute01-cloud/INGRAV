"""Numbered SQLite migrations for INGRAV."""

from __future__ import annotations

from industrial_vision.storage.migrations import Migration

# New tables are appended here with a new version.  Existing ROI tables remain
# created by ROIStore for behaviour compatibility.
MIGRATIONS: tuple[Migration, ...] = ()
