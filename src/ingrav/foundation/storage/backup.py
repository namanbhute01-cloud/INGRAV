"""Consistent SQLite database backups."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ingrav.foundation.storage.database.sqlite import connect_database


def backup_database(source: str | Path, destination: str | Path) -> Path:
    """Copy a live database to *destination* using SQLite's online backup API."""
    source_path = Path(source).expanduser()
    target = Path(destination).expanduser()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    origin = connect_database(source_path, read_only=True)
    copy = sqlite3.connect(str(target))
    try:
        origin.backup(copy)
        copy.commit()
    finally:
        copy.close()
        origin.close()
    return target


__all__ = ["backup_database"]
