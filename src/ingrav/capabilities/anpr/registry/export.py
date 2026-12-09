"""CSV / JSONL export for the plate registry.

The exporter is read-only: it selects the documented export columns and never
writes to SQLite.  P1.F owns the registry schema and UI; this module gives the
standalone CLI and the future API one shared serialiser.
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

EXPORT_COLUMNS = (
    "plate_id",
    "text_final",
    "status",
    "confidence",
    "first_seen",
    "last_seen",
    "camera_id",
    "vehicle_class",
    "sightings",
    "plate_crop_path",
)

_SQL_COLUMNS = tuple(
    "best_plate_crop AS plate_crop_path" if column == "plate_crop_path" else column
    for column in EXPORT_COLUMNS
)


def _row_mapping(row: Mapping[str, object]) -> dict[str, object]:
    return {column: row.get(column) for column in EXPORT_COLUMNS}


def export_rows(rows: Sequence[Mapping[str, object]], *, fmt: str) -> str:
    """Serialise registry rows as ``csv`` or ``jsonl``."""
    normalised = fmt.strip().lower()
    if normalised not in {"csv", "jsonl"}:
        raise ValueError("export format must be 'csv' or 'jsonl'")
    if normalised == "csv":
        buffer = io.StringIO()
        writer = csv.DictWriter(
            buffer,
            fieldnames=list(EXPORT_COLUMNS),
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    column: "" if value is None else value
                    for column, value in _row_mapping(row).items()
                }
            )
        return buffer.getvalue()

    lines = [
        json.dumps(
            {column: _json_value(value) for column, value in _row_mapping(row).items()},
            ensure_ascii=False,
        )
        for row in rows
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def _json_value(value: object) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def read_plate_rows(db_path: str | Path) -> list[dict[str, object]]:
    """Read the export columns from ``plate_records`` without writing."""
    path = Path(db_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {path}")
    connection = sqlite3.connect(str(path))
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'plate_records'"
        ).fetchone()
        if exists is None:
            raise ValueError(
                f"{path}: no plate_records table; the plate registry is not initialised"
            )
        query = f"SELECT {', '.join(_SQL_COLUMNS)} FROM plate_records ORDER BY first_seen, plate_id"
        try:
            rows = connection.execute(query).fetchall()
        except sqlite3.OperationalError as exc:
            raise ValueError(f"{path}: plate_records schema is not exportable: {exc}") from exc
    finally:
        connection.close()
    return [{column: row[column] for column in EXPORT_COLUMNS} for row in rows]


def export_plate_records(db_path: str | Path, *, fmt: str) -> str:
    """Read the registry and return a serialised export."""
    return export_rows(read_plate_rows(db_path), fmt=fmt)
