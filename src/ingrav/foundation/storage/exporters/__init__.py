"""Generic export writers.

Storage knows how to quote and rotate a CSV or JSON file; the use case owns
the ordered columns and the JSON paths they read.  Files are generated from the
database, never edited by hand.
"""

from __future__ import annotations

from ingrav.foundation.storage.exporters.csv import (
    Column,
    append_csv,
    resolve_path,
    write_csv,
)
from ingrav.foundation.storage.exporters.datasets import (
    DETECTION_COLUMNS,
    EVIDENCE_COLUMNS,
    MODEL_RUN_COLUMNS,
    ExportReport,
    ExportResult,
    StorageExporter,
)
from ingrav.foundation.storage.exporters.json import write_json
from ingrav.foundation.storage.exporters.jsonl import write_jsonl

__all__ = [
    "DETECTION_COLUMNS",
    "EVIDENCE_COLUMNS",
    "MODEL_RUN_COLUMNS",
    "Column",
    "ExportReport",
    "ExportResult",
    "StorageExporter",
    "append_csv",
    "resolve_path",
    "write_csv",
    "write_json",
    "write_jsonl",
]
