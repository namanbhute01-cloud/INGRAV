"""INGRAV Module 02 — Automatic Number Plate Recognition.

The package is layered so the pure logic can be tested without weights, a
camera or a clock:

- ``text``       normalisation, Indian formats, state codes, confusables
- ``quality``    pure crop metrics and the quality gate
- ``aggregate``  weighted consensus and per-track lifecycle
- ``registry``   pure merge/dedupe/correction rules
- ``scheduler``  OCR budget and best-crop selection policy
- ``detect`` / ``ocr`` backend interfaces and implementations (later step)

Nothing in the pure modules imports a model runtime or opens a database.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .types import MergeAction, MergeDecision, PlateAuditEntry

__all__ = ["MergeAction", "MergeDecision", "PlateAuditEntry", "__version__"]
