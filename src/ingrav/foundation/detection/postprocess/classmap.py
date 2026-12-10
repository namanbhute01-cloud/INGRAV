"""Canonical label mapping for backend postprocessing.

The alias table is pure data and lives in contracts so every module agrees on
what ``truck`` means; this is the Module 02 import surface.
"""

from __future__ import annotations

from ingrav.contracts.taxonomy import CLASS_ALIASES, canonical_class

__all__ = ["CLASS_ALIASES", "canonical_class"]
