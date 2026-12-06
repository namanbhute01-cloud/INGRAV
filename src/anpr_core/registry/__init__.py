"""Plate-registry rules (pure)."""

from __future__ import annotations

from .merge import (
    apply_manual_correction,
    decide_merge,
    edit_distance,
    merge_record,
)

__all__ = [
    "apply_manual_correction",
    "decide_merge",
    "edit_distance",
    "merge_record",
]
