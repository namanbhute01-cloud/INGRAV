"""Module-local value objects for ANPR.

Plate observations, readings and registry rows come from
:mod:`ingrav_contracts.types`.  The objects here are decisions and audit
records that only Module 02 needs.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class MergeAction(str, Enum):
    """What the registry should do with a finished reading."""

    CREATE = "create"
    MERGE = "merge"
    CREATE_UNREADABLE = "create_unreadable"


@dataclass(frozen=True, slots=True)
class MergeDecision:
    """Pure registry decision for one finished reading."""

    action: MergeAction
    target_plate_id: int | None = None
    possible_duplicate_of: int | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.action is MergeAction.MERGE and self.target_plate_id is None:
            raise ValueError("a merge decision requires target_plate_id")
        if self.possible_duplicate_of is not None and self.possible_duplicate_of < 0:
            raise ValueError("possible_duplicate_of must be >= 0")


@dataclass(frozen=True, slots=True)
class PlateAuditEntry:
    """One row destined for ``plate_audit``."""

    plate_id: int
    action: str
    old_value: str | None
    new_value: str | None
    actor: str
    ts: datetime

    def __post_init__(self) -> None:
        if self.plate_id < 0:
            raise ValueError("plate_id must be >= 0")
        if not self.action:
            raise ValueError("audit action must not be empty")
        if not self.actor:
            raise ValueError("audit actor must not be empty")
        if self.ts.tzinfo is None or self.ts.utcoffset() is None:
            raise ValueError("audit ts must be timezone-aware")
