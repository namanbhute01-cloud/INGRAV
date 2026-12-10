"""Pure checklist derivation for one inbound-goods record.

A checklist item is only ``VERIFIED`` when an operator or a rule explicitly
says so.  A detector class never ticks identity, and a stored image never ticks
cover verification just because bytes exist.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ingrav.contracts.status import VerificationStatus

CHECKLIST_ITEMS = ("identity", "tracked", "cover", "weight", "evidence")


def as_status(value: str | VerificationStatus) -> VerificationStatus:
    """Coerce a stored string back to the status enum."""
    return value if isinstance(value, VerificationStatus) else VerificationStatus(value)


def set_checklist(
    doc: dict[str, Any], item: str, status: VerificationStatus | str
) -> dict[str, Any]:
    """Return a copy with one checklist item changed."""
    if item not in CHECKLIST_ITEMS:
        raise KeyError(f"unknown checklist item: {item}")
    value = as_status(status)
    updated = dict(doc)
    updated["checklist"] = {**doc.get("checklist", {}), item: value.value}
    return updated


def derive_record_status(doc: Mapping[str, Any]) -> VerificationStatus:
    """Aggregate checklist statuses without inventing verification."""
    checklist = doc.get("checklist", {})
    statuses = {as_status(str(value)) for value in checklist.values()}
    if VerificationStatus.FAILED in statuses:
        return VerificationStatus.FAILED
    if VerificationStatus.MANUAL_REVIEW in statuses:
        return VerificationStatus.MANUAL_REVIEW
    if VerificationStatus.UNKNOWN in statuses:
        return VerificationStatus.UNKNOWN
    applicable = statuses - {VerificationStatus.NOT_APPLICABLE}
    if applicable and all(status is VerificationStatus.VERIFIED for status in applicable):
        return VerificationStatus.VERIFIED
    return VerificationStatus.PENDING


__all__ = ["CHECKLIST_ITEMS", "as_status", "derive_record_status", "set_checklist"]
