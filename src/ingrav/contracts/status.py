"""One verification vocabulary for every module and use case.

A record is never marked ``VERIFIED`` because an object happened to be
detected.  Verification is an explicit claim by a rule, a sensor integration
or an operator, and each claim names its source in the record document.
"""

from __future__ import annotations

from enum import Enum


class VerificationStatus(str, Enum):
    """Lifecycle status shared by checklist items, fields and records."""

    PENDING = "PENDING"
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    NOT_APPLICABLE = "NOT_APPLICABLE"


_GLYPHS: dict[VerificationStatus, str] = {
    VerificationStatus.VERIFIED: "✓",
    VerificationStatus.FAILED: "✗",
    VerificationStatus.MANUAL_REVIEW: "!",
    VerificationStatus.PENDING: "…",
    VerificationStatus.UNKNOWN: "?",
    VerificationStatus.NOT_APPLICABLE: "–",  # noqa: RUF001
}


def glyph(status: VerificationStatus | str) -> str:
    """Return the receipt glyph; a tick is printed only for ``VERIFIED``."""
    value = status if isinstance(status, VerificationStatus) else VerificationStatus(status)
    return _GLYPHS[value]


def is_verified(status: VerificationStatus | str | None) -> bool:
    """True only for an explicit ``VERIFIED`` status."""
    if status is None:
        return False
    value = status if isinstance(status, VerificationStatus) else VerificationStatus(status)
    return value is VerificationStatus.VERIFIED


__all__ = ["VerificationStatus", "glyph", "is_verified"]
