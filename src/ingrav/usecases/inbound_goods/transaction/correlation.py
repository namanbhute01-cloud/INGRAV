"""Correlate evidence slots with the checklist.

Pure functions only: they inspect the stored document and return the status a
rule would derive.  Nothing here guesses that a file exists because a camera id
is configured.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ingrav.contracts.records import EvidenceStatus
from ingrav.contracts.status import VerificationStatus
from ingrav.usecases.inbound_goods.pipeline import CAMERA_ROLES


def evidence_checklist_status(
    camera_evidence: Mapping[str, Mapping[str, Any]],
) -> VerificationStatus:
    """Aggregate configured camera evidence into one checklist status.

    Pending while any configured role is still processing; failed if any role
    failed; verified only when every configured role stored its file.
    """
    configured = [role for role in CAMERA_ROLES if camera_evidence.get(role, {}).get("camera_id")]
    if not configured:
        return VerificationStatus.PENDING
    statuses = {
        role: EvidenceStatus(camera_evidence.get(role, {}).get("status", "pending"))
        for role in configured
    }
    if any(status is EvidenceStatus.FAILED for status in statuses.values()):
        return VerificationStatus.FAILED
    if all(status is EvidenceStatus.STORED for status in statuses.values()):
        return VerificationStatus.VERIFIED
    return VerificationStatus.PENDING


__all__ = ["evidence_checklist_status"]
