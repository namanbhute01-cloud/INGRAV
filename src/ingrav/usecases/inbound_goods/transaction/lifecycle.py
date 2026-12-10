"""Record lifecycle constants and pure close transition.

Closing a record derives its status from the checklist; the service owns the
storage writes and the manifest.  Keeping the state names here prevents string
literals drifting between the service and queries.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ingrav.contracts.status import VerificationStatus
from ingrav.usecases.inbound_goods.transaction.checklist import derive_record_status

OPEN_STATE = "open"
CLOSED_STATE = "closed"


def close_status(doc: Mapping[str, Any]) -> VerificationStatus:
    """Status to store when a record closes: derive it, never assume VERIFIED."""
    return derive_record_status(doc)


__all__ = ["CLOSED_STATE", "OPEN_STATE", "close_status"]
