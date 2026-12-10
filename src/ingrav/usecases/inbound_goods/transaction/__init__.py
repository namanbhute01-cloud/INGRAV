"""Inbound-goods transaction layer: reducer, checklist, lifecycle, correlation.

The service stays importable directly from
:mod:`ingrav.usecases.inbound_goods.transaction.service`; importing this
package does not pull the storage-backed service so presentation modules can
import the pure helpers without a cycle.
"""

from __future__ import annotations

from ingrav.usecases.inbound_goods.transaction.checklist import (
    CHECKLIST_ITEMS,
    derive_record_status,
    set_checklist,
)
from ingrav.usecases.inbound_goods.transaction.correlation import evidence_checklist_status
from ingrav.usecases.inbound_goods.transaction.lifecycle import (
    CLOSED_STATE,
    OPEN_STATE,
    close_status,
)
from ingrav.usecases.inbound_goods.transaction.reducer import (
    camera_slot,
    field,
    flatten_record,
    iso_utc,
    new_document,
)

__all__ = [
    "CHECKLIST_ITEMS",
    "CLOSED_STATE",
    "OPEN_STATE",
    "camera_slot",
    "close_status",
    "derive_record_status",
    "evidence_checklist_status",
    "field",
    "flatten_record",
    "iso_utc",
    "new_document",
    "set_checklist",
]
