"""Inbound-goods pipeline definition.

The constants here are the use case's public vocabulary: the record type it
owns, the camera roles it accepts and the ID format it allocates.  Keeping them
in one module lets a future pipeline graph and the transaction layer share the
same definitions without importing each other.
"""

from __future__ import annotations

PIPELINE_NAME = "inbound_goods"
RECORD_TYPE = "inbound_visit"
ID_NAMESPACE = "inbound_goods"
ID_TEMPLATE = "INV-{year}-{seq:05d}"
CAMERA_ROLES = ("gate_front", "side_view", "rear_view", "weighbridge")

__all__ = [
    "CAMERA_ROLES",
    "ID_NAMESPACE",
    "ID_TEMPLATE",
    "PIPELINE_NAME",
    "RECORD_TYPE",
]
