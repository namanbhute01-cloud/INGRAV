"""Pure projection: build the inbound record document from observations.

The reducer never reads the clock, the database or a detector.  Callers pass
values in; unknowns stay ``None`` with an explicit ``PENDING``/``UNKNOWN``
status.  A detector contributes a class, never a wheel count.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from ingrav.contracts.records import Record
from ingrav.contracts.status import VerificationStatus
from ingrav.usecases.inbound_goods.pipeline import CAMERA_ROLES
from ingrav.usecases.inbound_goods.transaction.checklist import CHECKLIST_ITEMS


def field(
    value: Any = None,
    *,
    status: VerificationStatus = VerificationStatus.PENDING,
    source: str | None = None,
    confidence: float | None = None,
) -> dict[str, Any]:
    """One value with its provenance; missing data stays explicit."""
    return {
        "value": value,
        "status": status.value,
        "source": source,
        "confidence": confidence,
    }


def camera_slot(camera_id: str | None = None) -> dict[str, Any]:
    """One camera role, empty until evidence is attached."""
    return {
        "camera_id": camera_id,
        "evidence_id": None,
        "status": "pending",
        "captured_at": None,
    }


def iso_utc(value: datetime | None) -> str | None:
    """Render a timezone-aware timestamp as UTC ISO-8601."""
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("record timestamps must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def new_document(
    *,
    transaction_id: str,
    entry_time: datetime | None = None,
    exit_time: datetime | None = None,
    cameras: Mapping[str, str | None] | None = None,
    plate: str | None = None,
    vehicle_class: str | None = None,
    vehicle_type_label: str | None = None,
    material_expected: str | None = None,
) -> dict[str, Any]:
    """Build an honest empty document with every item explicitly PENDING."""
    camera_map = {role: camera_slot((cameras or {}).get(role)) for role in CAMERA_ROLES}
    return {
        "transaction_id": transaction_id,
        "truck": {
            "plate": field(plate),
            "vehicle_class": field(vehicle_class, source="detector" if vehicle_class else None),
            "vehicle_type_label": field(
                vehicle_type_label,
                status=VerificationStatus.UNKNOWN,
                source="vehicle_master" if vehicle_type_label else None,
            ),
        },
        "times": {
            "entry": iso_utc(entry_time),
            "exit": iso_utc(exit_time),
        },
        "material": {
            "expected": field(material_expected, source="po" if material_expected else None),
            "visual_check": field(),
            "cover": {
                "colour": None,
                "coverage_pct": None,
                "status": VerificationStatus.PENDING.value,
                "source": None,
            },
        },
        "weight": {
            "gross_kg": None,
            "tare_kg": None,
            "net_kg": None,
            "net_computed": False,
            "status": VerificationStatus.PENDING.value,
            "source": None,
        },
        "camera_evidence": camera_map,
        "checklist": {item: VerificationStatus.PENDING.value for item in CHECKLIST_ITEMS},
    }


def flatten_record(record: Record) -> dict[str, Any]:
    """Add export-only record metadata without mutating the stored document."""
    return {
        **dict(record.doc),
        "record": {
            "record_id": record.record_id,
            "state": record.state,
            "status": record.status.value if record.status else None,
            "version": record.version,
            "created_at": record.created_at.isoformat(),
            "updated_at": record.updated_at.isoformat(),
            "closed_at": record.closed_at.isoformat() if record.closed_at else None,
        },
    }


__all__ = [
    "camera_slot",
    "field",
    "flatten_record",
    "iso_utc",
    "new_document",
]
