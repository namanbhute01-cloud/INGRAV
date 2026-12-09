"""Inbound-goods document shape, export columns and receipt renderer.

A detector contributes a class, never a wheel count.  An ANPR read is stored
with its own status; it becomes ``VERIFIED`` only through an explicit
verification call.  The weight status is likewise independent of the numbers
being present.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from ingrav.contracts.records import Record
from ingrav.contracts.status import VerificationStatus, glyph, is_verified
from ingrav.foundation.storage.exporters import Column

RECORD_TYPE = "inbound_visit"
CAMERA_ROLES = ("gate_front", "side_view", "rear_view", "weighbridge")
CHECKLIST_ITEMS = ("identity", "tracked", "cover", "weight", "evidence")

_EVIDENCE_GLYPHS = {"stored": "●", "failed": "✗", "pending": "…", "orphan": "?"}


def _evidence_glyph(status: str) -> str:
    return _EVIDENCE_GLYPHS.get(status, "?")


def _field(
    value: Any = None,
    *,
    status: VerificationStatus = VerificationStatus.PENDING,
    source: str | None = None,
    confidence: float | None = None,
) -> dict[str, Any]:
    return {
        "value": value,
        "status": status.value,
        "source": source,
        "confidence": confidence,
    }


def _camera(camera_id: str | None = None) -> dict[str, Any]:
    return {
        "camera_id": camera_id,
        "evidence_id": None,
        "status": "pending",
        "captured_at": None,
    }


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
    camera_map = {role: _camera((cameras or {}).get(role)) for role in CAMERA_ROLES}
    return {
        "transaction_id": transaction_id,
        "truck": {
            "plate": _field(plate),
            "vehicle_class": _field(vehicle_class, source="detector" if vehicle_class else None),
            "vehicle_type_label": _field(
                vehicle_type_label,
                status=VerificationStatus.UNKNOWN,
                source="vehicle_master" if vehicle_type_label else None,
            ),
        },
        "times": {
            "entry": _iso(entry_time),
            "exit": _iso(exit_time),
        },
        "material": {
            "expected": _field(material_expected, source="po" if material_expected else None),
            "visual_check": _field(),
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


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("record timestamps must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def _status(value: str | VerificationStatus) -> VerificationStatus:
    return value if isinstance(value, VerificationStatus) else VerificationStatus(value)


def set_checklist(
    doc: dict[str, Any], item: str, status: VerificationStatus | str
) -> dict[str, Any]:
    """Return a copy with one checklist item changed."""
    if item not in CHECKLIST_ITEMS:
        raise KeyError(f"unknown checklist item: {item}")
    value = _status(status)
    updated = dict(doc)
    updated["checklist"] = {**doc.get("checklist", {}), item: value.value}
    return updated


def derive_record_status(doc: Mapping[str, Any]) -> VerificationStatus:
    """Aggregate checklist statuses without inventing verification."""
    checklist = doc.get("checklist", {})
    statuses = {_status(str(value)) for value in checklist.values()}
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


INBOUND_COLUMNS: tuple[Column, ...] = (
    Column("ID", "transaction_id"),
    Column("Truck number plate", "truck.plate.value"),
    Column("Plate status", "truck.plate.status"),
    Column("Vehicle type", "truck.vehicle_type_label.value"),
    Column("Vehicle class", "truck.vehicle_class.value"),
    Column("Entry time", "times.entry"),
    Column("Exit time", "times.exit"),
    Column("Material expected", "material.expected.value"),
    Column("Material visual check", "material.visual_check.value"),
    Column("Cover colour", "material.cover.colour"),
    Column("Cover coverage %", "material.cover.coverage_pct"),
    Column("Cover status", "material.cover.status"),
    Column("Gross weight kg", "weight.gross_kg"),
    Column("Tare weight kg", "weight.tare_kg"),
    Column("Net weight kg", "weight.net_kg"),
    Column("Gate front camera", "camera_evidence.gate_front.camera_id"),
    Column("Side view camera", "camera_evidence.side_view.camera_id"),
    Column("Rear view camera", "camera_evidence.rear_view.camera_id"),
    Column("Weighbridge camera", "camera_evidence.weighbridge.camera_id"),
    Column("Identity verified", "checklist.identity"),
    Column("Vehicle tracked", "checklist.tracked"),
    Column("Cover verified", "checklist.cover"),
    Column("Weight captured", "checklist.weight"),
    Column("Evidence stored", "checklist.evidence"),
    Column("Record status", "record.status"),
    Column("Record state", "record.state"),
    Column("Record version", "record.version"),
)

DETECTION_COLUMNS: tuple[Column, ...] = (
    Column("Detection ID", "detection_id"),
    Column("ID", "record_id"),
    Column("Camera", "camera_id"),
    Column("Frame", "frame_id"),
    Column("Captured at", "captured_at"),
    Column("Class", "class_name"),
    Column("Confidence", "confidence"),
    Column("X1", "box.x0"),
    Column("Y1", "box.y0"),
    Column("X2", "box.x1"),
    Column("Y2", "box.y1"),
    Column("Model run", "model_run_id"),
)

EVIDENCE_COLUMNS: tuple[Column, ...] = (
    Column("ID", "record_id"),
    Column("Evidence ID", "evidence_id"),
    Column("Role", "role"),
    Column("Kind", "kind"),
    Column("Camera", "camera_id"),
    Column("Captured at", "captured_at"),
    Column("Status", "status"),
    Column("Width", "width"),
    Column("Height", "height"),
    Column("SHA-256", "sha256"),
    Column("Relative path", "rel_path"),
)


def _display(value: Any) -> str:
    return "" if value is None else str(value)


def _line(label: str, value: Any, status: str | None = None) -> str:
    suffix = f"  [{glyph(status)} {status}]" if status else ""
    return f"  {label}: {_display(value)}{suffix}"


def receipt_text(record: Record) -> str:
    """Render the operator receipt; a tick appears only for VERIFIED."""
    doc = record.doc
    truck = doc.get("truck", {})
    plate = truck.get("plate", {})
    times = doc.get("times", {})
    material = doc.get("material", {})
    cover = material.get("cover", {})
    weight = doc.get("weight", {})
    cameras = doc.get("camera_evidence", {})
    checklist = doc.get("checklist", {})

    lines = [
        "INBOUND VEHICLE RECORD",
        "=" * 24,
        f"ID: {doc.get('transaction_id', record.record_id)}",
        _line("Truck number plate", plate.get("value"), plate.get("status")),
        _line("Vehicle type", truck.get("vehicle_type_label", {}).get("value")),
        _line("Vehicle class", truck.get("vehicle_class", {}).get("value")),
        _line("Entry time", times.get("entry")),
        _line("Exit time", times.get("exit")),
        "",
        "Material",
        _line("Expected", material.get("expected", {}).get("value")),
        _line("Visual check", material.get("visual_check", {}).get("value")),
        _line("Cover", cover.get("colour")),
        _line(
            "Coverage",
            f"{cover.get('coverage_pct')}%" if cover.get("coverage_pct") is not None else None,
        ),
        f"  Cover status: {glyph(cover.get('status'))} {cover.get('status', 'PENDING')}",
        "",
        "Weight",
        _line(
            "Gross", f"{weight.get('gross_kg')} kg" if weight.get("gross_kg") is not None else None
        ),
        _line("Tare", f"{weight.get('tare_kg')} kg" if weight.get("tare_kg") is not None else None),
        _line("Net", f"{weight.get('net_kg')} kg" if weight.get("net_kg") is not None else None),
        f"  Weight status: {glyph(weight.get('status'))} {weight.get('status', 'PENDING')}",
        "",
        "Camera evidence",
    ]
    for role in CAMERA_ROLES:
        entry = cameras.get(role, {})
        label = role.replace("_", " ").capitalize()
        suffix = (
            f"  [{_evidence_glyph(str(entry.get('status')))} {entry.get('status')}]"
            if entry.get("status")
            else ""
        )
        lines.append(f"  {label}: {_display(entry.get('camera_id'))}{suffix}")
    lines += ["", "Status"]
    labels = {
        "identity": "Identity verified",
        "tracked": "Vehicle tracked",
        "cover": "Cover verified",
        "weight": "Weight captured",
        "evidence": "Evidence stored",
    }
    for item in CHECKLIST_ITEMS:
        status = checklist.get(item, VerificationStatus.PENDING.value)
        lines.append(f"  {labels[item]}: {glyph(status)} {status}")
    record_status = record.status.value if record.status else derive_record_status(doc).value
    if is_verified(record_status):
        lines.append(f"  Record: {glyph(record_status)} {record_status}")
    else:
        lines.append(f"  Record: {glyph(record_status)} {record_status}")
    lines.append("")
    lines.append(f"Record version {record.version} · {record.record_id}")
    return "\n".join(lines)


__all__ = [
    "CAMERA_ROLES",
    "CHECKLIST_ITEMS",
    "DETECTION_COLUMNS",
    "EVIDENCE_COLUMNS",
    "INBOUND_COLUMNS",
    "RECORD_TYPE",
    "derive_record_status",
    "flatten_record",
    "new_document",
    "receipt_text",
    "set_checklist",
]
