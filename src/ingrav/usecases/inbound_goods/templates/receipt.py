"""Plain-text operator receipt for one inbound record.

A tick appears only for ``VERIFIED``.  The receipt is rendered from the stored
document, so it can be printed at any point and always shows what is known.
"""

from __future__ import annotations

from typing import Any

from ingrav.contracts.records import Record
from ingrav.contracts.status import VerificationStatus, glyph
from ingrav.usecases.inbound_goods.pipeline import CAMERA_ROLES
from ingrav.usecases.inbound_goods.transaction.checklist import (
    CHECKLIST_ITEMS,
    derive_record_status,
)

_EVIDENCE_GLYPHS = {"stored": "●", "failed": "✗", "pending": "…", "orphan": "?"}


def _evidence_glyph(status: str) -> str:
    return _EVIDENCE_GLYPHS.get(status, "?")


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
    lines.append(f"  Record: {glyph(record_status)} {record_status}")
    lines.append("")
    lines.append(f"Record version {record.version} · {record.record_id}")
    return "\n".join(lines)


__all__ = ["receipt_text"]
