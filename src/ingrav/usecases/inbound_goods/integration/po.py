"""Purchase-order source port.

The port is deliberately inert: no network client ships in this module yet.
A future adapter returns the expected material for a purchase order; the
transaction layer records the result with ``source="po:<id>"`` and never
invents a material name when the lookup returns nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class PurchaseOrder:
    """The fields a PO lookup may contribute to an inbound record."""

    po_id: str
    supplier: str | None = None
    expected_material: str | None = None


class PurchaseOrderSource(Protocol):
    """Look up one purchase order by id."""

    def lookup(self, po_id: str) -> PurchaseOrder | None:
        """Return the order, or ``None`` when it is unknown."""
        ...


__all__ = ["PurchaseOrder", "PurchaseOrderSource"]
