"""Inbound-goods output templates (columns and receipt).

CSV/JSON rows and the text receipt are generated from the stored record; this
package owns the presentation definitions so storage stays use-case agnostic.
"""

from __future__ import annotations

from ingrav.usecases.inbound_goods.templates.columns import (
    DETECTION_COLUMNS,
    EVIDENCE_COLUMNS,
    INBOUND_COLUMNS,
)
from ingrav.usecases.inbound_goods.templates.receipt import receipt_text

__all__ = [
    "DETECTION_COLUMNS",
    "EVIDENCE_COLUMNS",
    "INBOUND_COLUMNS",
    "receipt_text",
]
