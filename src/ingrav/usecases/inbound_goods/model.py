"""Deprecated import path for the inbound-goods document model.

The reducer, checklist and templates now live under
:mod:`ingrav.usecases.inbound_goods.transaction` and
:mod:`ingrav.usecases.inbound_goods.templates`.
"""

from __future__ import annotations

import warnings

from ingrav.usecases.inbound_goods.pipeline import (
    CAMERA_ROLES,
    RECORD_TYPE,
)
from ingrav.usecases.inbound_goods.templates import (
    DETECTION_COLUMNS,
    EVIDENCE_COLUMNS,
    INBOUND_COLUMNS,
    receipt_text,
)
from ingrav.usecases.inbound_goods.transaction.checklist import (
    CHECKLIST_ITEMS,
    derive_record_status,
    set_checklist,
)
from ingrav.usecases.inbound_goods.transaction.reducer import (
    flatten_record,
    new_document,
)

warnings.warn(
    "ingrav.usecases.inbound_goods.model moved to "
    "ingrav.usecases.inbound_goods.transaction.reducer; "
    "import from the transaction package",
    DeprecationWarning,
    stacklevel=2,
)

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
