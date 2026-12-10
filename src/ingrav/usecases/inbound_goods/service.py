"""Deprecated import path for the inbound-goods service.

The service now lives in
:mod:`ingrav.usecases.inbound_goods.transaction.service`.
"""

from __future__ import annotations

import warnings

from ingrav.usecases.inbound_goods.pipeline import ID_NAMESPACE, ID_TEMPLATE
from ingrav.usecases.inbound_goods.transaction.service import InboundGoodsService, open_service

warnings.warn(
    "ingrav.usecases.inbound_goods.service moved to "
    "ingrav.usecases.inbound_goods.transaction.service; "
    "import from the transaction package",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["ID_NAMESPACE", "ID_TEMPLATE", "InboundGoodsService", "open_service"]
