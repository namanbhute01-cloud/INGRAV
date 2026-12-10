"""External integration ports for the inbound-goods use case.

Adapters live outside the use case; this package only declares what the
transaction layer may ask for.  Nothing in here performs I/O by itself.
"""

from __future__ import annotations

from ingrav.usecases.inbound_goods.integration.po import PurchaseOrder, PurchaseOrderSource
from ingrav.usecases.inbound_goods.integration.weighbridge import (
    WeighbridgeReading,
    WeighbridgeSource,
)

__all__ = [
    "PurchaseOrder",
    "PurchaseOrderSource",
    "WeighbridgeReading",
    "WeighbridgeSource",
]
