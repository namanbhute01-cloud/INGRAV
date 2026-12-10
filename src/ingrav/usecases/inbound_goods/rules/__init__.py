"""Declarative rules evaluated before a field becomes verified.

Rules are pure and use-case owned; this package must not read storage, models
or the clock.  A rule result is a checklist status, never a fact.
"""

from __future__ import annotations

from ingrav.usecases.inbound_goods.rules.weight import net_weight

__all__ = ["net_weight"]
