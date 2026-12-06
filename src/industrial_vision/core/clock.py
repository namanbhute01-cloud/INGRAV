"""Compatibility shim for clocks.

The implementation moved to :mod:`ingrav_contracts.clock` in Phase 0.  This
module re-exports the public names so existing imports keep working unchanged.
"""

from __future__ import annotations

from ingrav_contracts.clock import Clock, VideoClock, WallClock

__all__ = ["Clock", "VideoClock", "WallClock"]
