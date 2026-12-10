"""Reader health snapshots.

The threaded manager owns the counters; this module is the stable import
surface used by apps and health endpoints.
"""

from __future__ import annotations

from ingrav.foundation.video_source.manager import ReaderHealth, ReaderState

__all__ = ["ReaderHealth", "ReaderState"]
