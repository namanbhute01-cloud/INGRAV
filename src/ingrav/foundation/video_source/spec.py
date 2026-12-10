"""Source specification used by adapters and tools.

``SourceSpec`` is the validated runtime configuration for one source; keeping
the alias here avoids importing the whole camera/detector configuration from
low-level Module 01 tools.
"""

from __future__ import annotations

from ingrav.runtime.config import SourceConfig

SourceSpec = SourceConfig

__all__ = ["SourceConfig", "SourceSpec"]
