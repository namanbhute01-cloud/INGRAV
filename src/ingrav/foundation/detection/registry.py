"""Model-registry import surface for Module 02.

The parsed ``models/registry.yaml`` lives in runtime because configuration is a
shared service; this module is the name detection code uses so a future
detection-specific loader can evolve without touching call sites.
"""

from __future__ import annotations

from ingrav.runtime.model_registry import (
    SUPPORTED_BACKENDS,
    ModelEntry,
    ModelRegistry,
    ModelRegistryError,
    registry_path_for,
)

__all__ = [
    "SUPPORTED_BACKENDS",
    "ModelEntry",
    "ModelRegistry",
    "ModelRegistryError",
    "registry_path_for",
]
