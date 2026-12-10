"""Compatibility shim: the application now lives in :mod:`ingrav.apps`."""

from __future__ import annotations

import importlib
import sys
import warnings
from types import ModuleType

warnings.warn(
    "industrial_vision moved under the ingrav namespace; import from ingrav instead",
    DeprecationWarning,
    stacklevel=2,
)

_ALIASES: dict[str, str] = {
    "industrial_vision.config": "ingrav.runtime.config",
    "industrial_vision.core": "ingrav.contracts",
    "industrial_vision.core.clock": "ingrav.contracts.clock",
    "industrial_vision.core.geometry": "ingrav.contracts.geometry",
    "industrial_vision.core.logging": "ingrav.runtime.logging",
    "industrial_vision.core.types": "ingrav.contracts.types",
    "industrial_vision.camera": "ingrav.foundation.video_source",
    "industrial_vision.camera.stream": "ingrav.foundation.video_source.adapters.opencv",
    "industrial_vision.camera.frame_reader": "ingrav.foundation.video_source.manager",
    "industrial_vision.detection": "ingrav.foundation.detection",
    "industrial_vision.detection.live": "ingrav.apps.cli.live",
    "industrial_vision.detection.settings": "ingrav.foundation.detection.settings",
    "industrial_vision.detection.evidence": "ingrav.apps.evidence",
    "industrial_vision.detection.tracker": "ingrav.capabilities.tracking.iou",
    "industrial_vision.anpr": "ingrav.capabilities.anpr",
    "industrial_vision.anpr.store": "ingrav.capabilities.anpr.store",
    "industrial_vision.anpr.worker": "ingrav.capabilities.anpr.worker",
    "industrial_vision.events": "ingrav.runtime.bus",
    "industrial_vision.events.bus": "ingrav.runtime.bus",
    "industrial_vision.roi": "ingrav.runtime.roi",
    "industrial_vision.roi.roi_config": "ingrav.runtime.roi",
    "industrial_vision.roi.roi_store": "ingrav.foundation.storage.roi_store",
    "industrial_vision.storage": "ingrav.foundation.storage",
    "industrial_vision.storage.database": "ingrav.foundation.storage.database",
    "industrial_vision.storage.migrations": "ingrav.foundation.storage.database.migrations",
    "industrial_vision.storage.schema": "ingrav.foundation.storage.database.schema",
    "industrial_vision.engine": "ingrav.apps.engine",
    "industrial_vision.main": "ingrav.apps.cli.main",
    "industrial_vision.web": "ingrav.apps.web",
    "industrial_vision.web.app": "ingrav.apps.web.app",
    "industrial_vision.web.routes": "ingrav.apps.web.routes",
    "industrial_vision.web.mjpeg": "ingrav.apps.web.mjpeg",
}

_modules: dict[str, ModuleType] = {}
for _old, _new in _ALIASES.items():
    _module = importlib.import_module(_new)
    sys.modules[_old] = _module
    _modules[_old] = _module

# Give the deprecated package the same child attributes a real package
# would have, so ``pkg.sub`` attribute access and monkeypatching work.
for _alias, _child_module in _modules.items():
    _parent, _, _child = _alias.rpartition(".")
    if _parent in sys.modules:
        setattr(sys.modules[_parent], _child, _child_module)

from ingrav import *  # noqa: E402, F403
from ingrav import __all__ as _exported  # noqa: E402

__all__ = [*_exported, *["__version__"]]
