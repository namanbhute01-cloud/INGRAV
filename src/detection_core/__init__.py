"""Compatibility shim: Module 01 now lives in :mod:`ingrav.foundation.detection`."""

from __future__ import annotations

import importlib
import sys
import warnings
from types import ModuleType

warnings.warn(
    "detection_core moved under the ingrav namespace; import from ingrav.foundation.detection instead",
    DeprecationWarning,
    stacklevel=2,
)

_ALIASES: dict[str, str] = {
    "detection_core.types": "ingrav.foundation.detection.types",
    "detection_core.pipeline": "ingrav.foundation.detection.engine",
    "detection_core.env": "ingrav.runtime.env",
    "detection_core.main": "ingrav.apps.cli.detection_cli",
    "detection_core.detection": "ingrav.foundation.detection.backends",
    "detection_core.detection.base": "ingrav.foundation.detection.backends.base",
    "detection_core.detection.fake": "ingrav.foundation.detection.backends.fake",
    "detection_core.detection.registry": "ingrav.foundation.detection.backends.registry",
    "detection_core.detection.yolo_backend": "ingrav.foundation.detection.backends.yolo_backend",
    "detection_core.detection.mirage_backend": "ingrav.foundation.detection.backends.mirage_backend",
    "detection_core.roi": "ingrav.foundation.detection.regions",
    "detection_core.roi.config": "ingrav.foundation.detection.regions.config",
    "detection_core.roi.cropper": "ingrav.foundation.detection.regions.cropper",
    "detection_core.roi.editor": "ingrav.foundation.detection.regions.editor",
    "detection_core.benchmark": "ingrav.foundation.detection.evaluation",
    "detection_core.benchmark.accuracy": "ingrav.foundation.detection.evaluation.accuracy",
    "detection_core.benchmark.performance": "ingrav.foundation.detection.evaluation.performance",
    "detection_core.benchmark.runner": "ingrav.foundation.detection.evaluation.runner",
    "detection_core.visualization": "ingrav.foundation.detection.visualization",
    "detection_core.visualization.renderer": "ingrav.foundation.detection.visualization.renderer",
    "detection_core.video": "ingrav.foundation.video_source.core",
    "detection_core.video.source": "ingrav.foundation.video_source.core.source",
    "detection_core.video.rtsp": "ingrav.foundation.video_source.core.rtsp",
    "detection_core.video.video_file": "ingrav.foundation.video_source.core.video_file",
    "detection_core.video.webcam": "ingrav.foundation.video_source.core.webcam",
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

from ingrav.foundation.detection import *  # noqa: E402, F403
from ingrav.foundation.detection import __all__ as _exported  # noqa: E402

__all__ = [*_exported, *["__version__"]]
