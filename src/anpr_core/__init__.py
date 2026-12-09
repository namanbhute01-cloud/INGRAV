"""Compatibility shim: ANPR now lives in :mod:`ingrav.capabilities.anpr`."""

from __future__ import annotations

import importlib
import sys
import warnings
from types import ModuleType

warnings.warn(
    "anpr_core moved under the ingrav namespace; import from ingrav.capabilities.anpr instead",
    DeprecationWarning,
    stacklevel=2,
)

_ALIASES: dict[str, str] = {
    "anpr_core.types": "ingrav.capabilities.anpr.types",
    "anpr_core.config": "ingrav.capabilities.anpr.config",
    "anpr_core.main": "ingrav.capabilities.anpr.main",
    "anpr_core.pipeline": "ingrav.capabilities.anpr.pipeline",
    "anpr_core.service": "ingrav.capabilities.anpr.service",
    "anpr_core.association": "ingrav.capabilities.anpr.association",
    "anpr_core.scheduler": "ingrav.capabilities.anpr.scheduler",
    "anpr_core.errors": "ingrav.capabilities.anpr.errors",
    "anpr_core.factory": "ingrav.capabilities.anpr.factory",
    "anpr_core.aggregate": "ingrav.capabilities.anpr.aggregate",
    "anpr_core.aggregate.aggregator": "ingrav.capabilities.anpr.aggregate.aggregator",
    "anpr_core.aggregate.consensus": "ingrav.capabilities.anpr.aggregate.consensus",
    "anpr_core.benchmark": "ingrav.capabilities.anpr.benchmark",
    "anpr_core.benchmark.accuracy": "ingrav.capabilities.anpr.benchmark.accuracy",
    "anpr_core.benchmark.labels": "ingrav.capabilities.anpr.benchmark.labels",
    "anpr_core.benchmark.performance": "ingrav.capabilities.anpr.benchmark.performance",
    "anpr_core.benchmark.runner": "ingrav.capabilities.anpr.benchmark.runner",
    "anpr_core.detect": "ingrav.capabilities.anpr.detect",
    "anpr_core.detect.base": "ingrav.capabilities.anpr.detect.base",
    "anpr_core.detect.fake": "ingrav.capabilities.anpr.detect.fake",
    "anpr_core.detect.registry": "ingrav.capabilities.anpr.detect.registry",
    "anpr_core.detect.fast_alpr": "ingrav.capabilities.anpr.detect.fast_alpr",
    "anpr_core.detect.mirage_plate": "ingrav.capabilities.anpr.detect.mirage_plate",
    "anpr_core.ocr": "ingrav.capabilities.anpr.ocr",
    "anpr_core.ocr.base": "ingrav.capabilities.anpr.ocr.base",
    "anpr_core.ocr.fake": "ingrav.capabilities.anpr.ocr.fake",
    "anpr_core.ocr.registry": "ingrav.capabilities.anpr.ocr.registry",
    "anpr_core.ocr.fast_plate": "ingrav.capabilities.anpr.ocr.fast_plate",
    "anpr_core.ocr.rapidocr": "ingrav.capabilities.anpr.ocr.rapidocr",
    "anpr_core.preprocess": "ingrav.capabilities.anpr.preprocess",
    "anpr_core.preprocess.plate": "ingrav.capabilities.anpr.preprocess.plate",
    "anpr_core.quality": "ingrav.capabilities.anpr.quality",
    "anpr_core.quality.gate": "ingrav.capabilities.anpr.quality.gate",
    "anpr_core.quality.metrics": "ingrav.capabilities.anpr.quality.metrics",
    "anpr_core.registry": "ingrav.capabilities.anpr.registry",
    "anpr_core.registry.export": "ingrav.capabilities.anpr.registry.export",
    "anpr_core.registry.merge": "ingrav.capabilities.anpr.registry.merge",
    "anpr_core.search": "ingrav.capabilities.anpr.search",
    "anpr_core.search.region": "ingrav.capabilities.anpr.search.region",
    "anpr_core.text": "ingrav.capabilities.anpr.text",
    "anpr_core.text.formats_in": "ingrav.capabilities.anpr.text.formats_in",
    "anpr_core.text.normalize": "ingrav.capabilities.anpr.text.normalize",
    "anpr_core.text.state_codes": "ingrav.capabilities.anpr.text.state_codes",
    "anpr_core.visualization": "ingrav.capabilities.anpr.visualization",
    "anpr_core.visualization.renderer": "ingrav.capabilities.anpr.visualization.renderer",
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

from ingrav.capabilities.anpr import *  # noqa: E402, F403
from ingrav.capabilities.anpr import __all__ as _exported  # noqa: E402

__all__ = [*_exported, *["__version__"]]
