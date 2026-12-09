"""Compatibility shim: use :mod:`ingrav.contracts`."""

from __future__ import annotations

import importlib
import sys
import warnings
from types import ModuleType

warnings.warn(
    "ingrav_contracts moved under the ingrav namespace; import from ingrav.contracts instead",
    DeprecationWarning,
    stacklevel=2,
)

_ALIASES: dict[str, str] = {
    "ingrav_contracts.clock": "ingrav.contracts.clock",
    "ingrav_contracts.geometry": "ingrav.contracts.geometry",
    "ingrav_contracts.types": "ingrav.contracts.types",
    "ingrav_contracts.interfaces": "ingrav.contracts.interfaces",
    "ingrav_contracts.interfaces.anpr": "ingrav.contracts.interfaces.anpr",
    "ingrav_contracts.interfaces.detection": "ingrav.contracts.interfaces.detection",
    "ingrav_contracts.interfaces.events": "ingrav.contracts.interfaces.events",
    "ingrav_contracts.interfaces.tracking": "ingrav.contracts.interfaces.tracking",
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

from ingrav.contracts import *  # noqa: E402, F403
from ingrav.contracts import __all__ as _exported  # noqa: E402

__all__ = [*_exported, *[]]
