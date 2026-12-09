"""Loader for the editable Indian state-code data file.

The pure format validator takes the code set as an argument.  Only this loader
touches the filesystem, so tests and the application can also inject their own
set (for example a future state-code update) without editing Python.
"""

from __future__ import annotations

from collections.abc import Iterable
from importlib.resources import files
from pathlib import Path

import yaml

_DEFAULT_RESOURCE = ("ingrav.capabilities.anpr.data", "in_state_codes.yaml")


def _read_yaml(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"state-code file must contain a mapping: {path}")
    return raw


def _collect(raw: dict[str, object], path: Path) -> frozenset[str]:
    codes: set[str] = set()
    for key in ("codes", "legacy"):
        values = raw.get(key, [])
        if not isinstance(values, list):
            raise ValueError(f"{path}: {key!r} must be a list")
        for value in values:
            if not isinstance(value, str) or len(value) != 2 or not value.isalpha():
                raise ValueError(f"{path}: invalid state code {value!r}")
            codes.add(value.upper())
    if not codes:
        raise ValueError(f"{path}: no state codes found")
    return frozenset(codes)


def load_state_codes(path: str | Path | None = None) -> frozenset[str]:
    """Return the known state/UT codes.

    With no path the editable file shipped inside the package is used.  The
    returned set includes both current and legacy codes.
    """
    if path is not None:
        return _collect(_read_yaml(Path(path)), Path(path))
    package, name = _DEFAULT_RESOURCE
    resource = files(package).joinpath(name)
    with resource.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"state-code resource must contain a mapping: {resource}")
    return _collect(raw, Path(str(resource)))


def load_state_codes_from(raw: dict[str, object]) -> frozenset[str]:
    """Validate and flatten an already-parsed mapping (used by tests/tools)."""
    return _collect(raw, Path("<memory>"))


def state_codes_subset(codes: Iterable[str]) -> frozenset[str]:
    """Normalise an injected code collection."""
    result: set[str] = set()
    for code in codes:
        if not isinstance(code, str) or len(code) != 2 or not code.isalpha():
            raise ValueError(f"invalid state code {code!r}")
        result.add(code.upper())
    return frozenset(result)
