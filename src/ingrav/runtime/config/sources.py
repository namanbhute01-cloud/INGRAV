"""Configuration sources: YAML files today, optional profiles/entry points later."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ingrav.runtime.config.validate import ConfigError


def read_yaml(path: Path) -> dict[str, Any]:
    """Read one YAML mapping, raising :class:`ConfigError` with source context."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read configuration file {path}: {exc.strerror or exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        problem = getattr(exc, "problem", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        detail = f": {problem}" if problem else ""
        raise ConfigError(f"invalid YAML in {path}{where}{detail}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"invalid configuration in {path}: top level must be a mapping")
    return data


__all__ = ["read_yaml"]
