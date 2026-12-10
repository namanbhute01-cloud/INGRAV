"""Validation and environment substitution for configuration files."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_ModelT = TypeVar("_ModelT", bound=BaseModel)


class ConfigError(Exception):
    """Configuration could not be read, substituted or validated."""


def path_for(parent: str, key: object) -> str:
    """Render a dotted field path for an error message."""
    key_text = str(key)
    return f"{parent}.{key_text}" if parent else key_text


def substitute_env(value: Any, path: str = "") -> Any:
    """Recursively expand ``${NAME}`` and ``${NAME:-default}`` in YAML values."""
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            default = match.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            location = path or "<root>"
            raise ConfigError(
                f"environment variable {name!r} is not set (referenced at {location})"
            )

        return _ENV_PATTERN.sub(replace, value)
    if isinstance(value, dict):
        return {key: substitute_env(item, path_for(path, key)) for key, item in value.items()}
    if isinstance(value, list):
        prefix = path or "<root>"
        return [substitute_env(item, f"{prefix}[{index}]") for index, item in enumerate(value)]
    return value


def validate_model(model_type: type[_ModelT], data: object, path: Path) -> _ModelT:
    """Validate one pydantic model and raise :class:`ConfigError` with field paths."""
    try:
        return model_type.model_validate(data)
    except ValidationError as exc:
        lines: list[str] = []
        for error in exc.errors(include_url=False):
            location = ".".join(str(part) for part in error["loc"]) or "<root>"
            lines.append(f"  - {location}: {error['msg']}")
        details = "\n".join(lines)
        raise ConfigError(f"invalid configuration in {path}:\n{details}") from exc


__all__ = ["ConfigError", "path_for", "substitute_env", "validate_model"]
