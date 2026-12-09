"""Minimal ``.env`` file loader (standard library only).

Local camera credentials and source selection stay out of the repository while
the process can still be started with a plain ``python -m …`` command. Existing
environment variables always win, so a shell export or service unit can
override the file.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_KEY_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines from *path*.

    Blank lines and ``#`` comments are ignored; an optional ``export`` prefix
    and matching single/double quotes around the value are stripped. A missing
    file returns an empty mapping. Malformed lines raise :class:`ValueError`
    naming the line number but never echo the value.
    """
    if not path.is_file():
        return {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc.strerror or exc}") from exc

    values: dict[str, str] = {}
    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").lstrip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not _KEY_PATTERN.fullmatch(key):
            raise ValueError(f"invalid .env line {number}: expected KEY=VALUE")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values


def load_env_file(path: Path = Path(".env"), *, override: bool = False) -> dict[str, str]:
    """Load *path* into :data:`os.environ` and return the parsed values.

    Environment variables that are already set are kept unless ``override`` is
    true. A missing file is not an error so the application can run with only
    real environment variables.
    """
    loaded = parse_env_file(path)
    for key, value in loaded.items():
        if override or key not in os.environ:
            os.environ[key] = value
    return loaded
