"""Whole-document JSON exports with an atomic replace."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def write_json(
    path: str | Path,
    document: Mapping[str, Any],
    *,
    indent: int = 2,
) -> Path:
    """Replace *path* with one UTF-8 JSON document, atomically."""
    if indent < 0:
        raise ValueError("indent must be >= 0")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    data = json.dumps(document, ensure_ascii=False, indent=indent, sort_keys=True) + "\n"
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, target)
    return target


__all__ = ["write_json"]
