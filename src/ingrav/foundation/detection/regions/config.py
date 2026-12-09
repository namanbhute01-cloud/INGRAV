"""Load and save normalised ROI files as JSON or YAML.

The web application stores ROI versions in SQLite; the standalone detection
core only needs a portable file so the same ROI can be reused by a preview,
a benchmark run and a future module.  Values are always normalised fractions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from ingrav.foundation.detection.types import ROIConfig

_ROI_KEYS = ("x", "y", "w", "h", "pad_pct")


def _parse_mapping(data: Any, *, source: Path) -> ROIConfig:
    if not isinstance(data, dict):
        raise ValueError(f"{source}: ROI file must contain a mapping")
    candidate = data.get("roi", data)
    if not isinstance(candidate, dict):
        raise ValueError(f"{source}: 'roi' must be a mapping")
    if not any(key in candidate for key in _ROI_KEYS):
        raise ValueError(
            f"{source}: expected ROI keys {', '.join(_ROI_KEYS)}; got {sorted(candidate)}"
        )
    try:
        return ROIConfig.from_dict(candidate)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: invalid ROI: {exc}") from exc


def load_roi(path: str | Path) -> ROIConfig:
    """Read a normalised ROI from a ``.json``, ``.yaml`` or ``.yml`` file."""
    target = Path(path).expanduser()
    if not target.is_file():
        raise FileNotFoundError(f"ROI file not found: {target}")
    text = target.read_text(encoding="utf-8")
    if target.suffix.lower() in {".yaml", ".yml"}:
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"{target}: invalid YAML: {exc}") from exc
    else:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{target}: invalid JSON: {exc}") from exc
    return _parse_mapping(data, source=target)


def save_roi(path: str | Path, roi: ROIConfig) -> Path:
    """Write a ROI file, choosing YAML for ``.yaml``/``.yml`` and JSON otherwise."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"roi": roi.to_dict()}
    if target.suffix.lower() in {".yaml", ".yml"}:
        text = yaml.safe_dump(payload, sort_keys=False)
    else:
        text = json.dumps(payload, indent=2) + "\n"
    target.write_text(text, encoding="utf-8")
    return target
