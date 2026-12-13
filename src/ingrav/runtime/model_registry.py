"""Model registry: the single source of truth for model backends and weights.

``.env`` selects a registry id (for example ``DETECTION_MODEL=vehicle_yolo26n``);
this module resolves it into the backend, weights, classes and thresholds the
detection foundation needs.  A legacy weights path in ``DETECTION_MODEL`` keeps
working unchanged.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_BACKENDS = {"yolo", "mirage", "fake"}


class ModelRegistryError(ValueError):
    """The registry file is missing, malformed or references an unknown model."""


@dataclass(frozen=True, slots=True)
class ModelEntry:
    """One selectable model definition."""

    model_id: str
    backend: str
    task: str | None = None
    weights: str | None = None
    classes: tuple[str, ...] = ()
    conf: float | None = None
    iou: float | None = None
    max_det: int | None = None
    imgsz: int | None = None
    imgsz_min: int | None = None
    imgsz_max: int | None = None
    device: str | None = None
    licence: str | None = None
    status: str | None = None
    sha256: str | None = None
    source: str | None = None
    requires: Mapping[str, str] = field(default_factory=dict)
    prompts: tuple[str, ...] = ()
    eval_report: str | None = None

    def __post_init__(self) -> None:
        if not self.model_id:
            raise ModelRegistryError("model id must not be empty")
        if self.backend not in SUPPORTED_BACKENDS:
            raise ModelRegistryError(
                f"model {self.model_id!r} uses unsupported backend {self.backend!r}; "
                f"expected one of {sorted(SUPPORTED_BACKENDS)}"
            )
        if self.conf is not None and not 0.0 < self.conf < 1.0:
            raise ModelRegistryError(f"model {self.model_id!r} has invalid conf")
        if self.iou is not None and not 0.0 < self.iou < 1.0:
            raise ModelRegistryError(f"model {self.model_id!r} has invalid iou")
        if self.max_det is not None and not 0 < self.max_det <= 10_000:
            raise ModelRegistryError(f"model {self.model_id!r} has invalid max_det")
        if self.task is not None and self.task not in {"detect", "segment", "classify", "pose"}:
            raise ModelRegistryError(f"model {self.model_id!r} has unsupported task {self.task!r}")
        for name in ("imgsz", "imgsz_min", "imgsz_max"):
            value = getattr(self, name)
            if value is not None and (value <= 0 or value % 32):
                raise ModelRegistryError(
                    f"model {self.model_id!r} {name} must be a positive multiple of 32"
                )

    @property
    def classes_or_prompts(self) -> tuple[str, ...]:
        """Canonical classes, falling back to open-vocabulary prompts."""
        return self.classes or self.prompts


class ModelRegistry:
    """Parsed ``models/registry.yaml`` with helpers for selection."""

    def __init__(self, models: Mapping[str, ModelEntry], *, default: str | None = None) -> None:
        self.models = dict(models)
        self.default = default
        if default is not None and default not in self.models:
            raise ModelRegistryError(f"default model {default!r} is not defined")

    @classmethod
    def load(cls, path: str | Path) -> ModelRegistry:
        """Load and validate a registry file."""
        registry_path = Path(path)
        try:
            data = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ModelRegistryError(f"cannot read model registry {registry_path}: {exc}") from exc
        except yaml.YAMLError as exc:
            raise ModelRegistryError(f"invalid YAML in model registry {registry_path}") from exc
        if not isinstance(data, dict):
            raise ModelRegistryError(f"model registry {registry_path} must be a mapping")
        raw_models = data.get("models", {})
        if not isinstance(raw_models, dict):
            raise ModelRegistryError("registry 'models' must be a mapping")
        models: dict[str, ModelEntry] = {}
        for model_id, raw in raw_models.items():
            if not isinstance(raw, dict):
                raise ModelRegistryError(f"model {model_id!r} must be a mapping")
            models[str(model_id)] = _entry(str(model_id), raw)
        default = data.get("default")
        if default is not None:
            default = str(default)
        return cls(models, default=default)

    def get(self, model_id: str) -> ModelEntry | None:
        """Return an entry by id or ``None``."""
        return self.models.get(model_id)

    def require(self, model_id: str) -> ModelEntry:
        """Return an entry or raise with a list of known ids."""
        entry = self.get(model_id)
        if entry is None:
            known = ", ".join(sorted(self.models)) or "<none>"
            raise ModelRegistryError(f"unknown model id {model_id!r}; known: {known}")
        return entry

    def resolve(self, selection: str) -> ModelEntry | None:
        """Resolve a registry id; treat a path/extension as legacy weights."""
        value = selection.strip()
        if not value:
            return None
        if value in self.models:
            return self.models[value]
        suffix = Path(value).suffix.lower()
        if "/" in value or "\\" in value or suffix in {".pt", ".onnx", ".engine", ".xml", ".bin"}:
            return None
        raise ModelRegistryError(
            f"DETECTION_MODEL={value!r} is not a known registry id "
            "and does not look like a weights path"
        )

    def describe(self) -> dict[str, Any]:
        """Small JSON-friendly summary for health/config output."""
        return {
            "default": self.default,
            "models": {
                model_id: {
                    "backend": entry.backend,
                    "classes": list(entry.classes),
                    "licence": entry.licence,
                    "status": entry.status,
                }
                for model_id, entry in self.models.items()
            },
        }


def _entry(model_id: str, raw: Mapping[str, Any]) -> ModelEntry:
    classes_raw = raw.get("classes", ())
    if isinstance(classes_raw, Mapping) or (
        isinstance(classes_raw, Sequence) and not isinstance(classes_raw, str)
    ):
        classes = tuple(str(name) for name in classes_raw)
    elif classes_raw in (None, ""):
        classes = ()
    else:
        raise ModelRegistryError(f"model {model_id!r} classes must be a mapping or list")
    prompts_raw = raw.get("prompts", ())
    prompts = (
        tuple(str(item) for item in prompts_raw)
        if isinstance(prompts_raw, Sequence) and not isinstance(prompts_raw, str)
        else ()
    )
    thresholds = raw.get("thresholds", {})
    input_config = raw.get("input", {})
    requires = raw.get("requires", {})
    if not isinstance(thresholds, Mapping) or not isinstance(input_config, Mapping):
        raise ModelRegistryError(f"model {model_id!r} thresholds/input must be mappings")
    if not isinstance(requires, Mapping):
        raise ModelRegistryError(f"model {model_id!r} requires must be a mapping")
    weights = raw.get("weights")
    return ModelEntry(
        model_id=model_id,
        backend=str(raw.get("backend", "")),
        task=str(raw["task"]) if "task" in raw else None,
        weights=str(weights) if weights is not None else None,
        classes=classes,
        conf=float(thresholds["conf"]) if "conf" in thresholds else None,
        iou=float(thresholds["iou"]) if "iou" in thresholds else None,
        max_det=int(raw["max_det"]) if "max_det" in raw else None,
        imgsz=int(input_config["imgsz"]) if "imgsz" in input_config else None,
        imgsz_min=int(input_config["imgsz_min"]) if "imgsz_min" in input_config else None,
        imgsz_max=int(input_config["imgsz_max"]) if "imgsz_max" in input_config else None,
        device=str(raw["device"]) if "device" in raw else None,
        licence=str(raw["licence"]) if "licence" in raw else None,
        status=str(raw["status"]) if "status" in raw else None,
        sha256=str(raw["sha256"]) if "sha256" in raw else None,
        source=str(raw["source"]) if "source" in raw else None,
        requires={str(key): str(value) for key, value in requires.items()},
        prompts=prompts,
        eval_report=str(raw["eval_report"]) if "eval_report" in raw else None,
    )


def registry_path_for(config_path: str | Path) -> Path:
    """Return the registry path for a ``config/cameras.yaml`` location."""
    override = os.environ.get("INGRAV_MODEL_REGISTRY", "").strip()
    if override:
        return Path(override)
    return Path(config_path).resolve().parent.parent / "models" / "registry.yaml"


__all__ = [
    "SUPPORTED_BACKENDS",
    "ModelEntry",
    "ModelRegistry",
    "ModelRegistryError",
    "registry_path_for",
]
