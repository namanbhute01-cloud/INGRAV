"""Model registry loading and ``.env``-driven selection."""

from __future__ import annotations

from pathlib import Path

import pytest

from ingrav.runtime.config import load_cameras_config
from ingrav.runtime.model_registry import (
    ModelRegistry,
    ModelRegistryError,
    registry_path_for,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY = REPO_ROOT / "models" / "registry.yaml"

CAMERAS_YAML = """
cameras:
  - id: CAM_01
    name: Main gate
    source:
      type: file
      url: data/samples/sample.mp4
    detector:
      backend: "${DETECTION_BACKEND:-fake}"
      model: "${DETECTION_MODEL:-models/yolo26n.pt}"
      device: "${DETECTION_DEVICE:-auto}"
      classes: "${DETECTION_CLASSES:-truck,bus,car}"
      conf: "${DETECTION_CONF:-0.10}"
      imgsz_min: 320
      imgsz_max: 960
    default_roi:
      x: 0.30
      y: 0.40
      w: 0.40
      h: 0.40
"""

REGISTRY_YAML = """
default: vehicle_fake
models:
  vehicle_fake:
    backend: fake
    classes: [truck, bus, car]
    thresholds: {conf: 0.2}
    input: {imgsz: 640, imgsz_min: 320, imgsz_max: 640}
    licence: test-only
  vehicle_big:
    backend: yolo
    task: detect
    weights: models/yolo/big.pt
    classes: [truck]
    thresholds: {conf: 0.4, iou: 0.45}
    max_det: 120
    input: {imgsz: 960}
    device: cpu
    licence: AGPL-3.0
"""


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "DETECTION_MODEL",
        "DETECTION_BACKEND",
        "DETECTION_CLASSES",
        "DETECTION_CONF",
        "DETECTION_IOU",
        "DETECTION_MAX_DET",
        "DETECTION_IMGSZ",
        "DETECTION_DEVICE",
        "INGRAV_MODEL_REGISTRY",
    ):
        monkeypatch.delenv(name, raising=False)


def _site(tmp_path: Path, *, registry: str = REGISTRY_YAML) -> Path:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "cameras.yaml").write_text(CAMERAS_YAML, encoding="utf-8")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "registry.yaml").write_text(registry, encoding="utf-8")
    return tmp_path / "config" / "cameras.yaml"


def test_shipped_registry_loads_without_weights() -> None:
    registry = ModelRegistry.load(REGISTRY)
    assert registry.default in registry.models
    assert registry.require("vehicle_mirage").backend == "mirage"
    assert registry.require("plate_yolo_n").licence
    summary = registry.describe()
    assert summary["models"]["vehicle_yolo26n"]["backend"] == "yolo"


def test_shipped_yolo_entry_carries_nms_and_checksum() -> None:
    entry = ModelRegistry.load(REGISTRY).require("vehicle_yolo26n")
    assert entry.task == "detect"
    assert entry.weights == "models/weights/vehicle_yolo26n.pt"
    assert entry.conf == pytest.approx(0.35)
    assert entry.iou == pytest.approx(0.50)
    assert entry.max_det == 300
    assert entry.sha256 and len(entry.sha256) == 64
    assert entry.status == "candidate"


def test_registry_rejects_invalid_task_iou_and_max_det(tmp_path: Path) -> None:
    template = "models:\n  broken:\n    backend: yolo\n    weights: w.pt\n    {extra}\n"
    for extra, match in (
        ("task: rank", "unsupported task"),
        ("thresholds: {iou: 1.5}", "invalid iou"),
        ("max_det: 0", "invalid max_det"),
    ):
        path = tmp_path / "registry.yaml"
        path.write_text(template.format(extra=extra), encoding="utf-8")
        with pytest.raises(ModelRegistryError, match=match):
            ModelRegistry.load(path)


def test_missing_or_invalid_registry_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ModelRegistryError):
        ModelRegistry.load(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ModelRegistryError):
        ModelRegistry.load(bad)
    bad.write_text("models:\n  broken:\n    backend: unknown\n", encoding="utf-8")
    with pytest.raises(ModelRegistryError, match="unsupported backend"):
        ModelRegistry.load(bad)
    bad.write_text("default: nope\nmodels: {}\n", encoding="utf-8")
    with pytest.raises(ModelRegistryError, match="not defined"):
        ModelRegistry.load(bad)


def test_resolve_distinguishes_id_from_legacy_path(tmp_path: Path) -> None:
    registry = ModelRegistry.load(REGISTRY)
    assert registry.resolve("vehicle_yolo26n") is not None
    assert registry.resolve("models/yolo26n.pt") is None
    assert registry.resolve("yolo26n.pt") is None
    assert registry.resolve("") is None
    with pytest.raises(ModelRegistryError, match="not a known registry id"):
        registry.resolve("not_a_model")


def test_env_model_id_selects_backend_weights_classes_and_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = _site(tmp_path)
    monkeypatch.setenv("DETECTION_MODEL", "vehicle_big")
    camera = load_cameras_config(config_path).cameras[0]
    assert camera.detector.backend == "yolo"
    assert camera.detector.model == "models/yolo/big.pt"
    assert camera.detector.classes == ["truck"]
    assert camera.detector.conf == pytest.approx(0.4)
    assert camera.detector.iou == pytest.approx(0.45)
    assert camera.detector.max_det == 120
    assert camera.detector.imgsz_max == 960
    assert camera.detector.imgsz_min == 320
    assert camera.detector.device == "cpu"


def test_legacy_weights_path_keeps_cameras_yaml_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = _site(tmp_path)
    monkeypatch.setenv("DETECTION_MODEL", "yolo26n.pt")
    camera = load_cameras_config(config_path).cameras[0]
    assert camera.detector.backend == "fake"  # cameras.yaml default is untouched
    assert camera.detector.model == "yolo26n.pt"


def test_explicit_env_overrides_win_over_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = _site(tmp_path)
    monkeypatch.setenv("DETECTION_MODEL", "vehicle_big")
    monkeypatch.setenv("DETECTION_CLASSES", "truck,bus")
    monkeypatch.setenv("DETECTION_CONF", "0.55")
    monkeypatch.setenv("DETECTION_IOU", "0.60")
    monkeypatch.setenv("DETECTION_MAX_DET", "42")
    monkeypatch.setenv("DETECTION_IMGSZ", "320")
    monkeypatch.setenv("DETECTION_DEVICE", "cuda:0")
    camera = load_cameras_config(config_path).cameras[0]
    assert camera.detector.classes == ["truck", "bus"]
    assert camera.detector.conf == pytest.approx(0.55)
    assert camera.detector.iou == pytest.approx(0.60)
    assert camera.detector.max_det == 42
    assert camera.detector.imgsz_max == 320
    assert camera.detector.imgsz_min <= 320
    assert camera.detector.device == "cuda:0"


def test_backend_none_disables_registry_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = _site(tmp_path)
    monkeypatch.setenv("DETECTION_MODEL", "vehicle_big")
    monkeypatch.setenv("DETECTION_BACKEND", "none")
    camera = load_cameras_config(config_path).cameras[0]
    assert camera.detector.backend == "none"


def test_registry_path_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    override = tmp_path / "custom" / "registry.yaml"
    monkeypatch.setenv("INGRAV_MODEL_REGISTRY", str(override))
    assert registry_path_for(tmp_path / "config" / "cameras.yaml") == override
    monkeypatch.delenv("INGRAV_MODEL_REGISTRY")
    assert registry_path_for(tmp_path / "config" / "cameras.yaml") == (
        tmp_path / "models" / "registry.yaml"
    )
