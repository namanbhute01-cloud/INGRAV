"""Enforce INGRAV's layered imports and heavy-library isolation.

The rules mirror ``docs/architecture/INGRAV_PLATFORM_ARCHITECTURE.md``:

- ``contracts`` import only the standard library and NumPy;
- layers point downward (apps → usecases → capabilities → foundation →
  contracts/runtime) and never upward;
- sibling foundations (video_source, detection, storage) and sibling
  capabilities never import each other;
- heavy model/capture libraries stay in the adapter files that need them.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
ROOT = SRC / "ingrav"

LAYERS = {
    "contracts": 0,
    "runtime": 1,
    "foundation": 2,
    "capabilities": 3,
    "usecases": 4,
    "apps": 5,
}
INDEPENDENT_GROUPS = {
    "foundation": ("video_source", "detection", "storage"),
    "capabilities": ("tracking", "zone_events", "anpr", "cargo_inspection"),
    "usecases": ("inbound_goods",),
}
HEAVY_RUNTIMES = {
    "ultralytics",
    "torch",
    "torchvision",
    "cactus",
    "onnxruntime",
    "paddle",
    "paddleocr",
    "rapidocr_onnxruntime",
    "fast_alpr",
    "fast_plate_ocr",
    "open_image_models",
    "transformers",
    "easyocr",
    "cv2",
}
STDLIB = set(sys.stdlib_module_names)


def _python_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*.py") if "__pycache__" not in path.parts)


def _imports(path: Path) -> Iterator[tuple[str, int, bool]]:
    """Yield ``(module, line, in_function)`` for absolute imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    function_lines = {
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    def inside_function(line: int) -> bool:
        return any(start <= line for start in function_lines)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, node.lineno, inside_function(node.lineno)
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                continue
            yield node.module, node.lineno, inside_function(node.lineno)


def _relative(path: Path) -> str:
    return path.relative_to(SRC).as_posix()


def _layer_of(module: str) -> int | None:
    parts = module.split(".")
    if len(parts) < 2 or parts[0] != "ingrav":
        return None
    return LAYERS.get(parts[1])


def test_contracts_import_only_stdlib_and_numpy() -> None:
    violations: list[str] = []
    for path in _python_files(ROOT / "contracts"):
        for name, line, _ in _imports(path):
            top = name.split(".")[0]
            if top in {"ingrav", "numpy"} or top in STDLIB:
                continue
            violations.append(f"{_relative(path)}:{line} imports {name}")
    assert not violations, "contracts must stay pure:\n" + "\n".join(violations)


def test_layers_only_import_downward() -> None:
    violations: list[str] = []
    for path in _python_files(ROOT):
        rel = path.relative_to(ROOT)
        if len(rel.parts) < 2:
            continue
        home = LAYERS[rel.parts[0]]
        for name, line, _ in _imports(path):
            target = _layer_of(name)
            if target is None:
                continue
            if target > home:
                violations.append(
                    f"{_relative(path)}:{line} ({rel.parts[0]}) imports higher layer {name}"
                )
    assert not violations, "layer direction broken:\n" + "\n".join(violations)


def test_foundations_and_capabilities_are_independent() -> None:
    violations: list[str] = []
    for layer, siblings in INDEPENDENT_GROUPS.items():
        for path in _python_files(ROOT / layer):
            rel = path.relative_to(ROOT / layer)
            if len(rel.parts) < 2 or rel.parts[0] not in siblings:
                continue
            own = rel.parts[0]
            for name, line, _ in _imports(path):
                parts = name.split(".")
                if len(parts) >= 3 and parts[0] == "ingrav" and parts[1] == layer:
                    target = parts[2]
                    if target in siblings and target != own:
                        violations.append(f"{_relative(path)}:{line} imports sibling {name}")
    assert not violations, "sibling modules must stay independent:\n" + "\n".join(violations)


def test_heavy_runtime_imports_are_isolated() -> None:
    violations: list[str] = []
    for path in _python_files(ROOT):
        rel = _relative(path)
        for name, line, _ in _imports(path):
            if name.split(".")[0] not in HEAVY_RUNTIMES:
                continue
            if _heavy_import_allowed(rel):
                continue
            violations.append(f"{rel}:{line} imports heavy runtime {name}")
    assert not violations, "heavy runtimes must stay in backend files:\n" + "\n".join(violations)


def _heavy_import_allowed(relative_path: str) -> bool:
    allowed_prefixes = (
        "ingrav/foundation/video_source/core/",
        "ingrav/foundation/video_source/adapters/",
        "ingrav/foundation/video_source/engines/",
        "ingrav/foundation/video_source/manager.py",
        "ingrav/foundation/video_source/reader.py",
        "ingrav/foundation/video_source/stream.py",
        "ingrav/foundation/detection/backends/",
        "ingrav/foundation/detection/export.py",
        "ingrav/foundation/storage/codec.py",
        "ingrav/foundation/detection/regions/editor.py",
        "ingrav/foundation/detection/evaluation/runner.py",
        "ingrav/foundation/detection/evaluation/performance.py",
        # The evaluation package is an adapter surface: dataset/native/
        # vehicle_eval decode images or run Ultralytics and must import the
        # heavy runtimes locally to the module that needs them.
        "ingrav/foundation/detection/evaluation/",
        "ingrav/foundation/detection/visualization/",
        "ingrav/capabilities/anpr/detect/",
        "ingrav/capabilities/anpr/ocr/",
        "ingrav/capabilities/anpr/preprocess/",
        "ingrav/capabilities/anpr/benchmark/",
        "ingrav/capabilities/anpr/main.py",
        "ingrav/capabilities/anpr/worker.py",
        "ingrav/capabilities/anpr/visualization/",
        "ingrav/capabilities/tracking/",
        "ingrav/apps/",
    )
    if relative_path.startswith("ingrav/apps/"):
        return True
    if not relative_path.startswith(allowed_prefixes):
        return False
    # Base/fake/registry files must stay importable without the runtime.
    filename = relative_path.rsplit("/", 1)[-1]
    return filename not in {"base.py", "fake.py", "registry.py", "__init__.py"}


@pytest.mark.parametrize(
    "package",
    [
        "ingrav/contracts",
        "ingrav/runtime",
        "ingrav/foundation/video_source",
        "ingrav/foundation/detection",
        "ingrav/foundation/storage",
        "ingrav/capabilities/tracking",
        "ingrav/capabilities/anpr",
        "ingrav/usecases/inbound_goods",
        "ingrav/apps",
    ],
)
def test_required_packages_exist(package: str) -> None:
    assert (SRC / package / "__init__.py").is_file()
