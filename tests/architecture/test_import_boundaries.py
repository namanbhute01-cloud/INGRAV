"""Enforce INGRAV's module boundaries with an AST scan.

Rules (architecture §4.2):
- contracts import only the standard library and NumPy;
- a module never imports the application or another module;
- heavy runtime libraries live only in the implementation files that need them.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
CONTRACTS = "ingrav_contracts"
APP = "industrial_vision"
MODULES = (
    "detection_core",
    "anpr_core",
    "tracking_core",
    "event_core",
    "cargo_core",
    "integration_core",
)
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
}
STDLIB = set(sys.stdlib_module_names)


def _python_files(package: str) -> list[Path]:
    root = SRC / package
    if not root.is_dir():
        return []
    return sorted(root.rglob("*.py"))


def _absolute_imports(path: Path) -> Iterator[tuple[str, int]]:
    """Yield ``(top_level_name, line)`` for every absolute import in *path*."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0], node.lineno
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                continue
            if node.module:
                yield node.module.split(".")[0], node.lineno


def _relative(path: Path) -> str:
    return path.relative_to(SRC).as_posix()


def test_contracts_import_only_stdlib_and_numpy() -> None:
    violations: list[str] = []
    for path in _python_files(CONTRACTS):
        for name, line in _absolute_imports(path):
            if name in {CONTRACTS, "numpy"} or name in STDLIB:
                continue
            violations.append(f"{_relative(path)}:{line} imports {name}")
    assert not violations, "contracts must stay pure:\n" + "\n".join(violations)


def test_modules_do_not_import_app_or_each_other() -> None:
    violations: list[str] = []
    for module in MODULES:
        for path in _python_files(module):
            for name, line in _absolute_imports(path):
                if name == APP or (name in MODULES and name != module):
                    violations.append(f"{_relative(path)}:{line} imports {name}")
    assert not violations, "module isolation broken:\n" + "\n".join(violations)


def test_heavy_runtime_imports_are_isolated() -> None:
    violations: list[str] = []
    for package in (CONTRACTS, APP, *MODULES):
        for path in _python_files(package):
            rel = _relative(path)
            for name, line in _absolute_imports(path):
                if name not in HEAVY_RUNTIMES:
                    continue
                if _heavy_import_allowed(rel):
                    continue
                violations.append(f"{rel}:{line} imports heavy runtime {name}")
    assert not violations, "heavy runtimes must stay in backend files:\n" + "\n".join(violations)


def _heavy_import_allowed(relative_path: str) -> bool:
    allowed_prefixes = (
        "detection_core/detection/",
        "anpr_core/detect/",
        "anpr_core/ocr/",
        "tracking_core/bytetrack",
        "cargo_core/segment/",
    )
    if not relative_path.startswith(allowed_prefixes):
        return False
    # Base/fake/registry files must stay importable without the runtime.
    filename = relative_path.rsplit("/", 1)[-1]
    return filename not in {"base.py", "fake.py", "registry.py", "__init__.py"}


@pytest.mark.parametrize("module", MODULES)
def test_module_packages_exist_or_are_not_required_yet(module: str) -> None:
    """Every listed module is either present or explicitly future work."""
    if module in {"anpr_core", "tracking_core", "event_core", "cargo_core", "integration_core"}:
        # These are introduced phase by phase.  The test documents the target
        # and fails only if a package exists but is not importable.
        root = SRC / module
        if root.is_dir():
            assert (root / "__init__.py").is_file()
    else:
        assert (SRC / module / "__init__.py").is_file()
