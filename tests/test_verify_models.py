"""Tests for the model manifest verifier."""

from __future__ import annotations

import hashlib
from pathlib import Path

from tools.verify_models import main, verify_manifest


def _write_manifest(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def test_repository_manifest_is_valid() -> None:
    assert verify_manifest(Path("models/manifest.yaml"), Path(".")) == []


def test_hash_check_accepts_matching_file_and_rejects_mismatch(tmp_path: Path) -> None:
    weights = tmp_path / "models" / "w.bin"
    weights.parent.mkdir()
    weights.write_bytes(b"hello")
    digest = hashlib.sha256(b"hello").hexdigest()
    manifest = _write_manifest(
        tmp_path / "manifest.yaml",
        f"""
models:
  - id: demo
    role: vehicle_detector
    backend: yolo
    file: models/w.bin
    sha256: "{digest}"
    version: "1"
    licence: "MIT"
    source: "test"
    status: candidate
    required: true
""",
    )
    assert verify_manifest(manifest, tmp_path) == []

    manifest.write_text(manifest.read_text().replace(digest, "0" * 64), encoding="utf-8")
    problems = verify_manifest(manifest, tmp_path)
    assert any("sha256 mismatch" in problem for problem in problems)


def test_missing_required_weights_and_bad_status(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path / "manifest.yaml",
        """
models:
  - id: demo
    role: vehicle_detector
    backend: yolo
    file: models/missing.pt
    version: "1"
    licence: "MIT"
    source: "test"
    status: broken
    required: true
""",
    )
    problems = verify_manifest(manifest, tmp_path)
    assert any("invalid status" in problem for problem in problems)
    assert any("required weights missing" in problem for problem in problems)


def test_cli_exit_codes(tmp_path: Path) -> None:
    manifest = _write_manifest(tmp_path / "manifest.yaml", "models: []\n")
    assert main(["--manifest", str(manifest), "--root", str(tmp_path)]) == 0
    manifest.write_text("models: not-a-list\n", encoding="utf-8")
    assert main(["--manifest", str(manifest), "--root", str(tmp_path)]) == 1
