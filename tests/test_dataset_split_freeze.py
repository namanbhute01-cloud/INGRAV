"""Frozen test split: grouping rules, manifest integrity and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ingrav.apps.cli.detection_cli import main
from ingrav.foundation.detection.evaluation.dataset import DatasetError
from ingrav.foundation.detection.evaluation.splits import (
    freeze_test_split,
    verify_test_split,
)


def _dataset(
    tmp_path: Path,
    *,
    train: tuple[str, ...] = ("visitA__frame1.jpg",),
    val: tuple[str, ...] = ("visitB__frame1.jpg",),
    test: tuple[str, ...] = ("visitC__frame1.jpg", "visitD__frame1.jpg"),
) -> Path:
    root = tmp_path / "dataset"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "dataset.yaml").write_text(
        """
path: .
train: images/train
val: images/val
test: images/test
names:
  0: car
  1: bus
  2: truck
""",
        encoding="utf-8",
    )
    for split, names in (("train", train), ("val", val), ("test", test)):
        images = root / "images" / split
        labels = root / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for name in names:
            (images / name).write_bytes(f"{split}/{name}".encode())
    (root / "labels" / "test" / "visitC__frame1.txt").write_text(
        "2 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    return root


def test_freeze_writes_a_complete_manifest(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    manifest = freeze_test_split(root)
    target = root / "test_split_manifest.json"
    assert target.is_file()
    assert manifest["image_count"] == 2
    assert manifest["groups"] == ["visitC", "visitD"]
    assert manifest["accuracy"] == "NOT EVALUATED"
    assert manifest["frozen"] is True
    assert len(str(manifest["test_split_sha256"])) == 64
    images = {entry["path"]: entry for entry in manifest["images"]}
    assert images["images/test/visitC__frame1.jpg"]["label_sha256"] is not None
    assert images["images/test/visitD__frame1.jpg"]["label_sha256"] is None
    assert json.loads(target.read_text(encoding="utf-8")) == manifest


def test_empty_test_split_is_refused(tmp_path: Path) -> None:
    root = _dataset(tmp_path, test=())
    with pytest.raises(DatasetError, match="test split is empty"):
        freeze_test_split(root)


def test_ungrouped_filenames_are_refused(tmp_path: Path) -> None:
    root = _dataset(tmp_path, test=("plain.jpg",))
    with pytest.raises(DatasetError, match="group names"):
        freeze_test_split(root)


def test_group_leakage_is_refused(tmp_path: Path) -> None:
    root = _dataset(tmp_path, train=("visitC__frame1.jpg",))
    with pytest.raises(DatasetError, match="visitC"):
        freeze_test_split(root)


def test_manifest_is_not_overwritten_without_permission(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    freeze_test_split(root)
    with pytest.raises(DatasetError, match="already exists"):
        freeze_test_split(root)
    second = freeze_test_split(root, overwrite=True)
    assert second["image_count"] == 2


def test_verify_accepts_an_untouched_split(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    freeze_test_split(root)
    result = verify_test_split(root)
    assert result.ok
    assert result.checked == 2
    assert result.changed == ()


def test_verify_detects_changed_missing_and_extra_images(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    freeze_test_split(root)
    (root / "images" / "test" / "visitC__frame1.jpg").write_bytes(b"tampered")
    (root / "images" / "test" / "visitD__frame1.jpg").unlink()
    (root / "images" / "test" / "visitE__frame1.jpg").write_bytes(b"new")
    result = verify_test_split(root)
    assert not result.ok
    assert "images/test/visitC__frame1.jpg" in result.changed
    assert "images/test/visitD__frame1.jpg" in result.missing
    assert "images/test/visitE__frame1.jpg" in result.extra


def test_verify_detects_label_changes(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    freeze_test_split(root)
    (root / "labels" / "test" / "visitC__frame1.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    result = verify_test_split(root)
    assert not result.ok
    assert "images/test/visitC__frame1.jpg" in result.changed


def test_verify_detects_dataset_yaml_and_manifest_tampering(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    freeze_test_split(root)
    with (root / "dataset.yaml").open("a", encoding="utf-8") as handle:
        handle.write("\n# edited after freeze\n")
    result = verify_test_split(root)
    assert not result.ok
    assert result.dataset_yaml_changed
    assert not result.manifest_digest_ok


def test_cli_freeze_and_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _dataset(tmp_path)
    assert main(["freeze-test", "--dataset", str(root)]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["frozen"] is True

    assert main(["verify-test", "--dataset", str(root)]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["ok"] is True

    (root / "images" / "test" / "visitC__frame1.jpg").write_bytes(b"changed")
    assert main(["verify-test", "--dataset", str(root)]) == 1
