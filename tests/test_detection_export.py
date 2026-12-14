"""OpenVINO export build step: provenance, safety and CLI wiring."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest

from ingrav.apps.cli.detection_cli import main
from ingrav.foundation.detection.export import ExportError, export_openvino


class _FakeYolo:
    last_kwargs: ClassVar[dict[str, object]] = {}
    fail = False
    produce_ir = True

    def __init__(self, path: str) -> None:
        self.path = Path(path)

    def export(self, **kwargs: object) -> str:
        type(self).last_kwargs = dict(kwargs)
        if type(self).fail:
            raise RuntimeError("exporter exploded")
        target = self.path.with_name(f"{self.path.stem}_openvino_model")
        target.mkdir(parents=True, exist_ok=True)
        if type(self).produce_ir:
            (target / "model.xml").write_text("<net/>", encoding="utf-8")
            (target / "model.bin").write_bytes(b"\x00")
        return str(target)


@pytest.fixture()
def fake_ultralytics(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.SimpleNamespace(YOLO=_FakeYolo, __version__="9.9.9-test")
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    _FakeYolo.fail = False
    _FakeYolo.produce_ir = True
    _FakeYolo.last_kwargs = {}


def _weights(tmp_path: Path) -> Path:
    path = tmp_path / "vehicle_yolo26n.pt"
    path.write_bytes(b"fake-checkpoint")
    return path


def test_export_copies_provenance_and_never_touches_the_source(
    tmp_path: Path, fake_ultralytics: None
) -> None:
    source = _weights(tmp_path)
    before = source.read_bytes()
    out = tmp_path / "openvino" / "vehicle_yolo26n"
    result = export_openvino(source, out=out)

    assert (out / "model.xml").is_file()
    assert source.read_bytes() == before
    assert result.source_sha256 == hashlib.sha256(before).hexdigest()
    assert result.package_version == "9.9.9-test"
    assert _FakeYolo.last_kwargs == {
        "format": "openvino",
        "imgsz": 640,
        "half": True,
        "dynamic": False,
        "device": "cpu",
    }
    metadata = json.loads((out / "export.json").read_text(encoding="utf-8"))
    assert metadata["precision"] == "FP16"
    assert metadata["accuracy"] == "NOT EVALUATED"
    assert metadata["source_weights"] == str(source.resolve())


def test_export_supports_fp32_and_dynamic_shapes(tmp_path: Path, fake_ultralytics: None) -> None:
    result = export_openvino(_weights(tmp_path), imgsz=320, half=False, dynamic=True)
    assert result.output_dir.name == "vehicle_yolo26n_openvino_model"
    assert _FakeYolo.last_kwargs["half"] is False
    assert _FakeYolo.last_kwargs["dynamic"] is True
    assert _FakeYolo.last_kwargs["imgsz"] == 320


def test_export_refuses_to_overwrite_an_existing_directory(
    tmp_path: Path, fake_ultralytics: None
) -> None:
    out = tmp_path / "already-there"
    out.mkdir()
    with pytest.raises(ExportError, match="already exists"):
        export_openvino(_weights(tmp_path), out=out)


def test_export_validates_inputs(tmp_path: Path, fake_ultralytics: None) -> None:
    with pytest.raises(ExportError, match="not found"):
        export_openvino(tmp_path / "missing.pt")
    with pytest.raises(ExportError, match="multiple of 32"):
        export_openvino(_weights(tmp_path), imgsz=300)


def test_exporter_failure_is_wrapped(tmp_path: Path, fake_ultralytics: None) -> None:
    _FakeYolo.fail = True
    with pytest.raises(ExportError, match="OpenVINO export failed"):
        export_openvino(_weights(tmp_path), out=tmp_path / "out")


def test_exporter_must_produce_an_ir(tmp_path: Path, fake_ultralytics: None) -> None:
    _FakeYolo.produce_ir = False
    with pytest.raises(ExportError, match="did not produce"):
        export_openvino(_weights(tmp_path), out=tmp_path / "out")


def test_cli_export_prints_metadata_and_writes_json(
    tmp_path: Path, fake_ultralytics: None, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _weights(tmp_path)
    out = tmp_path / "cli-openvino"
    report = tmp_path / "export-report.json"
    code = main(
        [
            "export",
            "--model",
            str(source),
            "--out",
            str(out),
            "--json",
            str(report),
        ]
    )
    printed = json.loads(capsys.readouterr().out)
    assert code == 0
    assert report.is_file()
    assert printed["format"] == "openvino"
    assert printed["accuracy"] == "NOT EVALUATED"
    assert printed["model_id"] is None
