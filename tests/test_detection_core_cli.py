"""CLI parsing and end-to-end commands with the scripted backend."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from detection_core.main import build_parser, main


def test_parser_benchmark_requires_one_input() -> None:
    args = build_parser().parse_args(["benchmark", "--images", "frames"])
    assert args.command == "benchmark"
    assert args.images == "frames"
    assert args.backends is None


def test_check_reports_versions(capsys) -> None:
    code = main(["check"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["module"] == "ingrav.foundation.detection"
    assert payload["opencv"]
    assert "hardware" in payload
    yolo = payload["models"]["yolo"]
    assert isinstance(yolo["weights_present"], bool)
    assert yolo["weights_present"] is Path(yolo["weights"]).is_file()


def test_preview_writes_annotated_frames(sample_clip: Path, tmp_path: Path, capsys) -> None:
    output = tmp_path / "preview"
    code = main(
        [
            "preview",
            "--source",
            str(sample_clip),
            "--backend",
            "fake",
            "--frames",
            "2",
            "--out",
            str(output),
        ]
    )
    assert code == 0
    assert "frame 0" in capsys.readouterr().out
    files = sorted(output.glob("*.jpg"))
    assert len(files) == 2
    assert cv2.imread(str(files[0])) is not None


def test_benchmark_cli_writes_reports(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    cv2.imwrite(str(images / "empty.jpg"), np.full((120, 160, 3), 20, dtype=np.uint8))
    json_path = tmp_path / "report.json"
    markdown_path = tmp_path / "report.md"
    code = main(
        [
            "benchmark",
            "--images",
            str(images),
            "--backend",
            "fake",
            "--quiet",
            "--json",
            str(json_path),
            "--markdown",
            str(markdown_path),
        ]
    )
    assert code == 0
    assert json.loads(json_path.read_text(encoding="utf-8"))["samples"] == 1
    assert "Module 01" in markdown_path.read_text(encoding="utf-8")


def test_benchmark_cli_rejects_two_inputs(tmp_path: Path, capsys) -> None:
    code = main(
        [
            "benchmark",
            "--images",
            str(tmp_path),
            "--source",
            "clip.mp4",
        ]
    )
    assert code == 2
    assert "exactly one" in capsys.readouterr().err


def test_preview_rejects_bad_roi(sample_clip: Path, capsys) -> None:
    code = main(
        [
            "preview",
            "--source",
            str(sample_clip),
            "--backend",
            "fake",
            "--roi",
            "0.1,0.2,0.3",
        ]
    )
    assert code == 2
    assert "--roi" in capsys.readouterr().err


def test_preview_rejects_two_backends(sample_clip: Path, capsys) -> None:
    code = main(
        [
            "preview",
            "--source",
            str(sample_clip),
            "--backend",
            "fake",
            "--backend",
            "yolo",
        ]
    )
    assert code == 2
    assert "exactly one" in capsys.readouterr().err


def test_benchmark_cli_accepts_roi_file(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    cv2.imwrite(str(images / "empty.jpg"), np.full((120, 160, 3), 20, dtype=np.uint8))
    roi_path = tmp_path / "roi.json"
    roi_path.write_text(
        json.dumps({"roi": {"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5, "pad_pct": 0.1}}),
        encoding="utf-8",
    )
    code = main(
        [
            "benchmark",
            "--images",
            str(images),
            "--backend",
            "fake",
            "--roi-file",
            str(roi_path),
            "--quiet",
        ]
    )
    assert code == 0


def test_resolve_source_prefers_cli_then_env(
    monkeypatch: pytest.MonkeyPatch,
    sample_clip: Path,
) -> None:
    from detection_core.main import _resolve_source

    monkeypatch.delenv("DETECTION_SOURCE", raising=False)
    monkeypatch.delenv("CAM_01_SOURCE_URL", raising=False)
    args = build_parser().parse_args(["preview", "--source", str(sample_clip)])
    assert _resolve_source(args) == str(sample_clip)

    monkeypatch.setenv("DETECTION_SOURCE", str(sample_clip))
    args = build_parser().parse_args(["preview"])
    assert _resolve_source(args) == str(sample_clip)

    monkeypatch.delenv("DETECTION_SOURCE", raising=False)
    monkeypatch.setenv("CAM_01_SOURCE_URL", str(sample_clip))
    args = build_parser().parse_args(["preview"])
    assert _resolve_source(args) == str(sample_clip)

    monkeypatch.delenv("CAM_01_SOURCE_URL", raising=False)
    with pytest.raises(ValueError):
        _resolve_source(build_parser().parse_args(["preview"]))


def test_resolve_rtsp_transport_env_and_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from detection_core.main import _resolve_rtsp_transport

    args = build_parser().parse_args(["preview", "--source", "rtsp://h/s"])
    assert _resolve_rtsp_transport(args) == "tcp"
    assert (
        build_parser()
        .parse_args(["preview", "--source", "rtsp://h/s", "--rtsp-transport", "udp"])
        .rtsp_transport
        == "udp"
    )

    monkeypatch.setenv("CAM_01_RTSP_TRANSPORT", "udp")
    args = build_parser().parse_args(["preview", "--source", "rtsp://h/s"])
    assert _resolve_rtsp_transport(args) == "udp"

    monkeypatch.setenv("CAM_01_RTSP_TRANSPORT", "carrier-pigeon")
    with pytest.raises(ValueError):
        _resolve_rtsp_transport(build_parser().parse_args(["preview", "--source", "rtsp://h/s"]))


def test_resolve_backends_env_and_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from detection_core.main import _resolve_backends

    monkeypatch.delenv("DETECTION_BACKEND", raising=False)
    assert _resolve_backends(build_parser().parse_args(["benchmark", "--images", "frames"])) == [
        "yolo"
    ]
    assert _resolve_backends(
        build_parser().parse_args(["preview", "--source", "x", "--backend", "fake"])
    ) == ["fake"]

    monkeypatch.setenv("DETECTION_BACKEND", "mirage")
    assert _resolve_backends(build_parser().parse_args(["preview", "--source", "x"])) == ["mirage"]

    monkeypatch.setenv("DETECTION_BACKEND", "nope")
    with pytest.raises(ValueError):
        _resolve_backends(build_parser().parse_args(["preview", "--source", "x"]))


def test_preview_uses_env_source_and_backend(
    sample_clip: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DETECTION_SOURCE", str(sample_clip))
    monkeypatch.setenv("DETECTION_BACKEND", "fake")
    monkeypatch.delenv("CAM_01_SOURCE_URL", raising=False)
    output = tmp_path / "env_preview"
    code = main(["preview", "--frames", "1", "--out", str(output)])
    assert code == 0
    assert list(output.glob("*.jpg"))


def test_main_loads_dotenv_from_working_directory(
    sample_clip: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = ("DETECTION_SOURCE", "DETECTION_BACKEND", "CAM_01_SOURCE_URL")
    saved = {key: os.environ.get(key) for key in keys}
    for key in keys:
        os.environ.pop(key, None)
    try:
        (tmp_path / ".env").write_text(
            f"DETECTION_SOURCE={sample_clip}\nDETECTION_BACKEND=fake\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(tmp_path)
        output = tmp_path / "dotenv_preview"
        assert main(["preview", "--frames", "1", "--out", str(output)]) == 0
        assert list(output.glob("*.jpg"))
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
