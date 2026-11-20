"""CLI parsing and end-to-end commands with the scripted backend."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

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
    assert payload["module"] == "detection_core"
    assert payload["opencv"]
    assert "hardware" in payload
    assert payload["models"]["yolo"]["weights_present"] is True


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
