"""The minimal .env loader used by both entrypoints."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from detection_core.env import load_env_file, parse_env_file


def test_missing_file_is_not_an_error(tmp_path: Path) -> None:
    assert parse_env_file(tmp_path / "missing.env") == {}
    assert load_env_file(tmp_path / "missing.env") == {}


def test_parses_comments_export_quotes_and_blanks(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text(
        "\n".join(
            [
                "# comment",
                "",
                "CAM_01_SOURCE_TYPE=webcam",
                "export CAM_01_SOURCE_URL=0",
                'CAM_01_SOURCE_URL_QUOTED="/dev/video0"',
                "CAM_01_RTSP_TRANSPORT='tcp'",
            ]
        ),
        encoding="utf-8",
    )
    values = parse_env_file(path)
    assert values == {
        "CAM_01_SOURCE_TYPE": "webcam",
        "CAM_01_SOURCE_URL": "0",
        "CAM_01_SOURCE_URL_QUOTED": "/dev/video0",
        "CAM_01_RTSP_TRANSPORT": "tcp",
    }


def test_existing_environment_wins_unless_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / ".env"
    path.write_text("TEST_ENV_KEY=from-file\nTEST_ENV_ONLY=file\n", encoding="utf-8")
    monkeypatch.setenv("TEST_ENV_KEY", "from-shell")
    monkeypatch.delenv("TEST_ENV_ONLY", raising=False)

    load_env_file(path)
    assert os.environ["TEST_ENV_KEY"] == "from-shell"
    assert os.environ["TEST_ENV_ONLY"] == "file"

    load_env_file(path, override=True)
    assert os.environ["TEST_ENV_KEY"] == "from-file"


@pytest.mark.parametrize("line", ["NO_EQUALS", "=value", "1BAD=value", "BAD-KEY=value"])
def test_invalid_lines_name_the_line_without_echoing_values(tmp_path: Path, line: str) -> None:
    path = tmp_path / ".env"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ValueError) as caught:
        parse_env_file(path)
    assert "line 1" in str(caught.value)
    assert line not in str(caught.value)


def test_loads_example_file_if_present() -> None:
    example = Path(__file__).resolve().parents[1] / ".env.example"
    values = parse_env_file(example)
    assert values["CAM_01_SOURCE_TYPE"] in {"file", "webcam", "rtsp"}
    assert "CAM_01_SOURCE_URL" in values
