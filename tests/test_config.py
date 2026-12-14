"""Configuration loading, environment substitution and validation errors."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from ingrav.runtime.config import (
    CamerasConfig,
    ConfigError,
    load_app_config,
    load_cameras_config,
    load_configs,
    mask_source,
)

APP_YAML = """
timezone: Asia/Kolkata
data_dir: ./data
web:
  host: 0.0.0.0
  port: 8000
  preview_fps: 10
  preview_width: 960
logging:
  level: INFO
  json: true
"""

BASE_CAMERAS = """
cameras:
  - id: CAM_01
    name: Main gate
    source:
      type: file
      url: data/samples/sample.mp4
    default_roi:
      x: 0.30
      y: 0.40
      w: 0.40
      h: 0.40
"""


def write_config(
    tmp_path: Path,
    cameras: str = BASE_CAMERAS,
    app: str = APP_YAML,
) -> Path:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "app.yaml").write_text(app, encoding="utf-8")
    (config_dir / "cameras.yaml").write_text(cameras, encoding="utf-8")
    return config_dir


def valid_cameras(**camera_fields: object) -> str:
    """Build a one-camera YAML string with field overrides at camera level."""
    lines = [
        "cameras:",
        "  - id: CAM_01",
        "    name: Main gate",
        "    source:",
        "      type: file",
        "      url: data/samples/sample.mp4",
        "    default_roi:",
        "      x: 0.30",
        "      y: 0.40",
        "      w: 0.40",
        "      h: 0.40",
    ]
    for key, value in camera_fields.items():
        lines.append(f"    {key}: {value}")
    return "\n".join(lines) + "\n"


def test_project_config_is_valid() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    app, cameras = load_configs(repo_root / "config")
    assert app.timezone == "Asia/Kolkata"
    assert app.data_dir == Path("./data")
    assert len(cameras.cameras) == 4
    # First camera should be C01 (gate entry)
    camera = cameras.cameras[0]
    assert camera.id == "C01"
    assert camera.name == "Gate Front"
    assert camera.role == "gate_entry"
    assert camera.source.type == "file"
    assert camera.detector.backend == "yolo"
    assert camera.detector.classes == ["truck", "bus", "car"]
    assert camera.detector.conf == pytest.approx(0.35)
    assert camera.default_roi.w == pytest.approx(0.40)
    # Verify zone is configured (zone is stored as dict)
    assert camera.zone is not None
    assert camera.zone.get("id") == "factory_entry"
    assert camera.zone.get("direction") == "inbound"


def test_load_configs_with_defaults(tmp_path: Path) -> None:
    config_dir = write_config(tmp_path)
    app, cameras = load_configs(config_dir)
    assert app.web.port == 8000
    camera = cameras.cameras[0]
    assert camera.detector.model == "models/weights/vehicle_yolo26n.pt"
    assert camera.sampling.sample_fps == 5
    assert camera.events.confirm_hits == 3
    assert camera.plate.enabled is False


def test_env_substitution_in_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_CAM_URL", "rtsp://alice:secret@cam.local:554/s1")
    cameras = BASE_CAMERAS.replace(
        "      type: file\n      url: data/samples/sample.mp4",
        "      type: rtsp\n      url: ${TEST_CAM_URL}",
    )
    config_dir = write_config(tmp_path, cameras=cameras)
    _, loaded = load_configs(config_dir)
    source = loaded.cameras[0].source
    assert source.url == "rtsp://alice:secret@cam.local:554/s1"
    assert source.masked_source == "rtsp://***:***@cam.local:554/s1"


def test_env_substitution_in_nested_values_and_int_coercion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_PORT", "8123")
    monkeypatch.setenv("TEST_CAM_ID", "CAM_SHIFT")
    app = APP_YAML.replace("  port: 8000", "  port: ${TEST_PORT}")
    cameras = BASE_CAMERAS.replace("id: CAM_01", "id: ${TEST_CAM_ID}")
    config_dir = write_config(tmp_path, cameras=cameras, app=app)
    loaded_app, loaded_cameras = load_configs(config_dir)
    assert loaded_app.web.port == 8123
    assert loaded_cameras.cameras[0].id == "CAM_SHIFT"


def test_missing_env_var_is_safe_and_names_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TEST_MISSING_CAM", raising=False)
    cameras = BASE_CAMERAS.replace(
        "      type: file\n      url: data/samples/sample.mp4",
        "      type: rtsp\n      url: ${TEST_MISSING_CAM}",
    )
    config_dir = write_config(tmp_path, cameras=cameras)
    with pytest.raises(ConfigError) as caught:
        load_configs(config_dir)
    message = str(caught.value)
    assert "TEST_MISSING_CAM" in message
    assert "cameras[0].source.url" in message
    assert "secret" not in message


def test_validation_error_names_field_without_echoing_value(tmp_path: Path) -> None:
    cameras = BASE_CAMERAS.replace(
        "      type: file\n      url: data/samples/sample.mp4",
        "      type: rtsp\n      url: http://alice:secret@cam.local/s1",
    )
    config_dir = write_config(tmp_path, cameras=cameras)
    with pytest.raises(ConfigError) as caught:
        load_configs(config_dir)
    message = str(caught.value)
    assert "cameras.0.source" in message
    assert "secret" not in message


def test_invalid_roi_field_path(tmp_path: Path) -> None:
    cameras = BASE_CAMERAS.replace("      x: 0.30", "      x: -0.30")
    config_dir = write_config(tmp_path, cameras=cameras)
    with pytest.raises(ConfigError) as caught:
        load_configs(config_dir)
    assert "cameras.0.default_roi.x" in str(caught.value)


def test_duplicate_camera_ids(tmp_path: Path) -> None:
    second = BASE_CAMERAS.split("cameras:\n", 1)[1]
    cameras = "cameras:\n" + second + "  - id: CAM_01\n    name: Copy\n" + second.split("\n", 1)[1]
    config_dir = write_config(tmp_path, cameras=cameras)
    with pytest.raises(ConfigError) as caught:
        load_configs(config_dir)
    assert "duplicate camera id" in str(caught.value)


@pytest.mark.parametrize(
    "source",
    [
        "      type: webcam\n      url: 0",
        "      type: webcam\n      url: /dev/video0",
        "      type: webcam\n      url: '2'",
    ],
)
def test_webcam_sources(tmp_path: Path, source: str) -> None:
    cameras = BASE_CAMERAS.replace("      type: file\n      url: data/samples/sample.mp4", source)
    config_dir = write_config(tmp_path, cameras=cameras)
    _, loaded = load_configs(config_dir)
    assert loaded.cameras[0].source.type == "webcam"


@pytest.mark.parametrize(
    "source",
    [
        "      type: webcam\n      url: front",
        "      type: webcam\n      url: -1",
        "      type: rtsp",
        "      type: rtsp\n      url: data/clip.mp4",
        "      type: file",
        "      type: file\n      url: ''",
    ],
)
def test_invalid_sources(tmp_path: Path, source: str) -> None:
    cameras = BASE_CAMERAS.replace("      type: file\n      url: data/samples/sample.mp4", source)
    config_dir = write_config(tmp_path, cameras=cameras)
    with pytest.raises(ConfigError):
        load_configs(config_dir)


def test_invalid_timezone(tmp_path: Path) -> None:
    app = APP_YAML.replace("timezone: Asia/Kolkata", "timezone: Mars/Olympus")
    config_dir = write_config(tmp_path, app=app)
    with pytest.raises(ConfigError) as caught:
        load_configs(config_dir)
    assert "timezone" in str(caught.value)


@pytest.mark.parametrize(
    "app",
    [
        APP_YAML.replace("logging:\n  level: INFO", "logging:\n  level: VERBOSE"),
        APP_YAML.replace("  port: 8000", "  port: 70000"),
        APP_YAML.replace("  preview_fps: 10", "  preview_fps: 0"),
        APP_YAML.replace("data_dir: ./data", "data_dir: ''"),
        APP_YAML + "\nunknown: true\n",
    ],
)
def test_invalid_app_config(tmp_path: Path, app: str) -> None:
    config_dir = write_config(tmp_path, app=app)
    with pytest.raises(ConfigError):
        load_configs(config_dir)


def test_blank_app_yaml_fails_on_missing_cameras(tmp_path: Path) -> None:
    config_dir = write_config(tmp_path, cameras="", app="")
    with pytest.raises(ConfigError):
        load_configs(config_dir)


@pytest.mark.parametrize(
    "camera_override",
    [
        {"detector": "{classes: []}"},
        {"detector": "{classes: [truck, truck]}"},
        {"detector": "{classes: ['']}"},
        {"detector": "{imgsz_min: 300}"},
        {"detector": "{imgsz_min: 960, imgsz_max: 320}"},
        {"detector": "{conf: 0.0}"},
        {"events": "{confirm_hits: 6, confirm_window: 5}"},
        {"events": "{exit_frames: 0}"},
        {"id": "1BAD"},
        {"id": "BAD ID"},
        {"plate": "{unknown: true}"},
    ],
)
def test_invalid_camera_fields(tmp_path: Path, camera_override: dict[str, object]) -> None:
    cameras = valid_cameras(**camera_override)
    config_dir = write_config(tmp_path, cameras=cameras)
    with pytest.raises(ConfigError):
        load_configs(config_dir)


def test_naive_start_time_is_converted_to_utc(tmp_path: Path) -> None:
    cameras = BASE_CAMERAS.replace(
        "      url: data/samples/sample.mp4",
        "      url: data/samples/sample.mp4\n      start_time: 2026-11-11T09:00:00",
    )
    config_dir = write_config(tmp_path, cameras=cameras)
    _, loaded = load_configs(config_dir)
    start = loaded.cameras[0].source.start_time
    assert start == datetime(2026, 11, 11, 9, 0, tzinfo=timezone.utc)


def test_invalid_yaml_reports_location_without_content(tmp_path: Path) -> None:
    config_dir = write_config(tmp_path, cameras="cameras: [\n")
    with pytest.raises(ConfigError) as caught:
        load_configs(config_dir)
    message = str(caught.value)
    assert "invalid YAML" in message
    assert "line" in message


def test_top_level_must_be_mapping(tmp_path: Path) -> None:
    config_dir = write_config(tmp_path, cameras="- CAM_01\n- CAM_02\n")
    with pytest.raises(ConfigError) as caught:
        load_configs(config_dir)
    assert "top level must be a mapping" in str(caught.value)


def test_missing_files(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as caught:
        load_app_config(tmp_path / "nope.yaml")
    assert "cannot read" in str(caught.value)


def test_by_id() -> None:
    cameras = CamerasConfig.model_validate(
        {
            "cameras": [
                {
                    "id": "CAM_01",
                    "name": "Gate",
                    "source": {"type": "file", "url": "clip.mp4"},
                    "default_roi": {"x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2},
                }
            ]
        }
    )
    assert cameras.by_id("CAM_01").name == "Gate"
    with pytest.raises(KeyError):
        cameras.by_id("CAM_02")


def test_load_cameras_config_direct(tmp_path: Path) -> None:
    config_dir = write_config(tmp_path)
    loaded = load_cameras_config(config_dir / "cameras.yaml")
    assert loaded.cameras[0].id == "CAM_01"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "<unset>"),
        (0, "0"),
        ("data/clip.mp4", "data/clip.mp4"),
        ("rtsp://cam.local:554/s1", "rtsp://cam.local:554/s1"),
        ("rtsp://alice@cam.local/s1", "rtsp://***@cam.local/s1"),
        ("rtsp://alice:secret@cam.local:554/s1", "rtsp://***:***@cam.local:554/s1"),
        ("https://user:pass@example.com/x?q=1", "https://***:***@example.com/x?q=1"),
        ("rtsp://[::1]:554/s1", "rtsp://[::1]:554/s1"),
        ("rtsp://user:pass@cam.local:notaport/s1", "<invalid-url>"),
    ],
)
def test_mask_source(value: str | int | None, expected: str) -> None:
    assert mask_source(value) == expected


def test_env_default_syntax_is_used_when_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TEST_SOURCE_TYPE", raising=False)
    monkeypatch.delenv("TEST_SOURCE_URL", raising=False)
    cameras = BASE_CAMERAS.replace(
        "      type: file\n      url: data/samples/sample.mp4",
        '      type: "${TEST_SOURCE_TYPE:-webcam}"\n      url: "${TEST_SOURCE_URL:-0}"',
    )
    config_dir = write_config(tmp_path, cameras=cameras)
    _, loaded = load_configs(config_dir)
    assert loaded.cameras[0].source.type == "webcam"
    assert loaded.cameras[0].source.url == "0"


def test_env_default_syntax_is_overridden_by_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_SOURCE_TYPE", "file")
    monkeypatch.setenv("TEST_SOURCE_URL", "data/samples/sample.mp4")
    cameras = BASE_CAMERAS.replace(
        "      type: file\n      url: data/samples/sample.mp4",
        '      type: "${TEST_SOURCE_TYPE:-webcam}"\n      url: "${TEST_SOURCE_URL:-0}"',
    )
    config_dir = write_config(tmp_path, cameras=cameras)
    _, loaded = load_configs(config_dir)
    assert loaded.cameras[0].source.type == "file"
    assert loaded.cameras[0].source.url == "data/samples/sample.mp4"


def test_project_camera_source_is_env_driven(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    # Test C01 env vars (YAML references CAM_01_ prefix)
    monkeypatch.setenv("CAM_01_SOURCE_TYPE", "webcam")
    monkeypatch.setenv("CAM_01_SOURCE_URL", "0")
    monkeypatch.setenv("CAM_01_RTSP_TRANSPORT", "udp")
    _, cameras = load_configs(repo_root / "config")
    source = cameras.cameras[0].source
    assert source.type == "webcam"
    assert source.url == "0"
    assert source.rtsp_transport == "udp"
    # Test C03 env vars
    monkeypatch.setenv("CAM_03_SOURCE_TYPE", "file")
    monkeypatch.setenv("CAM_03_SOURCE_URL", "data/samples/sample.mp4")
    _, cameras = load_configs(repo_root / "config")
    source = cameras.cameras[1].source
    assert source.type == "file"
    assert source.url == "data/samples/sample.mp4"
    # Test C07 env vars
    monkeypatch.setenv("CAM_07_SOURCE_TYPE", "file")
    monkeypatch.setenv("CAM_07_SOURCE_URL", "data/samples/sample.mp4")
    _, cameras = load_configs(repo_root / "config")
    source = cameras.cameras[2].source
    assert source.type == "file"
    assert source.url == "data/samples/sample.mp4"
    # Test C09 env vars
    monkeypatch.setenv("CAM_09_SOURCE_TYPE", "file")
    monkeypatch.setenv("CAM_09_SOURCE_URL", "data/samples/sample.mp4")
    _, cameras = load_configs(repo_root / "config")
    source = cameras.cameras[3].source
    assert source.type == "file"
    assert source.url == "data/samples/sample.mp4"
