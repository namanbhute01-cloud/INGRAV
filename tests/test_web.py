"""Web layer and engine preview tests."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from detection_core.detection.base import DetectionBackend
from detection_core.detection.fake import FakeBackend
from detection_core.types import Detection, FrameImage
from industrial_vision.config import (
    AppConfig,
    CameraConfig,
    CamerasConfig,
    DetectorConfig,
    LoggingConfig,
    SourceConfig,
    WebConfig,
)
from industrial_vision.core.types import PRect
from industrial_vision.engine import VisionEngine
from industrial_vision.roi.roi_config import ROIConfig
from industrial_vision.web.app import create_app

try:
    from fastapi.testclient import TestClient
except RuntimeError:  # pragma: no cover - only when httpx2 is unavailable
    TestClient = None  # type: ignore[assignment,misc]

pytestmark = pytest.mark.skipif(
    TestClient is None, reason="FastAPI TestClient needs httpx2 (Python >= 3.11)"
)


def make_engine(
    source_url: str,
    *,
    preview_width: int = 160,
    preview_fps: int = 10,
    loop: bool = True,
    pace: str = "realtime",
    backend_factory: Callable[[CameraConfig], DetectionBackend] | None = None,
    detector_backend: str = "none",
) -> VisionEngine:
    app_config = AppConfig(
        timezone="UTC",
        data_dir=Path("data"),
        web=WebConfig(preview_fps=preview_fps, preview_width=preview_width),
        logging=LoggingConfig(level="WARNING", json=False),
    )
    camera = CameraConfig(
        id="CAM_01",
        name="Test gate",
        source=SourceConfig(type="file", url=source_url, loop=loop, pace=pace),
        detector=DetectorConfig(
            backend=detector_backend, classes=["truck", "bus", "car"], conf=0.35
        ),
        default_roi=ROIConfig(x=0.25, y=0.25, w=0.5, h=0.5, pad_pct=0.1),
    )
    return VisionEngine(
        app_config,
        CamerasConfig(cameras=[camera]),
        backend_factory=backend_factory,
    )


def wait_for(predicate: Callable[[], bool], timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def get_frame(client: TestClient, timeout_s: float = 3.0) -> object:
    deadline = time.monotonic() + timeout_s
    last_status = None
    while time.monotonic() < deadline:
        response = client.get("/api/frame/CAM_01.jpg")
        last_status = response.status_code
        if response.status_code == 200:
            return response
        time.sleep(0.02)
    raise AssertionError(f"frame endpoint never became ready (last status {last_status})")


def test_preview_page_and_frame_api(sample_clip: Path) -> None:
    engine = make_engine(str(sample_clip))
    with TestClient(create_app(engine)) as client:
        index = client.get("/")
        assert index.status_code == 200
        assert "Industrial Vision" in index.text
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/style.css").status_code == 200

        cameras = client.get("/api/cameras")
        assert cameras.status_code == 200
        assert cameras.headers["cache-control"] == "no-store"
        payload = cameras.json()
        assert len(payload) == 1
        assert payload[0]["id"] == "CAM_01"
        assert payload[0]["stream_url"] == "/stream/CAM_01.mjpg"
        assert payload[0]["roi"]["x"] == 0.25

        frame = get_frame(client)
        assert frame.headers["content-type"] == "image/jpeg"
        assert int(frame.headers["x-frame-seq"]) >= 1
        assert int(frame.headers["x-frame-age-ms"]) >= 0
        image = cv2.imdecode(
            np.frombuffer(frame.content, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        assert image is not None
        assert image.shape == (240, 320, 3)

        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["stage"] == "S3"
        assert health["detector"]["available"] is False
        camera_health = health["cameras"]["CAM_01"]
        assert camera_health["connected"] is True
        assert camera_health["width"] == 320
        assert camera_health["height"] == 240
        assert camera_health["frames_captured"] >= 1

        cameras = client.get("/api/cameras").json()
        assert cameras[0]["roi_imgsz"] == 320

    assert engine.health()["cameras"]["CAM_01"]["state"] == "stopped"
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("capture-")]


def test_mjpeg_generator_emits_annotated_preview(sample_clip: Path) -> None:
    engine = make_engine(str(sample_clip), preview_width=160)
    engine.start()
    try:
        assert wait_for(lambda: engine.latest_packet("CAM_01") is not None)
        stream = engine.mjpeg_stream("CAM_01")
        try:
            part = next(stream)
        finally:
            stream.close()

        assert part.startswith(b"--frame\r\n")
        header, jpeg = part.split(b"\r\n\r\n", 1)
        assert b"Content-Type: image/jpeg" in header
        assert b"Content-Length:" in header
        image = cv2.imdecode(np.frombuffer(jpeg.rstrip(b"\r\n"), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert image is not None
        assert image.shape == (120, 160, 3)
    finally:
        engine.stop()


def test_preview_overlay_can_be_disabled(sample_clip: Path) -> None:
    engine = make_engine(str(sample_clip), preview_width=160)
    engine.start()
    try:
        assert wait_for(lambda: engine.latest_packet("CAM_01") is not None)
        packet = engine.latest_packet("CAM_01")
        assert packet is not None

        with_overlay = engine.preview_jpeg("CAM_01", packet, overlay=True)
        plain = engine.preview_jpeg("CAM_01", packet, overlay=False)
        assert with_overlay != plain

        annotated = cv2.imdecode(np.frombuffer(with_overlay, dtype=np.uint8), cv2.IMREAD_COLOR)
        raw = cv2.imdecode(np.frombuffer(plain, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert annotated is not None and raw is not None
        assert annotated.shape == raw.shape == (120, 160, 3)
        assert not np.array_equal(annotated, raw)
    finally:
        engine.stop()


def _fake_backend_script(image: FrameImage, call_number: int) -> list[Detection]:
    del call_number
    height, width = image.shape[:2]
    return [
        Detection(
            box=PRect(0, 0, int(width), int(height)),
            conf=0.9,
            class_name="truck",
        )
    ]


def test_live_detection_runs_fake_backend_on_sample_clip(sample_clip: Path) -> None:
    engine = make_engine(
        str(sample_clip),
        backend_factory=lambda _camera: FakeBackend(script=_fake_backend_script),
        detector_backend="fake",
    )
    engine.start()
    try:
        state = None
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            candidate = engine.detection_state("CAM_01")
            if candidate.status == "running" and candidate.detections:
                state = candidate
                break
            time.sleep(0.05)
        assert state is not None, "live detection worker never produced a result"

        assert state.backend == "fake"
        assert state.error is None
        assert state.imgsz is not None
        assert state.latency_ms is not None and state.latency_ms >= 0.0
        assert state.crop_box is not None
        assert state.frame_seq is not None
        assert state.detections[0].detection.class_name == "truck"
        assert state.detections[0].detection.conf == pytest.approx(0.9)
        assert state.detections[0].track_id >= 1

        health = engine.health()
        assert health["stage"] == "S3"
        assert health["detector"]["available"] is True
        assert "fake" in health["detector"]["backends"]
        assert health["detection"]["CAM_01"]["status"] == "running"

        cameras = engine.camera_list()
        assert cameras[0]["detection"] == "running"
        assert cameras[0]["monitor"]["classes"] == ["truck", "bus", "car"]
        assert cameras[0]["roi"]["x"] == 0.25
    finally:
        engine.stop()


def test_engine_preview_draws_live_detection_boxes(sample_clip: Path) -> None:
    engine = make_engine(
        str(sample_clip),
        preview_width=160,
        backend_factory=lambda _camera: FakeBackend(script=_fake_backend_script),
        detector_backend="fake",
    )
    engine.start()
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            state = engine.detection_state("CAM_01")
            if state.status == "running" and state.detections:
                break
            time.sleep(0.05)
        state = engine.detection_state("CAM_01")
        assert state.status == "running" and state.detections

        packet = engine.latest_packet("CAM_01")
        assert packet is not None
        preview = engine.preview_jpeg("CAM_01", packet, overlay=True)
        annotated = cv2.imdecode(np.frombuffer(preview, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert annotated is not None
        assert annotated.shape == (120, 160, 3)

        # The detection box (solid vehicle colour) must reach the preview pixels.
        blue = np.array([255, 0, 0], dtype=np.int16)
        distance = np.abs(annotated.astype(np.int16) - blue).max(axis=2)
        assert bool((distance <= 150).any())
    finally:
        engine.stop()


def test_monitor_endpoint_roundtrips_classes_and_conf(sample_clip: Path) -> None:
    engine = make_engine(str(sample_clip))
    with TestClient(create_app(engine)) as client:
        response = client.get("/api/cameras/CAM_01/monitor")
        assert response.status_code == 200
        assert response.json()["camera_id"] == "CAM_01"
        assert response.json()["monitor"]["classes"] == ["truck", "bus", "car"]
        assert response.json()["monitor"]["conf"] == pytest.approx(0.35)

        updated = client.put(
            "/api/cameras/CAM_01/monitor",
            json={"classes": ["truck", "bus", "car"], "conf": 0.2},
        )
        assert updated.status_code == 200
        assert updated.json()["monitor"]["classes"] == ["truck", "bus", "car"]
        assert updated.json()["monitor"]["conf"] == pytest.approx(0.2)

        saved = client.get("/api/cameras/CAM_01/monitor")
        assert saved.json()["monitor"]["classes"] == ["truck", "bus", "car"]
        assert saved.json()["monitor"]["conf"] == pytest.approx(0.2)

        invalid = client.put(
            "/api/cameras/CAM_01/monitor", json={"classes": ["truck"], "conf": 9.0}
        )
        assert invalid.status_code == 422


def test_roi_editor_assets_are_served(sample_clip: Path) -> None:
    engine = make_engine(str(sample_clip))
    with TestClient(create_app(engine)) as client:
        page = client.get("/")
        assert 'id="roi-canvas"' in page.text
        assert 'id="roi-input-pad"' in page.text
        assert 'id="roi-save"' in page.text
        script = client.get("/static/app.js")
        assert script.status_code == 200
        assert "pointerdown" in script.text
        assert "/roi/reset" in script.text


def test_missing_source_fails_soft(tmp_path: Path) -> None:
    engine = make_engine(str(tmp_path / "not-there.mp4"))
    with TestClient(create_app(engine)) as client:
        assert wait_for(
            lambda: client.get("/api/health").json()["cameras"]["CAM_01"]["state"] == "reconnecting"
        )
        response = client.get("/api/frame/CAM_01.jpg")
        assert response.status_code == 503
        health = client.get("/api/health").json()
        assert health["status"] == "degraded"
        assert health["cameras"]["CAM_01"]["connected"] is False
        assert health["cameras"]["CAM_01"]["last_error"]


def test_unknown_camera_returns_404(sample_clip: Path) -> None:
    engine = make_engine(str(sample_clip))
    with TestClient(create_app(engine)) as client:
        assert client.get("/api/frame/UNKNOWN.jpg").status_code == 404
        assert client.get("/stream/UNKNOWN.mjpg").status_code == 404
        assert client.get("/api/frame/bad.id.jpg").status_code == 422
