"""ROI API tests: hot apply, reset, arming, T-18 restart and T-19 concurrency."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from industrial_vision.config import (
    AppConfig,
    CameraConfig,
    CamerasConfig,
    LoggingConfig,
    SourceConfig,
    WebConfig,
)
from industrial_vision.engine import VisionEngine
from industrial_vision.roi.roi_config import ROIConfig
from industrial_vision.roi.roi_store import ROIStore
from industrial_vision.web.app import create_app

try:
    from fastapi.testclient import TestClient
except RuntimeError:  # pragma: no cover - only when httpx2 is unavailable
    TestClient = None  # type: ignore[assignment,misc]

pytestmark = pytest.mark.skipif(
    TestClient is None, reason="FastAPI TestClient needs httpx2 (Python >= 3.11)"
)


def make_engine(source_url: str, store: ROIStore | None) -> VisionEngine:
    app_config = AppConfig(
        timezone="UTC",
        data_dir=Path("data"),
        web=WebConfig(preview_fps=10, preview_width=160),
        logging=LoggingConfig(level="WARNING", json=False),
    )
    camera = CameraConfig(
        id="CAM_01",
        name="Test gate",
        source=SourceConfig(type="file", url=source_url, loop=True, pace="realtime"),
        default_roi=ROIConfig(x=0.25, y=0.25, w=0.50, h=0.50, pad_pct=0.10),
    )
    return VisionEngine(app_config, CamerasConfig(cameras=[camera]), roi_store=store)


def wait_for_frames(client: TestClient, timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        health = client.get("/api/health").json()
        camera = health["cameras"]["CAM_01"]
        if camera["frames_captured"] > 0:
            return
        time.sleep(0.02)
    raise AssertionError("camera never captured a frame")


def custom_roi(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "x": 0.10,
        "y": 0.12,
        "w": 0.22,
        "h": 0.28,
        "pad_pct": 0.20,
        "enter_box_overlap": 0.20,
        "enter_zone_cover": 0.30,
        "exit_box_overlap": 0.05,
        "exit_zone_cover": 0.05,
        "enabled": True,
    }
    values.update(overrides)
    return values


def test_get_roi_seeds_default_as_version_one(tmp_path: Path, sample_clip: Path) -> None:
    store = ROIStore(tmp_path / "roi.db")
    try:
        engine = make_engine(str(sample_clip), store)
        with TestClient(create_app(engine)) as client:
            response = client.get("/api/cameras/CAM_01/roi")
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            payload = response.json()
            assert payload["camera_id"] == "CAM_01"
            assert payload["version"] == 1
            assert payload["roi"]["x"] == pytest.approx(0.25)
            assert payload["default_roi"]["w"] == pytest.approx(0.50)
            assert store.get_active("CAM_01") is not None
    finally:
        store.close()


def test_put_roi_hot_applies_and_returns_version(tmp_path: Path, sample_clip: Path) -> None:
    store = ROIStore(tmp_path / "roi.db")
    try:
        engine = make_engine(str(sample_clip), store)
        with TestClient(create_app(engine)) as client:
            wait_for_frames(client)

            response = client.put("/api/cameras/CAM_01/roi", json=custom_roi())
            assert response.status_code == 200
            payload = response.json()
            assert payload["version"] == 2
            assert payload["roi"]["x"] == pytest.approx(0.10)
            assert payload["roi"]["enter_zone_cover"] == pytest.approx(0.30)
            assert payload["frame"] == {"width": 320, "height": 240}

            active = engine.roi("CAM_01")
            assert active.x == pytest.approx(0.10)
            assert active.enabled is True
            assert engine.roi_state("CAM_01").version == 2

            cameras = client.get("/api/cameras").json()
            assert cameras[0]["roi_version"] == 2
            assert cameras[0]["roi"]["x"] == pytest.approx(0.10)
            assert cameras[0]["roi_imgsz"] is not None

            stored = store.get_active("CAM_01")
            assert stored is not None
            assert stored.version == 2
            assert stored.roi.x == pytest.approx(0.10)
    finally:
        store.close()


def test_put_roi_rejects_invalid_geometry(tmp_path: Path, sample_clip: Path) -> None:
    store = ROIStore(tmp_path / "roi.db")
    try:
        engine = make_engine(str(sample_clip), store)
        with TestClient(create_app(engine)) as client:
            response = client.put(
                "/api/cameras/CAM_01/roi",
                json={"x": 0.80, "y": 0.10, "w": 0.50, "h": 0.20},
            )
            assert response.status_code == 422
            assert client.get("/api/cameras/CAM_01/roi").json()["version"] == 1
            assert engine.roi_state("CAM_01").version == 1
    finally:
        store.close()


def test_reset_roi_restores_configured_default(tmp_path: Path, sample_clip: Path) -> None:
    store = ROIStore(tmp_path / "roi.db")
    try:
        engine = make_engine(str(sample_clip), store)
        with TestClient(create_app(engine)) as client:
            assert client.put("/api/cameras/CAM_01/roi", json=custom_roi()).status_code == 200

            response = client.post("/api/cameras/CAM_01/roi/reset")
            assert response.status_code == 200
            payload = response.json()
            assert payload["version"] == 3
            assert payload["roi"]["x"] == pytest.approx(0.25)
            assert payload["roi"]["pad_pct"] == pytest.approx(0.10)
            assert engine.roi("CAM_01").x == pytest.approx(0.25)
    finally:
        store.close()


def test_arm_and_disarm_persist(tmp_path: Path, sample_clip: Path) -> None:
    store = ROIStore(tmp_path / "roi.db")
    try:
        engine = make_engine(str(sample_clip), store)
        with TestClient(create_app(engine)) as client:
            disarmed = client.post("/api/cameras/CAM_01/disarm")
            assert disarmed.status_code == 200
            assert disarmed.json()["version"] == 2
            assert disarmed.json()["roi"]["enabled"] is False

            again = client.post("/api/cameras/CAM_01/disarm")
            assert again.json()["version"] == 2

            armed = client.post("/api/cameras/CAM_01/arm")
            assert armed.status_code == 200
            assert armed.json()["version"] == 3
            assert armed.json()["roi"]["enabled"] is True
            assert engine.roi("CAM_01").enabled is True
            assert store.get_active("CAM_01").roi.enabled is True  # type: ignore[union-attr]
    finally:
        store.close()


def test_unknown_camera_returns_404(sample_clip: Path) -> None:
    engine = make_engine(str(sample_clip), None)
    with TestClient(create_app(engine)) as client:
        assert client.get("/api/cameras/UNKNOWN/roi").status_code == 404
        assert client.put("/api/cameras/UNKNOWN/roi", json=custom_roi()).status_code == 404
        assert client.post("/api/cameras/UNKNOWN/roi/reset").status_code == 404
        assert client.post("/api/cameras/UNKNOWN/arm").status_code == 404


def test_t18_roi_survives_engine_restart(tmp_path: Path, sample_clip: Path) -> None:
    db_path = tmp_path / "roi.db"
    store = ROIStore(db_path)
    try:
        engine = make_engine(str(sample_clip), store)
        with TestClient(create_app(engine)) as client:
            response = client.put("/api/cameras/CAM_01/roi", json=custom_roi(x=0.42, pad_pct=0.25))
            assert response.status_code == 200
            assert response.json()["version"] == 2
    finally:
        store.close()

    reopened = ROIStore(db_path)
    try:
        engine = make_engine(str(sample_clip), reopened)
        with TestClient(create_app(engine)) as client:
            payload = client.get("/api/cameras/CAM_01/roi").json()
            assert payload["version"] == 2
            assert payload["roi"]["x"] == pytest.approx(0.42)
            assert payload["roi"]["pad_pct"] == pytest.approx(0.25)
            assert engine.roi("CAM_01").x == pytest.approx(0.42)
    finally:
        reopened.close()


def test_t19_fifty_concurrent_puts_do_not_deadlock(tmp_path: Path, sample_clip: Path) -> None:
    store = ROIStore(tmp_path / "roi.db")
    try:
        engine = make_engine(str(sample_clip), store)
        with TestClient(create_app(engine)) as client:
            wait_for_frames(client)
            expected_x = [0.10 + index * 0.001 for index in range(50)]

            def put(index: int) -> int:
                response = client.put(
                    "/api/cameras/CAM_01/roi",
                    json={"x": expected_x[index], "y": 0.20, "w": 0.20, "h": 0.20},
                )
                return response.status_code

            with ThreadPoolExecutor(max_workers=10) as pool:
                statuses = list(pool.map(put, range(50)))

            assert statuses == [200] * 50
            payload = client.get("/api/cameras/CAM_01/roi").json()
            assert payload["version"] == 51
            assert any(abs(payload["roi"]["x"] - value) < 1e-12 for value in expected_x)
            history = store.history("CAM_01")
            assert len(history) == 51
            assert history[0].version == 51
    finally:
        store.close()


def test_store_failure_returns_503_without_applying(tmp_path: Path, sample_clip: Path) -> None:
    store = ROIStore(tmp_path / "roi.db")
    engine = make_engine(str(sample_clip), store)
    try:
        with TestClient(create_app(engine)) as client:
            assert client.get("/api/cameras/CAM_01/roi").json()["version"] == 1
            store.close()

            response = client.put("/api/cameras/CAM_01/roi", json=custom_roi(x=0.40))
            assert response.status_code == 503
            assert response.json()["detail"] == "could not persist ROI configuration"
            assert engine.roi_state("CAM_01").version == 1
            assert engine.roi("CAM_01").x == pytest.approx(0.25)
    finally:
        store.close()
