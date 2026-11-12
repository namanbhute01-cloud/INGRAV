"""ROI store tests, including T-18 persistence and T-19 write concurrency."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from industrial_vision.roi.roi_config import ROIConfig
from industrial_vision.roi.roi_store import DATABASE_FILENAME, ROIStore, ROIStoreError


def make_roi(**overrides: object) -> ROIConfig:
    values: dict[str, object] = {
        "x": 0.20,
        "y": 0.25,
        "w": 0.30,
        "h": 0.35,
        "pad_pct": 0.15,
        "enter_box_overlap": 0.10,
        "enter_zone_cover": 0.25,
        "exit_box_overlap": 0.02,
        "exit_zone_cover": 0.02,
        "enabled": True,
    }
    values.update(overrides)
    return ROIConfig(**values)  # type: ignore[arg-type]


def open_store(tmp_path: Path) -> ROIStore:
    return ROIStore(tmp_path / "runtime" / DATABASE_FILENAME)


def test_save_and_get_active_roundtrip(tmp_path: Path) -> None:
    with open_store(tmp_path) as store:
        store.register_camera("CAM_01", "Main gate", "rtsp://camera/stream")
        saved = store.save_new_version("CAM_01", make_roi(), frame_w=1280, frame_h=720)

        assert saved.version == 1
        assert saved.camera_id == "CAM_01"
        assert saved.frame_w == 1280
        assert saved.frame_h == 720
        assert saved.created_at is not None

        active = store.get_active("CAM_01")
        assert active is not None
        assert active.version == 1
        assert active.roi == make_roi()
        assert active.roi.pad_pct == pytest.approx(0.15)
        assert active.roi.enabled is True


def test_saves_append_versions_and_keep_one_active(tmp_path: Path) -> None:
    db_path = tmp_path / "roi.db"
    with ROIStore(db_path) as store:
        store.save_new_version("CAM_01", make_roi(x=0.10))
        store.save_new_version("CAM_01", make_roi(x=0.20))
        saved = store.save_new_version("CAM_01", make_roi(x=0.30))

        assert saved.version == 3
        active = store.get_active("CAM_01")
        assert active is not None
        assert active.version == 3
        assert active.roi.x == pytest.approx(0.30)

        history = store.history("CAM_01")
        assert [state.version for state in history] == [3, 2, 1]
        assert history[1].roi.x == pytest.approx(0.20)

    connection = sqlite3.connect(db_path)
    try:
        active_count = connection.execute(
            "SELECT COUNT(*) FROM roi_configs WHERE camera_id = ? AND is_active = 1",
            ("CAM_01",),
        ).fetchone()
        total_count = connection.execute(
            "SELECT COUNT(*) FROM roi_configs WHERE camera_id = ?", ("CAM_01",)
        ).fetchone()
    finally:
        connection.close()
    assert active_count is not None and active_count[0] == 1
    assert total_count is not None and total_count[0] == 3


def test_reset_to_default_appends_new_version(tmp_path: Path) -> None:
    default = make_roi(x=0.30, y=0.40, w=0.40, h=0.40)
    with open_store(tmp_path) as store:
        store.save_new_version("CAM_01", make_roi(x=0.10))

        reset = store.reset_to_default("CAM_01", default, frame_w=640, frame_h=480)

        assert reset.version == 2
        assert reset.roi == default
        active = store.get_active("CAM_01")
        assert active is not None
        assert active.roi == default


def test_set_enabled_persists_and_is_idempotent(tmp_path: Path) -> None:
    with open_store(tmp_path) as store:
        store.save_new_version("CAM_01", make_roi(enabled=True))

        disarmed = store.set_enabled("CAM_01", False)
        assert disarmed.version == 2
        assert disarmed.roi.enabled is False
        assert store.get_active("CAM_01").roi.enabled is False  # type: ignore[union-attr]

        unchanged = store.set_enabled("CAM_01", False)
        assert unchanged.version == 2

        armed = store.set_enabled("CAM_01", True)
        assert armed.version == 3
        assert armed.roi.enabled is True


def test_set_enabled_uses_fallback_when_no_roi_exists(tmp_path: Path) -> None:
    with open_store(tmp_path) as store:
        state = store.set_enabled("CAM_01", True, fallback=make_roi())
        assert state.version == 1
        assert state.roi.enabled is True

        with pytest.raises(ROIStoreError), ROIStore(tmp_path / "other.db") as other:
            other.set_enabled("CAM_02", True)


def test_t18_active_roi_survives_reopen(tmp_path: Path) -> None:
    db_path = tmp_path / "roi.db"
    with ROIStore(db_path) as store:
        store.register_camera("CAM_01", "Main gate", "file:clip.mp4")
        store.save_new_version("CAM_01", make_roi(x=0.11))
        store.save_new_version("CAM_01", make_roi(x=0.42, pad_pct=0.25))

    with ROIStore(db_path) as reopened:
        active = reopened.get_active("CAM_01")
        assert active is not None
        assert active.version == 2
        assert active.roi.x == pytest.approx(0.42)
        assert active.roi.pad_pct == pytest.approx(0.25)

        next_state = reopened.save_new_version("CAM_01", make_roi(x=0.33))
        assert next_state.version == 3


def test_unknown_camera_has_no_active_roi(tmp_path: Path) -> None:
    with open_store(tmp_path) as store:
        assert store.get_active("UNKNOWN") is None
        assert store.history("UNKNOWN") == []


def test_t19_concurrent_saves_are_serialised(tmp_path: Path) -> None:
    with open_store(tmp_path) as store:
        store.save_new_version("CAM_01", make_roi(x=0.05))

        expected_x = [0.10 + index * 0.001 for index in range(50)]

        def save(index: int) -> int:
            state = store.save_new_version("CAM_01", make_roi(x=expected_x[index]))
            return state.version

        with ThreadPoolExecutor(max_workers=10) as pool:
            versions = list(pool.map(save, range(50)))

        assert sorted(versions) == list(range(2, 52))
        active = store.get_active("CAM_01")
        assert active is not None
        assert active.version == 51
        assert any(abs(active.roi.x - value) < 1e-12 for value in expected_x)
        assert len(store.history("CAM_01")) == 51


def test_closed_store_reports_error(tmp_path: Path) -> None:
    store = open_store(tmp_path)
    store.close()
    with pytest.raises(ROIStoreError):
        store.get_active("CAM_01")
    with pytest.raises(ROIStoreError):
        store.save_new_version("CAM_01", make_roi())
    store.close()


def test_invalid_stored_row_is_reported(tmp_path: Path) -> None:
    db_path = tmp_path / "roi.db"
    with ROIStore(db_path) as store:
        store.register_camera("CAM_01", "Main gate", "file:clip.mp4")
    connection = sqlite3.connect(db_path)
    try:
        connection.execute(
            """
            INSERT INTO roi_configs (
              camera_id, version, shape, x, y, w, h, pad_pct,
              enter_box_overlap, enter_zone_cover, exit_box_overlap,
              exit_zone_cover, enabled, created_at, is_active
            ) VALUES ('CAM_01', 1, 'rect', 0.9, 0.0, 0.5, 0.5, 0.1,
                      0.1, 0.25, 0.02, 0.02, 1, '2026-01-01T00:00:00.000Z', 1)
            """
        )
        connection.commit()
    finally:
        connection.close()

    with ROIStore(db_path) as store, pytest.raises(ROIStoreError, match="invalid"):
        store.get_active("CAM_01")
