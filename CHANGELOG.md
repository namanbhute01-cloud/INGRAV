# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- S0 scaffold: package layout, pinned dependencies, ruff/mypy/pre-commit, docs.
- Pure core types, `WallClock` / `VideoClock`, ROI geometry and overlap maths.
- Normalised ROI configuration with validation and hysteresis checks.
- YAML configuration loader with `${ENV}` substitution and safe errors.
- `python -m industrial_vision.main --check-config` CLI.
- Tests T-01 (geometry) and T-02 (ROI validation), plus clock/config tests.
- S1 camera viewer: `FrameSource` interface, OpenCV RTSP/file/webcam source,
  capture thread with latest-frame slot, stall watchdog and reconnect backoff.
- FastAPI web app with `/api/cameras`, `/api/health`, `/api/frame/{cam}.jpg`,
  `/stream/{cam}.mjpg` and a vanilla-JS live preview dashboard.
- Server-side ROI and padded-crop overlay plus derived `imgsz` in the preview.
- Deterministic synthetic-clip generator (`tools/make_synthetic_clip.py`) and
  the generated `data/samples/sample.mp4` first-run workflow.
- `start.sh` / `stop.sh` background lifecycle with PID and JSON log files.
- Tests T-10 (reconnect) and T-11 (reader lag), plus file loop/EOF, fail-soft,
  OpenCV decoding, synthetic clip and web endpoint tests.
- S2 ROI editor: canvas with draw/move/8-handle resize, normalised coordinate
  mapping, clamping, numeric inputs, padding slider, thresholds, Save/Reset/Arm
  buttons, ResizeObserver redraw, and `/api/cameras/{cam}/roi` hot-apply.
- Server overlay hidden while editing (`?overlay=0` on MJPEG); padded-crop outline
  visible after save.
- Versioned SQLite persistence in `data/industrial_vision.db`: every save appends
  a new version and marks exactly one row active per camera.
- API: `GET/PUT /api/cameras/{cam}/roi`, `POST /roi/reset`, `POST /arm`,
  `/disarm` with fail-soft 503 when DB unavailable.
- Tests T-18 (restart persistence), T-19 (50 concurrent PUTs, no deadlock).
- 19 S2 ROI-store and API tests, 21 web integration tests (overlay + editor assets).
- Browser verification at 1440×900, 1024×768, 800×620; canvas alignment and
  editor controls pass all three sizes.

### Changed
- Shipped web port is `8010` (architecture example used `8000`, which is often
  occupied). Override with `--port`; recorded in `docs/DECISIONS.md`.
- Engine now owns an injected `ROIStore` and persists every ROI change in
  WAL-mode SQLite; version 1 defaults from `cameras.yaml` on first start.
- `camera_list()` reports `roi_version` and `roi_imgsz` per camera; engine
  `camera_list` now calls `roi_state()` for latest snapshot.
- UI canvas editor converts canvas ↔ normalised coords from the displayed image
  rectangle, so resizing the window never moves the zone; ResizeObserver redraws.
- MJPEG stream exposes `?overlay=0` query parameter to hide server-drawn ROI
  while the canvas editor is open.

### Deprecated
- (none)

### Removed
- (none)

## [v0.1.0] — 2026-11-12
- S2 milestone committed: ROI editor, versioned persistence, API endpoints,
  restart and concurrency tests all green.
