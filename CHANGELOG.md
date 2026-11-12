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

### Changed
- Shipped web port is `8010` (architecture example used `8000`, which is often
  occupied). Override with `--port`; recorded in `docs/DECISIONS.md`.
