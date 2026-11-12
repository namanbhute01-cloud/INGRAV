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
