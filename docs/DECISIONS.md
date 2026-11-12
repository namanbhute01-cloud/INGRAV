# Decisions

Architecture decisions and deviations for V0.1. Add an entry when a design or
implementation choice is not already fixed by `docs/ARCHITECTURE_V0.1.md`.

## D-001 — Ultralytics YOLO26n is AGPL-3.0; licence decision pending

**Status:** open (owner decision required before commercial use)

Ultralytics code and weights are AGPL-3.0. The project uses version `8.4.211`
for prototyping and internal evaluation only. A factory deployment or sale may
require an Ultralytics enterprise licence, or replacement of the detector with
a licence-compatible implementation.

Mitigation: Ultralytics is isolated behind the `Detector` interface and only
imported inside `detection/vehicle_detector.py`. The dependency lives in the
optional `detect` extra so the rest of the system does not import it.

**Owner question:** is V0.1 internal evaluation only, or intended for sale?

## D-002 — Web canvas ROI editor, OpenCV window as fallback

**Status:** accepted for S2 (web canvas)

The architecture recommends a browser `<canvas>` editor because
`opencv-python-headless` has no GUI and CCTV machines are often administered
remotely. The storage format and API are identical if an OpenCV window is used
instead. Implemented in S2; this entry records the recommendation.

## D-003 — Heavy vision dependencies are optional

**Status:** accepted (S0)

`ultralytics` (and therefore PyTorch) is declared in the `detect` extra instead
of the mandatory install. S0–S2 do not import it. This keeps the development
and configuration-validation environment small on the target laptop.

Install it when starting S3:

```bash
pip install -e ".[detect]"
```

The version is pinned in `pyproject.toml`; update `docs/BENCHMARKS.md` with the
tested version when the detector is benchmarked.

## D-004 — Config paths are interpreted relative to the process working directory

**Status:** accepted

`config/app.yaml` uses `./data`, and camera configs use paths such as
`models/yolo26n.pt` and `config/bytetrack_v01.yaml`. These are resolved from
the directory where the application is started, which is the repository root
in the documented workflow. The config files themselves are located with the
`--config-dir` CLI option (default `./config`). No application path is baked
into code.

## D-005 — Committed camera config uses a file source

**Status:** accepted (S0)

`config/cameras.yaml` points at `data/samples/sample.mp4` so that
`--check-config` succeeds without requiring a secret. Real RTSP credentials are
supplied through `${CAM_01_URL}` as shown in the comment block and
`.env.example`. The sample clip is generated in S1.

## D-006 — Summary values are configuration, not code constants

**Status:** accepted

Thresholds from the architecture (enter/exit overlap, padding, confirmation
window, merge window, `imgsz` bounds, best-frame references, evidence margin)
are pydantic-validated fields in `config/app.yaml` / `config/cameras.yaml`.
Only truly structural values (32-pixel `imgsz` alignment, normalised ROI limits
`w,h >= 0.05`) are fixed in code because the architecture defines them as
invariants.

## D-007 — Python 3.10 compatibility

**Status:** accepted

The supported range is Python 3.10–3.12. Code avoids 3.11-only standard
library features (`datetime.UTC`, `enum.StrEnum`) so the same source runs on
all supported versions. Newer syntax is used only where `from __future__
annotations` or 3.10 features make it safe.

## D-008 — Dependency pins respect the Python 3.10–3.12 range

**Status:** accepted (S0)

The newest NumPy (2.5.x), Hypothesis (6.170.x) and pre-commit (4.7.x) require
Python 3.11/3.12. To keep the architecture's Python 3.10–3.12 support honest,
`pyproject.toml` pins:

- NumPy `2.2.6` for Python < 3.12 and `2.5.4` for Python >= 3.12.
- Hypothesis `6.160.0` (last 3.10-compatible line used here).
- pre-commit `4.6.0` (last 3.10-compatible line).

The test environment runs Python 3.12.3 with NumPy 2.5.4.
