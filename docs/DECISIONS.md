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
window, merge window, `imgsz` bounds, normalised ROI limits
`w,h >= 0.05`) are pydantic-validated fields in `config/app.yaml` / `config/cameras.yaml`.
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

## D-009 — Shipped web port is 8010

**Status:** accepted (S1)

The architecture example uses port `8000`, but that port is commonly occupied
by other development services. The shipped `config/app.yaml` and pydantic
default use `8010`; `--port` overrides it per run, and `start.sh` passes CLI
options through. The bind address remains configurable and defaults to
`0.0.0.0`.

## D-010 — S1 preview is raw video plus server-side ROI/crop overlays

**Status:** accepted (S1)

The S1 preview intentionally does not load Ultralytics. The capture thread
owns the source and the web layer annotates a copy of the latest frame with
the normalised ROI, padded crop and derived `imgsz`. The stream is capped by
`web.preview_fps` / `web.preview_width`; the raw `/api/frame/{cam}.jpg` still
is full resolution for the S2 editor. Detection boxes replace the annotation
source in S3 behind the same `LiveState` boundary.

## D-011 — Unread captured frames are counted as dropped

**Status:** accepted (S1)

The reader keeps one latest-frame slot and never queues. A captured frame
that is overwritten before any consumer retrieves it increments
`frames_dropped`. This is normal when the source runs faster than the preview
(e.g. 20 FPS source, 10 FPS preview); the UI labels it "frames skipped" and it
is not by itself an error indicator.

## D-012 — Test client dependency is Python 3.11+ only

**Status:** accepted (S1)

Starlette's `TestClient` requires `httpx2`, which declares Python >= 3.11.
It is a dev-only dependency behind a version marker; web tests skip when it is
unavailable. The application itself still supports Python 3.10–3.12.

## D-013 — ROI editor uses server-drawn overlay suppressed during edit

**Status:** accepted (S2)

The MJPEG stream and `/api/health` endpoint expose `?overlay=0` so the
canvas editor can draw its own zone without double-up. The server-drawn ROI
is suppressed while the canvas editor is open; the padded-crop outline
re-appears after Save and the overlay re-enables.

## D-014 — ROI persistence in SQLite

**Status:** accepted (S2)

Every ROI save appends a new version in WAL-mode SQLite; exactly one row per
camera is active. The first start seeds version 1 from `cameras.yaml` defaults.
`reset` creates a new version from `cameras.yaml`; `arm`/`disarm` create a
version only when `enabled` changes. Concurrent PUTs are serialised via a
single WAL-mode `RLock`-guarded connection; no deadlock observed with 50
parallel PUTs.

## D-015 — S2 browser canvas editor

**Status:** accepted (S2)

The UI canvas editor supports draw, drag-to-move, 8 resize handles, clamp to
frame, numeric inputs, padding slider, threshold fields, Save/Cancel/Reset/Arm
buttons, ResizeObserver redraw, and coordinate mapping from the displayed image
rectangle so resizing the browser window never moves the ROI zone. Server
overlay is hidden (`?overlay=0`) while the editor is open; server-drawn ROI
returns after save. Verified at 1440×900, 1024×768, and 800×620 window sizes.

## D-016 — Fail-soft ROI persistence

**Status:** accepted (S2)

If the SQLite ROI store cannot be opened or a stored row is invalid, `PUT /roi`
returns 503 with `"could not persist ROI configuration"` and the engine keeps
the previous version; state is never silently corrupted.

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

## D-009 — Shipped web port is 8010

**Status:** accepted (S1)

The architecture example uses port `8000`, but that port is commonly occupied
by other development services. The shipped `config/app.yaml` and pydantic
default use `8010`; `--port` overrides it per run, and `start.sh` passes CLI
options through. The bind address remains configurable and defaults to
`0.0.0.0`.

## D-010 — S1 preview is raw video plus server-side ROI/crop overlays

**Status:** accepted (S1)

The S1 preview intentionally does not load Ultralytics. The capture thread
owns the source and the web layer annotates a copy of the latest frame with
the normalised ROI, padded crop and derived `imgsz`. The stream is capped by
`web.preview_fps` / `web.preview_width`; the raw `/api/frame/{cam}.jpg` still
is full resolution for the S2 editor. Detection boxes replace the annotation
source in S3 behind the same `LiveState` boundary.

## D-011 — Unread captured frames are counted as dropped

**Status:** accepted (S1)

The reader keeps one latest-frame slot and never queues. A captured frame
that is overwritten before any consumer retrieves it increments
`frames_dropped`. This is normal when the source runs faster than the preview
(e.g. 20 FPS source, 10 FPS preview); the UI labels it "frames skipped" and it
is not by itself an error indicator.

## D-012 — Test client dependency is Python 3.11+ only

**Status:** accepted (S1)

Starlette's `TestClient` requires `httpx2`, which declares Python >= 3.11.
It is a dev-only dependency behind a version marker; web tests skip when it is
unavailable. The application itself still supports Python 3.10–3.12.
