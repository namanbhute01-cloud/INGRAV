# Industrial Vision — V0.1

ROI-based vehicle detection for one CCTV feed. An operator draws a movable
box on the live view; YOLO26n runs only on that box plus padding; trucks
entering the box are tracked and logged once per pass with timestamps and
image evidence. Plate detection and OCR arrive late in V0.1.

**Current stage: S2 complete; Module 01 detection core implemented.** The
browser shows a live preview from a file, webcam or RTSP source, with the
operator-controllable detection ROI and padded inference crop. ROI changes are
versioned in SQLite and hot-applied immediately without a process restart.
Module 01 isolates video input, ROI cropping, detection backends and
benchmarking into a standalone package (`detection_core`) so Mirage and YOLO26n
can be compared before the application layer commits to one detector.

## Requirements

- Python 3.10–3.12
- Linux (development target), 2+ CPU cores recommended
- No GPU required for S0–S2; measured on the target machine in S6

## Quick start

```bash
cd main_folder
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"

./start.sh
```

`start.sh` validates the configuration, generates the synthetic sample clip on
first use, starts the server in the background, and waits until the health
endpoint answers. Open:

**http://127.0.0.1:8010/**

Stop the application with:

```bash
./stop.sh
```

Runtime state is kept under `data/`:

| File | Purpose |
|---|---|
| `data/app.pid` | PID of the background process |
| `data/app.log` | JSON application log |
| `data/samples/sample.mp4` | Generated synthetic clip (not committed) |

If port 8010 is occupied, override it for this run:

```bash
./start.sh --port 8011
```

`--host`, `--port` and `--config-dir` are passed through to the application.
On a headless machine, bind to `127.0.0.1` and forward the port over SSH, or
bind to `0.0.0.0` and use the machine's LAN address.

## The detector is optional

S0–S2 run without any backend. Starting with the S3 live detection stage the app
needs one backend:

```bash
pip install -e ".[mirage]"   # Cactus Mirage — open-vocabulary, default live backend
pip install -e ".[detect]"   # Ultralytics YOLO26n — fixed classes, kept for comparison
```

`DETECTION_BACKEND` in `.env` (or the `backend` key in `config/cameras.yaml`)
selects the live backend; the shipped default is `mirage`. YOLO stays selectable
for backend comparison while Mirage is the primary live backend.

## Module 01 — Universal Detection Core

Module 01 is a standalone package for video input, ROI cropping, interchangeable
detection backends and benchmarking. It does not import the web app, SQLite or
the event pipeline.

```bash
# Both backends for the comparison
pip install -e ".[detection-core]"

python -m detection_core.main check
python -m detection_core.main preview --source data/samples/sample.mp4 \
  --backend yolo --frames 2
python -m detection_core.main benchmark --images /path/to/frames \
  --backend yolo --backend mirage \
  --json /tmp/bench.json --markdown /tmp/bench.md
```

Both backends receive the **same decoded frames and the same padded ROI crop**.
Boxes are returned in full-frame pixels. The report covers cold start, first
inference, p50/p95 latency, FPS, RSS, CPU cores, and optional
precision/recall/F1/mIoU when annotations are supplied.

Mirage is installed through the `mirage` extra (`cactus-compute`, Apache-2.0);
YOLO remains behind the `detect` extra (`ultralytics`, AGPL-3.0). Neither is
assumed to be the winner before measurement.

Full design, commands, annotation format and limitations:
[`docs/MODULE_01.md`](docs/MODULE_01.md). Measured results:
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

## What the S1 preview shows

- Live MJPEG feed at up to `web.preview_fps` and `web.preview_width`.
- Green rectangle: the configured ROI (normalised in `cameras.yaml`).
- Amber rectangle: the padded inference crop; `imgsz` is derived from it.
- The ROI can be edited in-browser: drag inside the zone to move, drag a handle
  to resize, adjust X/Y/Width/Height via numeric inputs, set padding and
  thresholds, then press Save to create a new version, Reset to restore the
  configured default, or Arm/Disarm to enable/disable detection.
- Connection state, source resolution and FPS, frame age, reconnect count and
  skipped-frame count.
- The ROI persists across restarts and survives concurrent PUTs.

## What the live preview shows (S3)

- Tracked detection boxes (stable track ids) drawn on the MJPEG preview, with
  class name and confidence, for objects inside the padded ROI crop.
- Operator controls for the monitored classes and the minimum confidence
  (`GET/PUT /api/cameras/{camera_id}/monitor`), plus the existing ROI editor and
  arm/disarm controls.
- Inference runs only on the padded crop; the full frame is never sent to the
  backend.

## Choose a camera or video source

`config/cameras.yaml` is environment-driven. Copy the template once:

```bash
cp .env.example .env
```

The app and the Module 01 CLI both load `.env` automatically. Edit the active
block for your feed; shell exports still take precedence.

**Webcam** (local USB or built-in camera):

```dotenv
CAM_01_SOURCE_TYPE=webcam
CAM_01_SOURCE_URL=0
```

If index `0` is the wrong device, try `1`, or use `/dev/video0`.

**RTSP / IP / CCTV camera:**

```dotenv
CAM_01_SOURCE_TYPE=rtsp
CAM_01_SOURCE_URL=rtsp://user:password@camera.local:554/stream1
CAM_01_RTSP_TRANSPORT=tcp
```

**Recorded video** (for detection or replaying a real pass):

```dotenv
CAM_01_SOURCE_TYPE=file
CAM_01_SOURCE_URL=/home/me/videos/truck_gate.mp4
```

Then start the app with `./start.sh`, or run a one-off Module 01 preview:

```bash
python -m detection_core.main preview --frames 3 --out /tmp/preview
```

`.env` is gitignored; never commit real credentials. The source is reopened
automatically on failure with a 1, 2, 4, 8, 16, 30 s backoff. OpenCV is
configured with the TCP transport and a socket timeout derived from
`stall_timeout_s`.

Regenerate the synthetic clip at any time:

```bash
.venv/bin/python tools/make_synthetic_clip.py
```

## Validate configuration only

```bash
python -m industrial_vision.main --check-config
```

Expected: a JSON log line `Configuration valid: 1 camera(s) ...`, exit code 0.
Invalid configuration exits with code 2 and reports the field path without
printing secret values.

## Configuration

- `config/app.yaml` — timezone, data directory, web and logging settings.
- `config/cameras.yaml` — camera source, detector, sampling, events, default ROI.
- Camera source and secrets come from `.env` or the shell; see `.env.example`.
- Full reference: [`docs/CONFIG.md`](docs/CONFIG.md).

Without `.env`, the committed camera config falls back to the synthetic file
source so configuration validation works without a camera or credentials.
Set the source in `.env` when real feeds or clips are available.

## Tests and quality

```bash
.venv/bin/pytest
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy src
.venv/bin/pre-commit run --all-files
```

S1 test highlights:

- **T-10** — a source that fails on a schedule is reopened; frames flow again
  and the reconnect count is reported.
- **T-11** — with a fast source and a slow consumer, each retrieval returns the
  newest frame and frame age stays bounded (no growing backlog).
- File looping, end-of-stream, missing-source fail-soft, MJPEG/JPEG endpoints,
  real OpenCV file decoding, deterministic synthetic clip generation.

S2 test highlights:

- **T-18** — ROI version survives engine restart; DB restores from last save.
- **T-19** — 50 concurrent PUTs all return 200, final version 51, no deadlock.
- **T-03 / T-04** — component tests on D1/D2 clips when provided.
- Browser verification at 1440×900, 1024×768, 800×620; canvas alignment and
  editor controls pass all three sizes.

Pure-module coverage (geometry, trigger, FSM, plate voting) must stay ≥ 90 %.

## Layout

```
config/                 app.yaml, cameras.yaml
data/                   runtime DB, evidence, PID/log and samples (not committed)
docs/                   architecture, validation, config, decisions
models/                 weights (not committed)
src/industrial_vision/  application package
src/detection_core/     Module 01: video, ROI, backends, benchmark, CLI
tests/                  unit and component tests
tools/                  synthetic clip, benchmarks, validation (later stages)
start.sh, stop.sh       local background launch and shutdown
```

## Known limitations (V0.1)

- One camera only.
- ROI rectangle only; no polygons.
- Decoding the full RTSP stream is unavoidable; only inference is restricted
  to the padded ROI.
- S1 preview draws the ROI but does not detect vehicles yet.
- Module 01 detects vehicles but does not integrate into the web preview or
  event pipeline yet; that is the next integration step.
- Real-footage accuracy is unmeasured until the owner supplies clips. Public
  still images can expose gross class errors but are not a substitute.

## Documents

- [`docs/ARCHITECTURE_V0.1.md`](docs/ARCHITECTURE_V0.1.md) — design source of truth
- [`docs/VALIDATION.md`](docs/VALIDATION.md) — tests and acceptance gates
- [`docs/MODULE_01.md`](docs/MODULE_01.md) — universal detection core
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — measured backend comparison
- [`docs/OPENCODE_INSTRUCTIONS_V0.1.md`](docs/OPENCODE_INSTRUCTIONS_V0.1.md) — stage plan
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — decisions and deviations
- [`docs/CONFIG.md`](docs/CONFIG.md) — configuration reference
- [`CHANGELOG.md`](CHANGELOG.md)
