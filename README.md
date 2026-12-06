# INGRAV — Intelligent Goods Recognition & Vehicle Analytics

INGRAV builds a per-truck digital record from existing CCTV: vehicle
observation, number-plate evidence, cargo observation, weighbridge data and
purchase-order context. AI produces **observations with confidence and
evidence**; deterministic rules and a human operator decide.

This repository is a **modular monorepo**: one importable package per module
under `src/`, a pure shared contracts package, and an application package that
wires them together.

**Current state:** S0–S3 of the application (preview, ROI editor, live
vehicle detection with tracking and evidence crops), Module 01
(`detection_core`), and Phase 0 foundation hardening. Module 02 (ANPR and the
plate list) P1.A–P1.F is complete: core, CLI, benchmark, visualisation,
SQLite registry, API, UI and live app wiring. Accuracy validation is next and
remains blocked on labelled owner footage.

## Modules

| ID | Package | Responsibility | State |
|---|---|---|---|
| App | `industrial_vision` | Web UI, API, orchestration, preview, stores | S0–S3 complete |
| Contracts | `ingrav_contracts` | Pure types, geometry, clocks, interfaces | Phase 0 |
| M01 | `detection_core` | Video input, ROI crop, YOLO/Mirage/fake backends, benchmark | complete |
| M02 | `anpr_core` | Plate detect, OCR, validation, consensus, plate list | P1.A–P1.F complete; accuracy pending |
| M03 | `tracking_core` | Backend-independent vehicle tracking | planned |
| M04 | `event_core` | Trigger, FSM, dedup, evidence, event history | planned |
| M05 | `cargo_core` | Cover/load observations for operator review | planned |
| M06 | `integration_core` | PO, weighbridge, rules, verdict | planned |

## Requirements

- Python 3.10–3.12
- Linux development target, 2+ CPU cores
- No GPU required for the current CPU path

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
first use, starts the server in the background, and waits until `/api/health`
answers. Open **http://127.0.0.1:8010/**.

Stop with `./stop.sh`. Runtime state stays under `data/`:

| Path | Purpose |
|---|---|
| `data/app.pid`, `data/app.log` | background process and JSON log |
| `data/industrial_vision.db` | ROI, monitor and plate-registry tables |
| `data/samples/` | local sample clips (not committed) |
| `data/detectedstuff/` | accepted vehicle detection crops (not committed) |
| `data/evidence/plates/` | plate evidence (not committed, Phase 1) |

## Backends

The live vehicle backend is selected by `DETECTION_BACKEND` (`.env` or
`config/cameras.yaml`):

```bash
pip install -e ".[mirage]"    # Cactus Mirage, open-vocabulary
pip install -e ".[detect]"    # Ultralytics YOLO26n, fixed classes
```

The shipped default is `mirage`, but on the current development laptop Mirage
is **not realtime** (warm p50 ≈ 15–18 s per frame). YOLO26n is ≈ 0.2–3 s
depending on the crop and is the practical live backend for development. No
accuracy winner is claimed until owner footage is labelled; see
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

Module 01 is standalone and can be exercised without the web app:

```bash
python -m detection_core.main check
python -m detection_core.main preview --source data/samples/sample.mp4 \
  --backend yolo --frames 2
python -m detection_core.main benchmark --images /path/to/frames \
  --backend yolo --backend mirage --json /tmp/bench.json
```

## Choose a camera or video source

Edit the active block in `.env` (gitignored; copy `.env.example` first):

**Webcam**

```dotenv
CAM_01_SOURCE_TYPE=webcam
CAM_01_SOURCE_URL=0
```

**RTSP / IP / CCTV camera**

```dotenv
CAM_01_SOURCE_TYPE=rtsp
CAM_01_SOURCE_URL=rtsp://user:password@camera.local:554/stream1
CAM_01_RTSP_TRANSPORT=tcp
```

**Recorded video**

```dotenv
CAM_01_SOURCE_TYPE=file
CAM_01_SOURCE_URL=/path/to/clip.mp4
```

Without a URL the committed config falls back to
`data/samples/sample.mp4`. Sources reopen automatically with a 1–30 s backoff;
credentials are masked in logs and API payloads.

## What the live preview shows (S3)

- MJPEG feed with the operator ROI (green) and padded inference crop (amber).
- Tracked detection boxes with stable ids, class names and confidence.
- Operator controls for monitored classes and the confidence floor
  (`GET/PUT /api/cameras/{camera_id}/monitor`).
- ROI editor with drag/resize, numeric inputs, padding, versioned SQLite
  persistence, Save/Reset/Arm; changes hot-apply without a restart.
- Inference runs **only** on the padded crop; the full frame is never sent to
  the detector.
- Accepted tracked detections are written as JPEG crops under
  `data/detectedstuff/<camera>/<class>_<track>_<seq>.jpg`.

## Tests and quality

```bash
.venv/bin/pytest
.venv/bin/ruff check src tests tools
.venv/bin/ruff format --check src tests tools
.venv/bin/mypy src
.venv/bin/pre-commit run --all-files
python tools/verify_models.py
```

The suite includes geometry/type invariants, config/env validation, camera
reconnect and lag, ROI persistence and concurrent writes, live fake-backend
detection, preview overlays, evidence crops, migration runner, model manifest,
and architecture import-boundary tests. Pure modules must stay ≥ 90 % covered.

## Layout

```
src/ingrav_contracts/   pure shared types, geometry, clocks, interfaces
src/industrial_vision/  application: web, engine, ROI, live detection, stores
src/detection_core/     Module 01: video, ROI, backends, benchmark, CLI
src/anpr_core/          Module 02: plate detection, OCR, consensus, registry
config/                 app.yaml, cameras.yaml, anpr.yaml
data/                   runtime DB, evidence and samples (not committed)
docs/                   architecture, phases, repo map, decisions, modules
models/                 model manifest; weights never committed
tests/                  unit, architecture, component and integration tests
tools/                  synthetic clip, model verifier, benchmarks/validation
```

## Documents

- [`docs/INGRAV_ARCHITECTURE.md`](docs/INGRAV_ARCHITECTURE.md) — architecture baseline
- [`docs/INGRAV_OPENCODE_INSTRUCTIONS.md`](docs/INGRAV_OPENCODE_INSTRUCTIONS.md) — phase plan
- [`docs/INGRAV_PHASES.md`](docs/INGRAV_PHASES.md) — live TODO by phase
- [`docs/REPO_MAP.md`](docs/REPO_MAP.md) — file map and Phase 0 inspection
- [`docs/MODULE_01.md`](docs/MODULE_01.md) — universal detection core
- [`docs/modules/MODULE_02.md`](docs/modules/MODULE_02.md) — ANPR core, CLI and benchmark
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — measured backend comparison
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — decisions and deviations
- [`docs/CONFIG.md`](docs/CONFIG.md) — configuration reference
- [`docs/ARCHITECTURE_V0.1.md`](docs/ARCHITECTURE_V0.1.md) — original V0.1 design
- [`CHANGELOG.md`](CHANGELOG.md)

## Known limitations

- One camera in the shipped configuration; the code is per-camera and can be
  extended, but multi-camera identity is out of scope.
- ROI is rectangular only.
- Mirage is far below realtime on this laptop; YOLO is the development backend.
- The IoU tracker is a stopgap until M03; it has no Kalman motion model and no
  explicit track-exit event.
- Event/FSM/history (M04) and cargo (M05) are not built.
- ANPR accuracy is **unmeasured** until labelled owner footage exists; Module
  02's first benchmark has one unlabelled owner still (latency only). The
  registry, API, UI and live wiring are in place (P1.F); G-M02 remains open.
- Plate text and vehicle images are personal-data-adjacent: keep storage local,
  do not log plate text at INFO, and apply the retention policy (90 days by
  default; purged at startup and daily).
