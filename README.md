# INGRAV — Intelligent Goods Recognition & Vehicle Analytics

INGRAV builds a per-truck digital record from existing CCTV: vehicle
observation, number-plate evidence, cargo observation, weighbridge data and
purchase-order context. AI produces **observations with confidence and
evidence**; deterministic rules and a human operator decide.

The repository is now a **reusable platform** with three independent foundation
modules — video source, detection and storage — plus capabilities (tracking,
ANPR) and use cases (inbound goods) on top. One importable package lives under
`src/ingrav/`; the old top-level packages remain as deprecation shims for one
release.

**Current state (14 Dec 2026):** platform restructure and Module 03 storage are
implemented. Video sources (RTSP/file/webcam/image directory/URL/push),
registry-driven detection (YOLO/Mirage/fake), tracking, ANPR (disabled by
default), generic records/evidence/detections/model runs, CSV/receipt exports
and the inbound-goods record lifecycle all have tests. Accepted live detections
persist through Module 03 on a bounded storage worker: detection rows,
model-run provenance and one clean detection folder under
`data/events/detections/` (`cars/`, `trucks/`, `buses/` and one combined
`detections.csv`); the legacy `data/detectedstuff/` writer is no longer on the
live path. A closed gate-entry truck tracklet automatically creates exactly one
`INV-` visit; later cameras produce review candidates, and open visits are
closed after a configurable idle timeout. ANPR accuracy remains **unmeasured**
pending labelled owner footage. No accuracy or speed claim is made beyond the
benchmarks in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

## Modules and layers

| Layer | Package | Responsibility | State |
|---|---|---|---|
| App | `ingrav.apps` | Web UI, API, engine, live worker, CLIs | preview, ROI, live detection, inbound CLI |
| Use case | `ingrav.usecases.inbound_goods` | `inbound_visit` document, rules, receipts | record lifecycle + exports |
| Capabilities | `ingrav.capabilities` | tracking (`iou`), `anpr` | IoU and ANPR implemented |
| Foundation | `ingrav.foundation` | `video_source`, `detection`, `storage` (siblings) | implemented |
| Runtime | `ingrav.runtime` | config, env, model registry, storage config, logging, bus | implemented |
| Contracts | `ingrav.contracts` | pure frames, types, status, records, interfaces | implemented |

`src/industrial_vision/`, `src/detection_core/`, `src/anpr_core/` and
`src/ingrav_contracts/` are compatibility shims that re-export the new paths
and emit `DeprecationWarning`.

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

cp .env.example .env        # first run; edit the active camera block
./start.sh
```

`start.sh` validates the configuration, generates the synthetic sample clip on
first use, starts the server in the background, and waits until `/api/health`
answers. Open **http://127.0.0.1:8010/**.

Stop with `./stop.sh`. Runtime state stays under `data/` (never committed):

| Path | Purpose |
|---|---|
| `data/app.pid`, `data/app.log` | background process and JSON log |
| `data/industrial_vision.db` | records, ROI, monitor and plate-registry tables |
| `data/events/detections/` | one detection folder: `cars/`, `trucks/`, `buses/` and the combined `detections.csv` |
| `data/events/records/` | record-owned entry/plate/cargo/weighbridge evidence |
| `data/samples/` | local sample clips |
| `data/evidence/plates/` | ANPR plate evidence (disabled by default) |

## Modules 01–03

### Module 01 — video source

Selected by `CAM_01_SOURCE_TYPE` in `.env`. Supported today: `rtsp`, `file`,
`webcam`, `image_dir`, `url` and in-process `push`. Sources reopen with a 1–30 s
backoff; credentials are masked in logs and API payloads. The reader keeps one
latest frame, counts drops and exposes health counters.

```dotenv
CAM_01_SOURCE_TYPE=rtsp
CAM_01_SOURCE_URL=rtsp://user:password@camera.local:554/stream1
CAM_01_RTSP_TRANSPORT=tcp
```

An Android phone running **IP Webcam** serves MJPEG on `/video`; the bare root
URL is only the control page and will not decode:

```dotenv
CAM_01_SOURCE_TYPE=url
CAM_01_SOURCE_URL=http://192.168.1.20:8080/video
```

### Module 02 — detection

`DETECTION_MODEL` selects an id from [`models/registry.yaml`](models/registry.yaml).
The registry is the single source of truth for backend, weights, classes,
thresholds, licence and status. `.env` only selects the id; no Python edit is
needed to switch models.

```dotenv
DETECTION_MODEL=vehicle_mirage      # or vehicle_yolo26n / vehicle_fake
DETECTION_CONF=                     # empty = registry default
DETECTION_DEVICE=auto
```

A weights path (`DETECTION_MODEL=yolo26n.pt`) keeps the legacy behaviour and
uses `config/cameras.yaml` / `DETECTION_BACKEND`. `DETECTION_BACKEND=none`
disables detection. Install optional backends with `pip install -e ".[mirage]"`
(Cactus Mirage) or `pip install -e ".[detect]"` (Ultralytics YOLO).

The shipped development default is Mirage, but on the current laptop it is
**not realtime** (warm p50 ≈ 15–18 s per frame). YOLO26n is the practical live
backend for development. No accuracy winner is claimed until owner footage is
labelled; see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### Module 03 — storage

SQLite is the source of truth; CSV, JSONL and receipts are generated exports.
`STORAGE_*` selects paths and policies:

```dotenv
STORAGE_BACKEND=sqlite
STORAGE_DB_PATH=data/industrial_vision.db
STORAGE_EVIDENCE_ROOT=data/events
STORAGE_EXPORT_ROOT=data/exports
STORAGE_IMAGE_FORMAT=jpg
STORAGE_IMAGE_QUALITY=90
STORAGE_DETECTIONS_POLICY=all           # all | events_only | off
STORAGE_DETECTION_IMAGE_MODE=first      # first | best | interval | all
STORAGE_DETECTION_LAYOUT=class_first
STORAGE_SAVE_DETECTION_CROPS=true
STORAGE_SAVE_ANNOTATED_FRAMES=false
STORAGE_CAPTURE_INTERVAL_S=2
STORAGE_MAX_IMAGES_PER_TRACK=100
STORAGE_CSV_AUTO_EXPORT=false
STORAGE_EXPORT_ON_SHUTDOWN=true
STORAGE_MIN_FREE_GB=5
```

Everything detected lands in one folder, with one class subfolder per vehicle
type and one combined CSV:

```
data/events/detections/
  cars/2026-12-12_12-15-30_CAM_01_track_0001_EV-a2821dc39d4d4285.jpg
  trucks/2026-12-12_12-16-02_CAM_01_track_0002_EV-1b04e4c7b6de5190.jpg
  buses/...
  detections.csv
```

Classes are lower-case canonical names in SQLite (`lorry` → `truck`,
`motorbike` → `motorcycle`); the operator-facing folders are plural
(`cars`, `trucks`, `buses`). An unknown or unsafe label becomes `unknown`.
Track ids come from the tracker — a detection without one is labelled
`untracked`, never a fabricated id. Record-owned evidence keeps the record
layout `data/events/records/{INV-...}/{role}/...`.

The inference thread only copies a crop and enqueues a bounded job. A single
storage worker encodes images, writes evidence and touches SQLite, so a slow
disk never blocks the camera or detector. Queue drops, failed writes and the
last error are reported by `/api/health` under `storage`.

`STORAGE_DETECTIONS_POLICY` controls rows: `all` (default) persists every
accepted detection, `events_only` only detections already linked to a record,
`off` persists nothing. `STORAGE_DETECTION_IMAGE_MODE` controls crops per track:
`first`, `best`, `interval` (`STORAGE_CAPTURE_INTERVAL_S`) or `all` (bounded by
`STORAGE_MAX_IMAGES_PER_TRACK`). Use `first` for one image per vehicle, or
`all` to collect every accepted crop.

Evidence writes are staged: a `pending` row, a temp file, `fsync`, an atomic
replace, then `stored` with SHA-256/size; failures become `failed` and are
reported. A sweep finalises or fails stale rows. Record snapshots form a hash
chain. Only one `RecordStore` writer exists per database path.

Regenerate and verify exports at any time:

```bash
ingrav-storage export         # one combined data/events/detections/detections.csv
ingrav-storage export --full  # plus optional audit CSVs under data/exports/
ingrav-storage health         # row counts + stored rows whose file is missing
```

`detections.csv` is rebuilt from SQLite with an atomic replace, so running the
command twice produces identical bytes. It carries the class, confidence, box,
track, model provenance, evidence path/status, record link and archive state for
every detection. `--full` additionally writes `evidence_index.csv`,
`model_runs.csv` and `inbound_events.csv` for audit.

Accepted detection crops can also be archived permanently to Google Drive. Run
the one-time setup, then start normally:

```bash
./setup.sh --client /path/to/client_secret_....json
./start.sh
```

The local detection folders become staging when Drive archiving is enabled: a
bounded worker uploads each crop and verifies the remote copy. Local deletion is
opt-in (`STORAGE_DRIVE_DELETE_LOCAL=true`) and happens only after verification;
the default is `false`, which keeps a local mirror. Drive class folders follow
the configured detector classes (`DETECTION_CLASSES` / `cameras.yaml`): `car`
goes to `cars`, `truck` to `trucks`, and a custom class keeps its safe name.
`ingrav-drive init` creates one folder per configured class, and the uploader
creates a missing class folder on demand. The setup writes `STORAGE_DRIVE_*`
into `.env`; see [`docs/CONFIG.md`](docs/CONFIG.md#module-03-storage-env).

### Inbound-goods CLI

```bash
ingrav-inbound create --plate KA01AB1234 --vehicle-class truck \
  --camera gate_front=CAM_01 --entry 2026-05-01T09:30:00+00:00
ingrav-inbound weight INV-2026-00001 --gross 38420 --tare 12150
ingrav-inbound verify INV-2026-00001
ingrav-inbound close INV-2026-00001
ingrav-inbound export
ingrav-inbound health
```

Unknown plate, weight, material, cover or evidence values stay empty and
`PENDING`/`UNKNOWN`. Detection never verifies identity or weight; only an
explicit operator/rule action does. See the full command list with
`ingrav-inbound --help`.

## Detection CLI

Module 02 is standalone and can be exercised without the web app:

```bash
python -m ingrav.apps.cli.detection_cli check
python -m ingrav.apps.cli.detection_cli preview --source data/samples/sample.mp4 \
  --backend yolo --frames 2
python -m ingrav.apps.cli.detection_cli benchmark --images /path/to/frames \
  --backend yolo --backend mirage --json /tmp/bench.json
python -m ingrav.apps.cli.detection_cli dataset-check \
  --dataset datasets/vehicle_detection_v1
python -m ingrav.apps.cli.detection_cli evaluate \
  --dataset datasets/vehicle_detection_v1 --split val
python -m ingrav.apps.cli.detection_cli native-validate \
  --data datasets/vehicle_detection_v1/dataset.yaml --split val
python -m ingrav.apps.cli.detection_cli freeze-test \
  --dataset datasets/vehicle_detection_v1        # SHA-256 manifest for the test split
python -m ingrav.apps.cli.detection_cli verify-test \
  --dataset datasets/vehicle_detection_v1        # exit 1 if anything changed
python -m ingrav.apps.cli.detection_cli export \
  --model vehicle_yolo26n --out models/openvino/vehicle_yolo26n
```

`freeze-test` refuses an empty test split, ungrouped filenames and any group
shared with train/val. `verify-test` exits `1` when an image, label,
`dataset.yaml` or the manifest digest changed. `export` writes an OpenVINO
FP16 (default) or FP32 directory with `export.json` provenance; it is a build
step, not an accuracy or speed result.

`datasets/vehicle_detection_v1/` is an empty skeleton until owner footage is
labelled; accuracy is **NOT EVALUATED**. Evaluation commands never fabricate
labels and the test split must stay frozen.

The deprecated `detection-core` script still works.

## What the live preview shows

- MJPEG feed with the operator ROI (green) and padded inference crop (amber).
- Tracked detection boxes with stable ids, class names and confidence.
- Operator controls for monitored classes and the confidence floor.
- ROI editor with drag/resize, numeric inputs, padding, versioned SQLite
  persistence and hot-apply.
- Inference runs **only** on the padded crop; the full frame is never sent to
  the detector.
- Accepted tracked detections are persisted by Module 03: detection rows,
  model-run provenance and crops under one detection folder
  (`data/events/detections/cars|trucks|buses/`) plus one combined
  `detections.csv`. Persistence policy and crop frequency are configuration,
  not code. Closed gate-entry truck tracklets create one inbound visit
  automatically; later cameras produce review candidates. `events_only` is
  available for record-linked-only capture.

## Tests and quality

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy src
.venv/bin/pre-commit run --all-files
python tools/verify_models.py
```

Current result (14 Dec 2026, clean environment with `.[dev]` only):
**1007 passed, 10 skipped**; ruff check/format, mypy and import-linter are
clean. The suite covers geometry/config, reconnect and lag, ROI persistence,
live fake-backend detection, preview overlays, migrations, model registry
selection, storage records/evidence/detections, detection capture modes and
class paths, SQLite-driven CSV idempotency, inbound goods and CLI, video source
adapters, ANPR and architecture import boundaries. Pure modules must stay
≥ 90 % covered. Real backends are opt-in with `INGRAV_RUN_REAL_BACKENDS=1`.

## Layout

```
src/ingrav/contracts/       pure frames, types, status, records, interfaces
src/ingrav/runtime/         config, env, registry, storage config, logging, bus
src/ingrav/foundation/      video_source · detection · storage (siblings)
src/ingrav/capabilities/    tracking · anpr
src/ingrav/usecases/        inbound_goods
src/ingrav/apps/            main, engine, live, web, detection/inbound CLIs
src/industrial_vision/      compatibility shim (deprecated)
src/detection_core/         compatibility shim (deprecated)
src/anpr_core/              compatibility shim (deprecated)
src/ingrav_contracts/       compatibility shim (deprecated)
config/                     app.yaml, cameras.yaml, anpr.yaml
models/                     registry.yaml and manifest; weights never committed
data/                       runtime DB, evidence and samples (not committed)
docs/                       architecture, decisions, modules, reports
tests/                      unit, architecture, component and integration tests
tools/                      synthetic clip, model verifier, benchmarks
```

## Documents

- [`docs/architecture/INGRAV_PLATFORM_ARCHITECTURE.md`](docs/architecture/INGRAV_PLATFORM_ARCHITECTURE.md) — implemented platform architecture
- [`docs/INGRAV_ARCHITECTURE.md`](docs/INGRAV_ARCHITECTURE.md) — domain architecture (structure superseded)
- [`docs/INGRAV_PHASES.md`](docs/INGRAV_PHASES.md) — live TODO by phase
- [`docs/REPO_MAP.md`](docs/REPO_MAP.md) — file map
- [`docs/MODULE_01.md`](docs/MODULE_01.md) — detection core
- [`docs/modules/MODULE_02.md`](docs/modules/MODULE_02.md) — ANPR core, CLI and benchmark
- [`docs/modules/MODULE_03.md`](docs/modules/MODULE_03.md) — storage, detection evidence, exports and validation
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — measured backend comparison
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — decisions and deviations
- [`docs/CONFIG.md`](docs/CONFIG.md) — configuration reference
- [`CHANGELOG.md`](CHANGELOG.md)

## Known limitations

- The shipped configuration declares four camera roles, but physical
  multi-camera identity is not proven. Track ids are camera-local; the default
  `review_only` association mode produces candidates and never merges them.
- ROI is rectangular only.
- Mirage is far below realtime on the current laptop; YOLO is the development
  backend.
- The IoU tracker is a stopgap; it has no Kalman motion model and no explicit
  track-exit event.
- The live engine creates one `INV-` record from a closed gate-entry truck
  tracklet and closes idle visits by timeout. It does not yet provide an
  operator record-review UI, weighbridge hardware integration, retention/backup
  automation or global cross-visit identity. The evidence writer enforces
  `STORAGE_MIN_FREE_GB`.
- Cross-camera links remain suggestions unless an operator accepts them (or a
  validated `auto_strict` policy is enabled). `STORAGE_DETECTIONS_POLICY=all`
  still saves every accepted detection; choose `events_only` for record-linked
  detections only.
- ANPR accuracy is **unmeasured** until labelled owner footage exists; the
  registry, API, UI and live wiring are in place. `config/anpr.yaml` stays
  `enabled: false`.
- Plate text and vehicle images are personal-data-adjacent: keep storage local,
  do not log plate text at INFO, and apply the retention policy (90 days by
  default; purged at startup and daily).
