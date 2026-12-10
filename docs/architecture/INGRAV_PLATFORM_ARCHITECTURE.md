# INGRAV Platform — Modular Base Architecture

**Reusable foundation for camera-based use cases:** Module 01 *Video Source* · Module 02 *Detection* · Module 03 *Storage*, with capabilities and use cases on top.

**Status:** implementation baseline for `ingrav` 0.2.0 (target layout reached through staged, behaviour-preserving moves with deprecation shims) · **Updated:** 10 Dec 2026
**Basis:** the local repository was read and exercised. Test results on this date: `718 passed, 8 skipped`, `ruff check` clean, `ruff format --check` clean, `mypy src` clean, `lint-imports` clean.
**Supersedes:** `INGRAV_ARCHITECTURE.md` §4–§8 for structural layout. Domain designs for ANPR, events and the transaction record remain valid and are re-homed here.

This document separates three things that the earlier draft mixed:

| Label | Meaning |
|---|---|
| **Implemented** | Code exists in this repository and is covered by tests. |
| **Target** | Agreed design, not yet coded. Do not treat it as present. |
| **Open** | Requires an owner decision or real footage/hardware. |

No accuracy or speed number is claimed here.

---

## 1. Vision

Build **one base** that can serve many camera-based products — inbound goods (INGRAV), defect inspection, CCTV people/vehicle analytics, warehouse monitoring — by keeping three things generic and replaceable:

> **Module 01 fetches video. Module 02 detects. Module 03 stores. Everything else is a capability or a use case built on top.**

Principles:

1. A camera module never knows what a truck is; a detection module never knows what a purchase order is; storage never knows which model produced a result.
2. Source, model and paths are changed by editing `.env` / config — never by editing Python.
3. Foundation modules are independently runnable, testable and reusable without the rest of INGRAV.
4. AI produces observations with confidence and evidence; rules and people decide.
5. Fail soft, degrade visibly, never lose an event silently.
6. Never fabricate a plate, vehicle type, weight, material, cover result or evidence file. Unknown values stay empty and `PENDING` / `UNKNOWN`.

---

## 2. Decisions (implemented)

| # | Decision | State |
|---|---|---|
| D1 | One importable namespace `src/ingrav/` with layers `contracts → runtime → foundation → capabilities → usecases → apps`. Higher layers may import lower layers; siblings never import each other. | **Implemented**; enforced by `tests/architecture/test_import_boundaries.py`. |
| D2 | Old packages (`industrial_vision`, `detection_core`, `anpr_core`, `ingrav_contracts`) remain as compatibility shims for one release and emit `DeprecationWarning`. | **Implemented**. |
| D3 | Foundation modules are siblings: `video_source`, `detection`, `storage`. | **Implemented**. |
| D4 | `config/` keeps its name; no `configs/` churn. | **Implemented**. |
| D5 | Model selection is registry-driven: `models/registry.yaml` defines backend, weights, classes, thresholds, licence and status; `.env` selects an id. | **Implemented** (`runtime/model_registry.py`). |
| D6 | Legacy `DETECTION_MODEL=<weights path>` and `DETECTION_BACKEND=…` keep working. A registry id wins over the legacy backend field. `DETECTION_BACKEND=none` disables detection. | **Implemented**; see §12.4. |
| D7 | Storage is generic: records, log, snapshots, evidence, detections, model runs, counters, audit/outbox tables. Use cases own the record document and export vocabulary. | **Implemented** for records/evidence/detections/exports. |
| D8 | One verification vocabulary: `PENDING / VERIFIED / FAILED / UNKNOWN / MANUAL_REVIEW / NOT_APPLICABLE`. A tick prints only for `VERIFIED`. | **Implemented** (`contracts/status.py`). |
| D9 | A detector class never becomes a verified identity, vehicle type, cover result or weight. | **Implemented** in the inbound use case. |
| D10 | Evidence is written through a staged protocol: `pending` row → temp file → `fsync` → atomic replace → row `stored`; failures become `failed`. | **Implemented**. |
| D11 | SQLite remains the source of truth; CSV/receipt exports are generated from it. | **Implemented**. |
| D12 | The existing database filename `industrial_vision.db` is preserved. | **Implemented**; `DATABASE_FILENAME` lives in `foundation/storage/database.py`. |
| D13 | Every ID is allocated in the same SQLite transaction as the record insert. | **Implemented** (`RecordStore.allocate_id`). |
| D14 | `anpr.enabled: false` starts no ANPR worker and leaves the rest of the app unchanged. | **Implemented**; covered by `test_a25_disabled_anpr_leaves_the_app_unchanged`. |
| D15 | Import-linter, pydantic-settings, supervisors, bounded queues, outbox workers and Postgres are **not** implemented yet. | **Target**; the current boundary test is a pytest AST check, not import-linter. |

### 2.1 Rejected or corrected from the earlier draft

| Earlier statement | Correction |
|---|---|
| “A conflicting `DETECTION_BACKEND` is a startup error.” | Too strict for migration. A registry id selects the backend; `DETECTION_BACKEND` is legacy and is ignored for that selection. `DETECTION_BACKEND=none` still disables detection. |
| “Source files were not read.” | They have now been read; this document reflects the actual tree. |
| “`DetectionFrame` is the universal object.” | The implemented Module 01/02 path uses `DetectionResult`/`TrackedDetection`; `DetectionFrame` remains a target contract. |
| “Module 03 owns `vehicle_events`, `material_records`.” | Rejected. Storage owns generic entities; `inbound_visit` is a use-case document. |
| “`CAMERAS=01,02` and `INGRAV_PROFILE` are the current contract.” | Not implemented. One camera block is active today; more cameras are added by extending `config/cameras.yaml`. |
| “Evidence folders are `vehicle/`, `number_plate/`.” | Rejected. Storage uses a generic `role` supplied by the use case (`gate_front`, `side_view`, `plate`, …). |
| “Detections are always persisted.” | Policy is `events_only` by default; the live engine does not yet link detections to records because zone events are not implemented. |
| “A separate `IdService` class exists.” | The allocation API exists on `RecordStore`; extracting a service is a target. |

---

## 3. Layers

```
apps/          web app · engine · CLIs
usecases/      inbound_goods (records, rules, receipts)
capabilities/  tracking · anpr · (zone_events, cargo planned)
foundation/    video_source · detection · storage   (siblings)
runtime/       config · env · model registry · storage config · bus · logging
contracts/     pure value objects, status, geometry, clocks, interfaces
```

Rules:

1. Higher layers import lower layers, never the reverse.
2. `video_source`, `detection` and `storage` do not import each other.
3. `contracts` imports only the standard library and NumPy.
4. Heavy libraries (`cv2`, `ultralytics`, `cactus`, OCR engines) stay in adapter files. Storage has one narrow codec adapter (`foundation/storage/codec.py`) with a lazy OpenCV import.

The executable rules live in `tests/architecture/test_import_boundaries.py`. They currently check layer direction, sibling independence, pure contracts, heavy-import allow-lists and required package presence.

### 3.1 Data flow (implemented vs target)

**Implemented today**

```
RTSP/file/webcam/image_dir/push
        │  FrameSource → FrameReader (latest-frame slot, watchdog)
        ▼
per-camera LiveDetectionWorker (Module 02 backend on padded ROI crop)
        │  tracking (IoU) + legacy crop evidence
        ▼
web preview, ANPR worker (when enabled), health
```

**Module 03 is implemented as a library and CLI, not yet wired to live zone events**

```
RecordStore ── records · log · snapshots · detections · model runs
EvidenceWriter ── pending → stored/failed · manifest · sweeper
InboundGoodsService ── record lifecycle, checklist, CSV/receipts
        ▲
        └── ingrav-inbound CLI (create / verify / evidence / close / export)
```

The target pipeline adds zone events, record assembly from events and a single storage writer. Until that exists, no live event claims to be in the record store.

---

## 4. Repository layout (implemented)

```
INGRAV/
├── config/                     app.yaml · cameras.yaml · anpr.yaml
├── models/registry.yaml        model ids → backend, weights, classes, licence
├── data/                       runtime only (gitignored)
└── src/ingrav/
    ├── __init__.py             __version__ = "0.2.0"
    ├── __main__.py             python -m ingrav
    ├── contracts/
    │   ├── frame.py  region.py  detection.py  evidence.py  record.py
    │   ├── status.py  ids.py  messages.py  taxonomy.py  errors.py
    │   ├── geometry.py  clock.py  frames.py  types.py
    │   └── interfaces/         video_source · detection_backend · tracker ·
    │                           recognizer · storage · tracking · events
    ├── runtime/
    │   ├── config/              settings.py · sources.py · validate.py
    │   ├── pipeline/           graph.py · stages.py · lanes.py
    │   ├── env.py  model_registry.py  storage_config.py  anpr_config.py
    │   ├── monitor.py  roi.py  bus.py  logging.py
    │   ├── queues.py           LatestValue / DropOldestQueue / LosslessQueue
    │   └── registry.py  supervisor.py  health.py
    ├── foundation/
    │   ├── video_source/       manager.py · spec.py · health.py · reconnect.py
    │   │                       adapters/ (base, opencv, webcam, rtsp, url,
    │   │                       file, image_dir, push) · engines/ (base, opencv)
    │   ├── detection/          engine.py · registry.py · loader.py · gate.py
    │   │                       service.py · types.py · settings.py
    │   │                       preprocess/ (region, resize) ·
    │   │                       postprocess/ (classmap, filters, coords) ·
    │   │                       backends/ (base, fake, registry, yolo/, mirage/) ·
    │   │                       evaluation/ (metrics, benchmark, report, runner)
    │   │                       regions/ (config, editor) · visualization/
    │   └── storage/            manager.py · ports.py · ids.py · audit.py
    │                       retention.py · backup.py · roi_store.py · codec.py
    │                       database/ (sqlite, migrations, schema, repositories)
    │                       evidence/ (path_manager, writer, manifest,
    │                                 checksum, sweeper) · exporters/
    │                       (csv, jsonl, json)
    ├── capabilities/
    │   ├── tracking/           IoU tracker
    │   ├── zone_events/       trigger/state machine/event manager
    │   ├── anpr/               detect/ocr/aggregate/store/worker/CLI/web API
    │   └── cargo_inspection/ inert skeleton
    ├── usecases/inbound_goods/
    │   ├── pipeline.py         record type, camera roles, ID format
    │   ├── transaction/        reducer.py · checklist.py · lifecycle.py
    │   │                       correlation.py · service.py
    │   ├── rules/              weight.py
    │   ├── integration/       po.py · weighbridge/
    │   └── templates/          columns.py · receipt.py
    └── apps/
        ├── cli/                main.py · detection_cli.py · inbound_cli.py
        │                       live.py · video_samples.py
        ├── web/                app.py · routes.py · mjpeg.py
        ├── engine.py  evidence.py  detection_storage.py
├── tests/                      pytest, including tests/architecture/
├── tools/                      synthetic clip generator
└── docs/
```

Old top-level packages are shims:

```
src/industrial_vision/  src/detection_core/  src/anpr_core/  src/ingrav_contracts/
```

They map imports to `ingrav.*`, expose parent attributes and warn once. They are not a second implementation.

### 4.1 Packaging

One distribution, `ingrav` 0.2.0. Console scripts:

| Script | Entry point |
|---|---|
| `ingrav` | `ingrav.apps.cli.main:main` |
| `ingrav-detection` | `ingrav.apps.cli.detection_cli:main` |
| `ingrav-anpr` | `ingrav.capabilities.anpr.main:main` |
| `ingrav-inbound` | `ingrav.apps.cli.inbound_cli:main` |
| `industrial-vision`, `detection-core` | deprecated compatibility scripts |

Optional extras remain `detect` (Ultralytics), `mirage` (Cactus), `anpr-fast`, `anpr-rapid`, `detection-core` and `dev`. Splitting foundation modules into separate distributions is **not** done; the import rules make it mechanical later if a second project needs it.

---

## 5. Contracts (implemented)

### 5.1 Frames

There are two frame shapes during the transition:

```python
# contracts/frames.py — pure cross-module value
@dataclass(frozen=True, slots=True)
class FramePacket:
    index: int
    image: np.ndarray                 # BGR uint8, owned by producer
    media_time_s: float | None = None
    camera_id: str = ""
    captured_at: datetime | None = None
    source_type: str = ""
    dropped_before: int = 0

# foundation/video_source/reader.py — live capture metadata
@dataclass(frozen=True, slots=True)
class FramePacket:                    # name collision is transitional
    seq: int
    frame: np.ndarray
    captured_monotonic: float
    captured_wall: datetime
    frame_index: int
    media_time_s: float | None
```

**Target:** unify on one packet with tz-aware `captured_at`, monotonic time, `pts_s`, `frame_id`, dimensions and `dropped_before`. The current split is deliberate to keep file/benchmark callers stable while the live reader carries latency metadata.

### 5.2 Status and glyphs

```python
class VerificationStatus(str, Enum):
    PENDING = "PENDING"
    VERIFIED = "VERIFIED"
    FAILED = "FAILED"
    UNKNOWN = "UNKNOWN"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    NOT_APPLICABLE = "NOT_APPLICABLE"
```

Receipt glyphs: `✓ VERIFIED · ✗ FAILED · ! MANUAL_REVIEW · … PENDING · ? UNKNOWN · – NOT_APPLICABLE`.
A tick is printed **only** for `VERIFIED`. Evidence storage uses its own `EvidenceStatus` (`pending/stored/failed/orphan`) and never prints a verification tick.

### 5.3 Records, log, evidence

```python
@dataclass(frozen=True, slots=True)
class Record:
    record_id: str
    record_type: str
    state: str
    doc: Mapping[str, Any]
    version: int
    created_at: datetime       # tz-aware
    updated_at: datetime
    status: VerificationStatus | None = None
    closed_at: datetime | None = None

@dataclass(frozen=True, slots=True)
class LogEntry:
    seq: int
    record_id: str | None
    message_id: str             # unique; duplicate append returns the first
    kind: str
    source: str
    observed_at: datetime
    received_at: datetime
    camera_id: str | None = None
    keys: Mapping[str, Any] = field(default_factory=dict)
    payload: Mapping[str, Any] = field(default_factory=dict)

@dataclass(frozen=True, slots=True)
class EvidenceFile:
    evidence_id: str
    record_id: str | None
    camera_id: str | None
    role: str
    kind: str
    rel_path: str
    status: EvidenceStatus
    sha256: str | None = None
    size: int | None = None
    width: int | None = None
    height: int | None = None
    captured_at: datetime | None = None
    created_at: datetime | None = None
    error: str | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)
```

All timestamps that enter storage must be timezone-aware; storage normalises them to UTC with a `Z` suffix.

### 5.4 Target detection contract

`DetectionFrame`, `RegionSpec`, `ModelInfo` and `RawDetection` remain **target** shapes. The implemented Module 02 backends return `Detection` values with crop-local boxes; `DetectionPipeline` maps them to the full frame. That boundary is already backend-independent.

---

## 6. Runtime services

| Service | Implemented behaviour |
|---|---|
| `config` | Pydantic v2 models, YAML loading, `${NAME:-default}` substitution, field-path errors. Secrets are never echoed. |
| `env` | Minimal `.env` parser; shell exports win; missing file is not an error. |
| `model_registry` | Loads `models/registry.yaml`; validates backend/classes/thresholds/imgsz; resolves a registry id vs a legacy weights path. |
| `storage_config` | Reads `STORAGE_*`; paths default under `data_dir`; validates backend, image format/quality, detection policy, free-space value. |
| `logging` | JSON or text; secrets masked; plate text excluded at INFO. |
| `bus` | Small in-process publish/subscribe used by ANPR events. |
| `roi`, `monitor`, `anpr_config` | Typed configuration for the live path. |
| `supervisor`, `pipeline graph`, lossless queues, outbox worker | **Target**, not implemented. |

Not implemented from the earlier draft: `pydantic-settings`, plugin entry-point groups, heartbeat supervisor, hardware-adaptive profiles, `INGRAV_PROFILE`.

---

## 7. Module 01 — Video Source

### 7.1 Responsibility

Fetch frames and expose a reopenable source plus a supervised reader. No model, no ROI, no database and no business vocabulary.

### 7.2 Implemented sources

| `source.type` | Behaviour |
|---|---|
| `rtsp` | OpenCV capture; `rtsp_transport` tcp/udp; credentials masked in logs and API. |
| `file` | Recorded video; `loop`, `pace: realtime | max`. |
| `webcam` | Integer index or `/dev/videoN`. |
| `image_dir` | Natural filename order (`frame1`, `frame2`, `frame10`); optional loop. |
| `url` | Any URL OpenCV can open (HTTP MJPEG, RTMP, UDP/SRT where the build supports it); treated as live, so a stall triggers reconnect rather than end-of-file. |
| `push` | In-process `PushFrameSource.push(frame)`; latest frame wins. No URL allowed. |

`FrameSource` separates `grab()` (advance the decoder) from `retrieve()` (convert to BGR), so an unconsumed live stream stays at the live edge.

### 7.3 Reader reliability (implemented)

`FrameReader` runs the blocking `open()`/`grab()`/`retrieve()` sequence in a capture thread, so the web process stays responsive. It provides:

- one-slot latest-frame delivery with drop counting;
- capture/decoded/dropped/fps/last-frame-age counters;
- a stall watchdog and wall-clock frame age;
- reconnect with 1, 2, 4, 8, 16, 30 s backoff and jitter;
- distinct `ended` (EOF) and `down/reconnecting` states;
- masked source names in health payloads.

**Not implemented:** PyAV/GStreamer engines, supervised per-open deadlines beyond the capture thread, ONVIF discovery, a `video probe/preview/record` CLI, sequential delivery mode for datasets.

### 7.4 Health

Per camera: `state`, `connected`, masked source, `fps`, resolution, frames captured/decoded/dropped, reconnect attempts, last error, last-frame age, uptime. Exposed through `/api/health` and `/api/cameras`.

---

## 8. Module 02 — Detection

### 8.1 Responsibility

Model selection, ROI/region preprocessing, backend inference and postprocessing. No tracking, events, records or storage.

### 8.2 Implemented components

| Component | State |
|---|---|
| `foundation/detection/pipeline.py` | Validated `DetectionPipeline`; accepts a local `FrameSource` Protocol and a `DetectionBackend`; maps crop boxes to full-frame coordinates. |
| `foundation/detection/regions/` | Normalised ROI config, padded cropper, `imgsz` rule, optional OpenCV editor. |
| `foundation/detection/backends/` | `yolo` (Ultralytics, lazy import), `mirage` (Cactus, lazy import), `fake` (deterministic tests), factory registry. |
| `foundation/detection/evaluation/` | Replay benchmark: identical frames/crops, cold/first/p50/p95, FPS, RSS, optional precision/recall/F1/mIoU, JSON/Markdown reports, annotated frames. |
| `foundation/detection/visualization/` | Box/label renderer. |
| `runtime/model_registry.py` | Registry parser and selector. |
| `apps/live.py` | Per-camera worker: sample FPS, motion gate, backend call, IoU tracking, legacy crop evidence, result publish. |
| `apps/detection_cli.py` | `check`, `preview`, `benchmark`, `edit-roi`. |

**Not implemented:** ONNX backend, shared model service with one loaded instance for all cameras, warm-up/hot reload/fallback profiles, checksum verification CLI, class-alias taxonomy, detector-side region specs.

### 8.3 Crop-then-detect rule

The padded ROI is cropped first and resized so `imgsz` follows the crop (`ceil32(max(w,h))` bounded by the camera min/max). This preserves native pixel scale and is the reason a large frame does not silently become a downscaled full-frame inference.

### 8.4 Model registry

`models/registry.yaml` is the single source of truth for what a model is. Implemented schema:

```yaml
default: vehicle_mirage
models:
  vehicle_yolo26n:
    backend: yolo
    task: detect
    weights: models/yolo/yolo26n.pt       # not committed
    classes: { truck: [truck], bus: [bus], car: [car] }
    input: { imgsz: 640, imgsz_min: 320, imgsz_max: 960 }
    thresholds: { conf: 0.35, iou: 0.50 }
    device: auto
    requires: { ultralytics: ">=8.4.211" }
    licence: "AGPL-3.0"
    status: candidate
    eval_report: null
  vehicle_mirage:
    backend: mirage
    prompts: [truck, bus, car]
    classes: { truck: [truck], bus: [bus], car: [car] }
    thresholds: { conf: 0.10 }
    licence: "Apache-2.0 (cactus-compute, per README)"
    status: candidate
```

Selection rules:

1. `DETECTION_MODEL` matching a registry id selects that entry's backend, weights, classes and thresholds.
2. A value containing `/` or ending in a known weights suffix (`.pt`, `.onnx`, `.engine`, `.xml`, `.bin`) is treated as a legacy path.
3. Any other unknown value is a configuration error naming `DETECTION_MODEL`; there is no silent fallback.
4. `DETECTION_CLASSES`, `DETECTION_CONF`, `DETECTION_IMGSZ`, `DETECTION_DEVICE` override the registry when non-empty.
5. `DETECTION_BACKEND=none` disables detection before registry selection.
6. `default`, `status`, `licence`, `eval_report` are descriptive today; there is no auto-fallback or auto-promotion. A model becomes `default` only after an evaluation report exists for named data and hardware.

**Not implemented:** `profiles`, `fallback`, `sha256` enforcement, role models (`DETECTION_MODEL_PLATE`, `DETECTION_MODEL_CARGO`).

---

## 9. Module 03 — Storage

### 9.1 Responsibility

Persist generic records, timelines, snapshots, evidence pointers, detections, model runs and exports without knowing the use case or model. Bytes stay on the filesystem; the database stores facts and relative paths.

### 9.2 Implemented schema

The migration runner is namespaced. Versions are independent per namespace; pre-namespace databases are upgraded in place by moving their rows to namespace `app`.

```sql
schema_migrations(
  namespace TEXT NOT NULL,
  version INTEGER NOT NULL,
  name TEXT NOT NULL,
  applied_at TEXT NOT NULL,
  PRIMARY KEY (namespace, version)
);

records(
  record_id TEXT PRIMARY KEY, record_type TEXT NOT NULL, state TEXT NOT NULL,
  status TEXT, doc_json TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 1,
  tags_json TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  closed_at TEXT
);

record_log(
  seq INTEGER PRIMARY KEY AUTOINCREMENT, record_id TEXT,
  message_id TEXT NOT NULL UNIQUE, kind TEXT NOT NULL, source TEXT NOT NULL,
  observed_at TEXT NOT NULL, received_at TEXT NOT NULL, camera_id TEXT,
  keys_json TEXT, payload_json TEXT, link_decision TEXT, link_confidence REAL
);

record_snapshots(
  record_id TEXT NOT NULL, version INTEGER NOT NULL, doc_json TEXT NOT NULL,
  sha256 TEXT NOT NULL, prev_hash TEXT, reason TEXT, actor TEXT,
  created_at TEXT NOT NULL, PRIMARY KEY(record_id, version)
);

evidence_files(
  evidence_id TEXT PRIMARY KEY, record_id TEXT, camera_id TEXT,
  role TEXT NOT NULL, kind TEXT NOT NULL, rel_path TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('pending','stored','failed','orphan')),
  sha256 TEXT, size INTEGER, width INTEGER, height INTEGER,
  captured_at TEXT, created_at TEXT NOT NULL, error TEXT, meta_json TEXT
);

detections(
  id INTEGER PRIMARY KEY AUTOINCREMENT, camera_id TEXT, frame_id INTEGER,
  captured_at TEXT, class_name TEXT, confidence REAL,
  x1 REAL, y1 REAL, x2 REAL, y2 REAL, model_run_id TEXT, record_id TEXT
);

model_runs(
  model_run_id TEXT PRIMARY KEY, model_id TEXT NOT NULL, backend TEXT NOT NULL,
  version TEXT, sha256 TEXT, device TEXT, imgsz INTEGER,
  started_at TEXT NOT NULL, ended_at TEXT, config_json TEXT
);

audit(...); counters(namespace, period, last_seq); outbox(...);
```

Namespaces currently in use:

| Namespace | Tables |
|---|---|
| `core` | records, log, snapshots, evidence, detections, model runs, audit, counters, outbox |
| `app` | ROI/monitor tables and plate-registry tables |

**Target:** move plate tables to their own `anpr` namespace once a compatibility migration is written; add a use-case namespace for any additional `inbound_goods` tables.

### 9.3 Repositories (implemented)

| Class | Responsibility |
|---|---|
| `RecordStore` | One WAL connection guarded by an `RLock`; create/get/list/update records; snapshot chain with `prev_hash`; `verify_chain`; append-only deduplicated log; ID allocation; health. |
| `EvidenceRepository` | Create pending rows, mark stored/failed, read by record/status. |
| `EvidenceWriter` | JPEG encode via a narrow codec adapter; staged file write; manifest; stale-pending sweep; orphan report. |
| `DetectionRepository` | Append detections, link to records, list by record/camera, count, delete. |
| `ModelRunRepository` | Start/finish/get reproducible model runs. |
| Exporters | `Column`, dot/JSON-pointer path resolution, atomic CSV, locked append, JSONL, formula-injection guard. |

**Not implemented:** separate `IdService` class, `memory` adapter, Postgres adapter, audit repository, outbox worker, backup/restore API, retention/purge jobs, disk-free guard, evidence manifest verification CLI.

### 9.4 IDs

`RecordStore.allocate_id(namespace, template, period=…)` increments `counters` inside the same `BEGIN IMMEDIATE` transaction that inserts the record. Templates belong to the use case; the inbound use case uses `INV-{year}-{seq:05d}` with a year-scoped counter in the site timezone. IDs are never reused.

### 9.5 Evidence path and staged write

`PathManager` is the only component that builds evidence paths. Default template:

```
{root}/{yyyy}/{mm}/{dd}/{record_id}/{role}/{name}.{ext}
```

Unassigned evidence uses `_unassigned/{yyyy}-{mm}-{dd}/{camera_id}/{name}.{ext}`. Components are sanitised, the resolver rejects absolute paths and traversal, and the database stores only relative paths.

`PathManager.build` and `PathManager.build_unassigned` accept an optional
`class_name`. When it is given, a class directory is inserted immediately
before the file name, so detection evidence for one class only lives in that
class folder (for example `.../detection/truck/crop.jpg`). Evidence that is
not detection-derived passes no `class_name` and keeps the template above.

Write protocol:

1. Insert `evidence_files` with `status=pending` and the intended `rel_path`.
2. Encode the image (OpenCV is lazily imported in `codec.py`).
3. Write `<name>.partial` in the destination directory.
4. `flush` + `fsync` the file.
5. `os.replace` to the final name; best-effort `fsync` the directory.
6. Mark the row `stored` with SHA-256, size, width and height.

Any `OSError` removes the partial file and marks the row `failed` with a bounded error string. A record's checklist item becomes `FAILED` when configured evidence fails; it never silently claims evidence exists.

`sweep(stale_minutes)` finalises pending rows whose file exists and fails the rest. `orphans()` lists files no row points at, excluding generated `manifest.json`. Files are never auto-deleted by these operations.

### 9.6 Exports

`Column` reads a nested document by dot path (`truck.plate.value`) or JSON pointer (`/truck/plate/status`). CSV writing:

- UTF-8 (optional BOM for spreadsheet consumers);
- RFC-4180 quoting;
- atomic replace on full rewrite, exclusive lock on append, header written once;
- empty cells for unknown values;
- leading `= + - @` neutralised with an apostrophe;
- ISO-8601 timestamps.

The inbound use case owns its columns and receipt layout. **Not implemented:** YAML export templates, monthly rotation, outbox-driven append, `export --rebuild`, HTML receipt.

### 9.7 SQLite operating rules

WAL, `foreign_keys=ON`, `busy_timeout=10000`, autocommit connection with explicit `BEGIN IMMEDIATE` transactions, one store object per process path. The API process, ANPR writer and CLI must share one database file, not two names. Backups must use the SQLite backup API; a plain copy of a live WAL database is not a backup.

---

## 10. Inbound-goods use case (implemented core)

Record type `inbound_visit`, ID `INV-{year}-{seq:05d}`. Storage persists it as a generic `Record`; the use case owns the document.

### 10.1 Document shape

```json
{
  "transaction_id": "INV-2026-00001",
  "truck": {
    "plate": {"value": null, "status": "PENDING", "source": null, "confidence": null},
    "vehicle_class": {"value": "truck", "status": "PENDING", "source": "detector", "confidence": null},
    "vehicle_type_label": {"value": null, "status": "UNKNOWN", "source": null, "confidence": null}
  },
  "times": {"entry": "2026-12-10T13:12:11+00:00", "exit": null},
  "material": {
    "expected": {"value": "Copper Scrap", "status": "PENDING", "source": "po", "confidence": null},
    "visual_check": {"value": null, "status": "PENDING", "source": null, "confidence": null},
    "cover": {"colour": null, "coverage_pct": null, "status": "PENDING", "source": null}
  },
  "weight": {
    "gross_kg": null, "tare_kg": null, "net_kg": null,
    "net_computed": false, "status": "PENDING", "source": null
  },
  "camera_evidence": {
    "gate_front": {"camera_id": "C01", "evidence_id": null, "status": "pending", "captured_at": null},
    "side_view":  {"camera_id": null, "evidence_id": null, "status": "pending", "captured_at": null},
    "rear_view":  {"camera_id": null, "evidence_id": null, "status": "pending", "captured_at": null},
    "weighbridge": {"camera_id": null, "evidence_id": null, "status": "pending", "captured_at": null}
  },
  "checklist": {
    "identity": "PENDING", "tracked": "PENDING", "cover": "PENDING",
    "weight": "PENDING", "evidence": "PENDING"
  }
}
```

The checklist is a **map**, not a list, in the implemented version. `camera_evidence` entries are objects with camera, evidence id, stored status and time.

### 10.2 Honesty rules

- A detector class sets `vehicle_class` with `status=PENDING`; it never verifies identity.
- An ANPR read stored through `set_plate` is `PENDING` unless a caller explicitly requests `VERIFIED` or calls `verify_identity`.
- `vehicle_type_label` starts `UNKNOWN`; only an operator/vehicle master/PO may set a value, and it remains `UNKNOWN` unless explicitly verified.
- `net = gross - tare` is computed only when both values exist; negative net raises.
- Weight and cover statuses derive from the caller's explicit status; a measurement alone leaves them `PENDING`.
- `attach_evidence` recomputes the `evidence` checklist item from **all configured** camera roles: `VERIFIED` only when every configured role is `stored`; `FAILED` if any failed; otherwise `PENDING`.
- `close` derives the record status from the checklist, writes the evidence manifest, appends a close log entry and sets `closed_at`.
- A record is never `VERIFIED` merely because evidence or an object exists.

`derive_record_status`: any `FAILED` → `FAILED`; else any `MANUAL_REVIEW` → `MANUAL_REVIEW`; else any `UNKNOWN` → `UNKNOWN`; else all applicable `VERIFIED` → `VERIFIED`; otherwise `PENDING`.

### 10.3 Exports and CLI

`ingrav-inbound` commands:

```
create --plate … --vehicle-class … --material … --camera ROLE=CAM_ID --entry ISO
show ID
plate ID --value … --status … --source … --confidence …
weight ID --gross … --tare … --status …
cover ID --colour … --coverage … --status …
verify ID [--plate …]
evidence ID --role … --camera … --image PATH [--kind first]
checklist ID --item … --status …
close ID
export [--out DIR]
sweep [--stale-minutes N]
health
```

`export` writes `inbound_events.csv`, `evidence_index.csv`, `detections.csv` and one text receipt per closed record under `receipts/`. Neither CSV nor receipt is hand-edited; both are regenerated from SQLite.

**Not implemented:** zone-event-driven record creation, PO/weighbridge integrations, cargo/cover measurement, HTML receipt, operator UI, record media viewer.

---

## 11. Capabilities

| Capability | State | Notes |
|---|---|---|
| `tracking` | **Implemented (IoU)** | Backend-independent; used by the live worker. Kalman/ByteTrack wrappers are target. |
| `anpr` | **Implemented, disabled by default** | Plate detect/OCR/consensus/validation, SQLite registry, retention, API/UI, live worker. `config/anpr.yaml` stays `enabled: false` pending owner footage. |
| `zone_events` | **Not implemented** | This is the missing link between live detections and inbound records. |
| `cargo_inspection` | **Not implemented** | Cover/load observations must remain observations, never verdicts. |

### 11.1 ANPR boundaries

- ANPR is a capability, not a foundation module.
- `anpr.enabled: false` starts no worker/retention thread, owns no plate store, and returns 404 from plate routes.
- Plate tables keep their original names; migrations are currently in namespace `app`.
- Evidence lives under `data/evidence/plates/…`; traversal is rejected.
- Plate text is never logged at INFO; health returns counters only.
- Accuracy and default detector/OCR remain **open** pending labelled owner footage.

---

## 12. Configuration

### 12.1 What lives where

| Setting | Location |
|---|---|
| Active camera source, model id, storage paths/policies | `.env` (gitignored) |
| Camera list, ROI, sampling, events, plate enable | `config/cameras.yaml` with `${ENV}` references |
| App timezone, data dir, web host/port, logging | `config/app.yaml` |
| What a model is | `models/registry.yaml` |
| ANPR detectors/OCR/quality/retention | `config/anpr.yaml` |

### 12.2 Precedence

1. process environment (shell/service export);
2. `.env` in the working directory;
3. `${NAME:-default}` substitution inside YAML;
4. YAML values and model defaults;
5. registry overrides when `DETECTION_MODEL` is a registry id.

Paths are interpreted relative to the process working directory. `.env` is never committed.

### 12.3 `.env.example` (implemented keys)

```ini
APP_TIMEZONE=Asia/Kolkata
LOG_LEVEL=INFO
WEB_HOST=0.0.0.0
WEB_PORT=8010

# Module 01
CAM_01_SOURCE_TYPE=file           # rtsp | file | webcam | image_dir | url | push
CAM_01_SOURCE_URL=data/samples/sample.mp4
CAM_01_RTSP_TRANSPORT=tcp
CAM_01_STALL_TIMEOUT_S=5

# Module 02
DETECTION_ENABLED=true
DETECTION_MODEL=vehicle_mirage    # registry id, or a legacy weights path
DETECTION_CLASSES=                # empty = registry / cameras.yaml
DETECTION_CONF=
DETECTION_IMGSZ=
DETECTION_DEVICE=auto
# DETECTION_BACKEND=mirage        # legacy only; ignored for a registry id

# Module 03
STORAGE_BACKEND=sqlite            # sqlite | none
STORAGE_DB_PATH=data/industrial_vision.db
STORAGE_EVIDENCE_ROOT=data/events
STORAGE_EXPORT_ROOT=data/exports
STORAGE_IMAGE_FORMAT=jpg          # jpg | png
STORAGE_IMAGE_QUALITY=90
STORAGE_DETECTIONS_POLICY=events_only   # events_only | all | off
STORAGE_MIN_FREE_GB=5

CACTUS_TELEMETRY=0
```

Not implemented from the earlier proposal: `CAMERAS=01,02`, `CAM_01_ID/NAME/ROLE`, per-camera credentials variables, `CAM_01_ENGINE`, `CAM_01_DELIVERY`, profile YAML, `PIPELINE_MAX_FRAME_QUEUE`, `STORAGE_SAVE_FULL_FRAMES`, `STORAGE_CSV_EXPORT`.

### 12.4 Old name → implemented meaning

| Variable | Meaning today |
|---|---|
| `DETECTION_MODEL=vehicle_yolo26n` | Registry id: backend, weights, classes, thresholds from the registry. |
| `DETECTION_MODEL=yolo26n.pt` | Legacy weights path; the backend comes from `config/cameras.yaml` / `DETECTION_BACKEND`. |
| `DETECTION_BACKEND=yolo|mirage|fake` | Legacy backend for a weights-path model. Ignored when `DETECTION_MODEL` is a registry id. |
| `DETECTION_BACKEND=none` | Disables detection entirely. |
| `DETECTION_CLASSES`, `DETECTION_CONF`, `DETECTION_IMGSZ`, `DETECTION_DEVICE` | Explicit overrides; empty means registry or `cameras.yaml`. |

---

## 13. Orchestration

### 13.1 Current implementation

- One `FrameReader` thread per camera.
- One `LiveDetectionWorker` thread per camera with a configured backend, ROI state and monitor policy.
- One `AnprWorker` thread per camera when ANPR is enabled.
- ROI and monitor state in SQLite through `ROIStore`; ANPR state through its own writer thread; generic records/evidence through `RecordStore` when the CLI or a future pipeline uses it.
- Web preview reads the latest JPEG/snapshot; slow clients cannot grow an unbounded frame queue.

### 13.2 Target

Two lanes: lossy live frames/detections (latest-wins, counted drops) and lossless events/evidence/record log (durable outbox). One storage writer thread. A supervisor restarts stalled workers with backoff. Zone events assemble records automatically.

**Current gap:** live detections are not linked to `inbound_visit` records because `zone_events` does not exist. Do not claim an automatic record from the live preview yet.

---

## 14. Failure behaviour

| Failure | Implemented behaviour |
|---|---|
| Camera dies/stalls | That reader reconnects with backoff; other cameras unaffected; health shows the state. |
| Source open hangs | `open()` runs in the capture thread; the process stays responsive. A per-open deadline is target. |
| Model weights missing/package missing | Backend creation fails; the live worker reports an error and the camera/API stays up. |
| Backend raises mid-run | Worker records the error and retries on the next sample; it does not crash the process. |
| Inference slower than input | Latest-frame slot drops old frames; drops are counted. |
| SQLite locked/write failure | Store operations raise `StorageError`; callers report failure. Outbox/spill is target. |
| Evidence encode/write fails | Row `failed`, partial removed, record evidence checklist `FAILED`, log warning. |
| Crash mid-write | Pending row + `.partial` remain; `sweep` finalises or fails them. |
| Disk full | The evidence write fails visibly (`failed` with error). The `STORAGE_MIN_FREE_GB` guard is target. |
| CSV deleted/corrupted | Regenerated by `ingrav-inbound export`; hash-chain verification is implemented for record snapshots. |
| Config invalid | Process exits non-zero before starting workers, naming the variable/field. |

---

## 15. Testing and CI

Current commands and status (10 Dec 2026):

```bash
.venv/bin/python -m pytest -q          # 668 passed, 8 skipped
.venv/bin/ruff check .                 # clean
.venv/bin/ruff format --check .        # clean
.venv/bin/mypy src                     # clean
```

| Level | What exists |
|---|---|
| Pure unit | geometry, clocks, status/glyph, ROI maths, region crop/imgsz, IDs, CSV paths/escaping. |
| Storage | namespaced migrations, legacy migration upgrade, record/log/snapshot round-trip, optimistic version checks, hash-chain verify, ID allocation, staged evidence writes, failure rows, sweep, orphans, manifest, CSV append/rewrite, detections/model runs. |
| Contracts | backend fakes, tracker, ANPR detector/OCR fakes, video source adapters (`image_dir`, `push`, factory). |
| Architecture | layer direction, sibling independence, pure contracts, heavy-import allow-list, required packages. |
| Component | detection CLI, ANPR CLI/API/UI, live worker with fake backend, web endpoints, `ingrav-inbound` CLI. |
| Integration | synthetic clip end-to-end file → detect; ANPR-disabled behaviour; storage + inbound lifecycle. |
| Real backends | opt-in `INGRAV_RUN_REAL_BACKENDS=1`; skipped by default. |

Not implemented: import-linter (the pytest AST test is the current gate), path-filtered CI jobs, crash-point injection harness, soak test, ≥90 % coverage gate, backup/restore test, real RTSP contract suite.

---

## 16. Security and privacy

- Credentials come from `.env`/environment and are masked everywhere; `.env` is gitignored.
- Data stays local; no cloud dependency is required.
- Plate text is personal-data-adjacent: no plate text at INFO, retention limits, audit on corrections/merges/exports.
- Evidence endpoints resolve paths and reject traversal/symlinks outside the evidence root.
- API authentication/roles are **not implemented**; bind to localhost/trusted LAN.
- Neither footage, plate crops, weights, databases nor `.env` are committed.

---

## 17. Migration state (strangler)

| Step | State |
|---|---|
| Tag the pre-restructure tree (`pre-restructure`) | Done. |
| Create `contracts`, `runtime`, storage foundations and layer tests | Done. |
| Move video source, detection backends/evaluation/regions, storage, ANPR and app files under `ingrav` | Done. |
| Keep old import paths as warning shims | Done. |
| Remove detection→video runtime coupling with a local `FrameSource` Protocol | Done. |
| Move legacy crop evidence out of foundation storage into `apps/evidence.py` | Done. |
| Update tests, scripts and package metadata | Done. |
| Remove shims | One release after no deprecation warnings; **not yet**. |
| Split distributions | Not planned until a second project needs it. |

Rollback remains the `pre-restructure` tag; every stage is intended to be a small commit with green tests.

---

## 18. Roadmap and current gates

| Stage | Deliverable | State |
|---|---|---|
| R0 | Baseline, tag, inventory | **Done.** |
| R1 | contracts/runtime/import boundaries/shims | **Done**; import-linter added (`.importlinter`, import-linter job in CI) and wired into the quality job; pydantic-settings still open. |
| R2 | Module 01 sources and reader | **Done for OpenCV, RTSP/file/webcam/image_dir/url/push**; PyAV/record/probe CLI open. |
| R3 | Module 02 registry/backends/pipeline | **Done for YOLO/Mirage/fake + registry selection; frame gate, model loader and the shared detection service are in place**; hot reload open. |
| R4 | Module 03 schema/evidence/exporters/CLI | **Done for records, evidence, detections, model runs, CSV/receipt/CLI**; retention/backup/outbox open. |
| R5 | Foundation-only end-to-end + storage ports in web | **Not done**; live engine still writes legacy crops. |
| R6 | Capabilities re-homed | ANPR and IoU tracking **done**; zone events **not done**; `cargo_inspection/` is an inert skeleton. |
| R7 | Inbound-goods v0 | Record lifecycle, verification, evidence and exports **done**; event-driven creation/operator UI **not done**. |
| R8+ | Cargo, PO/weighbridge rules, hardware adaptivity, hardening | Not started. |

### 18.1 Next concrete steps

1. Implement `capabilities/zone_events` (enter/exit/confirm, dedup, best frame) against `TrackedDetection`.
2. Wire zone events to `InboundGoodsService` and persist detections with `record_id`; keep `STORAGE_DETECTIONS_POLICY=events_only`.
3. Add a single storage writer/outbox path and route live evidence through `EvidenceWriter` instead of the legacy crop store.
4. Add retention, disk guard, backup/restore and `storage verify/sweep/export` CLI commands.
5. Add `tests` for the real RTSP path and accurate ANPR only when owner clips/credentials exist.
6. Keep the import-linter gate (layers, sibling independence, contracts purity) alongside the pytest AST checks, and refresh this document after each stage.

---

## 19. Open decisions

| # | Question | State / owner |
|---|---|---|
| 1 | Pilot camera count and roles (`gate_front`, `side_view`, `rear_view`, `weighbridge`) | **Open — owner.** |
| 2 | Capture engine: OpenCV only vs PyAV/GStreamer | **Open.** OpenCV is the only implemented engine. |
| 3 | Default detector and licence route (Mirage Apache vs Ultralytics AGPL) | **Open — pending evaluation on owner footage.** |
| 4 | Detections retention beyond event-linked rows | **Open.** Default policy is `events_only`; no retention job yet. |
| 5 | Evidence retention and who may export/edit | **Open.** |
| 6 | SQLite → Postgres trigger criteria | **Open.** SQLite only today. |
| 7 | `INV-{year}-{seq:05d}` format and yearly reset | **Implemented** with a year-scoped counter; owner confirmation still useful. |
| 8 | Import-linter adoption and CI path filters | **Done** (`.importlinter`, import-linter job in CI, path filters use `src/ingrav/**`). |
| 9 | API authentication/roles | **Open**; local-only today. |
| 10 | ANPR accuracy/default detector | **Blocked** on labelled owner plate crops and gate clips. |
