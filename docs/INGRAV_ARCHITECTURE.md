# INGRAV — Overall System Architecture

**INGRAV — Intelligent Goods Recognition & Vehicle Analytics**
**Document status:** Architecture baseline for all modules · detailed design for **Module 02 (ANPR)**
**Repository:** `github.com/namanbhute01-cloud/INGRAV` (modular monorepo)
**Companion:** `INGRAV_OPENCODE_INSTRUCTIONS.md` (phase-by-phase build plan)
**Supersedes for structure:** the single-package layout in `ARCHITECTURE_V0.1.md`. All V0.1 design rules (ROI normalisation, crop-then-detect, `imgsz` follows crop, FSM, evidence-from-full-frame) remain in force.

> **Structural update (10 Dec 2026):** the implementation now uses one
> `src/ingrav/` namespace with `contracts`, `runtime`, `foundation`,
> `capabilities`, `usecases` and `apps` layers, and Module 03 is a generic
> storage foundation rather than the per-use-case tables sketched here.
> Sections 4–8 and 10 of this document are superseded by
> [`architecture/INGRAV_PLATFORM_ARCHITECTURE.md`](architecture/INGRAV_PLATFORM_ARCHITECTURE.md).
> The ANPR design in §9, the security rules in §14 and the domain decisions
> remain valid.

---

## 0. How this document was produced (evidence and limits)

| Source | What it contributed | Limits |
|---|---|---|
| Repository README (read) | Current stage, package layout, endpoints, config, test inventory | Written by the project; not independently verified |
| `docs/MODULE_01.md` (read) | Module 01 package tree, backend contract, benchmark method | Code itself not read |
| Research note on modular monorepo (provided) | Module boundaries, contracts, model manifests, branch/tag workflow | Proposes a `modules/` layout that differs from what the repo already uses (see §5.1) |
| `docs/BENCHMARKS.md`, `AGENTS.md`, source files | **Not read** (fetch rate-limited) | Phase 0 of the build plan starts by reading them; where this document makes an assumption about existing code it is marked **[verify]** |

Nothing here is a measured result. Thresholds are starting values to be tuned on real footage.

---

## 1. Purpose

Factories receiving raw material verify each inbound truck manually. INGRAV uses the CCTV they already own to build a **per-truck digital record** from independent evidence:

| Evidence | Source | Nature |
|---|---|---|
| Vehicle presence, class, movement | CCTV + detector + tracker | AI (probabilistic) |
| Number plate (identity) | ANPR | AI (probabilistic, human-correctable) |
| Cover / load appearance | Cargo observation | AI observation, never a verdict |
| Weight | Weighbridge | Sensor (deterministic) |
| Expected material, supplier, rules | Purchase order / delivery data | Data (deterministic) |

**Principle:** AI produces *observations with confidence and evidence*. A deterministic rules engine and a human operator decide.

---

## 2. Current State (from the repository)

| Area | State | Notes |
|---|---|---|
| Application `industrial_vision` | Stages S0–S2 complete; S3 live detection preview described | Web UI, ROI editor, versioned ROI in SQLite, hot-apply, health, MJPEG |
| Module 01 `detection_core` | Standalone, implemented | Video input (file/webcam/RTSP), ROI crop, backends **YOLO26n** and **Mirage (Cactus)**, benchmark, CLI |
| Tracking / events / evidence (V0.1 S4) | **[verify]** README lists tracked boxes in the live preview but also says the event pipeline is not integrated | Phase 0 determines exactly what exists |
| ANPR | Not started | **Next module (Module 02)** |
| Cargo, integration | Not started | Later modules |
| Owner footage / accuracy | Pending | No measured accuracy on the real camera angle yet |
| Tooling | `AGENTS.md`, pre-commit, `start.sh/stop.sh`, CHANGELOG, `.env.example` | Good base; keep |

---

## 3. Architectural Principles

1. **Modular monorepo.** One repository, many independently developed, tested and versioned modules. Split a module into its own repo only when it is reusable or independently deployed.
2. **Logical modules, one process.** Modules are code boundaries, not services. They run in one Python application first.
3. **Replaceable behind interfaces.** Every model-specific piece (detector, OCR, tracker) sits behind an abstract interface; the rest of the system sees only standard data contracts.
4. **Modules never import each other.** They depend only on the shared contracts package; the application layer wires them together (§4.2). This is enforced by an automated test.
5. **Pure logic is pure.** Geometry, trigger, FSM, plate normaliser, consensus, rules: no I/O, no clock, no threads, no model imports.
6. **Evidence first, verdict last.** Observations carry confidence and evidence; decisions are rules + operator review.
7. **Don't spend inference outside the operator's box.** Decode cost remains; inference is restricted (V0.1 §6.4).
8. **Fail soft, degrade visibly.** A failing module marks results `REVIEW`; it never crashes the process or silently drops data.
9. **Configuration outside code, models outside Git.** Per-module YAML; weights tracked by manifest + checksum, never committed.
10. **Measure before claiming.** Every module ships a benchmark/validation report; no unmeasured performance or accuracy claim appears in UI or docs.
11. **Privacy by default.** Plate text and vehicle images are personal-data-adjacent: local storage, retention limits, audit trail, no plate text in routine logs.

---

## 4. Logical Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│ APPLICATION  (industrial_vision)  — web UI · API · orchestrator · config │
│   Dashboard · ROI editor · Plate list · Events · Review · Monitoring     │
└──────────────┬───────────────────────────────────────────────────────────┘
               │ wires modules through contracts + event bus
┌──────────────┴───────────────────────────────────────────────────────────┐
│ M01 detection_core   video input · ROI crop · detector backends (YOLO/Mirage)│
│ M02 anpr_core        plate detect · OCR · consensus · PLATE LIST   ◄ NEXT  │
│ M03 tracking_core    backend-agnostic vehicle tracking                      │
│ M04 event_core       trigger · FSM · dedup · evidence · event history       │
│ M05 cargo_core       cover colour/coverage · load/seal observations         │
│ M06 integration_core PO · delivery · weighbridge · rules · verification     │
└──────────────┬───────────────────────────────────────────────────────────┘
               │ depends only on
┌──────────────┴───────────────────────────────────────────────────────────┐
│ ingrav_contracts  (pure)  types · geometry · clock · interfaces · schemas│
└──────────────────────────────────────────────────────────────────────────┘
        Shared infrastructure (used by the app layer): SQLite store ·
        evidence storage · logging · config · model registry · metrics
```

### 4.1 Data flow (one frame)

```
FrameSource (M01) ─► ROI crop (M01) ─► Detector (M01) ─► Detections
        │                                                   │
        │                                          Tracker (M03) ─► TrackedVehicle[]
        │                                                   │
        │               ┌───────────────────────────────────┤
        │               ▼                                   ▼
        │        ANPR (M02) ─► PlateObservation[]     Event/FSM (M04) ─► VehicleEvent
        │               │                                   │
        │        PlateAggregator ─► PlateReading            │
        │               │                                   │
        │          Plate Registry ("plate list") ◄──────────┤ links plate_id ↔ event_id
        │                                                   │
        └──────────► Cargo (M05) ─► CargoObservation ───────┤
                                                            ▼
                         Integration (M06): PO + weighbridge + rules ─► PASS/REVIEW/EXCEPTION
```

### 4.2 Dependency rules (enforced by test `tests/architecture/test_import_boundaries.py`)

| From → To | Allowed |
|---|---|
| any module → `ingrav_contracts` | ✔ |
| module → another module | ✘ (communicate via contracts; app wires) |
| module → `industrial_vision` (app) | ✘ |
| `industrial_vision` → any module | ✔ |
| `ingrav_contracts` → anything else | ✘ (stdlib + numpy only) |
| optional heavy deps (ultralytics, paddle, cactus) | only inside that module's `backends`/`ocr`/`detect` implementation files, imported lazily |

> **Today:** Module 01 imports `industrial_vision.core.types/geometry` (pure). Phase 0 extracts those into `ingrav_contracts` with re-export shims, behaviour-preserving, so the rule above can be enforced.

---

## 5. Repository Structure

### 5.1 Decision: keep `src/<name>_core/` packages (do not move to `modules/`)
The research note proposes `modules/<name>/src`. The repository already uses importable, pip-installable packages under `src/` (Module 01 states this explicitly). Moving everything would break imports, tests and scripts for no gain in isolation. The same boundaries are achieved with **one package per module under `src/`** plus the import-boundary test. This is recorded as a decision in `docs/DECISIONS.md`.

### 5.2 Target layout

```
INGRAV/
├── README.md  CHANGELOG.md  AGENTS.md  pyproject.toml  .env.example  start.sh  stop.sh
├── .github/workflows/ci.yml            # path-filtered per module + integration
├── config/
│   ├── app.yaml   cameras.yaml         # existing
│   ├── anpr.yaml  tracking.yaml  events.yaml  cargo.yaml  integration.yaml   # added per module
├── data/                               # runtime (not committed): db, evidence, samples
├── models/
│   ├── manifest.yaml                   # name, version, backend, sha256, licence, source, eval-report link
│   └── (weights, not committed / Git LFS)
├── docs/
│   ├── ARCHITECTURE_V0.1.md  VALIDATION.md  DECISIONS.md  CONFIG.md  BENCHMARKS.md
│   ├── INGRAV_ARCHITECTURE.md  REPO_MAP.md
│   ├── modules/  MODULE_01.md MODULE_02.md …   # one per module (moved/linked from docs root)
│   └── reports/  eval_<module>_<model>_<date>.md
├── src/
│   ├── ingrav_contracts/     # NEW (Phase 0): pure shared types/interfaces
│   ├── industrial_vision/    # application: web, engine/orchestrator, stores, routes
│   ├── detection_core/       # M01  (exists)
│   ├── anpr_core/            # M02  (Phase 1)
│   ├── tracking_core/        # M03
│   ├── event_core/           # M04
│   ├── cargo_core/           # M05
│   └── integration_core/     # M06
├── tests/
│   ├── architecture/         # import boundaries, contract conformance
│   ├── <module>/             # unit tests per module
│   ├── integration/          # module↔app wiring with fake backends
│   └── e2e/                  # replay clips vs ground truth
└── tools/                    # benchmark, validate, make_synthetic_clip, verify_models
```

### 5.3 Per-module package template (every module follows it)

```
src/<module>_core/
├── __init__.py              # __version__ = "x.y.z"
├── main.py                  # CLI: check | run | benchmark | …
├── types.py                 # module-local types (contracts-compatible)
├── pipeline.py              # orchestrates the module's internals
├── <interface families>/    # base.py (ABC) · fake.py · registry.py · real backends
├── benchmark/               # runner · accuracy · performance
└── visualization/           # optional renderers
docs/modules/MODULE_0N.md    # design, commands, config, limitations (mirrors MODULE_01.md)
tests/<module>/              # unit + contract + benchmark-plumbing tests
```

---

## 6. Shared Contracts (`ingrav_contracts`)

Pure dataclasses (stdlib + numpy). All coordinates are **full-frame pixels** unless stated; ROI is **normalised**. All timestamps are timezone-aware UTC.

```python
@dataclass(frozen=True)
class Box:                      # full-frame pixel box
    x0: float; y0: float; x1: float; y1: float

@dataclass(frozen=True)
class Detection:                # M01 output
    class_name: str; confidence: float; box: Box

@dataclass(frozen=True)
class TrackedVehicle:           # M03 output (or M01 where it already tracks) [verify]
    camera_id: str; frame_seq: int; ts: datetime
    track_id: int; class_name: str; confidence: float; box: Box

@dataclass(frozen=True)
class FrameRef:                 # handle to the full-resolution frame
    camera_id: str; frame_seq: int; ts: datetime
    image_bgr: np.ndarray       # read-only view; modules must not mutate

@dataclass(frozen=True)
class PlateObservation:         # M02 per-frame output
    camera_id: str; frame_seq: int; ts: datetime
    track_id: int | None
    plate_box: Box              # full-frame pixels
    det_confidence: float
    text_raw: str; text_norm: str; ocr_confidence: float
    quality: PlateQuality       # width_px, height_px, sharpness, aspect, brightness, passed: bool
    crop_ref: str | None        # evidence path if saved

class PlateStatus(str, Enum):
    CONFIRMED = "confirmed"; PROVISIONAL = "provisional"
    UNREADABLE = "unreadable"; MANUAL = "manual"

@dataclass(frozen=True)
class PlateReading:             # M02 aggregated per vehicle track
    track_id: int; text_final: str | None; confidence: float
    status: PlateStatus; valid_format: str       # "standard" | "bh" | "relaxed" | "none"
    frames_used: int; agreement: float
    alternatives: list[tuple[str, float]]        # top-3 other candidates
    first_seen: datetime; last_seen: datetime
    best_plate_crop: str | None; best_vehicle_crop: str | None

@dataclass(frozen=True)
class PlateRecord:              # registry row = one entry in the "plate list"
    plate_id: int; camera_id: str
    text_auto: str | None; text_final: str | None; status: PlateStatus
    confidence: float; sightings: int; track_ids: list[int]
    first_seen: datetime; last_seen: datetime
    vehicle_class: str | None; event_id: int | None
    best_plate_crop: str | None; best_vehicle_crop: str | None
    possible_duplicate_of: int | None
    corrected_by: str | None; corrected_at: datetime | None
```

Interfaces (ABCs) live here too: `Detector` (M01 already has `DetectionBackend` — Phase 0 aliases it), `PlateDetector`, `PlateOcr`, `VehicleTracker`, `EventSink`, `Clock`. Other contracts (`VehicleEvent`, `CargoObservation`, `Weighment`, `PurchaseOrder`, `Verdict`) are defined when their module phase begins.

**Contract versioning:** `ingrav_contracts.__version__`; a breaking change requires updating every dependent module in the same PR and a `docs/DECISIONS.md` entry. Contract tests (`tests/architecture/`) run every backend implementation against the same conformance suite.

---

## 7. Application Orchestration

- **Threads (V0.1 design retained):** capture thread → inference loop (sample → crop → detect → track) → **ANPR worker** → writer thread (SQLite + JPEG) → web server.
- **ANPR runs in its own worker** fed by a bounded queue (`maxsize` small, drop-oldest), so OCR latency never blocks detection or the preview.
- **Event bus:** in-process publish/subscribe interface (`publish(event)`, `subscribe(topic)`), topics `vehicle.entered`, `vehicle.exited`, `plate.updated`, `plate.confirmed`, `cargo.observed`, `event.closed`. MQTT can implement the same interface later.
- **Clock:** injected `WallClock` / `VideoClock` (replays are deterministic).
- **Config:** pydantic-validated YAML + `${ENV}`; one file per module; invalid config exits non-zero with the field path (existing behaviour kept).
- **Storage:** one SQLite DB (WAL) with a **single writer thread**; numbered SQL migrations in `src/industrial_vision/storage/migrations/` with a `schema_migrations` table (extend what exists **[verify]**).

---

## 8. Module Catalogue

| ID | Package | Responsibility | Inputs → Outputs | Backends / interfaces | Phase |
|---|---|---|---|---|---|
| App | `industrial_vision` | Web UI, API, orchestration, stores | all contracts | — | exists |
| M01 | `detection_core` | Video input, ROI crop, detection, benchmark | frames → `Detection[]` | `DetectionBackend`: YOLO26n, Mirage, fake | ✔ done |
| M02 | `anpr_core` | Plate detection, OCR, validation, temporal consensus, **plate list** | `FrameRef + TrackedVehicle[]` → `PlateObservation[]`, `PlateReading`, `PlateRecord` | `PlateDetector`, `PlateOcr`, fake | **Phase 1** |
| M03 | `tracking_core` | Backend-independent vehicle tracking | `Detection[]` → `TrackedVehicle[]` | `VehicleTracker`: IoU-Kalman (own, pure), ByteTrack (optional) | Phase 2 |
| M04 | `event_core` | Trigger, FSM, dedup/merge, evidence, history, search, audit | `TrackedVehicle[]` (+ plate/cargo links) → `VehicleEvent` | `EventSink` | Phase 3 |
| M05 | `cargo_core` | Cover colour (HSV), coverage, load/empty, seal; operator review | `FrameRef + TrackedVehicle` → `CargoObservation` | `CargoSegmenter`, HSV | Phase 4 |
| M06 | `integration_core` | PO/delivery import, weighbridge adapters, rules, discrepancies, verification | events + readings + observations + data → `Verdict` | `WeighbridgeAdapter`, `PoSource`, rules engine | Phase 5 |
| X | cross-cutting | Hardware tiers, governor, model profiles | machine profile → per-module profile | `ModelProfile` | Phase 6 |

**Why tracking is its own module (departure from a YOLO-only design):** Mirage returns detections without track identity, and Ultralytics' tracker is tied to an AGPL backend. A backend-agnostic tracker keeps ANPR voting, events and plate lists identical whichever detector wins the Module 01 comparison.

---

## 9. Module 02 — ANPR (detailed design)

### 9.1 Goal
For every vehicle seen in the operator's ROI, **detect its number plate, read it, validate it, consolidate readings across frames into one best answer, and maintain a searchable, correctable list of plates** (the *plate list*).

Not in scope: vehicle detection (M01), tracking (M03), event logic (M04), PO matching (M06).

### 9.2 Pipeline

```
TrackedVehicle (track_id, box) + FrameRef (full-res)
        │
  [1] Eligibility & scheduling      active in ROI? plate not yet confirmed? budget left? interval ok?
        │
  [2] Search region                 vehicle box (+pad) ∩ padded ROI crop   → never infer outside the operator's box
        │
  [3] Plate detector                one-class; run at imgsz following region size (320–640)
        │
  [4] Plate↔vehicle association     plate centre inside vehicle box (else nearest ENTERING track; else drop)
        │
  [5] Quality gate                  width/height px, sharpness, brightness, aspect → pass | reject(reason)
        │
  [6] Preprocess                    margin crop → deskew → (two-line split) → resize → contrast
        │
  [7] OCR                           top-quality crops only (top-K in a rolling buffer, not every frame)
        │
  [8] Normalise & validate          uppercase, strip, positional confusable fix, India regex, state code
        │
  [9] Aggregator (per track)        weighted vote over frames → PlateReading (provisional → confirmed)
        │
 [10] Plate registry                dedupe/merge, possible-duplicate flags, persistence, manual correction, export
```

### 9.3 Search region and detector input
```
region = clamp( vehicle_box expanded by vehicle_pad_pct (default 5 %) ) ∩ padded_ROI_crop
imgsz  = clamp( ceil32(max(region.w, region.h)), 320, 640 )     # same rule as V0.1 §4.4
```
- Optional prior `vertical_band: [0.3, 1.0]` (search only the lower 70 % of the vehicle box, where plates normally sit). **Off by default; enable only if validation shows no recall loss.**
- Region resolution is **native** (taken from the full-resolution frame), never an upscaled low-res crop.

### 9.4 Detector and OCR backends (replaceable)

```python
class PlateDetector(ABC):
    def load(self) -> None: ...
    def detect(self, image_bgr, *, imgsz=None) -> list[PlateDetection]: ...   # boxes in REGION pixels
    def unload(self) -> None: ...

class PlateOcr(ABC):
    def load(self) -> None: ...
    def recognize(self, plate_bgr) -> OcrResult: ...    # text, per_char_conf, confidence ∈ [0,1]
    def unload(self) -> None: ...
```

| Role | Candidate | Why | To check before adopting |
|---|---|---|---|
| Plate detector | One-class YOLO (YOLO26n/s) fine-tuned on Indian plates | Small, fast, fine-tunable | AGPL (same decision as M01); weights provenance |
| Plate detector | Mirage open-vocabulary prompt ("number plate") | Zero training; already a Module 01 backend | Accuracy and latency on small objects — unmeasured |
| Plate detector | ONNX plate detectors from the open *fast-alpr* ecosystem | CPU-friendly | Licence of code *and* weights |
| OCR | PaddleOCR PP-OCRv5 (mobile / server) | Apache-2.0, mature | Latin/Indian-plate accuracy, CPU latency |
| OCR | Compact plate-specific ONNX OCR (*fast-plate-ocr* family) | Very fast on CPU | Licence; Indian plate coverage |
| Both | `fake` | Deterministic CI | — |

**Selection is by measurement** on the owner's clips (§9.10), recorded in `docs/DECISIONS.md` with licence and provenance. A model manifest entry and an evaluation report are required before any model becomes a default.

### 9.5 Quality gate (pure, `quality/gate.py`)
```
passed = width_px  >= min_width_px          # default 64   (provisional, re-tune on footage)
     and height_px >= min_height_px         # default 16
     and sharpness >= min_sharpness         # Laplacian variance, calibrated on owner clips
     and 40 <= mean_brightness <= 220
     and 1.5 <= aspect(w/h) <= 6.5          # covers two-line (~2:1) and single-line (~4–5:1) plates
```
Rejected crops are counted by reason (`too_small`, `blurry`, `dark`, `bright`, `aspect`) and surfaced in health and in the benchmark report. **`too_small` is a camera/ROI-placement signal, not a model problem**: the fix is zoom, lower mounting distance or moving the ROI.

### 9.6 Preprocessing (`preprocess/`)
1. Crop with 8 % margin.
2. Deskew by estimating text angle (min-area rectangle of the plate mask); skip when |angle| < 2°.
3. **Two-line plates** (aspect < 2.8): split at the horizontal midline (refine by projection valley), OCR each line, concatenate top+bottom.
4. Resize to the OCR backend's preferred height (per-backend setting), keep aspect.
5. Contrast: CLAHE on luminance; optional, A/B-tested in the benchmark (do not assume it helps).

### 9.7 Text normalisation and validation (pure, `text/`)

**Normalise:** uppercase; remove spaces, dots, dashes; drop characters outside `[A-Z0-9]`.

**Indian formats**
| Kind | Pattern | Marked |
|---|---|---|
| Standard | `^[A-Z]{2}\d{2}[A-Z]{1,3}\d{4}$` (also `\d{1}` RTO digit, e.g. `DL1CAB1234`: `^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}$`) | `standard` |
| BH series | `^\d{2}BH\d{4}[A-Z]{1,2}$` | `bh` |
| Relaxed | standard pattern with `\d{1,4}` tail or `[A-Z]{0,3}` series | `relaxed` |
| Other | anything else (temporary, defence, diplomatic, damaged) | `none` — **kept**, never discarded |

**Positional confusable correction** (applied only when it makes a candidate valid, and the original is kept in `text_raw`):
```
digit slot  : O→0  Q→0  D→0  I→1  L→1  Z→2  S→5  G→6  B→8
letter slot : 0→O  1→I  2→Z  5→S  6→G  8→B
```
Slots come from the pattern: positions 1–2 letters (state), next 1–2 digits (RTO), then 1–3 letters (series), last 4 digits (number).

**State codes** live in `src/anpr_core/data/in_state_codes.yaml` (not hard-coded): AN AP AR AS BR CH CG DD DL GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD PB PY RJ SK TN TR TS TG UK UP WB, plus legacy `OR`, `UA`, `DN`. **[verify against the current official list; keep the file editable and tested.]** A candidate with a valid pattern but unknown state code is `valid_format = relaxed`, not rejected.

### 9.8 Temporal aggregation (pure, `aggregate/`)

Per `track_id`, store (not unbounded: cap 40) observations `(text_norm, ocr_conf, quality_weight)`.

```
weight = ocr_confidence × min(1, width_px/120) × min(1, sharpness/sharp_ref)

candidates   = Σ weight per distinct text_norm
best         = argmax candidates
agreement    = candidates[best] / Σ candidates
char_vote    = for equal-length candidates within Hamming ≤ 2: per-position weighted vote
final        = char_vote if it is valid-format and weight ≥ best, else best

status:
  CONFIRMED   valid_format and frames_used ≥ min_frames (3) and agreement ≥ min_agreement (0.60) and weight ≥ min_weight
  PROVISIONAL a best candidate exists but the CONFIRMED conditions are not yet met
  UNREADABLE  track ended with no candidate passing minimum validity (record kept with best crop for review)
```
- Readings are emitted **live** (provisional → confirmed) so the plate list updates while the truck is in view, and finalised when the track exits.
- Top-3 `alternatives` are retained for the review UI.
- Early stop: after CONFIRMED, run `stop_after_confirmed_extra` (default 2) more OCRs, then stop spending OCR on that track.

### 9.9 Scheduling (compute policy)
- Plate detection: at most every `detect_every_n_samples` (default 1) **sampled** frames per active track.
- OCR: only on crops that pass the quality gate, at most every `ocr_min_interval_s` (0.3 s), at most `max_ocr_per_track` (15), choosing the **best-quality crop in a rolling buffer** rather than the latest.
- Stop conditions: confirmed (+extra), track exit, budget exhausted.
- ANPR queue bounded (drop-oldest); a dropped job is counted (`anpr_dropped`) and, if it affects a track that ends unreadable, noted in the record.

### 9.10 Plate registry — the "plate list"

One row per **vehicle pass**, updated live.

```sql
CREATE TABLE plate_records (
  plate_id INTEGER PRIMARY KEY AUTOINCREMENT,
  camera_id TEXT NOT NULL,
  text_auto TEXT, text_final TEXT,                 -- text_final = operator-corrected or auto
  status TEXT NOT NULL,                            -- confirmed|provisional|unreadable|manual
  valid_format TEXT, confidence REAL,
  sightings INTEGER NOT NULL DEFAULT 1,
  track_ids_json TEXT NOT NULL,
  first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
  vehicle_class TEXT, event_id INTEGER,
  alternatives_json TEXT,
  best_plate_crop TEXT, best_vehicle_crop TEXT, sha256_plate TEXT,
  possible_duplicate_of INTEGER REFERENCES plate_records(plate_id),
  corrected_by TEXT, corrected_at TEXT,
  model_info_json TEXT,                            -- detector/ocr names+versions for reproducibility
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE INDEX idx_plate_text  ON plate_records(text_final);
CREATE INDEX idx_plate_time  ON plate_records(camera_id, first_seen);

CREATE TABLE plate_audit (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  plate_id INTEGER NOT NULL REFERENCES plate_records(plate_id),
  action TEXT NOT NULL, old_value TEXT, new_value TEXT, actor TEXT, ts TEXT NOT NULL
);
```
Optional `plate_observations` table (per-frame, debug only, off by default, retention-limited).

**Merge / dedupe rules (pure, `registry/merge.py`)**
1. **Same pass:** one record per `track_id` set.
2. **Re-entry:** a new reading whose `text_final` **exactly** equals an existing record on the same camera and `last_seen` within `dedupe_window_s` (default 900 s) merges into it (`sightings += 1`, new track id appended).
3. **Near-matches never auto-merge.** Edit distance 1 (e.g., `KA01AB1234` vs `KA01AB1284`) may be two different trucks → create a separate record with `possible_duplicate_of` set; the reviewer decides.
4. **Unreadable** passes always create a record (status `unreadable`) with the best crop, so no truck vanishes from the list.
5. **Manual correction** sets `text_final`, `status = manual`, `corrected_by/at`, writes `plate_audit`; `text_auto` is never overwritten.

**Export:** CSV and JSON Lines (`plate_id, text_final, status, confidence, first_seen, last_seen, camera_id, vehicle_class, sightings, plate_crop_path`).

### 9.11 Application integration (API + UI)

| Endpoint | Purpose |
|---|---|
| `GET /api/plates?status=&q=&from=&to=&camera=&limit=&before=` | List/search |
| `GET /api/plates/{id}` | Detail, alternatives, audit, evidence URLs |
| `PATCH /api/plates/{id}` | Manual correction `{text_final, note}` |
| `POST /api/plates/{id}/merge` `{into}` / `…/unmerge` | Reviewer-resolved duplicates |
| `GET /api/plates/export.csv` / `.jsonl` | Export |
| `GET /api/stream/plates` (SSE) | `plate.updated`, `plate.confirmed` |
| `GET /api/anpr/health` | FPS, queue depth, reject counts by reason, latencies, model info |

UI "Plates" panel: table (time, plate text, status badge, confidence, class, sightings, plate-crop and vehicle thumbnails), filters (status, date, text search), edit dialog with top-3 alternatives, export button, live updates via SSE. Unreadable/provisional rows are visually distinct and sorted for review.

### 9.12 Configuration — `config/anpr.yaml`
```yaml
anpr:
  enabled: true
  profile: standard          # lite | standard | accurate | auto (auto arrives in Phase 6)
  detector: { backend: yolo_plate, model: models/plate_det_n.pt, conf: 0.30, imgsz_min: 320, imgsz_max: 640 }
  ocr:      { backend: paddle,     variant: mobile, min_conf: 0.30 }
  search:   { vehicle_pad_pct: 0.05, vertical_band: null }
  quality:  { min_width_px: 64, min_height_px: 16, min_sharpness: 40, aspect: [1.5, 6.5] }
  schedule: { detect_every_n_samples: 1, ocr_min_interval_s: 0.3, max_ocr_per_track: 15, stop_after_confirmed_extra: 2 }
  consensus:{ min_frames: 3, min_agreement: 0.60, min_weight: 1.2, char_vote: true, buffer_cap: 40 }
  registry: { dedupe_window_s: 900, flag_edit_distance: 1 }
  evidence: { save_plate_crop: true, save_vehicle_crop: true, jpeg_quality: 90 }
  privacy:  { log_plate_text: false, retention_days: 90 }
```
Profiles bundle detector+OCR+schedule choices:

| Profile | Intended hardware | Detector | OCR | Notes |
|---|---|---|---|---|
| `lite` | CPU-only low-end laptop | smallest plate detector, imgsz ≤ 320–416 | smallest OCR | fewer OCR attempts, stricter gate |
| `standard` | CPU 4–8 cores / iGPU | n-size detector, imgsz ≤ 480–640 | mobile OCR | default |
| `accurate` | GPU workstation | s/m detector, native crops | server OCR, ensemble voting | more OCR attempts per track |

### 9.13 Standalone module CLI (mirrors Module 01)
```
python -m anpr_core.main check                          # backends, models, hardware
python -m anpr_core.main read --image plate.jpg         # OCR + normalise one crop
python -m anpr_core.main detect --image frame.jpg --out /tmp/anpr   # detect+read all plates in a still
python -m anpr_core.main run --source clip.mp4 --roi x,y,w,h --out /tmp/anpr   # clip → plate list (uses detection_core + stopgap tracker)
python -m anpr_core.main benchmark --crops dir --labels labels.csv --backend … --json … --markdown …
python -m anpr_core.main export --db data/ingrav.db --format csv
```
`run` needs vehicle track ids: until M03 exists it uses the app's current tracker output **[verify]** or a test-only `tools/simple_iou_tracker.py` (explicitly non-production).

### 9.14 Validation (feeds `docs/reports/`)
| Metric | Definition |
|---|---|
| Plate detection recall | plates detected ÷ plates with `width_px ≥ min_width_px` (legible set) |
| Detection precision | true plates ÷ detected boxes |
| OCR exact-match | per-crop full-string accuracy; **post-vote** per-vehicle accuracy |
| Character error rate | Levenshtein ÷ length |
| List quality | unique vehicles recovered; duplicates per vehicle; false plates per hour; `unreadable` share |
| `too_small` share | fraction of passes where no crop passed the width gate (camera-placement KPI) |
| Latency | p50/p95 per stage (detect, preprocess, OCR), end-to-end enter→first-provisional, enter→confirmed |
| Resources | CPU cores, RSS (one backend per process for memory runs), as in Module 01 |

**Gate G-M02 (initial, tune on real data):** detection recall ≥ 90 % on the legible set; post-vote exact-match ≥ 85 % daytime; zero silent drops (every vehicle pass appears in the list as confirmed/provisional/unreadable); near-match auto-merge count = 0; manual-correction audit complete; `too_small` share reported.

**Test data:** labelled plate crops with text (≥ 200 recommended, ≥ 50 minimum), full-frame clips from the real angle (day/night, truck stopping, two trucks close), plus negatives (no plate visible, mud-covered, damaged, non-standard).

---

## 10. Modules 03–06 (summary design)

### 10.1 M03 `tracking_core`
- `VehicleTracker.update(detections, ts) -> list[TrackedVehicle]`, `reset()`.
- Implementations: **IoU + Kalman two-stage association** (ByteTrack-style, own pure code, no AGPL); optional wrapper around Ultralytics ByteTrack.
- Tuned for **sparse frames** (2–5 FPS): buffers counted in sampled frames; reset on ROI change/reconnect; ID-switch metrics in the benchmark.
- Exit: identical `TrackedVehicle` stream whichever detector is used.

### 10.2 M04 `event_core`
- Pure trigger (`box_in`, `zone_cov`, hysteresis) + per-track FSM (`OUTSIDE→ENTERING→DETECTED→CAPTURED→EXITED`) exactly as V0.1 §7.
- Event manager: dedup, merge window, best-frame scoring, evidence (`first.jpg`, `best.jpg`, `crop.jpg` from the full frame).
- History: search/filter/pagination, audit log, retention job. Links `plate_id`, `cargo_observation_id`.

### 10.3 M05 `cargo_core`
- **Observation only**: loaded/empty, cover present, cover coverage %, cover colour (OpenCV HSV, configurable colour table), seal visible, evidence images. Never states what material is under a cover.
- Detection+HSV path on weak hardware; segmentation path on stronger hardware (profiles).
- Output feeds the operator review screen and the M06 rules.

### 10.4 M06 `integration_core`
- `PoSource` (CSV first, ERP later), `WeighbridgeAdapter` (serial, Modbus, HTTP, file-drop, mock — built from **captured real samples**, not invented formats), `net = gross − tare` in code.
- Declarative rules (YAML) → `PASS / REVIEW / EXCEPTION`, every rule result stored with inputs and evidence (audit).
- Operator verification workflow (approve/override with reason, audited).

### 10.5 Cross-cutting: hardware adaptivity (Phase 6)
Machine probe → per-module `ModelProfile` (lite/standard/accurate) chosen by benchmark; runtime governor downshifts (sample rate → `imgsz` → optional modules → smaller model) and upshifts with hysteresis. Design is in the earlier `ARCHITECTURE.md` §5 and is applied per module through the existing `profile:` keys. **Not built until M02–M04 are measured on the target machine.**

---

## 11. Model Management

```yaml
# models/manifest.yaml
models:
  - id: plate_det_n_v1
    role: plate_detector
    backend: yolo_plate
    file: models/plate_det_n.pt
    sha256: "<hash>"
    version: "1.0.0"
    licence: "AGPL-3.0 (Ultralytics); training data: <source/licences>"
    trained_on: "<dataset + date>"
    input: { imgsz_min: 320, imgsz_max: 640 }
    eval_report: docs/reports/eval_anpr_plate_det_n_v1_<date>.md
    status: candidate        # candidate | default | retired
```
Rules: weights are **not** committed (gitignored or Git LFS); `tools/verify_models.py` checks hashes; a model becomes `default` only after its evaluation report passes the module gate; the previous default is kept until then; every record stores model names/versions (`model_info_json`).

---

## 12. Testing Strategy

| Level | Content |
|---|---|
| Unit | Pure modules (≥ 90 % coverage): geometry, trigger, FSM, normaliser, consensus, aggregator, registry merge, rules |
| Contract | One conformance suite per interface run against **every** backend (fake and real): output shape, coordinate system, bounds, no exceptions on black/tiny images, determinism for fakes |
| Architecture | Import-boundary test (§4.2); no module imports the app; heavy deps only in backend files |
| Component | Backend on labelled crops/frames (ANPR, detection) |
| Integration | Module ↔ app wiring with fake backends and `VideoClock` replays |
| E2E | `tools/validate.py` replays clips vs ground-truth JSON |
| Performance | `tools/bench.py` per module; one backend per process for RSS |
| Soak | 2-hour run, flat RAM/thread trend |
| CI | GitHub Actions: path-filtered module jobs; integration job when contracts/app change; ruff, mypy, pre-commit |

---

## 13. Git Workflow and Versioning

- `main` always runs (`./start.sh` works). Feature branches per module/phase: `feature/m02-anpr-core`, `feature/m03-tracking`, …
- One PR = one module or one closely related change; module tests + benchmark report + doc updates required.
- Conventional commits (`feat(anpr): …`, `test(anpr): …`).
- Each module has `__version__`; tags in the same repo: `anpr-v0.1.0`, `detection-core-v0.2.0`.
- A change to `ingrav_contracts` requires every dependent module's tests to pass in the same PR.
- Repo hygiene: `.gitignore` covers `data/`, `models/*.pt|onnx|engine`, `.env`, evidence, DB.

---

## 14. Security and Privacy

- Plate text and vehicle images stay on the local machine; no cloud calls (offline-first).
- Plate text is **not** written to routine logs (`log_plate_text: false`); logs reference ids.
- Retention policy and a purge job (default 90 days, configurable); export is an explicit, logged action.
- Every manual edit/merge is audited (who, when, old → new).
- Credentials only from env/secrets; URLs masked in logs/UI (existing behaviour kept).
- API authentication arrives with hardening (Phase 7); until then bind to `127.0.0.1` or a trusted LAN.
- Evidence endpoints are path-traversal safe (tested).

---

## 15. Roadmap

| Phase | Deliverable | Gate |
|---|---|---|
| 0 | Repo inspection, `REPO_MAP.md`, `ingrav_contracts`, import-boundary test, CI paths, model manifest, README retitled to INGRAV | Existing tests unchanged and green; `./start.sh` still works |
| **1** | **M02 ANPR + plate list (core, CLI, benchmark, app panel)** | G-M02 |
| 2 | M03 tracking | ID-switch / continuity metrics on clips |
| 3 | M04 events, evidence, history | V0.1 G3 metrics |
| 4 | M05 cargo observation | colour/coverage accuracy |
| 5 | M06 PO, weighbridge, rules, verification | Golden-session regression |
| 6 | Hardware tiers + governor | Chaos tests on real tiers |
| 7 | Hardening, auth, retention, packaging, synopsis report | Soak + clean-install < 30 min |

---

## 16. Open Decisions

1. **Licence:** Ultralytics (AGPL-3.0) for YOLO detector/plate models — internal use only, or to be sold? (Decision isolated behind interfaces.)
2. **Detector winner:** Mirage vs YOLO26n for vehicles — pending `BENCHMARKS.md` on target hardware with owner footage.
3. **Plate OCR choice:** PP-OCRv5 vs a compact plate-specific OCR — decided by §9.14 benchmark.
4. **Vehicle classes in the plate list:** trucks only, or also cars/two-wheelers (two-wheeler plates differ in size and layout)?
5. **Dedupe window** per site (default 15 minutes).
6. **Plate retention period** and who may export/edit.
7. **Footage:** day/night clips from the real angle, plate crops with labels, camera distance and mounting height.
8. **Target hardware** for the pilot.
