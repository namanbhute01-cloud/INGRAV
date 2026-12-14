# Decisions

Architecture decisions and deviations for V0.1. Add an entry when a design or
implementation choice is not already fixed by `docs/ARCHITECTURE_V0.1.md`.

## D-001 — Ultralytics YOLO26n is AGPL-3.0; licence decision pending

**Status:** open (owner decision required before commercial use)

Ultralytics code and weights are AGPL-3.0. The project uses version `8.4.211`
for prototyping and internal evaluation only. A factory deployment or sale may
require an Ultralytics enterprise licence, or replacement of the detector with
a licence-compatible implementation.

Mitigation: Ultralytics is isolated behind the detector interface and only
imported inside a backend module (`detection/vehicle_detector.py`, and in the
Module 01 experiment `detection_core/detection/yolo_backend.py`). The dependency
lives in the optional `detect` extra so the rest of the system does not import
it. See D-019.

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
`models/weights/vehicle_yolo26n.pt` and `config/tracker_v01.yaml` (INGRAV's own
Kalman/IoU tracker, D-042). These are resolved from the directory where the
application is started, which is the repository root in the documented
workflow. The config files themselves are located with the `--config-dir` CLI
option (default `./config`). No application path is baked into code.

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

## D-017 — Module 01 is the `detection_core` package under `src/`

**Status:** accepted (Module 01 experiment)

The universal detection core lives at `src/detection_core/` instead of a
top-level `module_01/` directory. This keeps it importable and installable with
the existing project, while preserving the proposed module tree inside the
package (`video/`, `roi/`, `detection/`, `benchmark/`, `visualization/`,
`main.py`). It has its own CLI (`python -m detection_core.main`) and does not
import the web app, SQLite store, engine, tracker, events or plate code.

The only shared dependency is the pure, I/O-free `industrial_vision.core`
geometry/value-object layer. Reusing that tested code avoids duplicating the
padded-crop and `imgsz` rules; it does not couple Module 01 to the application.

The S3 application integration will consume Module 01 deliberately, rather
than Module 01 reaching into the app.

## D-018 — One backend-neutral detection contract and coordinate boundary

**Status:** accepted (Module 01 experiment)

Both backends implement `load`, `detect` and `unload`. `detect` receives only
the padded ROI crop and returns boxes in crop pixels; the shared pipeline adds
the crop origin and clamps to the frame. Downstream code never sees backend
coordinates.

- Mirage boxes use a 0–1000 crop-relative scale; `MirageBackend` converts them
  to crop pixels before the shared mapping step.
- YOLO boxes are already crop pixels and receive the same mapping.
- `imgsz` is derived from the crop side for YOLO; Mirage ignores it because its
  encoder has a fixed resolution.
- Open-vocabulary labels are mapped to configured classes (truck, bus, car) by
  a case-insensitive alias table; `raw_name` is preserved for inspection.

Module 01 has no tracker. Tracking, event confirmation and deduplication remain
later modules, so detection identity is per frame here.

## D-019 — Mirage is an optional backend; no winner is assumed

**Status:** accepted (Module 01 experiment); accuracy pending owner footage

`cactus-compute==4.2.6` (Apache-2.0) is available through the `mirage` extra.
`ultralytics==8.4.211` remains behind the `detect` extra and its AGPL decision
(D-001) is unchanged. The Module 01 comparison installs both via the
`detection-core` extra.

Mirage is evaluated for open-vocabulary detection and possible later use for
attributes, segmentation and OCR. YOLO26n remains the fixed-class truck
baseline. Neither is treated as the replacement for the other before measured
accuracy, latency, RAM and CPU numbers exist on representative footage.

Public, license-tagged still images are cached outside the repository for
gross-error checks only. They cannot establish accuracy for the real camera
angle, night performance or target hardware.

## D-020 — Benchmark rules keep backend comparisons honest

**Status:** accepted (Module 01 experiment)

- Each sample is decoded once and replayed unchanged through every backend.
- Latency covers only `backend.detect`; decode, crop and coordinate mapping are
  excluded. Cold start (`backend.load`) and first inference are reported
  separately.
- Accuracy requires annotated full-frame ground truth. Matching is per class
  with an IoU threshold; a wrong-class detection is both a false positive and a
  false negative. Unannotated runs report timing and class counts only.
- Process RSS/peak RSS are only comparable when each backend runs in its own
  process. A single process that loads PyTorch and then Mirage retains
  allocator memory; the report records what it measured and the docs warn
  against cross-row memory claims.
- The synthetic clip validates plumbing. It is not accuracy evidence, and no
  speed or night-performance claim is made for the target machine until the
  owner supplies clips and hardware facts.

## D-021 — Mirage is the live S3 backend; tracking and monitoring are app layers

**Status:** accepted (S3 integration)

The web application now treats the detection backend as a per-camera runtime
switch instead of baking YOLO into the preview loop:

- `VisionEngine` builds one backend per camera through an injected factory and
  hands it to the async `LiveDetectionWorker`.
- The worker reuses the Module 01 `DetectionPipeline`, so only the padded ROI
  crop (plus padding) ever reaches the backend and boxes are mapped back to
  full-frame pixels before publication.
- Sampling follows `sampling.sample_fps`; inference latency is measured on the
  crop only; the preview stream stays responsive because inference runs on a
  single worker thread.

Mirage was selected as the live backend because Module 01 measured it on the
same frames as YOLO with an open-vocabulary object list, while YOLO remained
the fixed-class baseline for comparison. This supersedes the "no winner is
assumed" stance of D-019 only for the live preview path; the honest-accuracy
caveat is unchanged and no accuracy claim is made without annotated owner
footage.

Because Mirage has no built-in tracker, the live overlay uses a small IoU tracker
with stable ids; it resets on ROI version change, monitoring-policy change or
disarm.

The operator can edit the monitored classes and the minimum confidence through
`GET/PUT /api/cameras/{camera_id}/monitor`; the worker applies it live. An empty
class list means "monitor all objects".

## D-022 — Live performance and deployment limits recorded for S3

**Status:** accepted (S3 integration)

Live S3 runs on the development laptop reported:

- Webcam + Mirage, first inference after cold start ≈ 40 s, warm p50 ≈ 14–17 s
  per inference (≈ 0.05–0.07 FPS) — far below realtime.
- Recorded clip (`data/samples/sample.mp4`) through the engine reached
  `running` status with backend `mirage` after the first inference.

These numbers confirm the S3 gate "live boxes appear only inside the padded
crop" is plumbed end to end, but also confirm that a 15 s-per-frame backend
cannot deliver real-time overlays; the operator UI keeps showing boxes for the
last accepted inference until the next sample completes.

## D-023 — Keep `src/<name>_core/` packages; do not move to `modules/`

**Status:** accepted (Phase 0, 2026-12-06)

The repository already ships importable, pip-installable packages under `src/`.
Moving to a `modules/<name>/src` tree would break imports, tests, scripts and
the existing CLI for no gain in isolation. The INGRAV module boundaries are
enforced with one package per module, a shared contracts package and an
automated import-boundary test instead.

## D-024 — `ingrav_contracts` is the only shared dependency; old imports are shims

**Status:** accepted (Phase 0, 2026-12-06)

The pure value objects, geometry and clocks moved from
`industrial_vision.core.*` to `src/ingrav_contracts/`. The old modules remain as
re-export shims so application code and tests keep their public imports.
`detection_core` now imports `ingrav_contracts` only, which removes the
application dependency that existed before Phase 0.

Plate contracts (`PlateObservation`, `PlateReading`, `PlateRecord`,
`PlateStatus`, `PlateQuality`, `PlateDetection`, `OcrResult`) and the
`PlateDetector` / `PlateOcr` / `VehicleTracker` / `EventSink` interfaces live in
the same package. Timestamps are timezone-aware UTC; coordinates remain
full-frame pixels unless a type says otherwise.

## D-025 — Module isolation is enforced, not just documented

**Status:** accepted (Phase 0, 2026-12-06)

`tests/architecture/test_import_boundaries.py` scans every module with `ast`:

- contracts import only the standard library and NumPy;
- no module imports the application or another module;
- heavy runtimes (`ultralytics`, `torch`, `cactus`, `onnxruntime`, `paddle`,
  `fast_alpr`, `fast_plate_ocr`, `rapidocr_onnxruntime`, …) appear only in the
  implementation files that need them, never in base/fake/registry modules.

This replaces review-only discipline with a test that fails in CI.

## D-026 — Numbered SQLite migrations for new tables

**Status:** accepted (Phase 0, 2026-12-06)

Existing ROI tables are still created by `ROIStore` for behaviour compatibility.
New tables go through `industrial_vision.storage.migrations.apply_migrations`,
which records versions in `schema_migrations` and applies each migration in one
transaction. Plate tables are the first users. This keeps upgrades explicit and
rollback-safe without rewriting the working ROI store.

## D-027 — Model manifest and weight policy

**Status:** accepted (Phase 0, 2026-12-06)

`models/manifest.yaml` records role, backend, version, licence, provenance,
input policy, evaluation-report link and status (`candidate` / `default` /
`retired`) for every model. Weights are never committed. `tools/verify_models.py`
checks hashes, required files, duplicate ids and report links; a model cannot be
`default` without a hash and a report. Runtime-managed models (fast-alpr,
Mirage) have `file: null` and remain `candidate` until measured on owner data.

## D-028 — ANPR backend candidates are measured, not assumed

**Status:** proposed (Phase 1, 2026-12-06)

Module 02 starts with two replaceable real candidates behind `PlateDetector` /
`PlateOcr`:

- **fast-alpr / fast-plate-ocr** (MIT code; ONNX plate detector + plate-specific
  OCR). It is the practical CPU path and is the development default while
  Indian-plate accuracy is unmeasured.
- **Mirage** open-vocabulary plate prompt (Apache-2.0 runtime). Zero training,
  but ≈ 15 s/frame on this laptop and small-plate accuracy is unknown.
- **RapidOCR** (Apache-2.0) is an OCR comparison candidate.

No accuracy or speed claim is made from the bundled sample clip beyond what the
Phase 1 report records. A model becomes `default` only after the G-M02
evaluation on labelled owner footage; until then the report says
"undecided — pending footage". Non-standard/foreign plates are kept (never
discarded); they are classified `relaxed` or `none`, not silently dropped.

## D-029 — ANPR frame pipeline: search invariant, association defaults, fail-soft

**Status:** accepted (Phase 1 P1.B, 2026-12-06)

- The plate detector is only ever handed the array
  `vehicle_box(+pad) ∩ padded_ROI ∩ frame`, at native resolution, with
  `imgsz = clamp(ceil32(max(w,h)), 320, 640)`. A-11 asserts the array shape and
  the ROI clamp; the app must pass the current padded ROI to the pipeline.
- Plate↔vehicle association uses the containing vehicle box first (smallest
  containing box wins), then the nearest active track within
  `max(24 px, 0.5 × max(plate_w, plate_h))`. Unmatched plates wait in a bounded
  buffer (32 entries, 1 s) and are retried; expired entries are counted as
  `unassociated`. These tolerances are policy defaults, not measured values;
  they are candidates for tuning in P1.E/P1.G.
- Detector and OCR exceptions are caught at the pipeline boundary, counted by
  exception type and converted into degraded observations. The pipeline keeps
  no unbounded queue and never logs plate text. Persistence, evidence writing
  and event publication remain application concerns (delivered in P1.F, D-033).
- `config/anpr.yaml` still ships `enabled: false`; no real backend is wired into
  the application in P1.B.

## D-030 — P1.C detector wiring: fast-alpr and Mirage are candidates

**Status:** accepted (Phase 1 P1.C, 2026-12-06)

- `FastAlprPlateDetector` wraps the MIT-licensed fast-alpr ONNX detector via
  `open-image-models` (lazy import, fixed model resolution, `imgsz` ignored).
  It is the practical CPU candidate and is the development default in
  `config/anpr.yaml`, but remains `candidate` until the G-M02 evaluation.
- `MiragePlateDetector` runs the existing Cactus runtime through its public
  `Mirage` API. Its open-vocabulary labels are filtered to plate synonyms
  (`license plate`, `number plate`, `registration plate`, …); boxes are mapped
  from the 0–1000 crop-relative scale. It is a zero-training baseline only,
  and its ~34 s warm inference on the development laptop rules it out for live
  frames here.
- Both adapters translate runtime failures into `DetectorError`, which the
  pipeline already counts and degrades. Neither logs plate text or writes
  evidence.
- The opt-in A-10 suite passed for both runnable backends on 2026-12-06
  (`docs/reports/eval_anpr_detectors_2026-12-06.md`). This is plumbing and
  qualitative box plausibility only; there is no labelled Indian-plate data,
  so no accuracy or realtime claim is made.
- No Ultralytics plate weights were supplied, so `detect/yolo_plate.py` was not
  added. The owner options remain: (a) supply/authorise Indian-plate weights
  for a fine-tuned YOLO backend, or (b) continue with the fast-alpr ONNX
  candidate. Weights must be recorded in `models/manifest.yaml` with licence,
  source and hash before becoming `default`.

## D-031 — P1.D OCR candidates: fast-plate-ocr and RapidOCR are runnable

**Status:** accepted (Phase 1 P1.D, 2026-12-06)

- `FastPlateOcr` wraps fast-plate-ocr's `cct-xs-v2-global-model` through the
  public `LicensePlateRecognizer` API. It converts the pipeline's BGR crop to
  RGB, returns mean per-character confidence and keeps the raw text for the
  pure normaliser. It is the development OCR candidate, not a default.
- `RapidOcrEngine` runs RapidOCR recognition only (`use_det=False`) on one
  plate crop. It returns the line score (no per-character confidence) and is a
  general scene-text comparison candidate.
- Both adapters short-circuit degenerate crops with empty text and translate
  runtime failures into `OcrError`, which the pipeline counts and degrades.
  No plate text is logged by either adapter.
- The opt-in A-10 suite passed for both on 2026-12-06; each read the same
  owner plate crop with one character/separator difference
  (`docs/reports/eval_anpr_ocr_2026-12-06.md`). This is plumbing/qualitative
  evidence only; no labelled Indian-plate accuracy claim is made.
- PaddleOCR was not installed and is not required while two candidates are
  runnable. If it is added later it must pass the same A-10 and benchmark
  protocol before being considered for `default`.

## D-032 — P1.E CLI/benchmark stay qualitative until labelled footage exists

**Status:** accepted (Phase 1 P1.E, 2026-12-06)

- `anpr_core.main` provides `check`, `read`, `detect`, `run`, `benchmark` and
  `export`. The CLI reuses the same search-region, preprocessing, pipeline and
  aggregation code as the service; it is not a second implementation.
- `run` uses one pseudo vehicle track covering the operator ROI; the live app
  (P1.F, D-033) feeds real tracked vehicles instead. Module isolation (D-025) forbids importing
  `detection_core`, so this is explicitly non-production association and is
  documented in `docs/modules/MODULE_02.md`.
- Benchmark labels require `file,plate_text`, with optional width, notes, plate
  box, vehicle box, vehicle id and scenario. A plate box with empty text is
  detection-only; a text-labelled crop without a box is OCR-only; negative
  frames count against detector precision. Duplicate files and unknown columns
  are rejected.
- A/B toggles are `--clahe off|on|both`, `--band off|on|both` (plus
  `--vertical-band`), repeated `--variant`, and repeated `--ocr`/`--detector`.
  Every case replays the identical decoded array; the report never averages
  different inputs. Accuracy is reported only where text labels exist, and an
  em dash means unmeasured rather than zero error.
- `export` is read-only, uses `PRAGMA query_only`, and maps
  `best_plate_crop` to the documented `plate_crop_path`. The `plate_records`
  schema, writer thread and API were delivered in P1.F (D-033).
- The P1.E owner-still run had no plate-text label and a 77 px plate below the
  80 px gate, so it is plumbing/qualitative only
  (`docs/reports/eval_anpr_fast_alpr_fast_plate_ocr_2026-12-06.md`). Default
  detector + OCR remains **undecided — pending footage**; `config/anpr.yaml`
  stays `enabled: false`.

## D-033 — P1.F application integration: one writer, soft failure, explicit review

**Status:** accepted (Phase 1 P1.F, 2026-12-07)

- The registry uses one SQLite connection owned by an `anpr-plate-writer`
  thread. Reads and writes are submitted to that thread, so inference threads
  never touch SQLite; WAL mode keeps API reads responsive without a second
  writer. The `(camera_id, track_id)` index is rebuilt from `plate_records` at
  startup so a resumed track updates its row rather than duplicating it.
- `write_reading` persists near matches as `possible_duplicate_of` and never
  auto-merges them (D-029). Reviewer merges combine sightings, tracks, the
  visibility window and the best evidence, keep the target's `text_final`, and
  record `merge`/`unmerge` audit rows so the action is reversible.
- `GET /api/plates` `from`/`to` are interval-overlap predicates
  (`last_seen >= from`, `first_seen <= to`), not point-in-time comparisons; a
  vehicle visible across the window boundary is returned.
- Evidence is written only for conclusive readings under
  `<data_dir>/evidence/plates/YYYY-MM-DD/<camera>/` and served through the
  detail routes via a resolved-path check that rejects `..` and symlinks
  outside the evidence root.
- `anpr.enabled: false` starts no ANPR worker or retention thread, owns no
  plate store and returns 404 from every `/api/plates*` and `/api/anpr*`
  route; preview, detection, ROI and existing tests are unchanged. Storage,
  migration or per-camera backend failure disables or narrows ANPR
  (`anpr_health`, `worker_errors`) without stopping the camera application.
- Retention runs at startup and once per day, deleting expired rows and their
  evidence files (default 90 days). Plate text is never logged at INFO and the
  health endpoint reports counters only; SSE payloads stay in the local
  browser and carry the live row id/status so the UI can refresh.
- The API and UI are local-only operator tools: list, detail with top-three
  alternatives and audit, manual correction, merge/unmerge, CSV/JSONL export
  and SSE refresh. Detector/OCR defaults remain undecided and
  `config/anpr.yaml` stays `enabled: false` until P1.G measures owner footage.

## D-034 — One `ingrav` namespace with enforced layer boundaries

**Status:** accepted (platform restructure, 2026-12-10)

All code moved under `src/ingrav/` with layers `contracts → runtime →
foundation → capabilities → usecases → apps`. Higher layers may import lower
layers; foundation siblings (`video_source`, `detection`, `storage`) and
capability siblings never import each other. `tests/architecture/`
enforces layer direction, sibling independence, a pure-contracts rule and a
heavy-import allow-list (OpenCV, Torch, Ultralytics, Cactus, OCR engines).

`industrial_vision`, `detection_core`, `anpr_core` and `ingrav_contracts` are
thin re-export shims that emit `DeprecationWarning` for one release. They are
not a second implementation. Tests intentionally import some shim paths to
exercise compatibility.

## D-035 — Module 03 stores generic entities; use cases own vocabulary

**Status:** accepted (2026-12-10)

Storage owns `records`, `record_log`, `record_snapshots`, `evidence_files`,
`detections`, `model_runs`, `audit`, `counters` and `outbox`. It does not know
what a truck, purchase order or weighbridge reading is. The inbound-goods use
case owns the `inbound_visit` document, checklist, camera roles, `INV-…` id
template and its export columns. `camera_evidence` roles are supplied by the
use case (`gate_front`, `side_view`, `rear_view`, `weighbridge`), not hard-coded
in storage.

The database filename stays `industrial_vision.db`; `DATABASE_FILENAME` is
defined once in `foundation/storage/database.py` and re-exported by stores.

## D-036 — Registry-driven model selection with a legacy path fallback

**Status:** accepted (2026-12-10)

`models/registry.yaml` is the single source of truth for backend, weights,
classes, thresholds, device, licence and status. `DETECTION_MODEL` selects a
registry id; `DETECTION_CLASSES`, `DETECTION_CONF`, `DETECTION_IMGSZ` and
`DETECTION_DEVICE` override non-empty fields. A value that looks like a weights
path keeps the legacy behaviour: the backend comes from `cameras.yaml` /
`DETECTION_BACKEND`. An unknown bare id is a configuration error; there is no
silent fallback. `DETECTION_BACKEND=none` disables detection before selection.

Registry entries describe models; they do not promote one. `status`,
`licence`, `eval_report`, `sha256` and profile/fallback fields are recorded but
not enforced automatically. A model becomes the default only after an
evaluation report exists for named data and hardware.

## D-037 — Verification is explicit and never inferred from detection

**Status:** accepted (2026-12-10)

One vocabulary is shared by records, receipts and checklists:
`PENDING / VERIFIED / FAILED / UNKNOWN / MANUAL_REVIEW / NOT_APPLICABLE`.
A tick is printed only for `VERIFIED`; evidence storage has its own
`EvidenceStatus` (`pending/stored/failed/orphan`) and never prints one.

- `set_plate`, `set_vehicle_class`, detection and ANPR observations remain
  `PENDING` unless a caller explicitly supplies another status.
- `set_weight` and `set_cover` record the caller's explicit status, and mirror
  it into the matching checklist item; a measurement alone stays `PENDING`.
- `verify_identity` is the only path that verifies identity.
- Unknown plate, vehicle type, weight, material, cover or evidence remains
  empty/`UNKNOWN`/`PENDING`; nothing is fabricated.
- `close` derives the record status from the checklist: any `FAILED` →
  `FAILED`; else any `MANUAL_REVIEW`; else any `UNKNOWN`; else all applicable
  `VERIFIED` → `VERIFIED`; otherwise `PENDING`.

## D-038 — Staged evidence writes and a record snapshot hash chain

**Status:** accepted (2026-12-10)

An evidence write inserts a `pending` row, encodes the image through a narrow
codec adapter, writes `<name>.partial`, flushes and `fsync`s, atomically
replaces the final name, then marks the row `stored` with SHA-256, size and
dimensions. An `OSError` removes the partial file and marks the row `failed`
with a bounded error; the record's evidence checklist becomes `FAILED`. A
sweeper finalises rows whose file exists and fails the rest. Orphan reports
exclude generated `manifest.json` and `*.partial`. Files are never deleted by
these operations.

Every record update appends a `record_snapshots` row containing the document
hash and the previous hash, and `verify_chain` detects tampering or gaps.
Exports are regenerated from SQLite and never hand-edited.

## D-039 — Inbound-goods ids and derived exports

**Status:** accepted (2026-12-10)

Inbound records use `INV-{year}-{seq:05d}`. The counter is year-scoped in the
site timezone (`APP_TIMEZONE`, default `Asia/Kolkata`) and is allocated in the
same `BEGIN IMMEDIATE` transaction as the record insert; ids are never reused.
`ingrav-inbound export` writes `inbound_events.csv`, `evidence_index.csv`,
`detections.csv` and one text receipt per closed record. The detection and
evidence files use the canonical storage schema from `StorageExporter` (the
same files `ingrav-storage export` writes), so the two CLIs cannot overwrite
each other with different columns. CSVs are UTF-8, RFC-4180 quoted, atomically
replaced on rewrite and guard leading `= + - @` from spreadsheet formula
injection.

The EV/INV format and yearly reset remain an owner-confirmable choice; the
current implementation uses a yearly reset.

## D-040 — One clean detection folder and one combined CSV

**Status:** accepted (2026-12-12)

Detection evidence is grouped by operator-facing plural class directly under
`{STORAGE_EVIDENCE_ROOT}/detections/`:

```
detections/cars/{yyyy-mm-dd_HH-MM-SS}_{camera}_{track|untracked}_{evidence_id}.jpg
detections/trucks/...
detections/buses/...
detections/detections.csv
```

The database keeps the canonical singular class, so `lorry` still stores as
`truck`; the plural folder is a display/navigation choice only. There is no
date/camera/track nesting — the filename carries that context so each class
folder stays flat and sortable.

`ingrav-storage export` writes the single combined `detections.csv` into the
same folder. It contains detection details, model provenance, evidence
path/status/existence and the record link, so an operator does not need several
CSVs to inspect a run. The previous `evidence_index.csv`, `model_runs.csv` and
`inbound_events.csv` remain available as audit exports through
`ingrav-storage export --full`; they are not generated by the live loop.

`STORAGE_DETECTIONS_POLICY` defaults to `all` so accepted live detections are
saved even before zone events can link them to an inbound record.
`events_only` remains available for deployments that only want record-linked
evidence.

On 2026-12-13 the operator explicitly requested removal of the legacy
`data/events/_unassigned/` (41 files) and `data/detectedstuff/` (4,471
files) and of the reset archive under `data/archive/`. They were deleted;
records, record-owned evidence, ROI/camera settings, samples and the model
registry were preserved.

## D-041 — Detection rebaseline keeps one canonical checkpoint and blocks accuracy claims

**Status:** accepted (2026-12-13)

`vehicle_yolo26n` is the only canonical detection checkpoint at
`models/weights/vehicle_yolo26n.pt`, pinned by SHA-256
`9b09cc8b…ad4fef`. The registry remains the single selection source and the
entry stays `candidate` until a labelled test-split report exists. Inference
now uses the registry's real `conf`, NMS `iou`, `max_det`, image size and
device, and rejects a non-`detect` task at load. The checkpoint's real class
names (`car=2, motorcycle=3, bus=5, truck=7`) are resolved at load; no
bus↔truck heuristic or invented COCO assumption is allowed.

Old unlinked detection output was cleared once through the explicit
`reset-detections --apply --confirm DETECTION_RESET` path, after a timestamped
archive and a verified SQLite backup. Records, record-owned evidence, ANPR
crop evidence, ROI/camera settings, samples, weights, registry and logs were
preserved. The clean layout remains the D-040 plural-class folders plus one
`detections.csv`.

Accuracy work is gated on `datasets/vehicle_detection_v1/`: grouped splits,
human labels, duplicate/leakage validation, the exact INGRAV pipeline
evaluation and native Ultralytics validation. Until that exists, every report
says `NOT EVALUATED`; synthetic clips are plumbing fixtures only.

ANPR stays disabled by default and unmeasured. Its provisional legibility gate
was lowered from 80×18 to 64×16 px after a 77×22 px owner crop read
`WI445FP` at `0.9989`. Because the format classifier is India-specific, a
clearly read unknown-format plate is retained as `provisional` with the
observed text rather than being discarded as unreadable. The read-only
`anpr-core plates` command lists the registry with filters.

## D-042 — Local tracking is INGRAV's own Kalman/IoU tracker

**Status:** accepted (2026-12-14)

The per-camera tracker is INGRAV's own two-stage Kalman/IoU implementation
(`kind: kalman_iou`), configured by `config/tracker_v01.yaml`. It is
ByteTrack-inspired — high-confidence association first, low-confidence recovery
second — but it is not Ultralytics ByteTrack, does not wrap AGPL tracker code
and keeps its state inside `capabilities/tracking`.

`track_buffer_frames` is counted in **sampled updates**, not camera frames. At
the shipped 5 fps sampling, 15 updates ≈ 3 s and matches
`events.lost_timeout_s: 3`. If `sample_fps` changes, recompute it as
`lost_timeout_s * sample_fps`. `kind: iou` remains as a legacy stopgap, but the
shipped config and `DetectorConfig` default use `kalman_iou`.

The values (`iou_threshold`, `high_conf`, `process_noise`, …) are provisional
starting points. They are not accuracy claims and may only be tuned against
labelled site footage; the model and tracker stay `candidate` until then.
`--check-config` validates every enabled camera's tracker file and exits `2`
with the camera id on failure.

## D-043 — One visit, one transaction across four cameras

**Status:** accepted (2026-12-14); orchestration wired, review-only by default

The shipped `config/cameras.yaml` declares the site topology:

| Camera | Role | Expected order |
|---|---|---|
| `C01` | Gate Front / `gate_entry` | 1 |
| `C03` | Side View / `side_view` | 2 |
| `C07` | Rear View / `rear_view` | 3 |
| `C09` | Weighbridge / `weighbridge` | 4 |

`camera_network.transitions` records `C01 → C03 → C07 → C09` with a 15–60 s
travel window per edge; these are placeholders until measured on site.
`overlap_groups` lists the adjacent pairs whose views overlap.
`multicamera.association_mode` defaults to `review_only`: candidates may be
suggested for operator review, never auto-merged. `auto_strict` is reserved for
a deployment where every hard gate has been validated.

Business rule: the first gate-entry event creates exactly one `INV-` record for
the visit; later cameras **update** that record. A camera must never create a
second transaction for the same visit. A gate tracklet whose class is not
`truck` creates no inbound transaction: a car or bus is still tracked and
stored as a detection, but no bus→truck guess is made.

The association rules live in `capabilities/tracking/association.py`, closed
camera-local tracklets persist append-only (D-045), and
`usecases/inbound_goods/multicamera.py` wires them to visits (D-046). The
service returns suggestions and refuses an auto-link when the plate is weak or
edited, when classes differ, when the travel window is missed, when views
overlap simultaneously, or when two candidates are nearly tied.
`plate_match_min_conf`, `ambiguity_margin` and `max_candidates` are
configuration (`multicamera:`), and their defaults are provisional. Under the
default `review_only` mode the engine persists candidates and links nothing
until an operator accepts one; `auto_strict` is required for any automatic
link, and only an exact confident plate match with one clear best candidate
qualifies.

Environment prefixes stay `CAM_01_*`, `CAM_03_*`, `CAM_07_*`, `CAM_09_*` for
backward compatibility with existing `.env` files.

## D-044 — Accuracy tooling is opt-in and never self-certifying

**Status:** accepted (2026-12-14)

Three tools were added without weakening the accuracy gate:

1. **OCR cascade.** `anpr.ocr.fallback` is `null` by default. When set, a second
   engine runs only if the primary text is empty, raises, or scores below
   `fallback_below`; its result is accepted only when non-empty, above
   `fallback_min_conf` and not weaker than the primary. The two texts are never
   merged or voted. A missing fallback runtime logs a warning and leaves the
   primary working. Thresholds are provisional.
2. **OpenVINO export.** `ingrav-detection export` writes an OpenVINO IR
   directory with an `export.json` carrying the source SHA-256, runtime version
   and `accuracy: NOT EVALUATED`. It stages a copy, so the canonical checkpoint
   is never rewritten, and refuses to overwrite an existing directory. Export
   is a build step, not a speed or accuracy result; the exported artefact must
   be evaluated separately.
3. **Frozen test split.** `ingrav-detection freeze-test` writes a SHA-256
   manifest for the held-out test split after rejecting ungrouped filenames,
   cross-split group leakage and an empty split. `verify-test` fails when any
   image, label, `dataset.yaml` or the manifest digest changed. Freeze before
   tuning; evaluate the frozen manifest once.

None of these changes makes `models/registry.yaml` leave `candidate`, and no
report may state a metric until the owner-labelled dataset exists.

## D-045 — Tracklets persist append-only; retention is explicit

**Status:** accepted (2026-12-14); wired to the live engine

Closed camera-local tracks are persisted in the additive `tracklets` table
(core migration 3) through `TrackletRepository`, with a capability-level
`TrackletJournal` mapping `VehicleTracklet` values to rows and back. The design
keeps the honesty rules enforceable:

- a row stores only observed values; an empty plate read becomes `NULL`, never
  an empty string, and no class is inferred from another class;
- `append` is idempotent per `tracklet_id` and keeps the first stored values, so
  a retry cannot rewrite evidence;
- `recent()` is bounded, and `prune_keep_latest()` is an explicit operator
  action — there is no background purge of the database;
- the table deliberately has no global visit id or record link; a visit link
  lives in the separate `visit_tracklets` table (D-046) so a tracklet row
  stays an immutable observation;
- persistence does not imply association: the live recorder persists closed
  tracklets and forwards them to the coordinator, but `association_mode`
  remains `review_only` by default.

SQLite writes from the live path stay on the storage worker, never the
inference thread (Module 03 rule); the recorder enqueues closed tracklets and
the coordinator runs in that worker.

## D-046 — Visits are one record with linked camera-local tracklets

**Status:** accepted (2026-12-14)

Core migration 4 adds three additive tables:

- `vehicle_visits` — one row per visit-scoped identity: the `record_id`, the
  gate-entry tracklet, the gate camera and entry time. `record_id` and
  `entry_tracklet_id` are unique, so a replay cannot open a second visit.
- `visit_tracklets` — one camera-local tracklet linked to one visit, with
  `link_status` `entry`, `auto` or `accepted`. A tracklet can belong to one
  visit only; a different existing link is refused.
- `association_candidates` — append-only suggestions with score, travel time,
  reasons, ambiguity and decision columns. The pair
  `(new_tracklet_id, prior_tracklet_id)` is unique, so replaying a tracklet
  after a retry cannot duplicate a suggestion.

`MultiCameraCoordinator` processes closed tracklets on the storage worker.
Gate tracklets create the `INV-` record and visit exactly once; later cameras
only produce candidates, and a link happens only through an explicit
`accept_candidate` or a validated `auto_strict` outcome. `set_camera` updates
the existing record's camera slot without inventing evidence: evidence id and
status stay `pending` until a real image is attached, and the checklist stays
honest. A candidate whose prior tracklet has no visit stays pending rather than
creating a transaction.

The association score is a ranking heuristic, not a probability or an accuracy
metric. Visits stay `open` in this change: no automatic timeout closes a visit,
and there is no global vehicle identity across separate visits; a later
plate-confirmed re-identification is a separate concern.

## D-047 — Drive is the permanent image archive; local deletion follows verification

**Status:** accepted (2026-12-14); implemented, live Drive authorization pending

The owner wants accepted detection images archived permanently in the Drive of
`datastorage846@gmail.com`, grouped by class, while SQLite remains the metadata
source of truth. The local detection folders are therefore staging only.

- **Transport and scope.** Google Drive API v3 through the official client
  libraries, desktop OAuth with PKCE and the narrow
  `https://www.googleapis.com/auth/drive.file` scope. The OAuth client JSON and
  token are files outside Git; no credential is copied from Vibe Alchemist.
- **Layout.** `INGRAV_ARCHIVE/detections/{plural-class}/`,
  `INGRAV_ARCHIVE/records/{INV-...}/` and `INGRAV_ARCHIVE/exports/`. The class
  folders mirror the local `cars`/`trucks`/`buses`/`unknown` grouping; custom
  safe classes keep their own folder. The canonical singular class remains in
  `evidence_files.class_name`.
- **Durable state.** Core migration 5 adds `archive_outbox` with states
  `pending`, `uploading`, `retry`, `verified`, `local_deleted` and `failed`.
  `evidence_files.status` keeps its staged-write meaning; the archive lifecycle
  is separate. Claims use a lease, expired leases return to `retry`, and only
  exhausted retries become `failed`.
- **No delete before proof.** The uploader re-hashes the local file, reserves a
  Drive file id before uploading, attaches the stable `EV-` id and SHA-256 in
  `appProperties`, then verifies remote id, parent, filename, size, MD5 and the
  recorded SHA-256. Only a fully verified copy marks `verified`; the local file
  is deleted next and the row becomes `local_deleted`. A transient or permanent
  failure leaves the local file in place.
- **Duplicate safety.** A retry searches the reserved file id and then the
  evidence property, adopting an uncertain earlier upload rather than creating
  a second copy. A pre-generated file id lets Drive reject a duplicate create.
- **Isolation.** The bounded `DriveArchiveWorker` is independent of inference,
  camera readers and the detection storage worker. Authentication/root failures
  pause the queue without consuming attempts; every cycle is fail-soft.
- **Operator control.** `ingrav-drive auth|init|status|drain|retry|enqueue`
  owns setup and recovery. `STORAGE_DRIVE_DELETE_LOCAL=false` keeps a local
  mirror after verification. `ingrav-drive init` writes a tiny test image per
  class and trashes it; normal archival never deletes a remote file.
- **Validation.** Behaviour is covered with an in-memory Drive gateway and real
  temp SQLite/JPEG files. Live Google authorization, quota and owner-footage
  throughput are not yet measured, so no archive performance or retention
  claim is made.

This deliberately improves on Vibe Alchemist's flow, which uploads to one
folder and deletes the local file immediately after the upload call, and whose
public repository tracked credential files. INGRAV verifies first, retries
durably, keeps class folders and never commits secrets.
