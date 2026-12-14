# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added — permanent Google Drive archive (2026-12-14)
- One-time `setup.sh` installer: installs the `drive` extra, runs desktop
  OAuth, creates/verifies the `INGRAV_ARCHIVE` folder tree with a per-class
  write test, and writes `STORAGE_DRIVE_*` to `.env`. It is idempotent, backs
  up `.env`, and supports `--client`, `--reauth`, `--reinit`, `--no-browser`,
  `--skip-write-test` and `--no-install`.
- `ingrav-drive` now loads `.env` like the main entrypoint, so the configured
  account, root folder, credentials and token are used by `auth`, `init`,
  `status`, `drain`, `retry` and `enqueue` without manual exports.
- Optional permanent image archive: accepted detection crops are queued in a
  new SQLite `archive_outbox` (core migration 5), uploaded to Google Drive by a
  bounded background worker, verified against remote id, parent folder,
  filename, size, MD5 and the recorded SHA-256, and only then removed from the
  local staging folder.
- Drive layout mirrors local class grouping:
  `INGRAV_ARCHIVE/detections/{plural-class}/`, `records/{INV-...}/` and
  `exports/`. The folder set follows the configured detector classes
  (`DETECTION_CLASSES` or each enabled camera's `detector.classes`): `car` →
  `cars`, `truck` → `trucks`, custom classes keep their safe name. `init`
  creates one folder per configured class and its write test covers each; the
  uploader also creates a missing class folder on demand. The stable global
  `EV-` id, camera-local track id, class, camera and checksums stay in SQLite
  and in Drive `appProperties`; no cross-camera identity is implied.
- Durable outbox states `pending`, `uploading`, `retry`, `verified`,
  `local_deleted` and `failed`, with leases, stale-lease recovery, exponential
  retry backoff, attempt exhaustion and explicit operator retry. Authentication
  or root-folder failures pause the queue without consuming attempts.
- Pre-generated Drive file ids plus an evidence-id search make an uncertain
  upload idempotent: a retry adopts the existing remote file instead of
  creating a duplicate. A local file is never deleted before verification.
- Google Drive adapter with lazy optional imports, desktop OAuth/PKCE and the
  narrow `drive.file` scope. Credentials and tokens are files outside Git; the
  `drive` extra installs the official client libraries.
- `ingrav-drive` CLI: `auth`, `init` (create `INGRAV_ARCHIVE`, class folders and
  optionally self-test writes per class), `status`, `drain`, `retry` and
  `enqueue` for stored evidence that predates the archive.
- Engine wiring: an isolated `DriveArchiveWorker` starts only when
  `STORAGE_DRIVE_ENABLED=true`; `GET /api/health` reports archive readiness,
  preflight errors, counters and outbox state counts without credentials or
  paths.
- `detections.csv` / `evidence_index.csv` now carry archive state, Drive file
  id and verified/local-deleted timestamps; `ingrav-storage health` reports
  archive counts and treats a verified, deliberately deleted local file as
  archived rather than missing.
- Tests for migration/outbox behaviour, layout mapping, configured class
  folder discovery, checksum and remote verification, upload/retry/permanent-
  failure paths, duplicate adoption, local-deletion safety, auth pause, worker
  lifecycle, configuration, CSV/health integration and the Drive CLI.

### Added — multi-camera tracking and accuracy tooling (2026-12-14)
- Four-camera shipped config: `C01` Gate Front (`gate_entry`), `C03` Side View
  (`side_view`), `C07` Rear View (`rear_view`) and `C09` Weighbridge
  (`weighbridge`), with roles, zones, a directed `C01 → C03 → C07 → C09`
  topology, overlap groups and `multicamera.association_mode: review_only`.
  Travel windows are 15–60 s placeholders.
- Live capture-timestamp monitor (`capabilities/tracking/health.py`): counts
  backwards and implausibly future capture timestamps per camera and exposes
  `synchronised: UNKNOWN` in recorder health. It never rewrites a timestamp or
  claims camera clock sync.
- `config/tracker_v01.yaml` and INGRAV's own two-stage Kalman/IoU tracker
  (`kind: kalman_iou`): high-confidence association first, low-confidence
  recovery second, finite-difference velocity seeding on the second measurement
  and a motion prediction clock. `kind: iou` remains as the legacy stopgap.
- Per-camera `role`, `enabled` and `zone` settings; `--check-config` validates
  every enabled camera's tracker file and names the camera on failure.
  Disabled cameras start no reader, worker, model run or ANPR thread.
- Confidence-gated ANPR OCR cascade: optional `anpr.ocr.fallback`, with
  `fallback_below` and `fallback_min_conf`. Off by default; the two engines'
  texts are never merged and a missing fallback never stops the primary.
- `detection_cli export` writes an OpenVINO FP16 (default) or FP32 IR directory
  with `export.json` provenance (source SHA-256, runtime version, `imgsz`,
  precision) and `accuracy: NOT EVALUATED`; it stages a copy, never rewrites the
  checkpoint and refuses to overwrite an existing directory.
- `detection_cli freeze-test` / `verify-test`: a SHA-256 manifest for the
  held-out test split, refusing an empty split, ungrouped filenames and
  train/val group leakage; verification detects changed images, labels,
  `dataset.yaml` and manifest tampering.
- Tests for tracker configuration/association/recovery/expiry/reset, OCR
  cascade selection and failure paths, export safety/provenance and split
  freezing.
- Pure cross-camera association service (`capabilities/tracking/association.py`)
  and typed camera-topology config (`camera_network`, `overlap_groups`,
  `multicamera` with `plate_match_min_conf`, `ambiguity_margin`,
  `max_candidates`). It ranks tracklets from different cameras, defaults to
  `review_only`, rejects class/plate conflicts and travel-window violations,
  and never auto-links a weak, edited, simultaneous-overlap or near-tied
  candidate. The live engine now forwards closed tracklets to it.
- Bounded in-memory `TrackletBuilder` (`capabilities/tracking/tracklets.py`)
  that segments camera-local tracks into closed tracklets with first/last
  timestamps and one strongest-confidence class, closes stale tracks, caps open
  and historical state, and gives a reset track a fresh id.
- Append-only tracklet persistence: core migration 3 adds the `tracklets`
  table, `TrackletRepository` writes idempotently per `tracklet_id` and reads
  bounded history, and `TrackletJournal` maps closed `VehicleTracklet` values
  to rows and back. Retention is an explicit `prune_keep_latest()` call.
- One-visit transaction orchestration: core migration 4 adds `vehicle_visits`,
  `visit_tracklets` and `association_candidates`; `MultiCameraCoordinator`
  creates exactly one `INV-` record from a gate-entry truck tracklet, stores
  later-camera suggestions as pending candidates, links only on an explicit
  accept or a validated `auto_strict` outcome, and updates the existing record's
  camera slot without inventing evidence. Non-truck gate observations create no
  transaction.
- `gate_entry` configuration roles are normalised to the inbound document's
  historical `gate_front` key at the use-case boundary; a duplicate role after
  normalisation is refused.
- Tests for capture-clock anomalies, visit/candidate persistence, coordinator
  review/accept/auto-strict paths, and engine flush-to-visit wiring.
- Administrative visit timeout closure: `multicamera.visit_close_after_s`
  (default `0` = disabled; shipped `21600`) closes open visits idle for that
  period from a bounded engine thread. Closure uses the checklist-derived
  status, keeps the exit time unknown and never merges identities. The
  coordinator serialises closure with gate-entry creation and candidate linking
  so a just-touched visit is not closed from a stale snapshot.

### Fixed — production validation (2026-12-14)
- Google Drive uploads failed because the adapter called the removed
  `google.oauth2.credentials.Credentials.authorize`; it now builds
  `google_auth_httplib2.AuthorizedHttp` from the credentials and HTTP client.
  Validated against the live API: 97 evidence images uploaded and verified,
  with bus, car and truck rows stored under their matching Drive class folders;
  remote id, parent, name, size, MD5 and SHA-256 checked, and all local files
  retained with deletion disabled. A transient `ServerNotFoundError` left 30
  rows in backoff; a later drain verified them without creating duplicates.
- `ingrav-drive --db` was parsed but ignored; the override is now applied
  before the store opens, so `status`, `drain`, `retry`, `enqueue` and the
  worker operate on the requested database.
- Local archive deletion is now opt-in. `DriveArchiveConfig.delete_local`
  defaults to `false`; `STORAGE_DRIVE_DELETE_LOCAL=true` is required to remove
  staging files after remote verification. Tests that exercise deletion set it
  explicitly.
- Public CI: removed stale `type: ignore[attr-defined]` comments, added
  optional-import mypy overrides for the `drive` extra, and corrected the
  weights-version test to assert the real presence flag.

### Changed — multi-camera tracking and accuracy tooling (2026-12-14)
- Storage docs, `docs/CONFIG.md`, `docs/modules/MODULE_03.md`,
  `docs/DECISIONS.md` (D-047) and `.env.example` document the optional
  `STORAGE_DRIVE_*` archive settings and the `drive` extra. Live Drive
  authorization and upload/verification are validated; owner-footage archive
  throughput remains unmeasured.
- `config/bytetrack_v01.yaml` never existed; `config/tracker_v01.yaml` is the
  single per-camera tracker config, and `DetectorConfig` now defaults to it.
- Tracker buffers are documented in sampled updates (15 ≈ 3 s at 5 fps), not
  camera frames; all tracker thresholds remain provisional.
- `CAM_01_*`, `CAM_03_*`, `CAM_07_*` and `CAM_09_*` environment prefixes remain
  supported for backward compatibility.
- Tests now restore the process environment after each test so a developer
  `.env` loaded by CLI entrypoints cannot change later config assertions; the
  interval-capture test no longer waits for the worker between same-interval
  samples.
- Documentation: `docs/CONFIG.md`, `docs/DECISIONS.md` (D-042–D-046),
  `docs/modules/MODULE_03.md`, `docs/architecture/INGRAV_PLATFORM_ARCHITECTURE.md`,
  `AGENTS.md`, `docs/ARCHITECTURE_V0.1.md`, `README.md` and this changelog.

### Added — detection rebaseline (2026-12-13)
- One canonical YOLO checkpoint at `models/weights/vehicle_yolo26n.pt`
  (SHA-256 `9b09cc8b…ad4fef`), registry/manifest paths, task, checksum,
  thresholds and `max_det` reconciled. The entry remains `candidate`.
- `detection_cli classes` reports the checkpoint's real names and resolved
  class ids; `check` reports weight presence, SHA-256, expected match, task,
  selection status, confidence, NMS IoU, `max_det` and device.
- `datasets/vehicle_detection_v1/` skeleton with grouped `train/val/test`
  images and labels, `dataset.yaml`, `dataset_manifest.json` and annotation
  guidelines; the skeleton files are tracked, while real footage stays
  git-ignored. It is empty and its accuracy is `NOT EVALUATED`.
- `tools/validate_dataset.py` and `detection_cli dataset-check` validate
  decoded images, labels, normalised boxes, class ids, orphans, exact/near
  duplicates and recording/session/visit split leakage without writing.
- `detection_cli evaluate` runs the exact INGRAV crop→infer→map pipeline on a
  labelled split and writes per-class precision/recall/F1/mIoU, false
  positives/negatives, wrong-class matches, scenario metrics and a separate
  truck-versus-bus confusion table.
- `detection_cli native-validate` runs Ultralytics `YOLO.val` and refuses a
  checkpoint whose classes do not match `dataset.yaml`.
- `ingrav-storage reset-detections` provides a dry-run default plus
  `--apply --confirm DETECTION_RESET`: timestamped archive, online SQLite
  backup with integrity/row-count verification, transaction, file
  copy/verification, storage-health check and `manifest.json`. Only unlinked
  detection rows and `detection` evidence are eligible; records, record-owned
  evidence, ANPR crops, ROI/camera settings, samples and weights are preserved.
- Shared `storage_health()` behind `ingrav-storage health`.
- `anpr-core plates` lists the plate registry with status, camera, text,
  time, limit and cursor filters in table/JSON/CSV form, read-only.
- Tests for dataset validation/evaluation, native validation packaging,
  registry task/IoU/`max_det` wiring, YOLO NMS arguments and the safe reset.

### Changed — detection rebaseline (2026-12-13)
- YOLO inference now passes the registry's real `conf`, NMS `iou`, `imgsz`,
  device, class ids and `max_det` into `model.predict()`; non-`detect` tasks
  are rejected at load. Unknown model names remain `unknown`; the original
  class name is stored separately.
- The ANPR provisional legibility gate is 64×16 px after the 77×22 px owner
  crop read `WI445FP` at `0.9989`; it remains a KPI to recalibrate, not an
  accuracy claim. Unknown-format text (for example a foreign plate) is kept
  as `provisional` instead of being discarded as unreadable; only empty OCR is
  unreadable.
- The old unlinked detection output was cleared once with the safe reset and
  archived under `data/archive/detection_reset_20261213T113405Z/`; storage
  health is `ok: true`. On 2026-12-13 the operator explicitly requested
  removal of the reset archive, `data/events/_unassigned/` (41 files) and
  `data/detectedstuff/` (4,471 files); they were deleted.
- Documentation: new detection rebaseline audit, dataset/evaluation commands,
  ANPR listing and quality notes, D-041 decision.

### Added — live detection storage (2026-12-12)
- Live accepted detections now persist through Module 03 instead of the
  legacy `data/detectedstuff/` writer: detection rows, model-run provenance
  and images in one clean folder,
  `data/events/detections/{plural-class}/{yyyy-mm-dd_HH-MM-SS}_{camera}_{track|untracked}_{evidence_id}.jpg`.
- Detection evidence is flat inside plural class folders (`cars`, `trucks`,
  `buses`); the database keeps the canonical singular class (`lorry` →
  `truck`, `motorbike` → `motorcycle`). Safe unknown labels keep their own
  folder, missing/unsafe labels become `unknown`, and a detection without a
  tracker id is labelled `untracked`. The model's original label stays in
  `detections.original_class_name`.
- Core schema migration 2 adds `detections.track_id/original_class_name/
  model_id/model_version/backend/evidence_id/evidence_path/evidence_status`
  and `evidence_files.detection_id/class_name` in place; existing rows and
  databases remain readable.
- `DetectionRecorder` runs a bounded queue and one storage worker, so the
  inference thread never encodes images or touches SQLite. Queue drops,
  stored/failed/skipped images and the last error are reported in health.
- Capture modes `first` (default), `best`, `interval` and `all`, plus
  `STORAGE_MAX_IMAGES_PER_TRACK` and `STORAGE_SAVE_DETECTION_CROPS`.
  Detection policy `all` (default) persists every detection, `events_only`
  only record-linked detections and `off` persists nothing.
- One combined `data/events/detections/detections.csv` carries every detection
  with class, confidence, box, track, model provenance, evidence
  path/status/existence and record link. `ingrav-storage export` regenerates
  it atomically; `--full` adds the optional `evidence_index.csv`,
  `model_runs.csv` and `inbound_events.csv` audit exports. `ingrav-storage
  health` reports row counts and stored rows with missing files.
- `STORAGE_DETECTION_IMAGE_MODE`, `STORAGE_DETECTION_LAYOUT`,
  `STORAGE_SAVE_DETECTION_CROPS`, `STORAGE_SAVE_ANNOTATED_FRAMES`,
  `STORAGE_CAPTURE_INTERVAL_S`, `STORAGE_MAX_IMAGES_PER_TRACK`,
  `STORAGE_CSV_AUTO_EXPORT` and `STORAGE_EXPORT_ON_SHUTDOWN` are validated
  centrally and documented in `.env.example` and `docs/CONFIG.md`.
- The evidence writer enforces `STORAGE_MIN_FREE_GB` and supports PNG as well
  as JPEG through one lazy codec adapter.
- Tests for flat plural class paths, canonicalisation, crop clamping, every
  capture mode, failed writes, schema v1 → v2 upgrade, CSV
  idempotency/quoting/formula guarding/missing files, the storage CLI and a
  synthetic-video + fake-backend engine run producing `cars`/`trucks` folders,
  rows and the combined CSV.
- New `docs/modules/MODULE_03.md` with the storage contract and validation
  instructions; README, architecture, config and repository map updated.

### Changed — live detection storage (2026-12-12)
- Detection output is simpler to inspect: one `data/events/detections/` folder
  with flat `cars/`, `trucks/`, `buses/` class folders and one combined
  `detections.csv`. The previous date/camera/track tree and the automatic
  three extra CSVs were removed from the live path; `ingrav-storage export
  --full` still produces the audit CSVs.
- `STORAGE_DETECTIONS_POLICY` now defaults to `all`, so accepted detections are
  stored even before zone events can link them to an inbound record.
- `STORAGE_DETECTIONS_POLICY=off` now writes no detection images as well as no
  rows; `events_only` no longer stores unlinked unassigned crops.
- The live engine no longer constructs or calls the legacy `EvidenceStore`;
  the class remains only as a deprecated compatibility API with no call sites.
- `ingrav-inbound export` now writes `detections.csv` and `evidence_index.csv`
  with the canonical storage schema instead of a second, reduced format, so
  the inbound and storage CLIs cannot overwrite each other with conflicting
  columns. Record evidence moved to
  `data/events/records/{record_id}/{role}/` for new writes; stored relative
  paths in existing databases remain readable and are never moved.

### Added — platform 0.2.0 (2026-12-10)
- One `ingrav` namespace with `contracts`, `runtime`, `foundation`,
  `capabilities`, `usecases` and `apps` layers; layer/sibling/heavy-import
  boundaries enforced by `tests/architecture/`.
- Pure contracts for `VerificationStatus`, records, log entries, evidence files
  and frame packets.
- Module 03 storage foundation: namespaced migrations, one locked SQLite
  connection, records with optimistic versions, hash-chained snapshots,
  deduplicated append-only log, ID counters, staged evidence writes with
  `pending → stored/failed`, manifest, sweep/orphan reporting, detections,
  model runs and atomic CSV/JSONL exporters.
- `STORAGE_*` configuration (`backend`, database/evidence/export paths, image
  format/quality, detections policy, minimum free space) loaded from `.env`.
- `models/registry.yaml` with registry-driven model selection, legacy weights
  path fallback and explicit `DETECTION_*` overrides.
- `image_dir` and in-process `push` video sources.
- Inbound-goods use case: `INV-{year}-{seq:05d}` records, honest `PENDING`
  defaults, explicit verification, weight/cover/evidence/checklist updates,
  close + manifest, `inbound_events.csv`, `evidence_index.csv`,
  `detections.csv` and text receipts.
- `ingrav-inbound` operator CLI (create/show/plate/weight/cover/verify/
  evidence/checklist/close/export/sweep/health).
- Console scripts `ingrav`, `ingrav-detection`, `ingrav-anpr` and
  `ingrav-inbound`; distribution renamed to `ingrav` 0.2.0.
- Tests for storage records/evidence/detections, storage config, model
  registry, video source adapters, inbound goods and the inbound CLI.
- Evidence paths can carry a class folder: `PathManager.build`/
  `build_unassigned` and `EvidenceWriter.capture` accept an optional
  `class_name`, and detection-derived crops pass the detection class, so
  each class's images live in their own folder before the file name.

### Changed
- The database filename remains `data/industrial_vision.db` and is defined once
  in `foundation/storage/database.py`.
- ANPR, ROI/monitor configuration and logging moved to `ingrav.runtime` /
  `ingrav.capabilities`; imports inside the tree use the new paths.
- `.env.example` documents the Module 01/02/03 contract.
- `url` sources (HTTP MJPEG, RTMP, UDP/SRT) are treated as live, so an
  interrupted stream triggers reconnect instead of being read as end-of-file;
  README documents the Android IP Webcam `/video` endpoint.

### Deprecated
- `industrial_vision`, `detection_core`, `anpr_core` and `ingrav_contracts`
  are compatibility shims for one release and emit `DeprecationWarning`.
- `industrial-vision` and `detection-core` console scripts remain as aliases.

### Restructuring — target module layout (2026-12-10)
- Detection now follows the target layout:
  `preprocess/` (`region`, `resize`), `postprocess/` (`classmap`, `filters`,
  `coords`), `backends/yolo/` + `backends/mirage/` (package `backend`
  modules), `evaluation/metrics.py`, `evaluation/benchmark.py`,
  `evaluation/report.py`, plus `registry.py` (model registry re-export),
  `loader.py` (build a backend from a `ModelEntry`), `gate.py` (frame
  sampling/motion gate) and `service.py` (one shared bounded-queue
  detection service).
- Storage now follows the target layout:
  `database/` (SQLite helpers, schema, migrations, repositories),
  `evidence/` (path manager, writer, manifest, checksum, sweeper),
  `exporters/` (CSV, JSONL, JSON), plus `manager.py`, `ports.py`, `ids.py`,
  `audit.py`, `retention.py` and `backup.py`.
- Apps moved under `ingrav.apps.cli/` (`main`, `detection_cli`,
  `inbound_cli`, `live`, `video_samples`); web stays in `ingrav.apps.web/`.
- The inbound-goods use case re-homings: `transaction/` (`reducer`,
  `checklist`, `lifecycle`, `correlation`, `service`), `rules/`,
  `integration/` (PO, weighbridge ports), `templates/` (columns, receipt)
  and `pipeline.py` (record type, camera roles, ID format). The old
  `model.py` / `service.py` paths remain as shims.
- `capabilities/cargo_inspection/` is an inert package so the capability
  layer has its target home.
- `.importlinter` gained the `cargo_inspection` capability sibling;
  CI path filters now use `src/ingrav/**` and an import-linter job was added.

### Added — earlier V0.1 work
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
- S2 ROI editor: canvas with draw/move/8-handle resize, normalised coordinate
  mapping, clamping, numeric inputs, padding slider, thresholds, Save/Reset/Arm
  buttons, ResizeObserver redraw, and `/api/cameras/{cam}/roi` hot-apply.
- Server overlay hidden while editing (`?overlay=0` on MJPEG); padded-crop outline
  visible after save.
- Versioned SQLite persistence in `data/industrial_vision.db`: every save appends
  a new version and marks exactly one row active per camera.
- API: `GET/PUT /api/cameras/{cam}/roi`, `POST /roi/reset`, `POST /arm`,
  `/disarm` with fail-soft 503 when DB unavailable.
- Tests T-18 (restart persistence), T-19 (50 concurrent PUTs, no deadlock).
- 19 S2 ROI-store and API tests, 21 web integration tests (overlay + editor assets).
- Browser verification at 1440×900, 1024×768, 800×620; canvas alignment and
  editor controls pass all three sizes.
- Module 01 universal detection core (`src/detection_core/`): standalone
  video → ROI crop → detection pipeline with no web, SQLite, tracker, event or
  plate dependencies.
- `DetectionBackend` contract (`load`/`detect`/`unload`) with YOLO26n and Cactus
  Mirage implementations, plus a deterministic `FakeBackend` for tests.
- Crop-local → full-frame box mapping; Mirage 0–1000 boxes converted to crop
  pixels before the shared mapping step; dynamic YOLO `imgsz` from crop side.
- `video/` sources for RTSP, webcam and files with credential masking;
  `roi/` JSON/YAML config, padded cropper and optional OpenCV ROI editor.
- Benchmark harness replaying identical decoded frames and crops through every
  backend: cold start, first inference, p50/p95, FPS, RSS, peak RSS, CPU cores,
  optional precision/recall/F1/mIoU, per-scenario class counts, JSON and
  Markdown reports, annotated frames.
- CLI: `check`, `preview`, `benchmark` (images or sampled clip) and `edit-roi`.
- Unit/component tests for types, ROI mapping, pipeline, video sources,
  benchmark accuracy, runner fail-soft, CLI and optional real backends
  (`slow`); 100 Module 01 tests.
- Optional extras `mirage` (`cactus-compute==4.2.6`) and `detection-core`
  (both backends); console script `detection-core`.
- `docs/MODULE_01.md` design/usage guide and `docs/BENCHMARKS.md` measured
  comparison.
- Module 01 environment-driven configuration: `DETECTION_SOURCE`, `DETECTION_BACKEND`,
  `DETECTION_MODEL`, `DETECTION_CLASSES`, `DETECTION_CONF`, `DETECTION_IMGSZ`,
  `DETECTION_DEVICE` and camera source variables `CAM_01_SOURCE_TYPE`,
  `CAM_01_SOURCE_URL`, `CAM_01_RTSP_TRANSPORT` resolve CLI defaults; CLI flags
  take precedence; any feed type supported (RTSP / IP camera, video file for
  simulation, webcam).
- `docs/BENCHMARKS.md` created with the measured Module 01 numbers (synthetic
  clip and licensed stills benchmark runs).
- Minimal `.env` loader used by both entrypoints; `.env` is read from the
  working directory, shell exports win, and missing files are not an error.
- `${NAME:-default}` YAML substitution, so the committed `cameras.yaml` works
  without a `.env` while still allowing any `rtsp`, `file` or `webcam` source.
- `CAM_01_SOURCE_TYPE`, `CAM_01_SOURCE_URL` and `CAM_01_RTSP_TRANSPORT` now
  drive `config/cameras.yaml` directly; one `.env` file selects the feed.
- Verified YOLO detection end-to-end on the local webcam and on a recorded
  video through the Module 01 CLI.
- Live evidence capture: detected crops are written through the fail-soft
  `EvidenceStore` to `data/detectedstuff/<camera_id>/<class>_<track>_<seq>.jpg`
  whenever the live worker accepts a tracked detection.
- S3 live web detection path: the engine builds one detection backend per
  camera through the injected backend factory and
  `industrial_vision.detection.live.LiveDetectionWorker` runs it on the padded
  ROI crop through the shared `DetectionPipeline`, sampled at
  `sampling.sample_fps`, publishing an immutable `LiveDetectionState`.
- Live detection reporting and overlay: `/api/health` and `/api/cameras` expose
  backend, status, latency, `imgsz`, crop box, frame sequence and tracked
  detections; the MJPEG preview draws tracked boxes with class and confidence.
- Operator monitoring policy: `GET/PUT /api/cameras/{camera_id}/monitor` plus
  the detection panel controls for monitored classes and minimum confidence,
  applied live to the worker and persisted through the ROI store.
- Small IoU tracker (`industrial_vision/detection/tracker.py`) that keeps stable
  ids across Mirage detections; resets on ROI version change, monitor change or
  disarm.
- Live-path tests: scripted `FakeBackend` through the pipeline, IoU tracker
  identity, monitor filter, preview box drawing and monitor API round-trip.

- Phase 0 foundation: pure shared `src/ingrav_contracts/` package (types,
  geometry, clocks, interfaces); `industrial_vision.core.*` keeps re-export
  shims so existing imports are unchanged.
- `detection_core` now imports only `ingrav_contracts`; the previous application
  dependency is gone.
- Architecture/import-boundary tests (AST) enforce contracts purity, module
  isolation and isolated heavy-runtime imports; contract-conformance tests run
  the fake detection backend through the shared protocol.
- Numbered SQLite migration runner (`schema_migrations`, one transaction per
  step) for new module tables, with rollback tests.
- `models/manifest.yaml` plus `tools/verify_models.py` (hash, required file,
  duplicate-id and evaluation-report checks); weights remain uncommitted.
- GitHub Actions CI with path-filtered quality/test jobs; `.gitignore` audit.
- Module 02 P1.A pure core: text normaliser, Indian formats/state codes/BH
  series/relaxed classification, validity-checked confusable correction,
  quality metrics and gate, weighted consensus with character vote, per-track
  aggregator lifecycle, registry merge/dedupe/manual correction, OCR scheduler
  and `config/anpr.yaml` with strict pydantic validation.
- Module 02 tests A-01…A-09 (112 tests); pure `anpr_core` line/branch coverage
  97 %, strict mypy clean. No real backend accuracy is claimed yet.
- Module 02 P1.B interfaces and frame pipeline: `PlateDetector` / `PlateOcr`
  backends with deterministic fakes and registries, ROI-clamped search-region
  maths, margin crop/deskew/two-line split/resize/CLAHE preprocessing,
  plate↔vehicle association with a bounded 1 s retry buffer, and an
  `AnprPipeline` + stateful `AnprService` that emits live `PlateReading`
  updates.
- Bounded ANPR health counters for quality rejections, backend failures,
  unassociated plates and dropped detections; detector/OCR exceptions are
  caught, counted and degraded without crashing the frame loop. Plate text is
  not logged.
- Module 02 tests A-10…A-14 (52 new, 164 ANPR tests total); `anpr_core`
  line/branch coverage 96 %, strict mypy clean. `anpr.enabled` remains false
  and no real backend accuracy is claimed.
- Module 02 P1.C real detector adapters: `FastAlprPlateDetector` (ONNX
  `yolo-v9-t-384-license-plate-end2end`, lazy `open-image-models` import) and
  `MiragePlateDetector` (Cactus open-vocabulary labels filtered to plate
  synonyms, 0–1000 box mapping). Both convert runtime failures into typed
  `DetectorError`s and record name/version/licence in `info`.
- Opt-in A-10 conformance suite for real backends (`INGRAV_RUN_REAL_BACKENDS=1`),
  with clear skips when a runtime or weights are absent; unit tests stub the
  runtimes so the default suite never downloads weights.
- `plate_det_fast_alpr_v1` and `plate_det_mirage_v1` manifest entries (both
  `candidate`), and `docs/reports/eval_anpr_detectors_2026-12-06.md`
  (plumbing/qualitative only; no accuracy claim).
- `models/manifest.yaml` is now tracked; weights remain ignored. Added the
  `anpr-fast` optional extra.
- Module 02 P1.D real OCR adapters: `FastPlateOcr` (fast-plate-ocr
  `cct-xs-v2-global-model`, lazy import, RGB conversion, mean per-character
  confidence) and `RapidOcrEngine` (recognition-only RapidOCR, line score).
  Both return empty text for degenerate crops and raise typed `OcrError`s on
  runtime failures.
- Opt-in real OCR coverage in the A-10 suite, `anpr-rapid` optional extra, and
  `docs/reports/eval_anpr_ocr_2026-12-06.md` (plumbing/qualitative only; no
  accuracy claim). Both candidates read an owner plate crop; the text is not
  recorded in the report.
- Module 02 P1.E standalone CLI (`src/anpr_core/main.py`): `check`, `read`,
  `detect`, `run`, `benchmark` and `export`, with `--json`, annotated output,
  plate CSV/JSON and explicit failure codes. `run` is documented as a single
  pseudo-track harness until P1.F wires real vehicle tracks.
- Module 02 benchmark package: labels parser (optional box/vehicle/scenario
  columns, negative and unlabelled-text semantics), exact-match, CER, vote
  metrics, detector recall/precision, `too_small`, p50/p95 latency, cold start,
  RSS/peak RSS and CPU cores; JSON + Markdown reports and CLAHE/vertical-band/
  OCR-variant A/B cases.
- Headless ANPR renderer (ROI, search box, plate box, text/status) and
  read-only CSV/JSONL registry export (`PRAGMA query_only`; maps
  `best_plate_crop` to `plate_crop_path`).
- Tests A-15/A-16/A-17 plus renderer/export coverage: benchmark runner with
  fakes, CLI smoke for all six commands, labels/accuracy maths and read-only
  export.
- `docs/modules/MODULE_02.md`, P1.E owner-still benchmark report
  `docs/reports/eval_anpr_fast_alpr_fast_plate_ocr_2026-12-06.md` (no accuracy
  claim; default “undecided — pending footage”) and the Module 02 section in
  `docs/BENCHMARKS.md`.
- Module 02 P1.F application integration: numbered migration 1 creates
  `plate_records`/`plate_audit`; `industrial_vision/anpr/store.py` is a
  single-writer SQLite registry with restart index rebuild, exact-reentry
  merge, near-match flagging (`possible_duplicate_of`), manual correction,
  merge/unmerge, audit rows and CSV/JSONL export.
- Bounded `AnprWorker` per camera, fed by the live detection
  `result_callback`; frames are dropped oldest-first when the queue is full,
  OCR/detector failures are counted, and evidence is written under
  `data/evidence/plates/YYYY-MM-DD/<camera>/`.
- Plate API: `GET /api/plates` (filters + cursor pagination), detail with
  alternatives/audit/evidence URLs, `PATCH` correction, merge/unmerge,
  `GET /api/plates/export.csv|.jsonl`, SSE `/api/stream/plates` and
  `/api/anpr/health`; evidence routes are traversal- and symlink-safe.
- Plates panel in the web UI: live SSE refresh, status/text/camera/date
  filters, thumbnails, top-three correction alternatives, merge/unmerge and
  export; unreadable/provisional rows are visually distinct.
- Retention job purges expired rows and crops at startup and daily; plate text
  is omitted from INFO logs; the health endpoint reports counters only.
- Tests A-18…A-25 (17 integration tests): list/filter/paginate/detail/export,
  correction audit, merge/unmerge, restart persistence, 50-way concurrency,
  backend/storage/OCR failures, idle-queue survival, queue overflow,
  privacy/purge including duplicate/merge references, unreadable shutdown
  passes, traversal rejection and `anpr.enabled: false` unchanged behaviour.
- `docs/modules/MODULE_02.md`, `docs/CONFIG.md`, `docs/INGRAV_PHASES.md`,
  `README.md` and `docs/DECISIONS.md` updated for P1.F.

### Changed
- Module 01 shares only the pure `ingrav_contracts` value objects and geometry
  with the app; the rest of the application is not imported.
- Shipped web port is `8010` (architecture example used `8000`, which is often
  occupied). Override with `--port`; recorded in `docs/DECISIONS.md`.
- Engine now owns an injected `ROIStore` and persists every ROI change in
  WAL-mode SQLite; version 1 defaults from `cameras.yaml` on first start.
- `camera_list()` reports `roi_version` and `roi_imgsz` per camera; engine
  `camera_list` now calls `roi_state()` for latest snapshot.
- UI canvas editor converts canvas ↔ normalised coords from the displayed image
  rectangle, so resizing the window never moves the zone; ResizeObserver redraws.
- MJPEG stream exposes `?overlay=0` query parameter to hide server-drawn ROI
  while the canvas editor is open.
- `VideoSource.__enter__` leaves an already-open source untouched, so
  `open_source(...)` can be used safely in a `with` block.
- Mypy override for optional runtime stubs (`psutil`, `cactus`, `ultralytics`);
  coverage now includes `detection_core`.
- Detection stage moved from S2 to S3: `VisionEngine.STAGE` is `S3`, the health
  payload reports live detector status and the camera list reports detection
  state instead of the S2 placeholder.
- `DetectorConfig` gained a `backend` field (`none` | `mirage` | `yolo` | `fake`);
  the shipped `cameras.yaml` selects `${DETECTION_BACKEND:-mirage}` and defaults
  the monitoring classes to `truck,bus,car` at confidence `0.10`.
- `.env.example` and the local `.env` now select the Mirage backend with a `0.10`
  confidence floor; YOLO remains selectable for comparison.

### Fixed
- Engine ANPR wiring restored after an accidental checkout: `anpr_config`,
  `event_bus` and `plate_store` constructor arguments are accepted again, so
  `./start.sh` no longer fails with `TypeError`.
- The ANPR worker no longer exits after one empty 250 ms queue poll; a slow
  detector can now start feeding plates late without killing the worker
  (regression test A-22 idle-gap case).
- Plate list date filters now select rows whose `first_seen..last_seen` window
  overlaps the requested range (previously the predicates were reversed).
- Near-match readings now persist `possible_duplicate_of` instead of being
  silently left unflagged; reviewer merges keep the target row's plate text.
- Plate reads returning no row no longer trip an internal assertion, so
  unknown ids return 404 instead of 500.
- Queue overflow increments the ANPR `dropped` counter.

### Deprecated
- (none)

### Removed
- (none)

## [v0.1.0] — 2026-11-12
- S2 milestone committed: ROI editor, versioned persistence, API endpoints,
  restart and concurrency tests all green.
