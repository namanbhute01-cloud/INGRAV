# INGRAV — Repository Map and Phase 0 Inspection

**Inspected:** 2026-12-06 · **Commit:** `4e131a5` · **Branch:** `main`
**Scope:** every package under `src/`, the test suite, config, tools and docs.
**Status:** Phase 0 inspection record. Behaviour was not changed to produce this file.

---

## 1. Executive summary

The repository is already a **modular monorepo in practice**: one application
package (`industrial_vision`) and one independent module package
(`detection_core`) under `src/`. The main Phase 0 gap is that the pure contract
layer still lives inside the application (`industrial_vision.core`), so
`detection_core` imports the app package. Extracting `ingrav_contracts` removes
that coupling without changing behaviour.

The live path is further along than the architecture document assumed:

- A backend-independent IoU tracker already exists and is used by the live
  worker; track ids are stable across sampled frames.
- Tracked detections are already written as JPEG crops by a fail-soft
  `EvidenceStore`.
- There is **no** trigger/FSM/event table, event route, ANPR, plate registry or
  formal migration runner yet.

Module 02 (ANPR) is therefore the correct next build.

---

## 2. Package map

### 2.1 `src/ingrav_contracts/` — **missing (Phase 0 target)**

Pure shared value objects, geometry, clock and interfaces. Target imports:
stdlib + NumPy only. The application and every module may import it.

### 2.2 `src/industrial_vision/` — application / orchestrator

| Path | Responsibility | State | Imports (first-party) |
|---|---|---|---|
| `__init__.py` | version | complete | — |
| `__main__.py` | `python -m` shim | complete | `industrial_vision.main` |
| `main.py` | CLI, config load, DB open, Uvicorn, engine wiring | complete | app packages |
| `config.py` | pydantic config, `${ENV}` substitution, validation | complete | `roi.roi_config` |
| `core/types.py` | `NRect`, `PRect`, `OverlapMetrics`, detection/event value objects | complete, pure | — |
| `core/geometry.py` | crop/ROI/overlap/`imgsz` geometry | complete, pure | `core.types` |
| `core/clock.py` | `WallClock`, `VideoClock` | complete, pure | — |
| `core/logging.py`, `core/env.py` | JSON logging, `.env` loader | complete | stdlib |
| `camera/stream.py` | RTSP/file/webcam source, reconnect, masked URLs | complete | `config`, `roi` |
| `camera/frame_reader.py` | grab/retrieve loop, latest-frame slot, health | complete | `camera.stream` |
| `roi/roi_config.py` | validated normalized ROI + hysteresis | complete | `core.geometry` |
| `roi/roi_store.py` | SQLite ROI history + monitor policy | complete | `detection.settings` |
| `detection/settings.py` | operator monitor policy | complete | — |
| `detection/tracker.py` | backend-independent IoU tracker | complete | `detection_core.types` |
| `detection/evidence.py` | detected-crop JPEG evidence, fail-soft | complete | `tracker` |
| `detection/live.py` | async ROI-crop detection worker, filter, track, evidence | complete | `detection_core`, app |
| `engine.py` | camera/worker lifecycle, overlay, health, monitor API | complete, S3 | almost all app packages |
| `storage/` | migration / writer layer | **stub** (`__init__.py` only) | — |
| `events/` | trigger, FSM, event manager | **stub** (`__init__.py` only) | — |
| `recognition/` | plate stage (old V0.1 plan) | **stub** (`__init__.py` only) | — |
| `web/app.py` | FastAPI factory + lifespan | complete | `engine`, routes |
| `web/routes.py` | camera, ROI, monitor, detection endpoints | complete | engine |
| `web/mjpeg.py` | multipart response | complete | — |
| `web/static/*` | single-page UI, ROI editor, detection panel | complete S3 | browser |
| `web/static/index.html` | stage/pipeline panels | complete S3 | — |

### 2.3 `src/detection_core/` — Module 01

| Path | Responsibility | State | Imports (first-party) |
|---|---|---|---|
| `types.py` | `ROIConfig` (core), `Detection`, `CropResult`, `FramePacket`, `DetectionResult` | complete | **`industrial_vision.core` (must move)** |
| `pipeline.py` | crop → detect → map to full frame | complete | **`industrial_vision.core`** |
| `roi/cropper.py`, `roi/config.py`, `roi/editor.py` | crop, box mapping, ROI file/editor | complete | **`industrial_vision.core`** |
| `detection/base.py` | `DetectionBackend` ABC, `BackendError`, `canonical_class` | complete | `types` |
| `detection/fake.py` | deterministic scripted backend | complete | `base` |
| `detection/yolo_backend.py` | lazy Ultralytics backend | complete | `base`, `types`, **app** |
| `detection/mirage_backend.py` | lazy Cactus Mirage backend, 0–1000 box mapping | complete | `base`, `types`, **app** |
| `detection/registry.py` | `create_backend(name, ...)` | complete | backends |
| `video/source.py`, `video/*` | open/read source, reconnect/loop | complete | `types`, app config |
| `benchmark/*` | cold start, latency/FPS/RSS, accuracy | complete | **app geometry** |
| `visualization/renderer.py` | boxes/labels | complete | **app types** |
| `env.py` | `.env` loader | complete | stdlib |
| `main.py` | `check`, `preview`, `benchmark`, `capture` CLI | complete | all M01 |
| `__init__.py` | public exports | complete | all M01 |

**Boundary violation:** `detection_core` imports `industrial_vision.core.*` in
9 files. Phase 0 moves those pure types/geometry into `ingrav_contracts` and
leaves re-export shims in `industrial_vision.core` so app imports keep working.

### 2.4 `tests/` — 331 tests, 83 % total line coverage (baseline)

| File | Covers |
|---|---|
| `test_types.py`, `test_geometry.py`, `test_clock.py` | pure S0 contracts/geometry |
| `test_config.py`, `test_env.py`, `test_logging.py` | config/env/logging |
| `test_frame_reader.py`, `test_detection_core_video.py` | camera and video sources |
| `test_roi_config.py`, `test_roi_store.py`, `test_roi_api.py` | ROI editor/persistence |
| `test_web.py` | preview, MJPEG, live fake backend, overlay, monitor API |
| `test_live_detection.py` | tracker, filter, evidence crop |
| `test_detection_core_*` | M01 backends, pipeline, benchmark, CLI, ROI |
| `test_synthetic_clip.py` | deterministic clip generator |

**Gaps:** no architecture/import-boundary test, no ANPR test, no event tests, no
plate registry test, no coverage gate in CI.

### 2.5 `tools/`

| Path | Responsibility | State |
|---|---|---|
| `make_synthetic_clip.py` | deterministic MP4 for CI | complete |
| `verify_models.py` | model manifest hash check | **missing (P0.4)** |
| `validate.py`, `bench.py`, `bench_tracking.py` | future replay/bench tools | missing |

### 2.6 Config, docs, runtime

| Path | Responsibility | State |
|---|---|---|
| `config/app.yaml` | timezone, data dir, web, logging | complete |
| `config/cameras.yaml` | camera, detector, sampling, events, ROI, plate switch | complete |
| `config/anpr.yaml` | ANPR module config | **missing (Phase 1)** |
| `.env`, `.env.example` | source/backend selection | complete; `.env` is local |
| `data/` | runtime DB, samples, evidence | gitignored except `.gitkeep` |
| `models/` | weights directory | empty; manifest missing |
| `.github/workflows/ci.yml` | lint/type/test and path filters | **missing (P0.4)** |
| `docs/ARCHITECTURE_V0.1.md` | original S0–S6 design | complete |
| `docs/VALIDATION.md`, `BENCHMARKS.md`, `CONFIG.md`, `DECISIONS.md`, `MODULE_01.md` | existing docs | complete |
| `docs/INGRAV_ARCHITECTURE.md`, `INGRAV_OPENCODE_INSTRUCTIONS.md` | new baseline | copied in Phase 0 |
| `CHANGELOG.md`, `README.md`, `AGENTS.md` | project narrative/rules | need INGRAV update |

---

## 3. P0.1 questions — answers with evidence

### 3.1 Is there a tracker in the live worker? Stable ids? Tied to YOLO?

**Yes.** `industrial_vision/detection/tracker.py` defines `IouTracker` and
`TrackedDetection`; `LiveDetectionWorker` calls `self._tracker.update(...)`
after filtering (`detection/live.py`). It matches greedily by IoU (`0.30`),
prefers same-class matches, keeps unmatched tracks for `max_age_s=120`, and
resets on ROI change, monitor-policy change, manual reset, or disarm. It is
backend-independent and consumes `detection_core.types.Detection`, so it works
for Mirage, YOLO and fake. **No YOLO tracker state is used.**

Limits: it is IoU-only (no Kalman/ByteTrack), and ids restart at 1 after reset.
That is acceptable as the Phase 1 stopgap; M03 replaces it.

### 3.2 Do trigger/FSM/event/evidence/events-table/routes exist?

**No event pipeline.** `industrial_vision/events/` is an empty package.
`industrial_vision/storage/` is an empty package. There are no `events` or
`evidence` tables and no `/api/events` route.

**Evidence does exist partially:** `detection/evidence.py` writes the accepted
detection crop to `data/detectedstuff/<camera>/<class>_<track>_<seq>.jpg`
(fail-soft). There is no annotated full-frame `first.jpg`/`best.jpg` and no
event-linked evidence. S4 (M04) owns that.

### 3.3 How are SQLite migrations handled today?

**There is no migration runner.** `ROIStore.__init__` opens SQLite, sets WAL,
and executes a single `_SCHEMA` script with `CREATE TABLE IF NOT EXISTS` for
`cameras`, `roi_configs` and `monitor_configs`. There is no
`schema_migrations` table and no numbered migration step. Phase 0/1 introduces
a small numbered migration runner for new tables while leaving ROI behaviour
unchanged.

### 3.4 How does the live worker hand frames/detections to other components?

It does **not** hand them off. `LiveDetectionWorker._publish` stores an
immutable `LiveDetectionState` under a lock; the engine and API read
`latest()`. The worker owns the frame locally and discards it after evidence
capture. There is no callback, queue or event bus.

**ANPR attachment point:** add an optional result callback to
`LiveDetectionWorker` (called with `camera_id`, `FramePacket`, tracked
detections) and a bounded drop-oldest queue feeding an ANPR worker. The frame
is still in scope at that point, so ANPR can crop the full-resolution vehicle
regions without re-reading the source. This is the Phase 1 wiring.

### 3.5 What does `docs/BENCHMARKS.md` say?

Measured on the development laptop (2 physical / 2 logical cores, 7.6 GB RAM,
Python 3.12.3). YOLO26n p50 ≈ 990–1280 ms, Mirage p50 ≈ 15–18 s (≈ 0.05–0.06
FPS); Mirage cold first inference 13.7–26.8 s. Live Mirage on webcam: first
inference ≈ 40 s, warm p50 ≈ 14–17 s. No ground-truth annotations, so **no
accuracy claim**; qualitative class errors were observed. YOLO is currently the
practical live backend; Mirage remains selectable for the comparison.

### 3.6 Which tests exist and what is pure-module coverage?

331 tests pass in ≈ 49 s; total line coverage 83 %. Existing pure modules:
`core/types.py` and `core/geometry.py` are effectively fully covered (the
repository reports 24 files at 100 %); the new ANPR pure modules must meet the
≥ 90 % gate. There is no architecture test or coverage enforcement yet.

---

## 4. Phase 0 migration plan (behaviour-preserving)

1. Create `src/ingrav_contracts/` with the pure types/geometry/clock and
   interface ABCs/protocols; move the implementations out of
   `industrial_vision.core`.
2. Leave `industrial_vision/core/{types,geometry,clock}.py` as re-export shims.
3. Update `detection_core` to import `ingrav_contracts` (no app imports).
4. Add AST import-boundary and contract-conformance tests.
5. Add a numbered SQLite migration runner for new tables.
6. Add `models/manifest.yaml`, `tools/verify_models.py`, CI workflow, and the
   INGRAV README/module table.
7. Copy the baseline docs into `docs/` (done) and record decisions.
8. Run the full suite, ruff, format, mypy and `./start.sh`; report and stop for
   owner acknowledgement before Phase 1 feature work.

## 5. Phase 1 migration plan (Module 02 ANPR)

1. **P1.A** pure core: normalizer, Indian/generic formats, state codes, quality
   gate, consensus/aggregator, registry merge, scheduler, config.
2. **P1.B** interfaces, fakes, search region, preprocessing, pipeline/service.
3. **P1.C/D** real backends: fast-alpr (MIT, ONNX plate detector + plate OCR),
   Mirage open-vocabulary plate detector (candidate), RapidOCR (candidate);
   fake backends always available. No weights are invented.
4. **P1.E** CLI (`check`, `read`, `detect`, `run`, `export`), benchmark plumbing,
   visualisation, module docs; accuracy report marked pending owner labels.
5. **P1.F** migrations for `plate_records`/`plate_audit`, store/export, bounded
   ANPR worker, API, Plates panel, evidence serving, `anpr.enabled` switch
   (complete).
6. **P1.G** validation on the supplied clip; report qualitative results only;
   gate G-M02 stays open until labelled owner footage exists.

## 6. Risks and open questions

- **No labelled Indian-plate dataset/weights.** The built-in fast-alpr candidate
  is a general/European-oriented pretrained model; its Indian-plate accuracy is
  unmeasured. The Mirage candidate is unmeasured and slow on this laptop.
- **Sample clip is 4K European footage** (`data/samples/sample.mp4`), not the
  real gate angle. Plate text is personal-data-adjacent; keep evidence local.
- **Retention/edit policy** not decided (defaults: 90 days, single operator).
- **Vehicle classes** not decided (default: truck, bus, car; two-wheelers
  allowed by the tracker but not by the current monitor list).
- **Mirage realtime** is impractical on this hardware; ANPR defaults to the
  fast-alpr ONNX path, with Mirage as an explicit candidate.
- **Tracker lifecycle:** the IoU stopgap does not emit track-exit events, so
  ANPR finalisation will use a configurable lost timeout until M03.
