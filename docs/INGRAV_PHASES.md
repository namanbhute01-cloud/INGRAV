# INGRAV — Build Plan and TODO

**Source of truth:** `docs/INGRAV_ARCHITECTURE.md`
**Execution plan:** `docs/INGRAV_OPENCODE_INSTRUCTIONS.md`
**Current phase:** Phase 1 — Module 02 ANPR (P1.A–P1.F done; P1.G validation next).

Legend: `[x]` done · `[~]` in progress · `[ ]` not started · `[!]` blocked / needs owner.

---

## Phase 0 — Foundation hardening (behaviour-preserving)

- [x] P0.1 Inspect repository and write `docs/REPO_MAP.md`
  - [x] Read app, M01, tests, config, docs, tools
  - [x] Answer the six inspection questions
  - [x] Record baseline: 331 tests, 83 % total coverage
- [x] P0.2 Extract `src/ingrav_contracts/`
  - [x] `types.py` (`Box`, `Detection`, `TrackedVehicle`, `FrameRef`, plate types)
  - [x] `geometry.py` and `clock.py` (move pure implementation)
  - [x] `interfaces/` (`Detector`, `PlateDetector`, `PlateOcr`, `VehicleTracker`, `Clock`)
  - [x] Re-export shims in `industrial_vision.core.*`
  - [x] `detection_core` imports only `ingrav_contracts`
- [x] P0.3 Architecture tests
  - [x] `tests/architecture/test_import_boundaries.py` (AST)
  - [x] `tests/architecture/test_contracts_conformance.py` (detection backends)
- [x] P0.4 Repository hygiene
  - [x] Numbered SQLite migration runner + `schema_migrations`
  - [x] `.github/workflows/ci.yml` with path-filtered jobs
  - [x] `models/manifest.yaml` + `tools/verify_models.py`
  - [x] `.gitignore` audit
  - [x] README retitled INGRAV with module table + roadmap
  - [x] `docs/DECISIONS.md` entries
- [x] G-P0: 349 tests green, ruff/mypy clean, `./start.sh` unchanged, report

## Phase 1 — Module 02 `anpr_core` + plate list

- [x] P1.A Pure core
  - [x] `types.py`, `config.py`, `config/anpr.yaml`
  - [x] `text/normalize.py` (A-01)
  - [x] `text/formats_in.py` + `data/in_state_codes.yaml` (A-02)
  - [x] positional confusable correction (A-03)
  - [x] `quality/metrics.py` + `quality/gate.py` (A-04)
  - [x] `aggregate/consensus.py` + `aggregate/aggregator.py` (A-05/A-06)
  - [x] `registry/merge.py` (A-07)
  - [x] `scheduler.py` (A-08)
  - [x] config validation (A-09)
  - [x] Exit: 112 tests pass; `anpr_core` coverage 97 %; no I/O/heavy imports
- [x] P1.B Interfaces, fakes, search region, preprocessing
  - [x] `detect/{base,fake,registry}.py`
  - [x] `ocr/{base,fake,registry}.py`
  - [x] `search/region.py` (A-11)
  - [x] `preprocess/` (A-12)
  - [x] `pipeline.py` + `AnprService` (A-13)
  - [x] plate↔vehicle association (A-14)
  - [x] A-10 conformance suite
  - [x] Exit: A-10…A-14 pass; fake end-to-end produces a confirmed plate
    reading; backend failures counted and degraded; 164 ANPR tests, 96 %
    `anpr_core` coverage
- [x] P1.C Real plate detectors
  - [x] fast-alpr ONNX detector (MIT; candidate)
  - [x] Mirage open-vocabulary detector (zero-training baseline)
  - [!] optional YOLO plate detector — blocked: no plate weights supplied;
    options recorded in `docs/DECISIONS.md`
  - [x] model manifest entries + provenance (`plate_det_fast_alpr_v1`,
    `plate_det_mirage_v1`)
  - [x] Exit: both runnable detectors pass the opt-in A-10 suite; qualitative
    owner-crop report in `docs/reports/eval_anpr_detectors_2026-12-06.md`;
    no accuracy or realtime claim
- [x] P1.D Real OCR backends
  - [x] fast-plate-ocr (MIT; candidate)
  - [x] RapidOCR (Apache-2.0; candidate)
  - [!] optional PaddleOCR — not installed; two runnable candidates pass, so
    it remains optional
  - [x] Exit: both runnable OCRs pass the opt-in A-10 suite and read an owner
    plate crop; report in `docs/reports/eval_anpr_ocr_2026-12-06.md`; no
    accuracy claim
- [x] P1.E CLI, benchmark, visualisation
  - [x] `main.py` commands (`check`, `read`, `detect`, `run`, `export`,
    `benchmark`)
  - [x] benchmark runner + labels parser + CER/exact-match + resource metrics
  - [x] A/B toggles (CLAHE, vertical band, OCR variant)
  - [x] `docs/modules/MODULE_02.md`
  - [x] report marked “qualitative/pending owner footage” until labels exist
  - [x] A-15/A-16/A-17 pass; report
    `docs/reports/eval_anpr_fast_alpr_fast_plate_ocr_2026-12-06.md`;
    default remains “undecided — pending footage”
- [x] P1.F Persistence, API, UI, app wiring
  - [x] `plate_records` / `plate_audit` migration (schema version 1)
  - [x] `industrial_vision/anpr/store.py` single-writer SQLite registry +
    CSV/JSONL export
  - [x] bounded ANPR worker (drop-oldest, `anpr-<camera>` thread) fed from the
    live detection `result_callback`
  - [x] evidence under `data/evidence/plates/YYYY-MM-DD/<camera>/`
  - [x] `/api/plates`, detail, PATCH, merge/unmerge, export, SSE, health
  - [x] Plates panel with thumbnails, filters, correction dialog, merge/
    unmerge, export and live SSE updates
  - [x] `anpr.enabled: false` leaves the app unchanged (no ANPR threads or
    routes); storage/backend failure disables ANPR without stopping video
  - [x] A-18…A-25 pass; registry survives restart; retention purge at startup
    and daily; plate text absent from INFO logs
- [ ] P1.G Validation and G-M02
  - [ ] run on supplied clip; record detector/OCR versions and latency
  - [ ] owner-labelled crops/clips for real accuracy (blocked on owner)
  - [ ] G-M02 report; tag `anpr-v0.1.0` only if the gate passes

## Phase 2 — Module 03 `tracking_core`

- [ ] Contracts `VehicleTracker`, fake tracker
- [ ] IoU + Kalman two-stage tracker, sparse-frame tuning
- [ ] optional ByteTrack wrapper (lazy)
- [ ] reset semantics on ROI/source change
- [ ] benchmark: ID switches, fragmentation, continuity
- [ ] app wiring replaces the IoU stopgap
- [ ] `docs/modules/MODULE_03.md`, `config/tracking.yaml`
- [ ] G-M03

## Phase 3 — Module 04 `event_core`

- [ ] pure trigger + FSM (V0.1 §7)
- [ ] event manager: dedupe, merge, close reasons, best frame
- [ ] full-frame evidence `first.jpg`, `best.jpg`, clean `crop.jpg`
- [ ] events/evidence tables, search, audit, retention
- [ ] link `plate_id` ↔ `event_id`; Events UI
- [ ] replay validator vs ground truth
- [ ] `docs/modules/MODULE_04.md`, `config/events.yaml`
- [ ] G-M04

## Phase 4 — Module 05 `cargo_core`

- [ ] `CargoObservation` contracts
- [ ] HSV colour classifier + coverage
- [ ] `CargoSegmenter` interface + fake + real lazy backend
- [ ] inspection zone + multi-frame aggregation + evidence
- [ ] operator review UI (confirm/override, audited)
- [ ] benchmark/report, `docs/modules/MODULE_05.md`, `config/cargo.yaml`
- [ ] G-M05

## Phase 5 — Module 06 `integration_core`

- [ ] PO/delivery/weighment/verdict contracts
- [ ] CSV `PoSource`, weighbridge adapters from captured samples
- [ ] link weighment ↔ event by plate/time; review queue
- [ ] declarative YAML rules → PASS/REVIEW/EXCEPTION
- [ ] operator verification workflow + audit
- [ ] `docs/modules/MODULE_06.md`, `config/integration.yaml`
- [ ] G-M06

## Phase 6 — Hardware adaptivity

- [ ] hardware probe + tier rules
- [ ] model-profile resolution `(role, profile, runtime)`
- [ ] runtime governor downshift/upshift with hysteresis
- [ ] ONNX/OpenVINO/TensorRT export tooling
- [ ] `/metrics`, chaos tests, soak
- [ ] gate: downshift < 60 s, stay up, recover, 30-min soak clean

## Phase 7 — Hardening and release

- [ ] auth/roles/TLS, retention and purge, backup/restore
- [ ] CPU/CUDA packaging, clean-install < 30 min
- [ ] 2-hour soak, final `docs/VALIDATION` + synopsis report
- [ ] tag `v1.0.0` when agreed

---

## Owner decisions needed (do not block Phase 0)

1. Plate weights: fine-tune on owner footage, or adopt a licensed pretrained
   model? Current candidates: fast-alpr (MIT, ONNX) and Mirage (open vocab).
2. Plate-list scope: trucks only, or cars/buses/two-wheelers too?
3. Dedupe window (default 15 min) and retention (default 90 days).
4. Who may edit/merge/export plate records?
5. Are all plates Indian formats, or are foreign/temporary/defence plates
   expected? The supplied clip is European; generic plates are kept, never
   discarded.
