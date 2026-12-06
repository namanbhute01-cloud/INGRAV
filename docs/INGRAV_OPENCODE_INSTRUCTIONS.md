# INGRAV — OpenCode Build Instructions (Phase by Phase)

> **Read first, in this order:** `docs/INGRAV_ARCHITECTURE.md` → `docs/VALIDATION.md` → `docs/ARCHITECTURE_V0.1.md` → `docs/MODULE_01.md` → `AGENTS.md` → this file.
> The architecture is the source of truth. If this file and the architecture conflict, or if existing code contradicts an assumption marked **[verify]**, **stop and report**; do not guess.
> Place or merge this file as `docs/INGRAV_OPENCODE_INSTRUCTIONS.md`. If `AGENTS.md` already holds standing rules, keep them and add only what is missing.

---

## 0. Mission

INGRAV (*Intelligent Goods Recognition & Vehicle Analytics*) builds a per-truck digital record from existing CCTV, ANPR, cargo observation, weighbridge and purchase-order data. The repository is a **modular monorepo**: one package per module under `src/`, a shared pure contracts package, and an application package that wires them.

**Already done:** S0–S2 of the application; Module 01 `detection_core` (video input, ROI crop, YOLO26n and Mirage backends, benchmark, CLI).
**Build now:** Phase 0 (foundation), then **Phase 1 — Module 02 ANPR and the plate list**.
**Then, one phase at a time:** M03 tracking → M04 events → M05 cargo → M06 integration → hardware adaptivity → hardening.

---

## 1. Working Rules (apply to every phase)

1. **Inspect before you change.** Read the code and write down what exists. Never assume. Anything you could not verify is reported as unknown.
2. **Phase-gated.** Do not start a phase until the previous phase's exit criteria pass and the owner has acknowledged the report.
3. **Behaviour-preserving moves first.** Refactors must keep `pytest` green and `./start.sh` working before *and* after. Never combine a refactor and a feature in one commit.
4. **Modules never import each other.** They depend only on `ingrav_contracts`. The app wires modules together. Enforced by `tests/architecture/test_import_boundaries.py` (Phase 0).
5. **Pure logic is pure.** Normaliser, consensus, aggregator, registry merge, quality gate, geometry, trigger, FSM, rules: no I/O, no clock, no threads, no model imports.
6. **Interfaces first.** ABC → `fake` implementation → conformance test suite → real backends. Real backends import heavy libraries **lazily** and only inside their own files.
7. **Contract conformance.** Every backend (fake and real) passes the same conformance suite for its interface.
8. **Time from the injected `Clock`.** No `datetime.now()` / `time.time()` in pure logic.
9. **Config outside code.** Per-module YAML in `config/`; secrets via `.env`. Validate with pydantic; invalid config exits non-zero naming the field path.
10. **Fail soft.** A failing module must not crash the process or the preview; it degrades and flags `REVIEW`.
11. **Bounded everything.** No unbounded queues, lists or caches (frames, observations, tracks).
12. **Evidence from the full-resolution frame**, never from a downscaled crop.
13. **Privacy.** Do not log plate text at INFO or above (`privacy.log_plate_text: false`). Do not commit images, footage, DBs, weights, `.env`.
14. **Measure before claiming.** Every performance or accuracy statement in README/UI/docs must cite a report produced by the repo's tools on named data and named hardware. If footage is missing, write "pending real footage".
15. **No silent design changes.** Propose deviations with reasons in `docs/DECISIONS.md` and wait for approval.
16. **Small commits**, conventional style (`feat(anpr): …`). One feature branch per phase: `feature/m02-anpr-core`, etc. Merge to `main` only when the phase gate passes.
17. **Quality bar:** `ruff check`, `ruff format --check`, `mypy src`, `pre-commit run --all-files`, `pytest` all pass. Pure modules ≥ 90 % coverage.
18. **Pin dependencies** (including `ultralytics`, `paddleocr`/`onnxruntime`, `cactus-compute`); record versions in the benchmark reports.
19. **Docs travel with code.** Each module has `docs/modules/MODULE_0N.md` (design, commands, config, limitations), a `CHANGELOG.md` entry, and a version bump.
20. **Ask for what you lack** (footage, plate samples, weighbridge output, PO export). Never invent data.

---

## 2. Reporting Template (end of every phase and sub-step)

```
PHASE/STEP:   <id>
Done:         <bullets>
Stubbed:      <bullets>
Tests:        <passed/failed>; coverage on pure modules: <%>
Gate metrics: <measured numbers + dataset + hardware | "pending real footage">
Deviations:   <none | description + reason>
Unverified:   <things assumed but not confirmed>
Risks/Blockers: <list>
Questions for owner: <list>
Next:         <next step>
```

---

## 3. Phase 0 — Foundation Hardening (do this first)

**Goal:** make the repository ready for many modules without changing behaviour.

### P0.1 Inspect and map
- Read: `README.md`, `AGENTS.md`, `pyproject.toml`, `config/*`, `docs/*` (especially `BENCHMARKS.md`, `DECISIONS.md`, `CONFIG.md`), `src/industrial_vision/**`, `src/detection_core/**`, `tests/**`, `tools/**`.
- Produce `docs/REPO_MAP.md`: every package/file → responsibility → which module it belongs to → what it imports. Mark: *complete / partial / missing / unknown*.
- Answer in the report, with evidence from the code:
  1. Does a tracker exist in the live worker? Which one, and are track ids stable across frames? Is tracking tied to the YOLO backend only?
  2. Do trigger/FSM/event/evidence/events-table code and routes exist (V0.1 S4), or only the live preview?
  3. How are SQLite migrations handled today?
  4. How does the live worker hand frames and detections to other components? (Where would an ANPR worker attach?)
  5. What is in `docs/BENCHMARKS.md` (hardware, results, which backend currently leads)?
  6. Which tests exist and what is the current coverage of pure modules?

### P0.2 Extract `ingrav_contracts`
- Create `src/ingrav_contracts/` (stdlib + numpy only): `geometry.py`, `types.py` (`Box`, `Detection`, `TrackedVehicle`, `FrameRef`, plate types from architecture §6), `clock.py`, `interfaces/` (`DetectionBackend` alias, `PlateDetector`, `PlateOcr`, `VehicleTracker`, `Clock`).
- **Move** the pure parts of `industrial_vision.core.*` that Module 01 already imports; leave **re-export shims** in the old location so nothing breaks. Do not rename public symbols.
- Update `detection_core` to import from `ingrav_contracts`.
- Add `pyproject.toml` package discovery for the new package.

### P0.3 Architecture tests
- `tests/architecture/test_import_boundaries.py` (AST-based): modules import only `ingrav_contracts`; contracts import only stdlib/numpy; heavy libraries only inside backend files; app may import modules.
- `tests/architecture/test_contracts_conformance.py` skeleton (parametrised over interface implementations; starts with the existing detection backends including `fake`).

### P0.4 Repo hygiene
- `.github/workflows/ci.yml`: lint, type-check, tests; path-filtered jobs per module (`src/<module>/**`, `tests/<module>/**`) plus an integration job when `src/ingrav_contracts/**` or `src/industrial_vision/**` changes.
- `models/manifest.yaml` (schema in architecture §11) and `tools/verify_models.py` (hash check, report-link check).
- `.gitignore` audit (data, weights, evidence, `.env`, DB).
- README: retitle the project to **INGRAV**, add a module table and the phase roadmap, keep Quick Start and current-state honesty (fix any statement that is out of date after P0.1).
- `docs/DECISIONS.md`: record (a) keep `src/<name>_core/` instead of a `modules/` tree, (b) contracts package, (c) AGPL isolation status, (d) the module dependency rule.

**Exit gate (G-P0):** all pre-existing tests pass unchanged; new architecture tests pass; `./start.sh` serves the UI exactly as before; `REPO_MAP.md` reviewed; report lists answers to P0.1 questions. **Stop and wait for owner acknowledgement.**

---

## 4. Phase 1 — Module 02 `anpr_core` + Plate List  ◄ NEXT

**Goal:** for each vehicle in the operator's ROI, detect and read its number plate, consolidate across frames, and maintain a searchable, correctable **plate list**. Full design: architecture §9. Follow the sub-steps in order; each ends with a short report.

> **Dependency note:** ANPR needs stable `track_id`s. Use the tracker output that already exists in the live worker if P0.1 confirms it is stable and backend-independent; otherwise use the test-only `tools/simple_iou_tracker.py` for clip runs, and mark the dependency "pending M03". Never build a production tracker in this phase.

### P1.A — Pure core: text, quality, aggregation, registry logic
Create `src/anpr_core/` per the package template (architecture §5.3).

**Tasks**
1. `types.py` + use `ingrav_contracts` plate types (`PlateObservation`, `PlateReading`, `PlateRecord`, `PlateStatus`).
2. `text/normalize.py`: uppercase, strip, remove non-`[A-Z0-9]`.
3. `text/formats_in.py` + `data/in_state_codes.yaml`: Indian formats (standard incl. 1-digit RTO, BH series, relaxed, none) and state-code validation per architecture §9.7. Positional confusable correction applies **only** when it produces a valid candidate; `text_raw` is always preserved.
4. `quality/metrics.py` + `quality/gate.py`: width/height, Laplacian variance, brightness, aspect; returns `(passed, reasons[])`.
5. `aggregate/consensus.py` + `aggregate/aggregator.py`: weighted vote, optional char-level vote, statuses `CONFIRMED / PROVISIONAL / UNREADABLE`, top-3 alternatives, buffer cap, early-stop signal (`should_stop(track_id)`), live updates and finalisation at track end.
6. `registry/merge.py`: pure merge/dedupe rules: exact-match re-entry within `dedupe_window_s` merges; edit-distance ≤ 1 **never auto-merges** and sets `possible_duplicate_of`; unreadable always creates a record; manual correction semantics (`text_auto` never overwritten).
7. `scheduler.py` (pure policy): eligibility, `ocr_min_interval_s`, `max_ocr_per_track`, best-quality-in-buffer selection, stop conditions. Time via injected clock.
8. `config.py`: pydantic models for `config/anpr.yaml` (architecture §9.12) and `config/anpr.yaml` default file.

**Tests (IDs for the report)**
| ID | Target |
|---|---|
| A-01 | Normaliser: property-based (`hypothesis`) — idempotent, charset-safe, never lengthens |
| A-02 | Formats + state codes: table-driven valid/invalid/edge (BH, 1-digit RTO, relaxed, non-standard kept as `none`) |
| A-03 | Confusable correction only when it yields validity; `text_raw` preserved |
| A-04 | Quality gate: each rejection reason, boundary values |
| A-05 | Consensus: noisy sequences, char-vote, tie-breaking, agreement threshold |
| A-06 | Aggregator lifecycle: provisional→confirmed→finalised; unreadable; buffer cap; early stop |
| A-07 | Registry merge: exact re-entry merges; near-match flagged not merged; unreadable record created; window expiry |
| A-08 | Scheduler budget: interval, max attempts, stop after confirmed |
| A-09 | Config validation errors name the field path |

**Exit:** all A-01…A-09 pass; pure-module coverage ≥ 90 %; no I/O or heavy imports in these files (architecture test passes).

### P1.B — Interfaces, fakes, search region, preprocessing
**Tasks**
1. `detect/base.py` (`PlateDetector`), `detect/fake.py` (scripted/deterministic), `detect/registry.py` (`create_plate_detector(name)`).
2. `ocr/base.py` (`PlateOcr`, `OcrResult`), `ocr/fake.py`, `ocr/registry.py`.
3. `search/region.py`: `region = clamp(vehicle_box + pad) ∩ padded_ROI_crop`; `imgsz = clamp(ceil32(max(w,h)), 320, 640)`; map region-pixel boxes back to full-frame pixels (reuse `ingrav_contracts.geometry`). A test asserts the detector only ever receives the region-sized array.
4. `preprocess/`: margin crop, deskew (skip |angle| < 2°), two-line split (aspect < 2.8), resize per backend preference, CLAHE (switchable; **A/B in benchmark, not assumed beneficial**).
5. `pipeline.py` — `AnprPipeline.process(frame: FrameRef, vehicles: list[TrackedVehicle]) -> list[PlateObservation]` and a stateful `AnprService` that owns scheduler + aggregator and emits `PlateReading` updates. Detector/OCR failures raise typed errors that the pipeline catches, counts, and converts into degraded results (never crash).
6. Plate↔vehicle association: plate centre inside vehicle box; else nearest `ENTERING` track within a tolerance; else buffer ≤ 1 s and retry; else drop and count `unassociated`.

**Tests**
| ID | Target |
|---|---|
| A-10 | Contract conformance: `PlateDetector` and `PlateOcr` suites run on fakes (shape, coordinate system, bounds, black/tiny images never raise, determinism) |
| A-11 | Region maths at all four frame edges; ROI-clamp; `imgsz` rule; back-mapping round-trip |
| A-12 | Preprocess: deskew angle recovery on synthetic rotated plates; two-line split on synthetic two-line plates |
| A-13 | Pipeline with fake backends: vehicle passes → expected readings; backend exception → degraded, counted, no crash |
| A-14 | Association cases: inside, near, none, two vehicles |

**Exit:** A-10…A-14 pass; fake end-to-end run produces a correct plate list from scripted input.

### P1.C — Real plate detector backend(s)
**Tasks**
1. `detect/yolo_plate.py` (Ultralytics, lazy import, optional extra `.[anpr-yolo]`). Accept a configurable weights path; **do not invent weights**. If no Indian-plate weights are available, stop and ask the owner / document the options (fine-tune on owner footage vs obtain a licensed pretrained model) in `docs/DECISIONS.md`.
2. `detect/mirage_plate.py` (reuse the Module 01 Cactus runtime via its public factory only; open-vocabulary prompt "number plate"; convert native 0–1000 scale to region pixels). Treat as a zero-training baseline; its accuracy on small plates is **unmeasured**.
3. Each backend records name + version for `model_info_json`; entries added to `models/manifest.yaml` as `candidate`.
4. Run the A-10 conformance suite on every real backend (skip with a clear message if weights/extras are absent; never silently pass).

**Exit:** at least one real detector runs the conformance suite on a sample frame and returns plausible boxes on a public still or owner frame; report states which backends were runnable.

### P1.D — OCR backends
**Tasks**
1. `ocr/paddle.py` (PaddleOCR PP-OCRv5; variants `mobile`/`server`; lazy import; optional extra `.[anpr-paddle]`; restrict recognition charset to `A-Z0-9` where the API allows; return per-char confidence if available).
2. `ocr/fastplate.py` — a compact plate-specific ONNX OCR (check licence of code **and** weights; record in `DECISIONS.md`; skip with a clear message if unavailable).
3. Both pass A-10; OCR time and memory measured by the benchmark in P1.E.

**Exit:** ≥ 1 real OCR passes conformance and reads a sample plate crop; second candidate runnable or documented as blocked with reason.

### P1.E — CLI, benchmark, visualisation
**Tasks**
1. `main.py` with the commands in architecture §9.13: `check`, `read`, `detect`, `run`, `benchmark`, `export`.
2. `benchmark/runner.py`, `accuracy.py`, `performance.py`, `labels.py`: identical crops/frames replayed through each backend combination; metrics per architecture §9.14 (detection recall on the legible set, per-crop and post-vote exact-match, CER, `too_small` share, p50/p95 per stage, cold start, RSS (one backend per process), CPU cores). Labels CSV: `file,plate_text,plate_width_px(optional),notes`.
3. A/B toggles: CLAHE on/off; vertical-band prior on/off; OCR variant. Report each effect separately.
4. `visualization/renderer.py` (region, plate boxes, text, status).
5. Write results to `docs/reports/eval_anpr_<detector>_<ocr>_<date>.md` and update `docs/BENCHMARKS.md`. If owner crops/clips are missing, run on whatever licensed public stills exist, **label the report "plumbing/qualitative only"**.
6. `docs/modules/MODULE_02.md` (mirror the structure of `MODULE_01.md`).

**Tests:** A-15 (benchmark runner with fakes produces a valid report), A-16 (CLI smoke for `check/read/detect` with fakes), A-17 (labels parser/accuracy maths incl. CER).

**Exit:** reproducible benchmark command documented; report committed; recommended default detector+OCR named **only if** measured on real data, otherwise "undecided — pending footage".

### P1.F — Registry persistence, API, UI (application integration)
**Tasks**
1. Migration for `plate_records`, `plate_audit` (architecture §9.10), applied through the app's existing migration mechanism (from P0.1 answer 3).
2. `registry/store.py` (SQLite; uses the single writer thread — no writes from inference threads), `registry/export.py` (CSV, JSONL).
3. App wiring (in `industrial_vision`, not in `anpr_core`): an **ANPR worker** with a bounded drop-oldest queue fed from the live worker; publishes `plate.updated` / `plate.confirmed` on the event bus; writes plate/vehicle crop evidence (full-resolution, JPEG q90, SHA-256) under `data/evidence/plates/YYYY-MM-DD/<camera>/…`.
4. Endpoints per architecture §9.11: list/search, detail, `PATCH` correction (with audit), merge/unmerge, export, SSE, `/api/anpr/health`. Evidence serving must be path-traversal safe.
5. UI "Plates" panel: table with plate/vehicle thumbnails, status badges, filters, text search, edit dialog with top-3 alternatives, export, live SSE updates; unreadable/provisional rows visibly distinct.
6. Config: `config/anpr.yaml` loaded with the rest; `anpr.enabled: false` must leave the app behaving exactly as before.

**Tests**
| ID | Target |
|---|---|
| A-18 | API: list/search/filter/paginate; detail; export CSV/JSONL |
| A-19 | `PATCH` correction: `text_auto` preserved, `status=manual`, audit row written |
| A-20 | Persistence/restart: list survives restart; no duplicate records on restart |
| A-21 | Concurrency: 50 parallel reads/edits while the worker writes; no deadlock |
| A-22 | Failure injection: OCR raises, detector missing, disk full, queue overflow → app survives, counters and health flags set |
| A-23 | Privacy: plate text absent from INFO logs; retention purge job removes expired records + files |
| A-24 | Evidence endpoint rejects `../` traversal |
| A-25 | `anpr.enabled: false` → no ANPR threads, routes return 404/disabled, preview unchanged |

**Exit:** with `fake` backends the UI shows a live plate list from the synthetic clip; with real backends and a sample clip the list updates live; all A-18…A-25 pass.

### P1.G — Validation and report (gate G-M02)
**Tasks**
1. Run the §9.14 metrics on owner data. Request if missing: (a) ≥ 50 (target ≥ 200) labelled plate crops, (b) day/night clips from the real angle incl. a truck stopping and two trucks close, (c) negatives (no plate visible, mud-covered, damaged, non-standard), (d) camera distance/mounting height/resolution/codec.
2. Fill `docs/reports/eval_anpr_*.md`; list per-condition results (day/night), `too_small` share, duplicates, near-match flags, unreadable share.
3. Gate **G-M02:** detection recall ≥ 90 % on the legible set; post-vote exact-match ≥ 85 % (day); **no vehicle pass missing from the list** (confirmed / provisional / unreadable); zero auto-merged near-matches; audit complete. Report failures honestly; do not tune thresholds on the test set — use a separate tuning split.
4. Tag `anpr-v0.1.0` only if the gate passes (otherwise tag `anpr-v0.1.0-rc` and list what blocks).

**Exit:** report committed; gate result stated with evidence; owner acknowledges.

**Owner questions to raise at Phase 1 start (do not assume):**
1. Plate weights: fine-tune on your footage, or use a licensed pretrained model — which?
2. Vehicle classes in the plate list: trucks only, or cars/buses/two-wheelers too?
3. Dedupe window (default 15 min) and retention (default 90 days)?
4. Who may edit/merge/export plates?
5. Are all plates standard Indian formats, or are foreign/temporary/defence plates expected?

---

## 5. Phase 2 — Module 03 `tracking_core`

**Goal:** backend-agnostic vehicle tracking so ANPR, events and cargo behave identically whichever detector is used.

**Tasks**
1. `VehicleTracker` interface (contracts); `fake` scripted tracker.
2. `tracking_core/iou_kalman.py`: pure two-stage association (high-confidence then low-confidence detections, IoU, constant-velocity Kalman), buffers counted in **sampled frames** (`≈ lost_timeout_s × sample_fps`), min-hits confirmation, class-aware. No AGPL code.
3. Optional `bytetrack_ultralytics.py` wrapper behind the same interface (lazy import).
4. Reset on ROI change / reconnect; ids restart cleanly.
5. Benchmark `tools/bench_tracking.py`: ID switches, fragmentations, track-continuity over occlusion and stopped-truck clips, latency per frame; compare both implementations on identical detections.
6. Wire into the app; ANPR/event code switches from stopgap/YOLO-tied ids to `TrackedVehicle` from M03.
7. `docs/modules/MODULE_03.md`, config `config/tracking.yaml`.

**Tests:** association cases, occlusion gap, id-switch scenarios, sparse-frame (2–5 FPS) motion, reset semantics, conformance suite, determinism with `VideoClock`.
**Gate G-M03:** same `TrackedVehicle` stream shape for YOLO and Mirage runs; `events_per_true_truck ≤ 1.1` on the hard set (D3 in `VALIDATION.md`) once footage exists; no dependency on AGPL code in the default tracker.

---

## 6. Phase 3 — Module 04 `event_core`

**Goal:** one event per truck pass with evidence and history; link plate and (later) cargo.

**Tasks**
1. Pure `trigger.py` (`box_in`, `zone_cov`, enter/exit hysteresis, modes `overlap | center | bottom_center`) and `state_machine.py` exactly per `ARCHITECTURE_V0.1.md` §7.
2. `event_manager.py`: dedupe, merge window (IoU ≥ 0.3 within `merge_window_s`), close reasons (`exited|lost|roi_changed|source_disconnected|shutdown`), best-frame scoring.
3. `evidence.py`: `first.jpg`, `best.jpg` (annotated), `crop.jpg` (clean) from the **full frame**, SHA-256.
4. Storage: `events`, `evidence` tables (V0.1 §10); search/filter/pagination; audit log; retention job.
5. Link `plate_id` ↔ `event_id`; the events UI shows the plate when available.
6. API: `/api/events`, `/api/events/{id}`, `/evidence/{path}`, SSE; Events panel in the UI.
7. `tools/validate.py` replay vs ground-truth JSON (`VALIDATION.md` §7–8.3).
8. `docs/modules/MODULE_04.md`, `config/events.yaml`.

**Tests:** V0.1 T-05 (trigger), T-06 (FSM), T-07 (ROI edit mid-pass), T-08 (ID switch), T-09 (motion gate never suppresses a true entry), T-16 (disk full), T-20 (traversal/credentials).
**Gate G-M04 (= V0.1 G3):** event recall ≥ 95 % (D1), duplicate rate ≤ 10 %, false events ≤ 2/h on negatives, entry-time error p95 ≤ 1.0 s, evidence completeness 100 % — or "pending real footage" with scripted scenarios passed.

---

## 7. Phase 4 — Module 05 `cargo_core` (observation only)

**Goal:** record visible cargo attributes for operator review. **Never** state what material is under a cover.

**Tasks**
1. Contracts: `CargoObservation` (loaded/empty, cover present, coverage %, cover colour, seal visible, confidence, evidence paths).
2. `colour.py`: OpenCV HSV classifier with a configurable colour table; unit tests on synthetic swatches and real crops.
3. `coverage.py`: coverage from segmentation masks (`cargo_body ∩ tarpaulin / cargo_body`) where a segmentation backend exists; detection+HSV fallback for weak hardware (profile-driven).
4. `CargoSegmenter` interface + `fake`; real backend (YOLO26n-seg or an open alternative) behind lazy import; seal detector optional.
5. Trigger: runs when a track is in the configured *inspection zone* (a second named zone in the ROI config — extend the ROI store with named zones via a migration).
6. Multi-frame aggregation (best N frames); evidence images; operator review UI (confirm/override with reason, audited).
7. Benchmark + report; `docs/modules/MODULE_05.md`, `config/cargo.yaml`.

**Gate G-M05:** colour accuracy ≥ 95 %, coverage MAE ≤ 8 pp on labelled data (or "pending footage"); every observation carries confidence and evidence; UI wording never claims material identity.

---

## 8. Phase 5 — Module 06 `integration_core`

**Goal:** combine identity, weight and expectations into an auditable verdict.

**Tasks**
1. Contracts: `PurchaseOrder`, `DeliveryRecord`, `Weighment`, `Verdict`, `RuleResult`.
2. `PoSource`: CSV import first (ask the owner for a real export); ERP adapter later.
3. `WeighbridgeAdapter` ABC + `mock` + adapters (serial, Modbus, HTTP, file-drop) **built only from captured real samples** — ask the owner; never invent formats. `net = gross − tare` computed in code and unit-tested.
4. Linking: weighment ↔ vehicle event by plate/time window; unmatched items go to a review queue.
5. Declarative rules (YAML, no `eval`): identity confidence, plate in supplier's authorised list, cover present/colour, weight range, evidence completeness; aggregate `worst_of` → `PASS / REVIEW / EXCEPTION`; every rule result stored with inputs and evidence.
6. Operator verification workflow (approve/override with reason, audited); discrepancy list and search.
7. `docs/modules/MODULE_06.md`, `config/integration.yaml`.

**Tests:** rules engine (table-driven), weight arithmetic, adapters against captured strings, linking edge cases, golden-session regression (inputs → expected verdict + explanation).
**Gate G-M06:** golden sessions produce exactly the expected verdicts with explanations; no AI in weight logic.

---

## 9. Phase 6 — Hardware Adaptivity

**Goal:** the same install adapts to a low-end laptop or a high-end PC (earlier `ARCHITECTURE.md` §5).

**Tasks**
1. `hardware/probe.py`, tier rules, `micro_benchmark` per module backend; per-module **profiles** (`lite | standard | accurate`) already present in the configs; model registry resolves `(role, profile, runtime)` with a fallback chain.
2. Runtime governor: downshift ladder (idle sampling → FPS → `imgsz` → optional modules → smaller model → lower profile), upshift with hysteresis, thermal/battery rules; ANPR minimum OCR frames never reduced (verdict falls to `REVIEW` instead).
3. Export tooling (ONNX/OpenVINO INT8 calibrated on factory frames; TensorRT built on the target machine).
4. `/metrics`, Health page, chaos tests (CPU stress, killed camera, slow disk).

**Gate:** under synthetic load the governor downshifts within 60 s, the system stays up, and recovers; 30-minute soak clean.

---

## 10. Phase 7 — Hardening and Release

**Tasks:** API authentication (key/JWT) and optional TLS; role separation (view / edit / export); retention and purge jobs across modules; backup/restore of DB + evidence; installer/Docker (CPU and CUDA images); 2-hour soak (RAM/thread trend flat); clean-install quick-start < 30 min; **project synopsis report** (architecture, requirements, how it is built, validation results) generated from the repo docs and reports; tag `v0.1.0`/`v1.0.0` as agreed.

---

## 11. Must Not Do

- Do **not** restructure the repo into a `modules/` tree; keep `src/<name>_core/` (decision recorded).
- Do **not** let a module import another module or the application package.
- Do **not** put model-specific code in the app or in pure modules.
- Do **not** auto-merge plate near-matches; do **not** discard non-standard plates (keep as `none`).
- Do **not** run any model outside the operator's ROI crop (plate search region is clamped to it).
- Do **not** feed small regions at a large `imgsz`; `imgsz` follows the region.
- Do **not** write to SQLite or disk from inference/ANPR threads; use the writer thread.
- Do **not** create unbounded queues/buffers.
- Do **not** log plate text at INFO+, nor commit plates, footage, weights or `.env`.
- Do **not** state accuracy/speed numbers without a repo-generated report on named data/hardware.
- Do **not** invent weighbridge formats, PO schemas, plate weights or datasets.
- Do **not** tune thresholds on the test split.
- Do **not** add features from a later phase while the current phase gate is open.
- Do **not** change contracts silently; update all dependents and `DECISIONS.md` in the same PR.

---

## 12. Definition of Done (every task)

- [ ] Implemented behind interfaces; typed and documented.
- [ ] Unit + contract + (where relevant) integration tests added and passing; pure modules ≥ 90 % coverage.
- [ ] `ruff`, `mypy`, `pre-commit`, architecture tests pass; dependencies pinned.
- [ ] Failure paths handled and tested (fail soft).
- [ ] Config documented in `docs/CONFIG.md`; module doc updated; `CHANGELOG.md` and module `__version__` updated.
- [ ] Benchmark/validation report written (or explicitly marked pending footage).
- [ ] `./start.sh` still works; disabling the module leaves the app unchanged.

---

## 13. First Actions (start here)

1. Create branch `feature/p0-foundation`.
2. Do **P0.1** (inspect + `REPO_MAP.md`) and report the answers to the six questions.
3. Do **P0.2–P0.4** exactly as specified, behaviour-preserving, with tests green before and after.
4. Send the Phase 0 report using §2 and **stop for owner acknowledgement**.
5. Start Phase 1 on `feature/m02-anpr-core`; after P1.A ask the owner the five Phase 1 questions in §4 and request footage/crops for P1.E–P1.G.
