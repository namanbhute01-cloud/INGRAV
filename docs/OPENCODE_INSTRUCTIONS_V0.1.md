# OpenCode Build Instructions — V0.1 ROI-Based Vehicle Detection

> **Read first, in this order:** `docs/ARCHITECTURE_V0.1.md` → `docs/VALIDATION.md` → this file.
> The architecture is the source of truth for design. `VALIDATION.md` defines what "done" means.
> If anything conflicts or is unclear: **stop and ask**; do not guess.
> Tip: copy this file to the repo root as `AGENTS.md` so OpenCode loads it automatically.

---

## 0. Mission

Build a working **V0.1** system:

> One CCTV feed (RTSP / video file / webcam) → the operator draws a movable box (ROI) on the live view in a browser → YOLO26n runs **only on that box plus padding** → trucks entering the box are tracked and logged **once** per pass, with timestamps and image evidence → (late stage) number plate detected and read when in the box.

Success is defined by the gates in `VALIDATION.md` §9, not by "it runs".

**Not in V0.1** (do not build, do not scaffold): weighbridge, purchase orders, multi-camera identity, cargo/tarpaulin checks, hardware tiers/governor, TensorRT/OpenVINO export, authentication, polygons, MQTT.

---

## 1. Working Rules

1. **Stage-gated.** Work S0 → S6 in order (§4). Do not start a stage until the previous stage's exit criteria pass. At the end of each stage: run all tests, update `CHANGELOG.md`, and report (a) what works, (b) what is stubbed, (c) any deviation from the architecture and why.
2. **Pure logic stays pure.** `core/geometry.py`, `events/trigger.py`, `events/state_machine.py`, `recognition/plate_voting.py` have **no I/O, no clocks, no threads, no model imports**. They take values in and return values out.
3. **Interfaces first.** Define `Detector`, `FrameSource`, `OcrEngine`, `Clock` as ABCs before implementations. Provide `FakeDetector` (scripted detections) and `VideoClock` so the whole pipeline is testable without weights or a camera.
4. **Tests ship with code.** No module is done without unit tests. Coverage ≥ 90 % on the pure modules above.
5. **Normalised ROI everywhere.** Never store or pass ROI in pixels except inside `roi_processor` for the current frame.
6. **Time comes from the injected `Clock`.** Never call `datetime.now()` / `time.time()` inside the FSM, trigger, or event manager.
7. **No hard-coded paths, URLs, credentials, thresholds.** Everything in `config/*.yaml` or environment variables. `.env.example` only; never commit secrets.
8. **Fail soft.** Camera drop, disk error, missing model, or OCR failure must not crash the process (see architecture §14).
9. **Type hints, docstrings, structured JSON logging.** `ruff` and `mypy` must pass. No `print`.
10. **Small commits** with conventional messages (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
11. **Pin dependencies** (`ultralytics` especially) in `pyproject.toml`; record versions in `docs/BENCHMARKS.md`.
12. **Ask for what you don't have** (camera URL, sample clips, plate samples). Never invent data or claim a measurement you did not run.
13. **Never commit** weights, videos, datasets, evidence images, the SQLite DB, or credentials. Add them to `.gitignore` on day one.

---

## 2. Tech Stack (fixed)

| Area | Choice |
|---|---|
| Language | Python 3.10–3.12 |
| Video | `opencv-python-headless` (FFmpeg backend) |
| Detection + tracking | `ultralytics` (pinned) with **YOLO26n** (`yolo26n.pt`), ByteTrack via explicit YAML |
| Web | FastAPI + Uvicorn; static single-page UI (vanilla JS + `<canvas>`, no build step) |
| DB | `sqlite3` stdlib, WAL, single writer thread |
| Config | YAML + `pydantic` v2, `${ENV}` substitution |
| Numerics | `numpy` |
| Plate OCR (S5, optional extra) | PaddleOCR PP-OCRv5 or a lightweight ONNX plate recogniser — choose by benchmark, behind `OcrEngine` |
| Tests | `pytest`, `pytest-asyncio`, `hypothesis` |
| Quality | `ruff`, `mypy`, pre-commit |
| Metrics | `psutil` for CPU/RAM |

Install extras: `pip install -e ".[dev]"`, plate stage `pip install -e ".[plate]"`.
`yolo26n.pt` is downloaded by Ultralytics on first use (needs internet once); for offline machines place it in `models/` and reference it by path.

> Ultralytics is AGPL-3.0. Keep it **only** inside `detection/vehicle_detector.py` behind `Detector`. Write the licence note in `docs/DECISIONS.md` (decision pending with the owner).

---

## 3. Key Algorithms (implement exactly)

### 3.1 Crop and `imgsz`
```python
def padded_crop(zone: PRect, frame_w: int, frame_h: int, pad_pct: float) -> PRect:
    padx, pady = pad_pct * zone.w, pad_pct * zone.h
    c = PRect(zone.x0 - padx, zone.y0 - pady, zone.x1 + padx, zone.y1 + pady)
    c = clamp_to_frame(c, frame_w, frame_h)
    return snap_even(c)

def choose_imgsz(crop: PRect, imgsz_min=320, imgsz_max=960) -> int:
    side = max(crop.w, crop.h)
    return int(min(max(ceil_to_multiple(side, 32), imgsz_min), imgsz_max))
```
**Why it matters:** feeding a small crop at a large `imgsz` wastes the whole point of the ROI. `imgsz` must follow the crop and be recomputed on every ROI change.

### 3.2 Overlap metrics (full-frame pixel boxes)
```python
inter    = area(B ∩ Z)
box_in   = inter / area(B)       # 0 if area(B)==0
zone_cov = inter / area(Z)
inside   = box_in >= enter_box_overlap or zone_cov >= enter_zone_cover
outside  = box_in <= exit_box_overlap and zone_cov <= exit_zone_cover
```
Defaults: enter 0.10 / 0.25, exit 0.02 / 0.02. Distinct enter/exit thresholds = hysteresis.

### 3.3 Detector call
```python
results = model.track(
    crop, persist=True, tracker=cfg.tracker_cfg,       # ALWAYS explicit
    imgsz=imgsz, conf=cfg.conf, classes=class_ids,     # ids resolved from model.names by NAME
    verbose=False)
# boxes are in crop coordinates → add (crop.x0, crop.y0) to get full-frame coordinates
```
- One model instance per camera (tracker state lives in the predictor).
- `reset_tracker()` must truly clear state (re-create tracker/predictor). Called on ROI change, reconnect, manual reset. Write a test proving IDs restart after reset (using `FakeDetector`, or a real-model smoke test marked `slow`).
- INGRAV's local tracker is `config/tracker_v01.yaml` (`kind: kalman_iou`); `track_buffer_frames ≈ lost_timeout_s × sample_fps` is counted in sampled updates, not camera frames.

### 3.4 FSM (per track)
States: `OUTSIDE → ENTERING → DETECTED → CAPTURED → EXITED`.
- ENTERING on first `inside`.
- DETECTED when ≥ `confirm_hits` of the last `confirm_window` sampled frames are `inside` and conf ≥ `conf_confirm`; create the event; request `first.jpg`.
- Unconfirmed within `confirm_timeout_s` → discard (count `rejected_candidates`, no event).
- EXITED after `exit_frames` consecutive `outside` frames, or track absent > `lost_timeout_s`, or forced close (`roi_changed`, `source_disconnected`, `shutdown`).
- Signature: `update(obs: TrackObs, ts: datetime) -> list[FsmAction]`.

### 3.5 Event manager
- One event per track id.
- **Merge window** (`merge_window_s`, default 3): a new confirmed track whose first box has IoU ≥ 0.3 with the last box of an event that closed within the window **re-opens that event** instead of creating a new one.
- Best frame: `score = conf × clamp(box_in/0.6, 0, 1) × clamp(laplacian_var/lap_ref, 0, 1)`; keep only the single best full-resolution frame in memory.
- Evidence from the **full frame** (annotated `first.jpg`, `best.jpg`; clean `crop.jpg` = bbox + 10 % margin).

### 3.6 Capture thread
- `grab()` in a tight loop; `retrieve()` only when the sampler asks.
- Latest-frame slot, drop-oldest, lock-protected; **no unbounded queues anywhere**.
- RTSP: set `OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp"` before opening (configurable).
- Reconnect back-off 1, 2, 4, 8, 16, 30 s; stall watchdog (`stall_timeout_s`, default 5).
- File sources: `loop`, `pace: realtime|max`. With `pace: max` use `VideoClock` (frame-index time).

### 3.7 Motion gate
Downscale crop (≤160 px wide) → gray → blur → absdiff vs previous; motion if changed-pixel fraction > `min_area_pct`. **Only gate when there are no active tracks.** Force an inference every `keepalive_s`.

### 3.8 ROI hot-apply
`PUT /roi` → validate → store new version → engine swaps config atomically at the next frame boundary → reset tracker → close open events with `roi_changed` → recompute crop/`imgsz`. Never mutate ROI in place while the inference loop reads it (swap an immutable object).

---

## 4. Stages, Tasks and Exit Criteria

Structure follows architecture §3. Create the repo as specified there.

### S0 — Scaffold, config, pure core
**Tasks**
1. Repo skeleton, `pyproject.toml`, `ruff`/`mypy`/pre-commit, `.gitignore`, `.env.example`, `CHANGELOG.md`, `docs/` (copy the three documents in), `docs/DECISIONS.md` (start with AGPL note).
2. `core/types.py`, `core/clock.py` (`WallClock`, `VideoClock`).
3. `core/geometry.py` with everything in §3.1–3.2 plus normalised↔pixel conversion.
4. `roi/roi_config.py` (pydantic models + validation: `0 ≤ x < 1`, `x+w ≤ 1`, `w,h ≥ 0.05`, etc.).
5. Config loader for `app.yaml`, `cameras.yaml` with `${ENV}` substitution and clear error messages.
6. Unit tests **T-01, T-02** (see `VALIDATION.md` §8.1).

**Exit (G0, part 1):** tests green; `python -m industrial_vision.main --check-config` validates config and exits cleanly.

### S1 — Camera viewer
**Tasks**
1. `FrameSource` ABC; `camera/stream.py` (RTSP/file/webcam), `camera/frame_reader.py` per §3.6.
2. Web app skeleton: `/api/cameras`, `/stream/{cam}.mjpg`, `/api/frame/{cam}.jpg`, `/api/health`; static page showing the live feed and connection state.
3. `tools/make_synthetic_clip.py` (moving rectangles on a plain background; deterministic) for CI.
4. Tests: reconnect logic with a fake source that fails on schedule (**T-10**), reader lag under slow consumer (**T-11**).

**Exit (G0):** live preview works from file, webcam and (if available) RTSP; killing/restoring the source recovers within 30 s; frame age at use stays ≤ one sample period under artificial slowdown.

### S2 — ROI editor
**Tasks**
1. `roi/roi_store.py`: versioned persistence in SQLite (`roi_configs` table per architecture §10), `get_active`, `save_new_version`, `reset_to_default`.
2. API: `GET/PUT /api/cameras/{cam}/roi`, `POST /roi/reset`, `POST /arm`, `/disarm`.
3. UI canvas editor: draw, drag-to-move, 8 resize handles, clamp to frame, numeric inputs, padding slider, thresholds, Save / Reset / Arm. Convert canvas ↔ normalised coordinates from the **displayed image size** so resizing the window never moves the zone.
4. Server overlay hidden while editing; padded-crop outline visible after save.
5. Tests **T-18** (restart persistence), **T-19** (50 concurrent PUTs, no deadlock).

**Exit (G1):** ROI can be placed anywhere from the live view, persists across restarts, is stored normalised, and the change takes effect without restarting the process. Verify at three browser window sizes.

### S3 — Detector on the ROI crop
**Tasks**
1. `Detector` ABC, `FakeDetector`, `VehicleDetector` (Ultralytics) per §3.3. Class set by name from config. Device `auto`.
2. `roi/roi_processor.py`: crop, `imgsz`, box mapping back to full frame.
3. `detection/motion_gate.py`.
4. Inference loop (sampler → crop → gate → detector) publishing `LiveState`; preview shows boxes, class, conf, crop outline, current `imgsz`, p50/p95 inference ms.
5. `tools/bench.py`: crop-vs-full-frame comparison (**T-12**) and sustained run (**T-13**); write results to `docs/BENCHMARKS.md` (hardware, versions, numbers).
6. Component test on D1/D2 clips when provided (**T-03/T-04**) — if clips are not yet available, **ask the owner** and proceed with synthetic tests only.

**Exit (G2):** live boxes appear only for vehicles inside the padded crop; nothing is inferred outside it (assert via test that the detector only ever receives the crop-sized array); bench numbers recorded; if real clips exist, recall gate in `VALIDATION.md` §9 is evaluated and reported honestly (including failure).

### S4 — Trigger, tracking, events, storage
**Tasks**
1. `events/trigger.py`, `events/state_machine.py` (pure) with tests **T-05, T-06**.
2. `detection/tracker.py` lifecycle (reset policy), `events/event_manager.py` (dedup, merge window, best frame), `events/evidence.py`.
3. `storage/database.py` schema from architecture §10, writer thread, queries; model/imgsz/tracker saved per event.
4. API: `/api/events`, `/api/events/{id}`, `/evidence/{path}` (path-traversal safe), SSE `/api/stream/events`.
5. UI: event table with thumbnails, evidence viewer, health strip.
6. Tests: **T-07** (ROI edit mid-pass), **T-08** (ID switch/occlusion with scripted `FakeDetector`), **T-09** (motion gate never suppresses a true entry), **T-16** (disk-full/permission failure), **T-20** (traversal, no credentials in logs).
7. `tools/validate.py`: replays clips with `pace: max` + `VideoClock`, compares to ground truth JSON (`VALIDATION.md` §7), prints metrics (§8.3).

**Exit (G3):** metrics in `VALIDATION.md` §9 G3 met on the provided clips (or, if clips are not yet provided, on synthetic/scripted scenarios with an explicit note that real-footage validation is pending). One event per truck pass; duplicates controlled; evidence complete.

### S5 — Plate stage (behind `plate.enabled`, default off)
**Tasks**
1. `OcrEngine` ABC; plate detector (one-class YOLO) + OCR implementation; run **only on the ROI crop while ≥1 vehicle track is active**; associate plate → track by containment; minimum plate width gate (`plate_min_width_px`, count `plate_too_small`).
2. `recognition/plate_voting.py` (pure): normaliser (uppercase, strip, positional confusable fixes, India regex, state codes), character-position weighted vote over ≥ K frames; property-based tests (**T-17**).
3. `plates` table, plate crop evidence, show plate in UI.
4. Benchmark ≥ 2 candidate plate/OCR combinations on D5 clips, record accuracy + latency + licence in `docs/DECISIONS.md`; select one.

**Exit (G4):** plate numbers appear on events when legible; OCR failure never drops the vehicle event; accuracy reported per `VALIDATION.md` §9 G4, including the `plate_too_small` rate.

### S6 — Validation, soak, release
**Tasks**
1. Run T-12, T-13, T-21 (idle vs active CPU), **T-22 two-hour soak** (RAM/thread trend flat).
2. `README.md`: install, run, configure camera, draw ROI, read events, known limitations, troubleshooting. Quick-start must work on a clean machine in < 30 min.
3. Final report `docs/V0.1_REPORT.md`: gates passed/failed, measured numbers, open risks, recommended V0.2 scope (fine-tuning if G2 failed).
4. Tag `v0.1.0`.

**Exit (G5):** all gates reported with evidence.

---

## 5. Must Not Do

- Do **not** run any model on the full frame (except inside `tools/bench.py` for the explicit comparison).
- Do **not** feed a small crop at a large `imgsz`.
- Do **not** rely on the Ultralytics default tracker; always pass the YAML.
- Do **not** use pixel ROI coordinates for storage or API.
- Do **not** use wall-clock time inside pure logic.
- Do **not** write to SQLite or disk from the inference thread.
- Do **not** create unbounded queues/lists (frames, detections, events in memory).
- Do **not** log or draw camera credentials; mask URLs.
- Do **not** claim speed-ups, accuracy or "works at night" without a measurement from `bench.py`/`validate.py`.
- Do **not** add V0.2+ features (weighbridge, PO, multi-camera, polygons, tiers, auth).
- Do **not** hard-code the COCO class id for truck; resolve by name.
- Do **not** modify the architecture silently; propose changes with reasons and wait for approval.

---

## 6. Definition of Done (every task)

- [ ] Implemented against the interfaces in the architecture; typed and documented.
- [ ] Unit tests added and passing; pure modules ≥ 90 % coverage.
- [ ] `ruff` + `mypy` clean; dependencies pinned.
- [ ] Config options documented in `docs/CONFIG.md`.
- [ ] Failure paths handled and tested (fail soft).
- [ ] Logs/metrics added where relevant.
- [ ] `CHANGELOG.md` updated; deviations recorded in `docs/DECISIONS.md`.

---

## 7. First Actions (start here)

1. Create the repository skeleton exactly as in architecture §3, add the three documents under `docs/`.
2. Implement **S0** fully (geometry first, with tests).
3. Run the test suite and `--check-config`; paste the output into your S0 report.
4. Then **stop and ask the owner** for:
   - the ROI editor choice (web canvas recommended; OpenCV window is the accepted fallback),
   - a sample RTSP URL or at least 3–5 short clips from the real camera angle (day, night, a truck stopping in the zone, two trucks close together),
   - camera facts: resolution, codec, mounting height, distance to the plate position, direction of travel,
   - the target machine's CPU/GPU/RAM,
   - which vehicle classes should be logged (truck only vs truck + bus/tanker),
   - whether this is internal evaluation only or intended for sale (licence decision).
5. Wait for confirmation before starting S1 if any answer changes the plan; otherwise proceed.

---

## 8. Reporting Template (end of each stage)

```
STAGE: S<n>
Done:        <bullets>
Stubbed:     <bullets>
Tests:       <N passed / N failed>, coverage on pure modules: <%>
Gate metrics:<measured numbers, dataset name — or "pending real footage">
Deviations:  <none | description + reason>
Risks/Blockers: <list>
Questions:   <list>
Next:        S<n+1> tasks
```
