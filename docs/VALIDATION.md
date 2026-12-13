# V0.1 — Plan Validation & Test Strategy

**Subject:** ROI-Based Vehicle Detection System (V0.1)
**Verdict:** **GO — with 10 corrections applied.** The core idea (detect only inside a user-placed box, trigger on overlap, track, log once with evidence) is sound and buildable. Several details in the working plan would have caused silent failures; they are corrected in `ARCHITECTURE_V0.1.md` and listed in §4.

---

## 1. Summary

| Question | Answer |
|---|---|
| Is the concept feasible with one CCTV feed and a CPU laptop? | Yes, at low sample rates (≈2–5 FPS) with a nano model. Must be confirmed by measurement (§8). |
| Is "detect only in the box" a real saving? | **Only if `imgsz` shrinks with the crop** (§4, C2). Decode cost is not saved. |
| Is "UniFace" the right model? | **No.** UniFace is a face-analysis library. Use Ultralytics YOLO26 (§3). |
| Is the stack licence-safe for selling? | **Not yet.** YOLO26 is AGPL-3.0 (enterprise licence available). Decide before commercial use (§5, R7). |
| Biggest technical risk? | Generic COCO "truck" class may miss/mislabel Indian trucks (tankers, tippers, covered carriers) (R1). |
| Biggest process risk? | No labelled site footage yet. Validation needs real clips from the target camera angle (§7). |

---

## 2. Method and Evidence Standard

- **Verified** = confirmed in current public documentation/package pages during this review.
- **Reasoned** = follows from how the components work; must still be tested.
- **Unverified** = assumption; has a test in §7–§8.

Nothing in this document is a measured performance number. All thresholds are *proposed starting values* to be tuned on real footage.

---

## 3. Claim Verification

| # | Claim in the working plan | Status | Finding |
|---|---|---|---|
| V1 | "Use UniFace as the model" | **Incorrect** | UniFace is an MIT-licensed *face* analysis library (face detection, recognition, landmarks, face tracking, anti-spoofing). It has no vehicle or plate model. Its own tracker wraps BYTETracker for faces. Use Ultralytics YOLO for vehicles. |
| V2 | YOLO26 exists in n/s/m/l/x sizes, NMS-free, exportable | **Verified** | Five sizes (Nano…Extra-large); end-to-end NMS-free design; exports to ONNX, OpenVINO, TensorRT, CoreML, TFLite. |
| V3 | YOLO26 licence | **Verified** | AGPL-3.0; commercial/closed deployment needs an Ultralytics enterprise licence. |
| V4 | Ultralytics tracking with ByteTrack via `tracker="bytetrack.yaml"` | **Verified** | Supported. For frames fed from your own decoder/RTSP, pass `persist=True` so IDs continue across calls; keep one tracker per camera. |
| V5 | Default tracker | **Conflicting sources** | Some documentation lists BoT-SORT as default, newer course material lists TrackTrack. **Design consequence:** always pass the tracker YAML explicitly; pin the `ultralytics` version. |
| V6 | ROI crop reduces compute | **Partially true** | Inference cost scales with model input size, not source crop size (C2). Decode cost is unchanged. |
| V7 | Indian plate detection + OCR is a solved, reusable pattern | **Verified (existence)** | Open implementations exist: *Sentry* (MIT; two-stage YOLO26 + PaddleOCR, Indian plates, temporal voting, regex validation); *fast-alpr* family (YOLOv9 plate detector + compact ONNX OCR); an Indian-plate OCR specialist model (37 M parameters). **Accuracy on our footage is unverified.** Licences of each component must be checked individually. |
| V8 | YOLO26n will detect Indian trucks reliably | **Unverified** | COCO has `truck` and `bus`; Indian goods vehicles vary widely. Test in T-03/T-04. |
| V9 | RTSP + OpenCV gives low-latency frames | **Reasoned** | OpenCV buffers frames; without a drop-oldest reader the preview and detections lag. Architecture uses a latest-frame reader. |
| V10 | CPU-only laptop can run this | **Unverified** | Plausible for nano model at low FPS; measured in §8. |

---

## 4. Corrections to the Working Plan

### C1 — Naming: UniFace → Ultralytics YOLO26
See V1. Use `yolo26n.pt`. (If "UniFace" was meant because of an earlier face-analytics project, note it detects faces only.)

### C2 — Cropping saves compute only if `imgsz` follows the crop
YOLO letterboxes its input to `imgsz`. A 640×360 crop fed at `imgsz=1280` costs the same as the whole frame and just blurs the truck by upscaling. **Fix:** `imgsz = ceil32(max(crop_w, crop_h))`, clamped to [320, 960], recomputed on every ROI change. This preserves native pixel scale *and* delivers the saving. Architecture §4.4.
*Test:* T-12 (crop-vs-full benchmark).

### C3 — The overlap formula needs a second metric, and acknowledges clipping
`Overlap = area(truck ∩ ROI) / area(truck)` breaks when:
- the truck is much larger than the ROI (ratio stays tiny while the ROI is full), and
- the model only sees the padded crop, so the truck box is *clipped* at the crop edge and the ratio is inflated.

**Fix:** compute both `box_in = inter/area(box)` and `zone_cov = inter/area(zone)`; trigger on either; use separate enter/exit thresholds (hysteresis); take evidence from the full frame, not the crop. Architecture §4.6, §7.1.
*Test:* T-05, T-06 (large truck, small ROI; hover at edge).

### C4 — Tracker state lives in crop space; frames are sparse
- Moving/resizing the ROI changes the crop, which invalidates every track → **reset tracker and close open events (`roi_changed`)** on each ROI save.
- At ~5 FPS vehicles move much further between frames than at 25 FPS → set `track_buffer` in *sampled frames* and expect ID switches → **merge window** in the event manager.
- Share one model instance between cameras and the trackers collide → one predictor per camera.
*Test:* T-07 (ROI edit mid-pass), T-08 (ID-switch/occlusion).

### C5 — Do not hard-code COCO `truck`
Class set is configurable by **name** (`[truck]`, `[truck, bus]`, `[truck, bus, car]` for debugging). Add a fine-tuning path (V0.2) if recall on site footage is below the gate. Every event stores the class so mislabels are visible.
*Test:* T-03.

### C6 — ROI editor: web canvas instead of an OpenCV window (deliberate deviation)
Reasons: (1) `opencv-python-headless` has no GUI, (2) editing remotely/over the network is common for CCTV boxes, (3) the same page becomes the dashboard, so nothing is thrown away. Cost: ~150 lines of JS. **If you prefer the OpenCV window for speed, it is an acceptable fallback; the storage format and API are identical.** Decision requested in §9.

### C7 — Plate stage runs on the ROI crop, gated by an active vehicle track
Working plan: "truck → crop truck → plate detector". Requirement stated: *plate enters the box ⇒ detect it*. Plates can be in the box before the truck box is confirmed, and a truck box clipped by the crop is a poor plate search region. **Fix:** run the plate detector on the ROI crop while any vehicle track is active, associate plate→track by containment, and enforce a minimum plate pixel width (R4). Failure of OCR never invalidates the vehicle event. Architecture §12.

### C8 — Decoding is not saved; make the other costs small
Use `grab()` continuously, `retrieve()` only on sample ticks; motion gate when idle; 2–5 FPS sampling. Never claim "the computation outside the box disappears". Architecture §6.4.

### C9 — Deterministic validation requires a clock abstraction
Replaying video faster than real time with wall-clock timestamps corrupts every time-based metric. Inject `VideoClock` for file sources. Architecture §5.2.

### C10 — Licence decision is on the critical path to commercial use
AGPL-3.0 for Ultralytics. Keep it behind the `Detector` interface; record the decision. Not a V0.1 blocker, but a blocker to selling.

---

## 5. Risk Register

| ID | Risk | Likelihood | Impact | Mitigation | Verified by |
|---|---|---|---|---|---|
| R1 | COCO `truck` misses or mislabels Indian trucks (tankers, tippers, containers, covered/loaded trucks) | **High** | High | Configurable class set; log class; fine-tune on site footage in V0.2; start labelling now | T-03, T-04 |
| R2 | Night / IR / headlight glare degrades detection | High | High | Include night clips in the test set; set per-lighting acceptance; do not claim 24 h until proven | T-04 |
| R3 | Motion gate suppresses slow or stopped vehicles | Medium | High | Gate only when no active tracks; keep-alive inference; gate recall must be 100 % on the test set | T-09 |
| R4 | Plate too small / blurred at the camera's distance | **High** | High | Place ROI where plate is large; `plate_min_width_px` gate; measure pixels-on-plate in the pilot before promising ANPR | T-14, T-15 |
| R5 | Tracker ID switches create duplicate events | Medium | Medium | Merge window; hysteresis; counted metric `events_per_true_truck` | T-08 |
| R6 | RTSP stalls / H.265 decode issues / lag | Medium | Medium | Latest-frame reader, TCP transport, stall watchdog, reconnect back-off | T-10, T-11 |
| R7 | AGPL blocks commercial deployment | Certain (if sold) | High | Decision before pilot; `Detector` abstraction | DECISIONS.md |
| R8 | CPU too slow for desired FPS on target laptop | Medium | Medium | Lower `sample_fps`, smaller `imgsz`, motion gate; measure first | T-12, T-13 |
| R9 | ROI placement by operator is poor (too small, wrong place) | Medium | Medium | Min size validation; padded crop visualised in UI; operator guidance in README | T-02 |
| R10 | Evidence privacy (people in frame) | Low–Med | Medium | Retention config; evidence stays local; no cloud | Review |
| R11 | Disk exhaustion from snapshots | Medium | Medium | Fail-soft writes; health flag; retention job (V0.2) | T-16 |
| R12 | Dependency drift (Ultralytics API/tracker defaults) | Medium | Medium | Pin versions; explicit tracker YAML | CI |

---

## 6. What the Plan Got Right (keep as-is)

- Separate **trigger zone** and **inference crop with padding** — correct and non-obvious.
- **Normalised ROI coordinates**, per-camera, persisted — correct.
- **Sampling** rather than inference on every frame.
- **State machine** (`OUTSIDE → ENTERING → DETECTED → CAPTURED → EXITED`) to prevent duplicate logging.
- **Plate as a separate second stage** so a plate failure does not void a truck detection.
- **Small, ordered build sequence** with each step independently testable.
- Honest statement that decode cost remains.

---

## 7. Test Data Requirements

Validation cannot be done on synthetic clips alone. Minimum real dataset **from the intended camera angle** (ask the user to collect before S4 exit):

| Set | Content | Minimum |
|---|---|---|
| D1 Day | Trucks of mixed types passing through the intended zone, both directions if applicable | 30 truck passes |
| D2 Night | Same, with headlights/IR | 15 truck passes |
| D3 Hard | Two trucks close together, truck stopping inside the zone, partial occlusion by another vehicle, rain/glare if available | 10 passes |
| D4 Negatives | Cars, bikes, people, empty road, shadows, auto-rickshaws/tractors if present | 30 minutes |
| D5 Plate | Clips with truck plates at gate distance; plate crops labelled with text | 50 plates |
| D6 Synthetic | Generated moving-rectangle clips (`make_synthetic_clip.py`) for CI and geometry | auto |

### Ground-truth format (`ground_truth/<clip>.json`)
```json
{
  "clip": "d1_gate_0007.mp4",
  "fps": 25,
  "roi": {"x":0.30,"y":0.40,"w":0.40,"h":0.40},
  "passes": [
    {"id":"p1","class":"truck","t_enter_s":12.4,"t_exit_s":19.8,"plate":"KA01AB1234"}
  ],
  "notes": "night, rain"
}
```
`t_enter_s` = first moment any part of the truck is inside the ROI as judged by a human; `t_exit_s` = last.

---

## 8. Test Plan

### 8.1 Unit tests (no camera, no model)
| ID | Target | Cases |
|---|---|---|
| T-01 | Geometry | Intersection (none/partial/contained/touching edge); `box_in`, `zone_cov`; crop expansion at all four frame edges; even-snap; `imgsz` selection and clamping; normalised↔pixel round-trip across resolutions (720p/1080p/4K) |
| T-02 | ROI validation | Reject out-of-range, tiny, inverted; accept boundary values |
| T-05 | Trigger | Large box / small zone path; small box / large zone path; hysteresis (no flapping when hovering around threshold) |
| T-06 | FSM | Normal pass; flicker (not confirmed → discarded); track lost → EXITED; forced close reasons; confirm_hits across window; no double events |
| T-17 | Plate voting/normaliser | Property tests: confusable chars by slot, regex, state codes; vote over noisy sequences |

### 8.2 Component / integration tests
| ID | Scenario | Pass condition |
|---|---|---|
| T-03 | **Detector recall (D1, D2)** — model alone on ROI crops | See gates G2 |
| T-04 | Day vs night split | Recall reported per condition |
| T-07 | ROI edited during a pass | Open event closed `roi_changed`; tracker reset; no crash; new version used by next frame |
| T-08 | ID switch / occlusion (D3) | `events_per_true_truck ≤ 1.1` |
| T-09 | Motion gate | Zero suppressed true entries on D1–D3 |
| T-10 | RTSP kill and restore (e.g., block port 30 s) | Reconnects ≤ 30 s; open events closed `source_disconnected`; no thread leak |
| T-11 | Reader lag | Under artificial inference slowdown, frame age at use ≤ 1 sample period; no growing latency |
| T-16 | Disk full / permission denied on evidence dir | Process survives; `snapshot_error` set; health flag raised |
| T-18 | Restart persistence | ROI (active version) restored; stale open events closed `shutdown` |
| T-19 | Concurrency | PUT ROI ×50 while running; no deadlock; final state consistent |
| T-20 | Security basics | Evidence endpoint rejects `../` traversal; credentials absent from logs/UI |

### 8.3 End-to-end replay (`tools/validate.py`)
Runs clip(s) with `pace: max` + `VideoClock`, compares emitted events with ground truth. Matching rule: an emitted event matches a true pass if their time intervals overlap and class agrees (one-to-one assignment).

**Metrics**
| Metric | Definition |
|---|---|
| Event recall | matched passes / true passes |
| Event precision | matched events / emitted events |
| Duplicate rate | emitted events ÷ matched passes − 1 |
| Entry-time error | emitted `t_enter` − true `t_enter` (median, p95) |
| False events / hour | unmatched events on D4 normalised to hours |
| Class accuracy | correct class among matched |
| Evidence completeness | events with all three images readable |
| Plate (S5) | detection rate; full-string exact match after voting; character error rate; `plate_too_small` rate |

### 8.4 Performance protocol (`tools/bench.py`)
Run on the **actual target machine**; record hardware, OS, Python/Ultralytics versions.

| ID | Measurement |
|---|---|
| T-12 | **Crop vs full-frame**: same clip, same model, (a) full frame at the `imgsz` giving the same pixel scale for the truck, (b) ROI crop with dynamic `imgsz`. Report inference ms p50/p95 and CPU %. Crop path must be faster for ROI ≤ 25 % of the frame; if not, the saving claim is removed. |
| T-13 | Sustained run at `sample_fps` ∈ {2, 5, 10}: p50/p95 inference, end-to-end latency (event timestamp vs wall clock), CPU %, RAM, dropped frames |
| T-21 | Idle vs active: CPU with motion gate on/off on an empty-road clip |
| T-22 | **2-hour soak**: RAM trend flat; no thread growth; no stalled capture; DB size and evidence growth rate recorded |

---

## 9. Acceptance Gates

Initial values; revise once real data exists. Each gate blocks the next stage.

| Gate | Stage | Criteria |
|---|---|---|
| **G0** | S0–S1 | Unit tests T-01/02 green; live preview from RTSP/file/webcam; T-10 and T-11 pass |
| **G1** | S2 | ROI draw/move/resize works in browser at 3 window sizes; saved in normalised form; survives restart (T-18); T-19 passes |
| **G2** | S3 | Detector recall ≥ 95 % on D1 (day) and ≥ 85 % on D2 (night) for truck passes; if lower → trigger V0.2 fine-tuning plan, do not proceed to claim "works" |
| **G3** | S4 | Event recall ≥ 95 % (D1), duplicate rate ≤ 10 % (D1+D3), false events ≤ 2 / hour (D4), entry-time error p95 ≤ 1.0 s, evidence completeness 100 %, T-06/07/08/09 pass |
| **G4** | S5 | Plate detection ≥ 90 % where `plate_px_width ≥ plate_min_width_px`; full-string accuracy after voting ≥ 85 % on D5 daytime; honest report of `plate_too_small` rate |
| **G5** | S6 | T-12, T-13, T-21, T-22 reported; soak clean; README quick-start works on a clean machine in < 30 min |

**V0.2 go/no-go:** G3 passed on real site footage, plus measured numbers from T-12/T-13 on the target hardware. If G2 fails, V0.2 starts with dataset labelling and fine-tuning rather than new features.

---

## 10. Open Questions for the Project Owner

1. **ROI editor:** web canvas (recommended, C6) or OpenCV window first?
2. **Camera facts:** resolution, codec (H.264/H.265), mounting height, distance to the plate position, direction of travel — these decide whether ANPR is realistic (R4).
3. **Footage:** can you collect D1–D5 clips (and rough day/night mix) from the target site or a similar gate?
4. **Target machine:** CPU/GPU/RAM of the laptop/PC that will run the pilot (sets the first benchmark).
5. **Vehicle classes:** trucks only, or also tractors/trailers/tankers/buses in the log?
6. **Licensing:** is this for internal evaluation only, or will it be sold? (Controls when C10 becomes urgent.)
7. **Timezone/retention:** `Asia/Kolkata` and how many days of evidence to keep?

---

## 11. Review Checklist (use at each stage exit)

- [ ] All tests for the stage pass; coverage target met on pure modules (geometry, trigger, FSM, voting ≥ 90 %).
- [ ] Gate metrics measured on real or declared-synthetic data, with the data set named in the report.
- [ ] No unverified performance claim in README or UI text.
- [ ] Config, ROI version and model name stored with each event.
- [ ] `ruff` and `mypy` clean; dependencies pinned.
- [ ] `CHANGELOG.md` and `docs/DECISIONS.md` updated.

---

## 12. Module 03 storage validation (current)

The V0.1 gates above describe the original detection milestone. The live
detection → storage integration is validated with the following checks. Full
detail is in [`docs/modules/MODULE_03.md`](modules/MODULE_03.md).

### 12.1 Automated gate

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests tools
.venv/bin/ruff format --check src tests tools
.venv/bin/mypy src
.venv/bin/lint-imports
```

Storage-specific tests must cover: flat plural class paths and `unknown`
fallback, crop clamping, every capture mode, policy `all|events_only|off`,
failed evidence, v1 → v2 migration, CSV idempotency/quoting/formula
guard/missing files, the storage CLI, and a synthetic-video + fake-backend
engine run that produces `cars`/`trucks` folders, SQLite rows and the combined
`detections.csv`.

### 12.2 Manual dataset gate (fake backend, no model download)

Set `DETECTION_MODEL=vehicle_fake`, `STORAGE_DETECTIONS_POLICY=all`,
`STORAGE_DETECTION_IMAGE_MODE=all`, `STORAGE_EXPORT_ON_SHUTDOWN=true`, run
`./start.sh`, then `./stop.sh` and verify:

- `data/events/detections/cars/...` and `.../trucks/...` contain non-empty
  JPEGs directly in the class folder;
- `data/detectedstuff/` was removed on 2026-12-13 on explicit request; no new files are written there;
- `ingrav-storage health` reports `"ok": true` and
  `"missing_files": {"count": 0}`;
- `ingrav-storage export` writes
  `data/events/detections/detections.csv`, and a second run is byte-identical;
- every `stored` row in the combined CSV has a non-empty `evidence_path` and
  `evidence_file_exists=yes`.

### 12.3 Failure gate

- `STORAGE_EVIDENCE_ROOT` pointing at a file, or a free-space floor above the
  actual free space, must leave detection/preview running and mark evidence
  `failed` — never `stored`.
- `STORAGE_DETECTIONS_POLICY=events_only` with no record link must write no
  detection rows or crops.
- `STORAGE_DETECTIONS_POLICY=off` must write nothing.

Real RTSP and ANPR accuracy remain **pending owner credentials/labelled
footage**; do not mark them validated from synthetic data.
