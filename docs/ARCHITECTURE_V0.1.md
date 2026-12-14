# V0.1 — ROI-Based Vehicle Detection System
## Low-Level Technical Architecture

**Status:** Build baseline for V0.1
**Companion documents:** `VALIDATION.md` (what is verified, corrected and how it is tested) · `OPENCODE_INSTRUCTIONS_V0.1.md` (build instructions)
**Supersedes for V0.1 only:** the multi-camera / tier-adaptive design in `ARCHITECTURE.md` (that design resumes at V0.3+; see §16).

---

## 1. Scope

### 1.1 What V0.1 is
One CCTV feed. One user-drawn, movable detection box (ROI). A truck is detected **only** inside that box (plus a small context margin), tracked, logged once with a timestamp and image evidence. Optionally (late in V0.1) the number plate is detected and read when it is in the box.

### 1.2 In scope
| Area | V0.1 |
|---|---|
| Video input | RTSP URL, video file, webcam index |
| Live preview | Browser (MJPEG) |
| ROI editor | Draw / move / resize on the live frame, saved per camera, survives restart |
| Detector | Ultralytics **YOLO26n** (`yolo26n.pt`), run on the ROI crop only |
| Tracking | Camera-local ByteTrack via Ultralytics |
| Trigger | Configurable overlap between vehicle box and ROI |
| Events | One event per truck pass (no duplicates), SQLite |
| Evidence | Timestamped JPEG snapshots |
| Dashboard | Live feed + event log |
| Plate (S5) | Plate detector + OCR on the ROI crop, temporal voting |

### 1.3 Out of scope (explicitly)
Weighbridge, purchase orders, multi-camera identity, tarpaulin/cargo checks, hardware tiers/governor, TensorRT/OpenVINO export, authentication, multi-user. Interfaces must not *block* these later (§16), but nothing for them is built now.

### 1.4 Design principles
1. **Do not spend inference outside the box.** (Decode cost remains — see §6.4; we never claim otherwise.)
2. **Trigger zone ≠ inference crop.** The zone is exactly what the operator drew; the crop is the zone plus padding so vehicles are not cut mid-body.
3. **Normalised coordinates everywhere.** ROI is stored as fractions (0–1) of the frame, never pixels.
4. **Pure logic is separated from I/O.** Geometry, trigger and state machine are pure functions/classes testable without a camera or a model.
5. **Evidence first.** Every event carries images and the ROI version that produced it.
6. **Fail soft.** Camera drop, disk error or model error never crash the process.

---

## 2. System Overview

```
 RTSP / file / webcam
        │
        ▼
┌─────────────────────┐   latest-frame slot (drop-oldest)
│ T1  CAPTURE THREAD  │──────────────────────────────┐
│ grab() continuously │                              │
└─────────────────────┘                              │
                                                     ▼
┌──────────────────────────────────────────────────────────────┐
│ T2  INFERENCE LOOP  (target: sample_fps, default 5)          │
│                                                              │
│  Sampler ─► retrieve() ─► ROI crop (zone + padding)          │
│               │                                              │
│               ▼                                              │
│          Motion gate ──(idle & no tracks)──► skip            │
│               │                                              │
│               ▼                                              │
│      YOLO26n.track(crop, persist=True, tracker=bytetrack)    │
│               │                                              │
│               ▼  boxes → full-frame coordinates              │
│      Trigger (overlap) ─► Per-track State Machine            │
│               │                                              │
│               ├─► Event/Evidence jobs ──► queue ─────────┐   │
│               └─► Live state (boxes, stats) ─► shared    │   │
└──────────────────────────────────────────────────────────┼───┘
                                                           ▼
                                           ┌───────────────────────────┐
                                           │ T3  WRITER THREAD         │
                                           │ SQLite (WAL) + JPEG files │
                                           └───────────────────────────┘
┌──────────────────────────────────────────────────────────────┐
│ T4  WEB SERVER (FastAPI/Uvicorn)                             │
│  MJPEG preview · ROI GET/PUT · events API · SSE · health     │
│  Single-page UI: canvas ROI editor + event log               │
└──────────────────────────────────────────────────────────────┘
```

Threads, not processes, in V0.1 (one camera; OpenCV and ONNX/Torch release the GIL in native code). Process separation is a V0.3 concern.

---

## 3. Modules (maps to the agreed structure)

```
industrial_vision/
├── pyproject.toml
├── config/
│   ├── app.yaml                  # global settings
│   └── cameras.yaml              # per-camera source + parameters
├── models/                       # weights (not committed)
├── data/                         # runtime: sqlite db, evidence (not committed)
├── src/industrial_vision/
│   ├── core/
│   │   ├── geometry.py           # Rect, intersection, overlap, crop maths (PURE)
│   │   ├── clock.py              # WallClock / VideoClock
│   │   └── types.py              # Detection, TrackObs, Event dataclasses
│   ├── camera/
│   │   ├── stream.py             # source open/reconnect/watchdog
│   │   └── frame_reader.py       # capture thread, latest-frame slot, grab/retrieve
│   ├── roi/
│   │   ├── roi_config.py         # ROIConfig model + validation + normalisation
│   │   ├── roi_processor.py      # crop computation, imgsz selection, coordinate mapping
│   │   └── roi_store.py          # persistence + versioning (SQLite)
│   ├── detection/
│   │   ├── base.py               # Detector ABC (+ FakeDetector for tests)
│   │   ├── vehicle_detector.py   # Ultralytics YOLO26 wrapper
│   │   ├── motion_gate.py        # cheap frame-difference gate
│   │   └── tracker.py            # tracker lifecycle / reset policy
│   ├── events/
│   │   ├── trigger.py            # overlap metrics + enter/exit decisions (PURE)
│   │   ├── state_machine.py      # per-track FSM (PURE)
│   │   ├── event_manager.py      # dedup/merge, best-frame selection, job emission
│   │   └── evidence.py           # snapshot composition and saving
│   ├── recognition/              # S5 only
│   │   ├── plate_detector.py
│   │   ├── plate_ocr.py
│   │   └── plate_voting.py       # normaliser + temporal consensus (PURE)
│   ├── storage/
│   │   ├── database.py           # schema, migrations, writer thread
│   │   └── queries.py
│   ├── web/
│   │   ├── app.py                # FastAPI app factory
│   │   ├── routes.py
│   │   ├── mjpeg.py
│   │   └── static/ (index.html, app.js, style.css)
│   ├── engine.py                 # wires T1–T4, owns lifecycle
│   └── main.py                   # CLI entry
├── tools/
│   ├── bench.py                  # latency / CPU / crop-vs-full benchmark
│   ├── validate.py               # replay clips vs ground truth → metrics
│   └── make_synthetic_clip.py    # moving-rectangle video for CI
└── tests/
```

---

## 4. Coordinates and Geometry (`core/geometry.py`)

### 4.1 Conventions
- Origin top-left, x → right, y → down.
- `NRect(x, y, w, h)` normalised 0–1 relative to the **frame it was drawn on**.
- `PRect(x0, y0, x1, y1)` integer pixels in the **current frame**.
- Only axis-aligned rectangles in V0.1. Storage schema carries a `shape` field so polygons can be added later without a migration.

### 4.2 ROI → pixels
```
Z  = PRect(round(x*W), round(y*H), round((x+w)*W), round((y+h)*H))     # trigger zone
```
Validation on save: `0 ≤ x < 1`, `0 ≤ y < 1`, `x+w ≤ 1`, `y+h ≤ 1`, `w ≥ 0.05`, `h ≥ 0.05`.

### 4.3 Inference crop
```
padx = pad_pct * Z.width ;  pady = pad_pct * Z.height          # default pad_pct = 0.15
C    = clamp_to_frame( Z expanded by (padx, pady) )
C    = snap to even integers (codec/stride friendly)
```
`C` is the only region ever given to the model. `offset = (C.x0, C.y0)`.

### 4.4 Model input size (**important**)
YOLO cost depends on the *input size*, not on how many source pixels were cropped. If a 640×360 crop is letterboxed up to `imgsz=1280`, inference costs the same as full-frame and the crop gains nothing. Therefore:

```
native_side = max(C.width, C.height)
imgsz       = clamp( ceil_to_multiple(native_side, 32), imgsz_min=320, imgsz_max=960 )
```
- The crop is fed at (about) native pixel scale; objects keep the pixel size they have in the source.
- `imgsz` is recomputed whenever the ROI changes.
- With the PyTorch `.pt` weights any `imgsz` works. When ONNX/OpenVINO export is added later, export with a fixed size matching the ROI class or use dynamic axes.
- If the crop is larger than `imgsz_max`, it is downscaled (log a warning: "ROI larger than imgsz_max; effective resolution reduced").

### 4.5 Detection mapping
Model returns boxes in crop coordinates → add `offset` → full-frame pixel box `B`. All trigger logic and evidence use full-frame coordinates.

### 4.6 Overlap metrics
```
inter     = area(B ∩ Z)
box_in    = inter / area(B)         # fraction of the vehicle inside the zone
zone_cov  = inter / area(Z)         # fraction of the zone covered by the vehicle
```
Why two: a truck larger than the zone has a tiny `box_in` while filling the zone (`zone_cov` high); a small vehicle inside a big zone has high `box_in` and low `zone_cov`.

**Clipping caveat:** the model cannot see beyond the crop, so `B` is clipped at the crop border and `box_in` is biased upward for vehicles extending beyond it. This is acceptable for *triggering* (a vehicle reaching the zone is the event) but `box_in` must not be treated as "fraction of the whole truck". Evidence images therefore come from the **full frame**, not the crop.

---

## 5. Frame Acquisition (`camera/`)

### 5.1 Capture thread
- OpenCV `VideoCapture` with FFmpeg backend. For RTSP set `OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp"` before opening (configurable; TCP is the safe default).
- Loop calls `grab()` continuously (keeps the decoder current and discards old frames). `retrieve()` (BGR conversion) is performed **only** when the sampler requests a frame. This avoids colour-conversion cost on frames that will never be inferred.
- A single **latest-frame slot** guarded by a lock holds `(frame_seq, capture_time, grabbed_flag)`. Slot overwrite = drop-oldest; there is no unbounded queue.
- **Reconnect:** on read failure or `stall_timeout_s` (default 5 s) without a new frame → release, back-off 1, 2, 4, 8, 16, 30 s (cap), reopen. Health state exposed as `connected | reconnecting | down`.
- **File source:** options `loop: true|false` and `pace: realtime | max`. `max` is used for validation runs (§12).
- **Webcam:** integer source.

### 5.2 Clock abstraction (`core/clock.py`)
- `WallClock`: UTC now (live sources).
- `VideoClock`: derives time from frame index ÷ FPS (or container PTS) + a configured `start_time` (file sources in validation).
- All events/state-machine code takes timestamps from the injected clock, so replays are deterministic and independent of processing speed.

### 5.3 Sampler
Wall-clock based for live sources (target period `1/sample_fps`); frame-index based for file sources in `pace: max`. Sampling never blocks the capture thread.

---

## 6. Inference Loop

### 6.1 Per-iteration algorithm
```
1. wait until next sample time
2. frame = reader.retrieve_latest()            # None → continue
3. roi = roi_store.current()                   # atomic snapshot (config + version)
4. if roi.version != last_version: reset_tracker(); close_open_events("ROI_CHANGED"); recompute crop/imgsz
5. crop = frame[C]
6. if motion_gate.enabled and no active tracks and not motion_gate.update(crop): 
       (every keepalive_s force one inference regardless) → emit idle stats; continue
7. result = detector.track(crop, imgsz, conf, classes)       # persist=True
8. boxes → full-frame coords; filter by class set and min box size
9. for each track: metrics = overlap(B, Z); events = fsm.update(track, metrics, ts)
10. event_manager handles dedup, best-frame, emits write jobs
11. publish LiveState (boxes, states, fps, latencies) for preview
```

### 6.2 Detector wrapper (`detection/vehicle_detector.py`)
```python
class Detector(ABC):
    def track(self, bgr_crop: np.ndarray, imgsz: int) -> list[Detection]: ...
    def reset_tracker(self) -> None: ...
```
Ultralytics specifics:
- `model.track(crop, persist=True, tracker=<explicit yaml>, imgsz=imgsz, conf=conf, classes=class_ids, verbose=False)`.
- **Always pass `tracker=` explicitly.** The default tracker differs between Ultralytics versions/documentation, so never rely on it.
- Resolve class ids from `model.names` by **name** (`truck`, `bus`, …) rather than hard-coding COCO indices, so fine-tuned models work.
- One model/predictor instance per camera: tracker state lives inside the predictor.
- `reset_tracker()` re-creates predictor tracker state (or the wrapper's model instance). Called on ROI change, camera reconnect, and manual reset.
- Pin `ultralytics` to a tested version in `pyproject.toml`.
- Device selection: `device: auto` → CUDA if available else CPU. Model name configurable (`yolo26n.pt` default).

### 6.3 Tracker configuration for sparse frames
Motion models and buffers assume a steady cadence. We feed ~5 FPS, not 25–30, so:
- INGRAV uses its own two-stage Kalman/IoU tracker (`kind: kalman_iou`) configured in `config/tracker_v01.yaml`; it is not Ultralytics ByteTrack. Set `track_buffer_frames` in **sampled updates** (`≈ lost_timeout_s × sample_fps`, e.g. 3 s × 5 = 15). See D-042.
- Because tracking occurs in **crop space**, any change in the crop (ROI move/resize) invalidates tracker state ⇒ reset (§6.1 step 4).
- Expect occasional ID switches; the event manager's merge window (§8.3) is the safety net.

### 6.4 Honest compute accounting
| Cost | Affected by ROI? |
|---|---|
| Network decode (H.264/H.265) of full frame | No — unavoidable in V0.1 |
| BGR conversion | Reduced (retrieve only on sample ticks) |
| Detector inference | Yes — through smaller `imgsz` (§4.4) and fewer inferences (motion gate, sampling) |
| Tracker, trigger logic | Negligible |
| JPEG encode for preview | Independent; capped FPS/size |

### 6.5 Motion gate (`detection/motion_gate.py`)
- Downscale crop to ≤160 px width, grayscale, blur; `abs(diff)` vs previous (or MOG2 background); motion = fraction of changed pixels > `motion_min_area_pct` (default 0.5 %).
- **Gate only when there are no active tracks.** While a vehicle is tracked, inference continues even if it is stationary.
- `keepalive_s` (default 2 s) forces periodic inference to defend against slow vehicles/auto-exposure.
- Gate is configurable and can be disabled; validation measures whether it ever suppressed a true entry (must be zero on the test set).

---

## 7. Trigger and State Machine (`events/`)

### 7.1 Trigger (`trigger.py`, pure)
```
is_inside(m)  = (m.box_in  >= enter_box_overlap)      # default 0.10
             or (m.zone_cov >= enter_zone_cover)      # default 0.25
is_outside(m) = (m.box_in  <= exit_box_overlap)       # default 0.02
            and (m.zone_cov <= exit_zone_cover)       # default 0.02
```
Enter and exit thresholds differ on purpose (**hysteresis**) so a vehicle hovering at the zone edge does not flap.

Optional alternative modes (`trigger.mode`): `overlap` (default) · `center` (box centre inside zone) · `bottom_center` (box bottom-centre inside zone; useful for gate cameras looking down a road).

### 7.2 Per-track FSM (`state_machine.py`, pure)
```
OUTSIDE ──inside──► ENTERING ──confirm──► DETECTED ──snapshot saved──► CAPTURED
   ▲                    │ not confirmed                                   │
   └────────────────────┘ (discard)                                       │
                                                                          ▼
                                                    any ──outside for exit_frames / track lost──► EXITED
```
| State | Entered when | Actions |
|---|---|---|
| ENTERING | first sampled frame with `is_inside` | record `t_first`, start hit window |
| DETECTED | ≥ `confirm_hits` inside-hits in last `confirm_window` sampled frames (defaults 3 of 5) with conf ≥ `conf_confirm` | create event row (status `open`), save **first** snapshot job |
| CAPTURED | first snapshot persisted | begin best-frame tracking |
| EXITED | `is_outside` for `exit_frames` consecutive sampled frames (default 3), **or** track absent > `lost_timeout_s` (default 3), **or** forced close | finalise: `t_exit`, dwell, frame count, max conf, best snapshot job |
| (discard) | ENTERING but never confirmed within `confirm_timeout_s` | no event written (counted in stats as `rejected_candidates`) |

FSM is a pure class: `update(obs: TrackObs, ts) -> list[FsmAction]`. No I/O, no clocks.

### 7.3 Best-frame selection
For every inside-frame of a confirmed track compute
```
score = conf × clamp(box_in / 0.6, 0, 1) × clamp(laplacian_var / lap_ref, 0, 1)
```
and keep the highest-scoring full frame (held in memory as one JPEG-ready array, not a growing list). At EXIT the best frame is encoded and saved. `lap_ref` is a configurable sharpness reference. Weights are tunable and validated (§12 of `VALIDATION.md`).

---

## 8. Event Manager (`events/event_manager.py`)

### 8.1 Event record
```json
{
  "event_id": 1042,
  "camera_id": "CAM_01",
  "track_id": 17,
  "class": "truck",
  "t_enter": "2026-11-11T13:42:11.280Z",
  "t_confirmed": "2026-11-11T13:42:12.080Z",
  "t_exit": "2026-11-11T13:42:19.960Z",
  "dwell_s": 8.68,
  "max_conf": 0.91,
  "inside_frames": 41,
  "bbox_best": [412, 310, 1180, 760],
  "roi_version": 3,
  "status": "closed",
  "close_reason": "exited",
  "snapshots": {"first": "…", "best": "…", "crop": "…"},
  "plate": null
}
```

### 8.2 Deduplication
1. **One event per track id** (primary).
2. **Re-entry cool-down:** after an event closes, a new candidate whose box overlaps the previous event's *last box* (IoU ≥ 0.3) within `merge_window_s` (default 3 s) is merged into the previous event (re-opened) rather than creating a new one. This absorbs tracker ID switches and brief occlusions.
3. A genuinely new truck behind the first (queue) will normally have low IoU with the last box and a different track.

### 8.3 Close reasons
`exited` · `lost` · `roi_changed` · `source_disconnected` · `shutdown`. Events closed by `roi_changed`/`source_disconnected` are kept and flagged (`close_reason`) so they are filterable in validation.

---

## 9. Evidence (`events/evidence.py`)
Per event, from the **full-resolution frame**:
| File | Content |
|---|---|
| `first.jpg` | Annotated full frame at confirmation (ROI, padded crop outline, box, track id, timestamp banner) |
| `best.jpg` | Annotated full frame of best-score moment |
| `crop.jpg` | Clean vehicle crop (bbox + 10 % margin) from the best frame, unannotated |

- Layout: `data/evidence/YYYY-MM-DD/<camera_id>/event_<id>/…` (local date in configured timezone).
- JPEG quality 90; SHA-256 stored per file.
- Writer failures (disk full, permission) are logged and surfaced in `/api/health`; the event row is still written with `snapshot_error`.
- Camera credentials are never drawn on images or logged (URLs are masked in logs).

---

## 10. Storage (`storage/`)

SQLite, WAL mode, single writer thread consuming a queue (inference loop never touches the DB).

```sql
CREATE TABLE cameras (
  camera_id TEXT PRIMARY KEY,
  name TEXT,
  source_masked TEXT,
  created_at TEXT
);

CREATE TABLE roi_configs (
  roi_id INTEGER PRIMARY KEY AUTOINCREMENT,
  camera_id TEXT NOT NULL REFERENCES cameras(camera_id),
  version INTEGER NOT NULL,
  shape TEXT NOT NULL DEFAULT 'rect',          -- rect now; polygon later
  x REAL NOT NULL, y REAL NOT NULL, w REAL NOT NULL, h REAL NOT NULL,
  frame_w INTEGER, frame_h INTEGER,            -- frame size when drawn (audit only)
  pad_pct REAL NOT NULL,
  enter_box_overlap REAL NOT NULL, enter_zone_cover REAL NOT NULL,
  exit_box_overlap REAL NOT NULL,  exit_zone_cover REAL NOT NULL,
  enabled INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  is_active INTEGER NOT NULL DEFAULT 1,
  UNIQUE(camera_id, version)
);

CREATE TABLE events (
  event_id INTEGER PRIMARY KEY AUTOINCREMENT,
  camera_id TEXT NOT NULL,
  track_id INTEGER NOT NULL,
  class TEXT NOT NULL,
  t_enter TEXT NOT NULL, t_confirmed TEXT, t_exit TEXT,
  dwell_s REAL, max_conf REAL, inside_frames INTEGER,
  bbox_best_json TEXT,
  roi_version INTEGER NOT NULL,
  status TEXT NOT NULL,                         -- open | closed
  close_reason TEXT,
  model_name TEXT, imgsz INTEGER, tracker TEXT, -- reproducibility
  snapshot_error TEXT
);
CREATE INDEX idx_events_cam_time ON events(camera_id, t_enter);

CREATE TABLE evidence (
  evidence_id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL REFERENCES events(event_id),
  kind TEXT NOT NULL,                           -- first | best | crop
  path TEXT NOT NULL, sha256 TEXT, created_at TEXT
);

CREATE TABLE plates (                           -- S5
  plate_id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER NOT NULL REFERENCES events(event_id),
  text_raw TEXT, text_final TEXT, confidence REAL,
  frames_used INTEGER, valid_format INTEGER,
  crop_path TEXT, created_at TEXT
);

CREATE TABLE health_samples (                   -- 1 row / 10 s
  ts TEXT, camera_id TEXT, state TEXT,
  sample_fps REAL, infer_p50_ms REAL, infer_p95_ms REAL,
  frames_dropped INTEGER, inferences_skipped INTEGER, cpu_pct REAL, ram_mb REAL
);
```

All timestamps stored as UTC ISO-8601 with milliseconds; UI converts to the configured timezone (default `Asia/Kolkata`).

---

## 11. Web Layer (`web/`)

### 11.1 Endpoints
| Method & path | Purpose |
|---|---|
| `GET /api/cameras` | list cameras + connection state |
| `GET /stream/{cam}.mjpg` | annotated live preview (≤ `preview_fps`, ≤ `preview_width`) |
| `GET /api/frame/{cam}.jpg` | latest raw frame (still, for ROI editing) |
| `GET /api/cameras/{cam}/roi` | active ROI + parameters |
| `PUT /api/cameras/{cam}/roi` | validate → store new version → hot-apply |
| `POST /api/cameras/{cam}/roi/reset` | restore default ROI |
| `POST /api/cameras/{cam}/arm` / `disarm` | enable/disable detection |
| `GET /api/events?limit=&before=&camera=` | event list |
| `GET /api/events/{id}` | event detail + evidence URLs |
| `GET /evidence/{path}` | static evidence files (path-traversal safe) |
| `GET /api/stream/events` | Server-Sent Events: new/closed events |
| `GET /api/health` | engine state, FPS, latency percentiles, errors |

`PUT roi` body:
```json
{ "x":0.32,"y":0.41,"w":0.28,"h":0.35,
  "pad_pct":0.15,
  "enter_box_overlap":0.10,"enter_zone_cover":0.25,
  "exit_box_overlap":0.02,"exit_zone_cover":0.02,
  "enabled":true }
```
Server responds with the stored version number. The engine swaps config at the next frame boundary (atomic reference swap under a lock).

### 11.2 UI (single page, no build step required)
- `<img src="/stream/CAM_01.mjpg">` as the video layer; transparent `<canvas>` overlay for the editable ROI rectangle.
- Interactions: drag inside = move; 8 handles = resize; clamp to frame; numeric inputs and a padding slider; **Save**, **Reset**, **Arm/Disarm**.
- Canvas coordinates convert to normalised coordinates using the displayed image size, so window resizing never moves the zone.
- While editing, the server's own ROI overlay is hidden (avoid double drawing); after saving, the overlay returns.
- Event log table (time, track, class, dwell, thumbnail) updated via SSE; click opens evidence viewer.
- Health strip: connection state, sample FPS, p95 latency, current tracks, `imgsz`, crop size.

### 11.3 Preview
Server-side annotated frames (boxes, track id, FSM state, padded crop outline, ROI) encoded at JPEG q≈70, ≤ 10 FPS, width ≤ 960. The preview thread reads the latest frame and last published `LiveState`; it never triggers extra decode and never blocks inference.

---

## 12. Plate Stage (S5, behind `plate.enabled`)

Goal: read the plate when it is **in the box**, even if the whole truck is not yet confirmed.

```
Gate: run only while ≥1 vehicle track is ENTERING/DETECTED/CAPTURED
Region: the inference crop C (not the whole frame)
Stage 1: plate detector (separate small YOLO, 1 class) on C        → plate boxes
Associate: plate belongs to the vehicle track whose box contains the plate centre
           (else: attach to nearest ENTERING track; else buffer ≤ 1 s and retry)
Stage 2: plate crop → quality gate (min width px, blur) → perspective fix → OCR
Voting: per-track list of (text, conf); character-position weighted vote over ≥ K frames
Output: text_final, confidence, frames_used, valid_format; best plate crop saved
```
- **Minimum legibility:** plate crop width below `plate_min_width_px` (default 80; to be validated) is skipped and counted as `plate_too_small` — the correct fix is ROI placement / camera zoom, not a bigger model.
- **Format validation (India):** normalise (uppercase, strip spaces), positional character correction (`0/O, 1/I, 8/B, 5/S, 2/Z` by letter-vs-digit slot), regex for the standard `SS NN S{1,3} NNNN` pattern, state-code check; BH-series and non-standard plates flagged `valid_format = 0` rather than discarded.
- **Failure isolation:** OCR failure never invalidates the vehicle event; plate stays `null` with a reason.
- **Candidate components (benchmark in S5, choose by measured accuracy/latency on *our* clips; check each licence):** a one-class YOLO plate detector fine-tuned on Indian plates; OCR via PaddleOCR PP-OCRv5 or a lightweight plate-specific ONNX recogniser (`fast-plate-ocr`/`fast-alpr` family). Reference implementation worth reading: the MIT-licensed *Sentry* repository (YOLO26 + PaddleOCR, Indian plates, temporal voting).
- Plate model licence/weights provenance must be recorded in `docs/DECISIONS.md`.

---

## 13. Configuration

`config/app.yaml`
```yaml
timezone: Asia/Kolkata
data_dir: ./data
web: { host: 0.0.0.0, port: 8000, preview_fps: 10, preview_width: 960 }
logging: { level: INFO, json: true }
```

`config/cameras.yaml`
```yaml
cameras:
  - id: CAM_01
    name: Main gate
    source:
      type: rtsp                 # rtsp | file | webcam
      url: ${CAM_01_URL}         # from environment; never committed
      rtsp_transport: tcp
      stall_timeout_s: 5
      # file only: loop: true, pace: realtime|max, start_time: "2026-11-11T09:00:00Z"
    detector:
      model: models/weights/vehicle_yolo26n.pt
      device: auto
      tracker_cfg: config/tracker_v01.yaml
      classes: [truck]           # names, resolved via model.names; try [truck, bus]
      conf: 0.35
      imgsz_min: 320
      imgsz_max: 960
    sampling:
      sample_fps: 5
      motion_gate: { enabled: true, min_area_pct: 0.5, keepalive_s: 2 }
    events:
      confirm_hits: 3
      confirm_window: 5
      confirm_timeout_s: 2
      exit_frames: 3
      lost_timeout_s: 3
      merge_window_s: 3
      min_box_px: 40
    default_roi: { x: 0.30, y: 0.40, w: 0.40, h: 0.40, pad_pct: 0.15 }
    plate: { enabled: false }
```
Environment variable substitution (`${VAR}`) for secrets. `pydantic` validates at start-up; invalid config → clear error, non-zero exit.

---

## 14. Concurrency, Failure and Edge Cases

| Situation | Behaviour |
|---|---|
| RTSP drop / stall | Capture thread reconnects with back-off; open events closed `source_disconnected`; tracker reset |
| Inference slower than `sample_fps` | Sampler takes the *latest* frame (older ones are dropped); `frames_dropped` counted; never builds a backlog |
| ROI edited during an open event | Close with `roi_changed`; reset tracker; new version number |
| Two trucks in the zone | Separate tracks → separate events; merge rule prevents false merging unless boxes overlap heavily |
| Truck larger than zone | `zone_cov` trigger path handles it |
| Truck stops inside the zone | Active track keeps inference on; one event, long dwell; no repeats |
| Track ID switch mid-pass | Merge window re-opens the previous event |
| ROI touches frame edge | Padding clamped; crop may be asymmetric; geometry unit-tested |
| Very small ROI | Rejected by validation (`w,h ≥ 0.05`) |
| Night / IR / glare | Logged as known risk; handled by validation dataset, not by code in V0.1 |
| Disk full | Evidence write fails soft; event row kept with `snapshot_error`; health flag |
| Process restart | ROI loaded from DB (active version); open events from previous run closed `shutdown` at start-up |
| Model file missing | Clear error at start-up; web UI still serves camera view and states "detector unavailable" |

Shutdown: signal → stop sampler → drain writer queue → close open events (`shutdown`) → join threads (timeout 10 s).

---

## 15. Performance Targets (proposed — to be confirmed by measurement, see `VALIDATION.md` §8)

| Metric | Proposed target |
|---|---|
| Sample rate | 5 FPS default (configurable 1–15) |
| Entry → event row latency | ≤ 2 s after the vehicle reaches the confirm condition |
| Preview latency | ≤ 1.5 s behind live |
| Inference p95 on a CPU-only laptop, `yolo26n`, ROI crop | Measured baseline; must be lower than full-frame inference at matching pixel scale |
| Idle CPU (no motion, no tracks) | Substantially below active CPU (measured) |
| Memory | Stable over a 2-hour soak (no growth trend) |

These are starting hypotheses, not promises. No figure is to be quoted outside the project until `tools/bench.py` has produced it on the target machine.

---

## 16. Forward Compatibility (do not build now; do not block)

- `Detector`, `OcrEngine`, `FrameSource` are interfaces → later swap Ultralytics for another licence-compatible detector, or add TensorRT/OpenVINO runtimes.
- ROI `shape` field → polygons/multi-ROI per camera.
- `camera_id` on every table/event → multi-camera.
- `events` carries `model_name`, `imgsz`, `tracker` → reproducibility; later tier governor.
- Event bus is an in-process interface (`publish(event)`) → MQTT later.
- Event → "truck session" linkage (plate + time) is the hook for V0.3 weighbridge/PO work.

---

## 17. Licensing Note
Ultralytics YOLO code/weights are AGPL-3.0 (an enterprise licence is available). Acceptable for prototyping and internal evaluation. A decision is required **before** distributing or selling this to a factory; keep Ultralytics isolated behind `Detector` so replacement is a one-module change. Record the decision in `docs/DECISIONS.md`.

---

## 18. Build Order (maps to opencode stages S0–S6)

| Stage | Deliverable |
|---|---|
| S0 | Scaffold, config, geometry, clock, types, tests |
| S1 | Camera viewer (capture thread, reconnect, MJPEG preview, health) |
| S2 | ROI editor + persistence + versioning |
| S3 | Detector on ROI crop (dynamic `imgsz`), overlay, bench tool |
| S4 | Trigger, tracking, FSM, event manager, SQLite, evidence, event log UI |
| S5 | Plate detection + OCR + voting (flagged) |
| S6 | Validation harness, soak test, README, V0.1 tag |
