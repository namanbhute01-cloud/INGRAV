# Configuration

Configuration is YAML validated by pydantic v2 at start-up. Three files are
read from the directory passed to `--config-dir` (default `./config`):

- `app.yaml` — global settings
- `cameras.yaml` — one entry per camera
- `anpr.yaml` — Module 02 detector/OCR, quality, dedupe and privacy settings

Every value can be substituted from the environment with `${NAME}` or
`${NAME:-default}`. The substitution works inside strings, nested mappings and
lists. A missing variable without a default is a startup error; values are
never echoed in error messages.

Both entrypoints load `.env` from the working directory before reading the
YAML. Shell-exported variables take precedence over the file. Copy
`.env.example` to `.env` (gitignored) to configure a source once:

```bash
cp .env.example .env
```

Paths such as `data_dir`, `models/weights/vehicle_yolo26n.pt` and
`config/tracker_v01.yaml` are interpreted relative to the process working
directory (normally the repository root).

---

## `app.yaml`

```yaml
timezone: Asia/Kolkata
data_dir: ./data
web:
  host: 0.0.0.0
  port: 8010
  preview_fps: 10
  preview_width: 960
logging:
  level: INFO      # DEBUG | INFO | WARNING | ERROR | CRITICAL
  json: true       # structured JSON logs
```

| Key | Type | Default | Notes |
|---|---|---|---|
| `timezone` | IANA name | `Asia/Kolkata` | Used for evidence folder dates and UI display. Must exist in the system tz database. |
| `data_dir` | path | `./data` | Runtime database and evidence. Must not be empty. |
| `web.host` | string | `0.0.0.0` | Bind address. |
| `web.port` | int | `8010` | 1–65535. Override per run with `--port`. |
| `web.preview_fps` | int | `10` | MJPEG preview cap; 1–30. |
| `web.preview_width` | int | `960` | Preview downscale width; 160–3840. |
| `logging.level` | enum | `INFO` | Root log level. |
| `logging.json` | bool | `true` | One JSON object per line when true. |

### Separate operator dashboard

The React dashboard in `../dashboard/` is a separate application. Its
read-only API lives under `/api/dashboard/` and reuses the same engine and
SQLite store. Cross-origin calls from the dashboard dev or preview server are
allowed only for the origins named in `INGRAV_DASHBOARD_ORIGINS`
(comma-separated, no wildcard):

```bash
INGRAV_DASHBOARD_ORIGINS=http://localhost:8081,http://127.0.0.1:8081
```

The default allows local ports 8080, 8081 and 4173. Put the dashboard and API
on one origin (for example behind a reverse proxy) and leave the variable
empty to disable CORS entirely.

---

## `cameras.yaml`

```yaml
cameras:
  - id: C01
    name: Gate Front
    role: gate_entry            # gate_entry | side_view | rear_view | weighbridge
    enabled: true
    source:
      type: "${CAM_01_SOURCE_TYPE:-file}"                    # rtsp | file | webcam | image_dir | url | push
      url: "${CAM_01_SOURCE_URL:-data/samples/sample.mp4}"
      rtsp_transport: "${CAM_01_RTSP_TRANSPORT:-tcp}"        # rtsp only
      stall_timeout_s: 5
      loop: true                 # file only
      pace: realtime             # file only: realtime | max
      start_time: null           # file only: ISO-8601 for VideoClock
    detector:
      backend: "${DETECTION_BACKEND:-yolo}"
      model: "${DETECTION_MODEL:-vehicle_yolo26n}"
      device: "${DETECTION_DEVICE:-auto}"
      tracker_cfg: config/tracker_v01.yaml
      classes: "${DETECTION_CLASSES:-truck,bus,car}"
      conf: "${DETECTION_CONF:-0.35}"
      imgsz_min: 320
      imgsz_max: 960
    sampling:
      sample_fps: 5
      motion_gate:
        enabled: true
        min_area_pct: 0.5
        keepalive_s: 2
    events:
      confirm_hits: 3
      confirm_window: 5
      confirm_timeout_s: 2
      exit_frames: 3
      lost_timeout_s: 3
      merge_window_s: 3
      merge_iou: 0.3
      min_box_px: 40
      lap_ref: 100.0
      best_box_in_ref: 0.6
      evidence_crop_margin_pct: 0.10
    default_roi:
      x: 0.30
      y: 0.40
      w: 0.40
      h: 0.40
      pad_pct: 0.15
    plate:
      enabled: false
    zone:
      id: factory_entry
      direction: inbound        # inbound | outbound | both
```

### Camera identity

| Key | Required | Notes |
|---|---|---|
| `id` | yes | Starts with a letter; letters, digits, `_`, `-`; max 64; unique across cameras. Used in API paths, database rows and evidence folders. |
| `name` | yes | Human-readable label. |
| `role` | no | Semantic role (`gate_entry`, `side_view`, `rear_view`, `weighbridge`). The first gate-entry camera to see a visit owns the transaction id; later cameras update it. Roles are labels, not permission to auto-merge identities. |
| `enabled` | no | `false` skips the camera: no reader, worker, model run or ANPR thread starts. Default `true`. |
| `zone` | no | `{id, direction}` describing the physical zone; `direction` is `inbound`, `outbound` or `both`. |

### `source`

| Key | Type | Default | Validation |
|---|---|---|---|
| `type` | `rtsp` / `file` / `webcam` / `image_dir` / `url` / `push` | required | Selects the reader implementation. |
| `url` | string or int | `null` | RTSP: `rtsp://` or `rtsps://`. File: path or URL. Webcam: integer index, numeric string, or `/dev/videoN`. |
| `rtsp_transport` | `tcp` / `udp` | `tcp` | Set before opening an RTSP capture. |
| `stall_timeout_s` | float > 0 | `5.0` | Watchdog threshold before reconnect. |
| `loop` | bool | `true` | File source restarts at EOF. |
| `pace` | `realtime` / `max` | `realtime` | `max` is for deterministic validation with `VideoClock`. |
| `start_time` | ISO-8601 / null | `null` | Naive values are treated as UTC; converted to UTC. |

The shipped `cameras.yaml` reads all three source fields from the environment,
so one `.env` file selects the feed without editing YAML:

```dotenv
# C01 gate front (prefixes CAM_01_* remain the stable environment names)
CAM_01_SOURCE_TYPE=file
CAM_01_SOURCE_URL=data/samples/sample.mp4

# C03 side view
CAM_03_SOURCE_TYPE=file
CAM_03_SOURCE_URL=data/samples/sample.mp4

# RTSP / IP / CCTV
# CAM_01_SOURCE_TYPE=rtsp
# CAM_01_SOURCE_URL=rtsp://user:pass@camera.local:554/stream1

# recorded video
# CAM_01_SOURCE_TYPE=file
# CAM_01_SOURCE_URL=/home/me/videos/truck_gate.mp4
```

The shipped `cameras.yaml` declares four cameras — `C01` gate front
(`gate_entry`), `C03` side view (`side_view`), `C07` rear view (`rear_view`) and
`C09` weighbridge (`weighbridge`) — and reads each source from its
`CAM_0x_*` prefix. Set `enabled: false` on a camera that is not installed yet;
no worker or model run starts for it.

### `detector`

| Key | Default | Validation |
|---|---|---|
| `backend` | `none` | `none` \| `mirage` \| `yolo` \| `fake`. Only non-`none` backends start a live worker. |
| `model` | `models/weights/vehicle_yolo26n.pt` | Non-empty; registry id or weights path. |
| `device` | `auto` | Passed to Ultralytics; `auto` means CUDA if available, else CPU. |
| `tracker_cfg` | `config/tracker_v01.yaml` | Per-camera tracker YAML; validated at `--check-config` and passed explicitly to `track()`. |
| `classes` | `[truck]` (shipped default `[truck, bus, car]`) | Names resolved via `model.names`; non-empty, unique. |
| `conf` | `0.35` (shipped default `0.10`) | Strictly between 0 and 1. |
| `imgsz_min` | `320` | Multiple of 32; ≤ `imgsz_max`. |
| `imgsz_max` | `960` | Multiple of 32. |

`backend` selects the live detector used by the web engine
(`none` disables the live path, `mirage` / `yolo` / `fake` build through Module
01). The shipped `cameras.yaml` reads the selection and the monitoring defaults
from the environment:

```yaml
detector:
  backend: "${DETECTION_BACKEND:-yolo}"
  model: "${DETECTION_MODEL:-vehicle_yolo26n}"
  device: "${DETECTION_DEVICE:-auto}"
  tracker_cfg: config/tracker_v01.yaml
  classes: "${DETECTION_CLASSES:-truck,bus,car}"
  conf: "${DETECTION_CONF:-0.35}"
  imgsz_min: 320
  imgsz_max: 960
```

The operator-facing **monitoring policy** — the classes that should be
watched and the minimum detection score — is a per-camera setting edited
through the web UI or API:

- `GET /api/cameras/{camera_id}/monitor` — current policy.
- `PUT /api/cameras/{camera_id}/monitor` — body `{"classes": ["truck"], "conf": 0.25}`.
  Classes are open-vocabulary labels; an empty list means "monitor all objects".

The policy is applied live to the detection worker; changing it never restarts
the worker and never triggers a tracker reset by itself.

`imgsz` is recomputed from the padded crop with
`clamp(ceil32(max(crop_w, crop_h)), imgsz_min, imgsz_max)`.

### `config/tracker_v01.yaml` (per-camera tracker)

The local tracker is INGRAV's own two-stage Kalman/IoU implementation
(`kind: kalman_iou`), ByteTrack-inspired but not Ultralytics ByteTrack and not
AGPL tracker code. High-confidence detections are associated first; the second
stage uses lower-confidence detections to recover recently missed tracks.

```yaml
kind: kalman_iou            # kalman_iou (default) | iou (legacy stopgap)
iou_threshold: 0.30         # high-confidence association
low_iou_threshold: 0.20     # low-confidence recovery
high_conf: 0.50             # split between the two stages
new_track_threshold: 0.35   # minimum score to start a track
track_buffer_frames: 15     # sampled updates, not camera frames
max_age_s: 120.0            # hard cap on track lifetime
process_noise: 0.05         # Kalman process noise
```

`track_buffer_frames` is counted in **sampled updates**. At `sample_fps: 5`,
15 updates ≈ 3 s, matching `events.lost_timeout_s`. If sampling changes,
recompute it as `lost_timeout_s * sample_fps`. All numeric values are
provisional starting points, not accuracy claims; tune only against labelled
site footage. `--check-config` validates every camera's tracker file and exits
`2` on an error naming the camera.

### `sampling`

| Key | Default | Validation |
|---|---|---|
| `sample_fps` | `5` | 1–15. Sampling target, not camera FPS. |
| `motion_gate.enabled` | `true` | Gate only when no active tracks. |
| `motion_gate.min_area_pct` | `0.5` | > 0 and ≤ 100; percent of downscaled crop pixels changed. |
| `motion_gate.keepalive_s` | `2` | ≥ 0; periodic forced inference. |

### `events`

| Key | Default | Validation |
|---|---|---|
| `confirm_hits` | `3` | ≥ 1 and ≤ `confirm_window`. |
| `confirm_window` | `5` | ≥ 1. |
| `confirm_timeout_s` | `2` | > 0. |
| `exit_frames` | `3` | ≥ 1. |
| `lost_timeout_s` | `3` | > 0. |
| `merge_window_s` | `3` | ≥ 0. |
| `merge_iou` | `0.3` | 0–1. |
| `min_box_px` | `40` | ≥ 0. |
| `lap_ref` | `100` | > 0; sharpness reference for best-frame scoring. |
| `best_box_in_ref` | `0.6` | > 0 and ≤ 1; normalises `box_in` in the score. |
| `evidence_crop_margin_pct` | `0.10` | 0–1; margin around the vehicle for `crop.jpg`. |

### `default_roi`

Normalised to the frame; never pixels.

| Key | Default | Validation |
|---|---|---|
| `x`, `y` | required | `0 ≤ value < 1`. |
| `w`, `h` | required | `≥ 0.05`; `x+w ≤ 1`; `y+h ≤ 1`. |
| `pad_pct` | `0.15` | 0–1. Padding is a fraction of the zone size. |
| `enter_box_overlap` | `0.10` | 0–1. |
| `enter_zone_cover` | `0.25` | 0–1. |
| `exit_box_overlap` | `0.02` | 0–1; ≤ `enter_box_overlap`. |
| `exit_zone_cover` | `0.02` | 0–1; ≤ `enter_zone_cover`. |
| `enabled` | `true` | Arms detection. |
| `shape` | `rect` | Reserved for polygons. |

Enter and exit are deliberately different (hysteresis). A vehicle between the
two thresholds is neither entering nor exiting, so the state does not flap.

### `plate`

| Key | Default | Notes |
|---|---|---|
| `enabled` | `false` | Reserved camera-level plate switch; Module 02 is enabled by `anpr.enabled` in `config/anpr.yaml`. Keep ANPR disabled until labels and measurements exist. |

### Multi-camera topology

`cameras.yaml` also declares the physical camera graph and the association
policy. The keys are validated at start-up for the association service in
`capabilities/tracking/association.py`; a bounded `TrackletBuilder` turns local
tracks into closed tracklets, `TrackletJournal` persists them append-only and
`MultiCameraCoordinator` turns a gate-entry truck tracklet into exactly one
`INV-` visit. Under the default `review_only` mode later cameras only persist
pending candidates; an operator accept (or a validated `auto_strict` outcome)
links one to the existing record. There is no automatic merge and no global
identity across separate visits.

```yaml
camera_network:
  transitions:
    - {from: C01, to: C03, min_travel_s: 15, max_travel_s: 60}
    - {from: C03, to: C07, min_travel_s: 15, max_travel_s: 60}
    - {from: C07, to: C09, min_travel_s: 15, max_travel_s: 60}

overlap_groups:
  - cameras: [C01, C03]
  - cameras: [C03, C07]

multicamera:
  association_mode: review_only   # off | review_only | auto_strict
  plate_match_min_conf: 0.60      # provisional; both reads must meet it to auto-link
  ambiguity_margin: 0.05          # near-tied candidates are never auto-linked
  max_candidates: 10
  visit_close_after_s: 21600      # 6 h; 0 disables timeout closure
```

| Key | Meaning |
|---|---|
| `camera_network.transitions` | Directed edges in the expected travel order with a plausible travel-time window. A vehicle seen outside the window must not be auto-linked. |
| `overlap_groups` | Cameras whose fields of view overlap; only these may use close-range spatial association. |
| `multicamera.association_mode` | `off` disables suggestions; `review_only` (default) produces candidates and never merges; `auto_strict` is reserved for deployments where every hard gate has been validated. |
| `multicamera.plate_match_min_conf` | Minimum confidence for **both** plate reads before an exact match may auto-link. Provisional, not a measured accuracy value. |
| `multicamera.ambiguity_margin` | If the top two candidates score within this margin, none may auto-link. |
| `multicamera.max_candidates` | Upper bound on suggestions returned for one tracklet. |
| `multicamera.visit_close_after_s` | Close an open visit after this many seconds without a new sighting. `0` disables timeout closure. Closure is administrative: the record keeps its checklist-derived status and no exit time is invented. Shipped value is `21600` (6 h), provisional until measured. |

Travel times are placeholders until measured on site. One gate-entry event
creates one `INV-` transaction; later cameras update that transaction instead
of creating a second one. An open visit with no new sighting for
`multicamera.visit_close_after_s` is closed by the live engine; that timeout is
administrative and does not verify the record or invent an exit time. Ambiguous
identities are never auto-merged.

Association rules implemented in the pure service:

- same-camera tracklets are never cross-associated (the local merge window owns
  that case);
- only a configured directed transition or an overlapping view may produce a
  candidate; travel time must fall inside its window;
- a known class mismatch or a conflicting confident plate rejects the pair;
- an edit-distance-one plate is ambiguous and never auto-linked;
- simultaneous overlapping views carry no travel-time evidence and never
  auto-link;
- `review_only` only ever suggests. `auto_strict` may auto-link only an exact
  plate match with both reads at or above `plate_match_min_conf` and one clearly
  best candidate (the ranking margin blocks near-ties; a plate shared by more
  than one prior tracklet also blocks auto-linking);
- the candidate score is a ranking heuristic, not a probability or accuracy
  value.

---

## `anpr.yaml`

```yaml
anpr:
  enabled: false
  profile: standard        # lite | standard | accurate
  detector: { backend: fast_alpr, conf: 0.30, imgsz_min: 320, imgsz_max: 640 }
  ocr:      { backend: fast_plate_ocr, variant: null, min_conf: 0.30,
              fallback: null, fallback_below: 0.55, fallback_min_conf: 0.30 }
  search:   { vehicle_pad_pct: 0.05, vertical_band: null }
  quality:  { min_width_px: 64, min_height_px: 16, min_sharpness: 40,
              brightness: [40, 220], aspect: [1.5, 6.5] }
  schedule: { detect_every_n_samples: 1, ocr_min_interval_s: 0.30,
              max_ocr_per_track: 15, stop_after_confirmed_extra: 2 }
  consensus: { min_frames: 3, min_agreement: 0.60, min_weight: 1.2,
               char_vote: true, buffer_cap: 40, stop_after_confirmed_extra: 2 }
  registry: { dedupe_window_s: 900, flag_edit_distance: 1 }
  evidence: { save_plate_crop: true, save_vehicle_crop: true, jpeg_quality: 90 }
  privacy:  { log_plate_text: false, retention_days: 90 }
```

| Key | Default | Notes |
|---|---|---|
| `enabled` | `false` | `false` starts no ANPR worker/retention thread and every `/api/plates*` or `/api/anpr*` route returns 404; preview, detection and ROI are unchanged. |
| `profile` | `standard` | Reserved profile label (`lite`/`accurate`/`auto` arrive later). |
| `detector.backend` | `fast_alpr` | `fast_alpr`, `mirage` or `fake`; imported lazily. |
| `ocr.backend` | `fast_plate_ocr` | `fast_plate_ocr`, `rapidocr` or `fake`; imported lazily. |
| `ocr.fallback` | `null` | Optional second OCR engine. `null` disables the cascade. When set (for example `rapidocr`), it runs only if the primary result is empty, raises, or scores below `ocr.fallback_below`. |
| `ocr.fallback_below` | `0.55` | Primary confidence trigger. Provisional and unmeasured; tune on labelled plate crops, never on the test split. |
| `ocr.fallback_min_conf` | `0.30` | Minimum fallback confidence; must be ≤ `fallback_below`. |
| `registry.dedupe_window_s` | `900` | Exact re-entry inside the window merges; near matches are only flagged. |
| `registry.flag_edit_distance` | `1` | Edit distance that sets `possible_duplicate_of`; never auto-merges. |
| `privacy.log_plate_text` | `false` | Plate text is never logged at INFO by the application. |
| `privacy.retention_days` | `90` | Rows and evidence older than this are purged at startup and daily. |

The cascade never merges or votes two engines' text: it returns the stronger
acceptable reading, and a missing/broken fallback logs a warning while the
primary engine keeps working. The `anpr-rapid` extra installs the fallback
runtime.

Relative paths (`data_dir`, `models/...`) resolve from the process working
directory. The shipped file keeps `enabled: false` because detector/OCR choice
and accuracy remain pending owner footage (see `docs/DECISIONS.md`).

---

## Module 03 storage (`.env`)

Storage is configured directly from the environment (`.env` is loaded before
the YAML). `STORAGE_*` values are validated once at start-up; an invalid value
names the variable and never prints its value. Paths are relative to the
process working directory unless absolute.

```dotenv
STORAGE_BACKEND=sqlite
STORAGE_DB_PATH=data/industrial_vision.db
STORAGE_EVIDENCE_ROOT=data/events
STORAGE_EXPORT_ROOT=data/exports
STORAGE_IMAGE_FORMAT=jpg
STORAGE_IMAGE_QUALITY=90
STORAGE_DETECTIONS_POLICY=all
STORAGE_DETECTION_IMAGE_MODE=first
STORAGE_DETECTION_LAYOUT=class_first
STORAGE_SAVE_DETECTION_CROPS=true
STORAGE_SAVE_ANNOTATED_FRAMES=false
STORAGE_CAPTURE_INTERVAL_S=2
STORAGE_MAX_IMAGES_PER_TRACK=100
STORAGE_CSV_AUTO_EXPORT=false
STORAGE_EXPORT_ON_SHUTDOWN=true
STORAGE_MIN_FREE_GB=5
STORAGE_DRIVE_ENABLED=false
STORAGE_DRIVE_CREDENTIALS_FILE=data/credentials/google_oauth_client.json
STORAGE_DRIVE_TOKEN_FILE=data/credentials/google_token.json
STORAGE_DRIVE_ROOT_FOLDER_ID=
STORAGE_DRIVE_ACCOUNT_EMAIL=datastorage846@gmail.com
STORAGE_DRIVE_UPLOAD_INTERVAL_S=10
STORAGE_DRIVE_BATCH_SIZE=5
STORAGE_DRIVE_MAX_ATTEMPTS=12
STORAGE_DRIVE_LEASE_S=300
STORAGE_DRIVE_BACKOFF_BASE_S=15
STORAGE_DRIVE_BACKOFF_MAX_S=3600
STORAGE_DRIVE_DELETE_LOCAL=false
STORAGE_DRIVE_TIMEOUT_S=60
```

| Variable | Default | Allowed / meaning |
|---|---|---|
| `STORAGE_BACKEND` | `sqlite` | `sqlite` or `none` (no record store; detection still runs). |
| `STORAGE_DB_PATH` | `{data_dir}/industrial_vision.db` | SQLite file; existing databases upgrade in place. |
| `STORAGE_EVIDENCE_ROOT` | `{data_dir}/events` | Root for detection and record evidence. |
| `STORAGE_EXPORT_ROOT` | `{data_dir}/exports` | Root for the optional `ingrav-storage export --full` audit CSVs and receipts. |
| `STORAGE_IMAGE_FORMAT` | `jpg` | `jpg`/`jpeg`/`png`. |
| `STORAGE_IMAGE_QUALITY` | `90` | JPEG quality, 1–100. |
| `STORAGE_DETECTIONS_POLICY` | `all` | `all` persists every detection; `events_only` only record-linked detections; `off` persists nothing. |
| `STORAGE_DETECTION_IMAGE_MODE` | `first` | `first`, `best`, `interval` or `all` crops per track. |
| `STORAGE_DETECTION_LAYOUT` | `class_first` | Only `class_first` is implemented (one plural class folder per vehicle type). |
| `STORAGE_SAVE_DETECTION_CROPS` | `true` | `false` keeps detection rows but writes no crop. |
| `STORAGE_SAVE_ANNOTATED_FRAMES` | `false` | Also store a box-annotated frame per stored crop. |
| `STORAGE_CAPTURE_INTERVAL_S` | `2` | Minimum seconds between interval-mode crops; must be > 0. |
| `STORAGE_MAX_IMAGES_PER_TRACK` | `100` | Upper bound for `all` mode; must be ≥ 1. |
| `STORAGE_CSV_AUTO_EXPORT` | `false` | Regenerate the combined detection CSV every 60 s. |
| `STORAGE_EXPORT_ON_SHUTDOWN` | `true` | Regenerate the combined detection CSV during a graceful stop. |
| `STORAGE_MIN_FREE_GB` | `5` | Evidence writes fail below this free-space floor; `0` disables. |
| `STORAGE_DRIVE_ENABLED` | `false` | Copy stored detection evidence to Google Drive and verify it. Local deletion happens only when `STORAGE_DRIVE_DELETE_LOCAL=true`. Requires the `drive` extra. |
| `STORAGE_DRIVE_CREDENTIALS_FILE` | `{data_dir}/credentials/google_oauth_client.json` | Desktop OAuth client JSON. Never commit it. |
| `STORAGE_DRIVE_TOKEN_FILE` | `{data_dir}/credentials/google_token.json` | Authorized refresh token, written with mode `0600` where possible. Never commit it. |
| `STORAGE_DRIVE_ROOT_FOLDER_ID` | empty | `INGRAV_ARCHIVE` folder id from `ingrav-drive init`; required when enabled. |
| `STORAGE_DRIVE_ACCOUNT_EMAIL` | `datastorage846@gmail.com` | Expected authorized account; a mismatch stops uploads without consuming attempts. |
| `STORAGE_DRIVE_UPLOAD_INTERVAL_S` | `10` | Seconds between upload batches; must be > 0. |
| `STORAGE_DRIVE_BATCH_SIZE` | `5` | Files claimed per cycle; must be ≥ 1. |
| `STORAGE_DRIVE_MAX_ATTEMPTS` | `12` | Upload attempts before a row becomes `failed`; must be ≥ 1. |
| `STORAGE_DRIVE_LEASE_S` | `300` | Upload lease; an expired lease returns the row to `retry`. |
| `STORAGE_DRIVE_BACKOFF_BASE_S` | `15` | Exponential retry base in seconds. |
| `STORAGE_DRIVE_BACKOFF_MAX_S` | `3600` | Retry ceiling; must be ≥ the base. |
| `STORAGE_DRIVE_DELETE_LOCAL` | `false` | Delete the local file only after the remote copy is verified. Opt in with `true` only after live upload, checksum, retry and restart validation; `false` keeps a local mirror. |
| `STORAGE_DRIVE_TIMEOUT_S` | `60` | Drive HTTP timeout; must be > 0. |

Detection evidence layout (one folder, flat plural class folders):

```
{STORAGE_EVIDENCE_ROOT}/detections/{plural-class}/{yyyy-mm-dd_HH-MM-SS}_{camera_id}_{track_id|untracked}_{evidence_id}.jpg
{STORAGE_EVIDENCE_ROOT}/detections/detections.csv
```

`car` → `cars`, `truck` → `trucks`, `bus` → `buses`. Record-owned evidence
keeps `{STORAGE_EVIDENCE_ROOT}/records/{record_id}/{role}/{evidence_id}.jpg`.
Only detection-derived evidence gets a class folder.

The detection persistence contract, capture modes, staged write protocol and
CSV rules are documented in
[`docs/modules/MODULE_03.md`](modules/MODULE_03.md).

### Export and health commands

```bash
ingrav-storage export         # rebuild the combined data/events/detections/detections.csv
ingrav-storage export --full  # plus evidence_index/model_runs/inbound_events audit CSVs
ingrav-storage health         # JSON row counts + missing evidence files
```

`ingrav-storage` accepts `--db`, `--evidence-root` and `--export-root`
overrides. `health` exits `1` when a stored evidence row points at a missing
file.

### Permanent Google Drive archive

`STORAGE_DRIVE_ENABLED=true` turns the local detection folders into a staging
area. Each stored detection crop is queued in the SQLite `archive_outbox`,
uploaded by a bounded background worker and verified against Drive metadata.
SQLite keeps the evidence row, its global `EV-` id, class, camera, track id,
checksum and archive state. Local deletion is **opt-in**: with the default
`STORAGE_DRIVE_DELETE_LOCAL=false` the verified local file is kept as a mirror.
Set it to `true` only after the validation sequence below has passed on the
target account and host.

First-run setup (one time):

```bash
./setup.sh --client /path/to/client_secret_....json
```

`setup.sh` installs the optional `drive` extra, runs desktop OAuth, creates or
verifies `INGRAV_ARCHIVE` and one folder per configured detection class,
performs a small write test per class, and writes `STORAGE_DRIVE_ENABLED=true`,
the root folder id and the credential/token paths into `.env`. The class set
comes from the enabled cameras' `detector.classes` in `config/cameras.yaml`,
which resolves `DETECTION_CLASSES` from `.env`; adding a class there adds its
folder. It is safe to rerun: an existing token and root are reused. Useful
flags are `--reauth` (renew OAuth), `--reinit` (re-check folders and repeat the
write test), `--no-browser` (headless host), `--skip-write-test` and
`--no-install`.

The manual sequence remains available if the script is not suitable:

```bash
pip install -e '.[drive]'
ingrav-drive auth     # desktop OAuth; token is written outside Git
ingrav-drive init     # create INGRAV_ARCHIVE and one folder per configured class
# copy the printed STORAGE_DRIVE_ROOT_FOLDER_ID into .env
# set STORAGE_DRIVE_ENABLED=true, then restart the engine
```

Drive layout:

```
INGRAV_ARCHIVE/
├── detections/
│   ├── cars/          # detector class "car"
│   ├── trucks/        # detector class "truck"
│   ├── buses/         # detector class "bus"
│   └── <class>/       # any other configured/custom class
├── records/<INV-...>/
└── exports/
```

The class folders follow the configured detector vocabulary
(`DETECTION_CLASSES`, or each enabled camera's `detector.classes`): known
classes use their plural folder (`truck` → `trucks`, `car` → `cars`), a custom
class keeps its safe name (`forklift` → `forklift`), and a missing/unsafe class
becomes `unknown`. `ingrav-drive init` creates one folder per configured class;
the uploader also creates a missing class folder on demand, so adding a class
after setup still files its images correctly. The model's canonical singular
class stays in SQLite. Remote filenames are the unique local filenames, and
each file carries `ingrav_evidence_id`, `ingrav_sha256`, camera and record
properties for duplicate-safe retries.

Operator commands:

```bash
ingrav-drive status            # offline queue/configuration report
ingrav-drive status --remote   # also verify account and root folder access
ingrav-drive drain --limit 100 # bounded manual upload with the same rules
ingrav-drive retry             # return failed rows to the queue
ingrav-drive enqueue           # backfill stored evidence that predates the archive
```

All commands accept `--db PATH` to operate on a database other than
`STORAGE_DB_PATH`; the override is applied before the store opens.

Validation sequence, with deletion still disabled:

1. `ingrav-drive status --remote` — account and `INGRAV_ARCHIVE` root match.
2. `ingrav-drive enqueue` — stored evidence is queued once, with no duplicate
   rows.
3. `ingrav-drive drain --limit 20` — uploads report `uploaded`, `verified` and
   `0 failed`; compare remote id, parent, name, size, MD5 and SHA-256 with the
   local file. With deletion disabled the local file must still exist.
4. Rerun `drain` — a retry adopts the existing Drive file instead of creating a
   duplicate.
5. Restart the worker or process and confirm the queue resumes from SQLite
   without re-uploading verified rows.
6. Only then set `STORAGE_DRIVE_DELETE_LOCAL=true` and repeat a small upload to
   confirm a verified local file is removed exactly once.

The archive uses the narrow
`https://www.googleapis.com/auth/drive.file` scope. A local file is never
deleted before the remote file id, parent folder, size, MD5 and recorded
SHA-256 all match. Transient failures keep the local file and retry with
exponential backoff; authentication/configuration failures do not consume the
attempt budget. The uploader is independent of inference and the camera loop.
`ingrav-storage health` reports archive state counts and does not count a
verified, intentionally deleted local file as missing.

---

## Environment substitution

```yaml
source:
  type: "${CAM_01_SOURCE_TYPE:-file}"
  url: "${CAM_01_SOURCE_URL:-data/samples/sample.mp4}"
```

```bash
export CAM_01_SOURCE_TYPE=rtsp
export CAM_01_SOURCE_URL='rtsp://user:pass@camera.local:554/stream1'
python -m ingrav --check-config
```

The same values can live in `.env`; both entrypoints load it automatically.
Missing variables without a default produce an error naming the variable and
the field path, without printing the value:

```
environment variable 'CAM_01_SOURCE_URL' is not set (referenced at cameras[0].source.url)
```

## Checking configuration

```bash
python -m ingrav --check-config
```

Exit codes: `0` valid, `2` invalid or unreadable configuration. Success is
logged as a single structured message.

## Running

```bash
./start.sh              # background start using config/app.yaml
./start.sh --port 8011  # per-run web port override
./stop.sh               # graceful shutdown
```

`start.sh` waits for `/api/health` before printing the preview URL. The PID
and log are written to `data/app.pid` and `data/app.log`.
