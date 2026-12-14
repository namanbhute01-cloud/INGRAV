# Module 03 — Storage, evidence and exports

**State:** implemented for records, evidence, detections, model runs, live
detection persistence, database-driven CSV exports and the optional permanent
Google Drive archive. Local retention/purge and backup/restore APIs remain
open.

Module 03 is the only component that writes evidence files, SQLite rows or
dataset exports. Foundation modules stay siblings: detection and video source
never import storage; the app layer composes them.

---

## 1. Responsibilities

| Area | Implementation |
|---|---|
| Database | `foundation/storage/database/` — one WAL connection per path, namespaced migrations, repositories |
| Evidence files | `foundation/storage/evidence/` — path manager, staged writer, manifest, sweeper |
| Image codec | `foundation/storage/codec.py` — the only storage file importing OpenCV, lazily |
| Exports | `foundation/storage/exporters/` — atomic CSV, JSONL, JSON, formula guard |
| Live wiring | `apps/detection_storage.py` — bounded queue + storage worker |
| Permanent archive | `foundation/storage/archive/` — Drive layout, durable outbox, uploader, verification |
| Archive wiring | `apps/drive_archive.py` — bounded background Drive worker |
| Operator CLI | `apps/cli/storage_cli.py` — `ingrav-storage export|health`; `apps/cli/drive_cli.py` — `ingrav-drive` |

SQLite is the source of truth. CSV, JSONL, receipts and manifests are
generated artefacts and are never edited by hand.

---

## 2. Tables

Core migration 1 creates `records`, `record_log`, `record_snapshots`,
`evidence_files`, `detections`, `model_runs`, `audit`, `counters` and `outbox`.
Core migration 2 adds detection/evidence provenance in place:

```sql
-- detections
track_id INTEGER,
original_class_name TEXT,
model_id TEXT,
model_version TEXT,
backend TEXT,
evidence_id TEXT,
evidence_path TEXT,
evidence_status TEXT

-- evidence_files
detection_id INTEGER,
class_name TEXT
```

Migration 2 also adds camera/time, class and detection/status indexes. Core
migration 3 adds camera-local `tracklets` — the segments the cross-camera
association service compares:

```sql
tracklet_id TEXT PRIMARY KEY,
camera_id TEXT NOT NULL,
local_track_id INTEGER NOT NULL,
vehicle_class TEXT NOT NULL,
class_confidence REAL,
first_seen TEXT NOT NULL,
last_seen TEXT NOT NULL,
zone_id TEXT,
direction TEXT,
plate_text TEXT,
plate_confidence REAL,
created_at TEXT NOT NULL
```

Migration 3 also indexes `(camera_id, last_seen)` and `last_seen`. It is
additive: existing databases upgrade in place and older rows are untouched.
`TrackletRepository` appends closed tracklets idempotently per `tracklet_id`,
returns only bounded `recent()` slices, and never deletes automatically;
`prune_keep_latest()` is an explicit retention action. Rows carry only observed
values — no global visit id, record link or inferred plate. The visit link is a
separate table so a tracklet row stays an immutable observation.

Core migration 4 adds the visit identity tables used by the multi-camera
coordinator:

```sql
-- vehicle_visits: one gate-entry tracklet and one INV record per visit
visit_id TEXT PRIMARY KEY,
record_id TEXT NOT NULL UNIQUE,
entry_tracklet_id TEXT NOT NULL UNIQUE,
gate_camera_id TEXT NOT NULL,
entry_at TEXT NOT NULL,
last_seen TEXT NOT NULL,
status TEXT NOT NULL CHECK (status IN ('open', 'closed')),
created_at TEXT NOT NULL,
updated_at TEXT NOT NULL

-- visit_tracklets: one camera-local tracklet per visit
tracklet_id TEXT PRIMARY KEY,
visit_id TEXT NOT NULL REFERENCES vehicle_visits(visit_id),
camera_id TEXT NOT NULL,
link_status TEXT NOT NULL CHECK (link_status IN ('entry', 'auto', 'accepted')),
linked_at TEXT NOT NULL

-- association_candidates: append-only suggestions with an explicit decision
candidate_id INTEGER PRIMARY KEY AUTOINCREMENT,
new_tracklet_id TEXT NOT NULL,
prior_tracklet_id TEXT NOT NULL,
prior_visit_id TEXT,
score REAL NOT NULL,
travel_s REAL,
reasons_json TEXT NOT NULL,
ambiguous INTEGER NOT NULL DEFAULT 0,
auto_linked INTEGER NOT NULL DEFAULT 0,
status TEXT NOT NULL CHECK (status IN ('pending', 'accepted', 'rejected', 'auto')),
created_at TEXT NOT NULL,
decided_at TEXT,
decided_by TEXT,
UNIQUE (new_tracklet_id, prior_tracklet_id)
```

Migration 4 is additive. A visit and its gate tracklet link are created in one
transaction; a tracklet cannot be linked to two visits, and an association
candidate pair is stored once. Candidate score is a ranking heuristic, never a
probability or accuracy result. `decide()` accepts/rejects only a pending row,
and `reject_others()` closes competing suggestions after a decision.

Existing databases are upgraded in place; older rows keep `NULL` in the new
columns and remain readable.

Core migration 5 adds the durable upload queue used when the permanent Google
Drive archive is enabled:

```sql
archive_id INTEGER PRIMARY KEY AUTOINCREMENT,
evidence_id TEXT NOT NULL UNIQUE,
state TEXT NOT NULL CHECK (state IN (
  'pending', 'uploading', 'retry', 'verified', 'local_deleted', 'failed'
)),
attempts INTEGER NOT NULL DEFAULT 0,
next_attempt_at TEXT NOT NULL,
lease_until TEXT,
drive_file_id TEXT,
drive_parent_id TEXT,
drive_name TEXT,
remote_size INTEGER,
remote_md5 TEXT,
last_error TEXT,
created_at TEXT NOT NULL,
updated_at TEXT NOT NULL,
verified_at TEXT,
local_deleted_at TEXT
```

The outbox is separate from `evidence_files.status`: that column keeps the
local staged-write state (`pending`, `stored`, `failed`, `orphan`), while
`archive_outbox.state` records the remote lifecycle. A row is enqueued only
after evidence is `stored`. `claim()` takes a lease, `recover_stale()` returns
an expired upload to `retry`, and `fail_exhausted()` is the only automatic
transition to `failed`.

`evidence_files.status` is one of `pending`, `stored`, `failed`, `orphan`.
A detection row links to at most one primary evidence row through
`evidence_id`; returned/annotated variants remain queryable through
`evidence_files.detection_id`.

---

## 3. Evidence layouts

### 3.1 Detection evidence (one folder, plural classes)

```
{STORAGE_EVIDENCE_ROOT}/detections/{plural-class}/{yyyy-mm-dd_HH-MM-SS}_{camera_id}_{track}_{evidence_id}.{ext}
```

Example:

```
data/events/detections/cars/2026-12-12_12-15-30_CAM_01_track_0001_EV-a2821dc39d4d4285.jpg
data/events/detections/trucks/2026-12-12_12-16-02_CAM_01_track_0002_EV-1b04e4c7b6de5190.jpg
data/events/detections/detections.csv
```

- `plural-class`: the operator-facing folder from
  `contracts/taxonomy.detection_folder_name` (`car` → `cars`, `truck` →
  `trucks`, `bus` → `buses`). The database still stores the canonical singular
  class (`lorry` → `truck`, `motorbike` → `motorcycle`). An unrecognised but
  safe label keeps its own lower-case folder; blank, path-like or unsafe labels
  become `unknown`.
- Class folders stay flat. No year/month/day/camera/track directories are
  created under `detections/`.
- `track`: `track_0001` for tracker ids, or `untracked` when no id exists.
  Track ids are never invented.
- `evidence_id`: `EV-<16 hex>`, generated before the staged write. The
  timestamp, camera, track and id in the filename keep entries unique and
  sortable.
- The original model label is preserved separately in
  `detections.original_class_name`; canonicalisation never rewrites what the
  model reported.

### 3.2 Record evidence

```
{STORAGE_EVIDENCE_ROOT}/records/{record_id}/{role}/{evidence_id}.{ext}
```

Record-owned evidence (entry, number plate, cargo, weighbridge) keeps the
record-oriented layout. The class folder is not used there. `PathManager.build`
still accepts an optional `class_name` for callers that want one, inserted
before the file name.

All components are sanitised; the resolver rejects absolute paths, traversal
and symlinks outside the evidence root.

### 3.3 Staged write protocol

1. Insert `evidence_files` with `status=pending` and the intended `rel_path`.
2. Encode the image (JPEG/PNG).
3. Check `STORAGE_MIN_FREE_GB`; refuse the write below the floor.
4. Write `<name>.partial` in the destination directory.
5. `flush` + `fsync` the file.
6. `os.replace` to the final name; best-effort directory `fsync`.
7. Mark `stored` with SHA-256, size, width and height.

Any failure removes the partial file and marks the row `failed` with a bounded
error. A failed write is never reported as stored. `sweep(stale_minutes)`
finalises pending rows whose file exists and fails the rest; `orphans()` lists
files no row points at. Files are never auto-deleted by these operations.

---

## 4. Live detection persistence

`DetectionRecorder` receives accepted tracked detections from the engine's
result callback.

**Inference thread:** clamp/copy the crop, snapshot a little metadata, enqueue
a job on a bounded `queue.Queue` (default 64). It never encodes an image, never
touches SQLite and never waits on disk. If the queue is full the job is
dropped, counted, and logged once; detection and preview continue.

**Storage worker:** a single daemon thread creates model-run rows, appends
detection rows, evaluates the capture policy, encodes/writes evidence and
updates the detection's evidence fields. Exceptions are logged and swallowed.
`finish()` drains the queue, force-flushes a pending `best` crop and closes
model runs. Orderly shutdown is bounded (10 s).

### 4.1 Record policy — `STORAGE_DETECTIONS_POLICY`

| Value | Behaviour |
|---|---|
| `all` | Every accepted detection gets a row; evidence follows the image mode. **Default.** |
| `events_only` | Only detections with a `record_id` are persisted. |
| `off` | No detection rows and no detection images. |

Detection never creates an inbound record by itself. A closed gate-entry truck
tracklet does create one visit through `TrackletRecorder` and
`MultiCameraCoordinator`; zone events are still not wired, so detections carry
no `record_id` yet. `events_only` therefore stores nothing, while the default
`all` saves every accepted detection.

### 4.2 Image policy — `STORAGE_DETECTION_IMAGE_MODE`

| Value | Behaviour |
|---|---|
| `first` | One crop per `(camera, track)` — the first successfully stored crop. **Default.** |
| `best` | Keep the highest `confidence × sharpness` crop; flush when the track goes idle, when the best map overflows, or at shutdown. |
| `interval` | Store at most one crop per track every `STORAGE_CAPTURE_INTERVAL_S` seconds. |
| `all` | Store every accepted crop, bounded by `STORAGE_MAX_IMAGES_PER_TRACK` per track. |

`STORAGE_SAVE_DETECTION_CROPS=false` keeps rows but writes no crops.
`STORAGE_SAVE_ANNOTATED_FRAMES=true` additionally stores a box-annotated frame
for each stored crop. `STORAGE_DETECTION_LAYOUT` only accepts `class_first`,
which means one plural class folder per vehicle type.

Track state maps are bounded; stale entries are dropped when the map grows past
4096 tracks. `_best` candidates are capped at 128 tracks.

### 4.3 Health

`GET /api/health` includes `storage` with:

- `enabled`, `ok`, `detections`, `evidence`, `evidence_status`;
- `detections_policy`, `detection_image_mode`, `model_runs`;
- `queue_depth`, `queue_dropped`, `images.{stored,failed,skipped,annotated}`;
- `archive` when the Drive uploader is configured: readiness, preflight error,
  processed/failed counters and `archive_outbox` state counts;
- `last_error` and the CSV `export` status.

No paths, credentials or plate text are exposed.

### 4.4 Permanent Google Drive archive

When `STORAGE_DRIVE_ENABLED=true`, the local detection folders are staging
only. The flow is deliberately ordered so evidence is never lost:

1. the storage worker writes and marks the crop `stored`;
2. `DetectionRecorder` enqueues its evidence id in `archive_outbox`
   (`pending`); an enqueue failure is counted but never fails the local write;
3. the Drive worker preflights the authorized account and root folder, then
   claims a bounded batch with a lease (`uploading`);
4. the service re-hashes the local file, resolves the class folder, reserves a
   Drive file id, and uploads with the stable `ingrav_evidence_id` property;
5. it verifies the remote id, parent, filename, size, MD5 and recorded SHA-256;
6. only then does it mark `verified`, delete the local file and mark
   `local_deleted`.

Transient Drive errors keep the local file and schedule an exponential retry.
A permanent error is `failed`; the local file stays. Authentication/root
failures release the lease without consuming attempts and pause the batch. A
retry first looks for the reserved Drive id and then for the evidence property,
so an uncertain upload is adopted instead of duplicated. `verified` rows are
re-cleaned on later cycles, which makes a failed local deletion recoverable.
`STORAGE_DRIVE_DELETE_LOCAL=false` stops at `verified` and keeps a local
mirror.

The Drive layout mirrors the local class grouping: `detections/{class}/`,
`records/{INV-...}/` and `exports/`. `ingrav-drive init` creates one class
folder per configured detector class (`DETECTION_CLASSES` or the enabled
cameras' `detector.classes`): `truck` → `trucks`, `car` → `cars`, and a custom
class keeps its safe name. The uploader resolves the folder from each evidence
row's class and creates a missing folder on demand, so a newly added class is
filed correctly even if `init` was not rerun.

The worker is independent of inference, camera readers and the detection
storage worker. SQLite remains the metadata source of truth; the Drive copy is
the permanent image archive. Global `EV-` ids and camera-local track ids are
preserved unchanged. Credentials and tokens are files outside Git, and the
only scope requested is `drive.file`.

First-run setup is a one-time script:

```bash
./setup.sh --client /path/to/client_secret_....json
```

It installs the `drive` extra, runs OAuth, creates or verifies the folder tree,
performs the class write test, and writes the enabled flag, root folder id,
account and credential/token paths into `.env`. Re-running is safe and reuses
an existing token/root; `--reauth` renews OAuth and `--reinit` repeats folder
verification and the write test. The `ingrav-drive` CLI also loads `.env`, so
`status`, `drain`, `retry` and `enqueue` use the same configuration as the
engine.

---

## 5. CSV exports

`ingrav-storage export` rebuilds the one combined dataset from SQLite and
writes it beside the images:

```
{STORAGE_EVIDENCE_ROOT}/detections/detections.csv
```

| Column group | Contents |
|---|---|
| detection | id, camera, frame, track, timestamp, canonical + original class, confidence, box |
| model | model id/version, backend, model-run id |
| evidence | evidence id, relative path, status, file-exists flag, SHA-256, size, dimensions |
| archive | outbox state, Drive file id, verified-at and local-deleted-at timestamps |
| record | record id when linked |

`ingrav-storage export --full` additionally writes the optional audit datasets
under `STORAGE_EXPORT_ROOT`:

| File | Source | Contents |
|---|---|---|
| `evidence_index.csv` | `evidence_files` | evidence id, record/detection link, camera, class, kind, timestamp, relative path, SHA-256, size, dimensions, status, archive state/drive id/verified/deleted timestamps |
| `model_runs.csv` | `model_runs` | run id, model id/version, backend, checksum, device, imgsz, start/end, config JSON |
| `inbound_events.csv` | closed `inbound_visit` records | the inbound use-case column contract |

Properties:

- rebuilt from SQLite on every run, never appended from the video loop;
- atomic `os.replace`, UTF-8, RFC-4180 quoting;
- formula injection (`= + - @`) neutralised with a leading apostrophe;
- deterministic ordering, so a second run is byte-identical;
- evidence paths are relative to `STORAGE_EVIDENCE_ROOT`;
  `evidence_file_exists` reports the real file state honestly and missing
  files are counted, not faked.

`ingrav-storage health` prints JSON row counts, archive state counts and
missing-file details. It exits `0` only when SQLite is readable, no stored
evidence path is broken, and no archive row has permanently failed. A local
file removed after Drive verification is not reported as missing.

`STORAGE_CSV_AUTO_EXPORT=true` regenerates the combined `detections.csv` every
60 seconds; `STORAGE_EXPORT_ON_SHUTDOWN=true` regenerates it once during a
graceful engine stop. `inbound_events.csv` is written only by `--full` or the
inbound CLI.

---

## 6. Configuration

All values are read once at start-up by `runtime/storage_config.py`:

| Variable | Default | Validation |
|---|---|---|
| `STORAGE_BACKEND` | `sqlite` | `sqlite` or `none` |
| `STORAGE_DB_PATH` | `{data_dir}/industrial_vision.db` | non-empty |
| `STORAGE_EVIDENCE_ROOT` | `{data_dir}/events` | non-empty |
| `STORAGE_EXPORT_ROOT` | `{data_dir}/exports` | non-empty |
| `STORAGE_IMAGE_FORMAT` | `jpg` | `jpg`/`jpeg`/`png` |
| `STORAGE_IMAGE_QUALITY` | `90` | 1–100 |
| `STORAGE_DETECTIONS_POLICY` | `all` | `all`/`events_only`/`off` |
| `STORAGE_DETECTION_IMAGE_MODE` | `first` | `first`/`best`/`interval`/`all` |
| `STORAGE_DETECTION_LAYOUT` | `class_first` | `class_first` only |
| `STORAGE_SAVE_DETECTION_CROPS` | `true` | boolean |
| `STORAGE_SAVE_ANNOTATED_FRAMES` | `false` | boolean |
| `STORAGE_CAPTURE_INTERVAL_S` | `2` | > 0 |
| `STORAGE_MAX_IMAGES_PER_TRACK` | `100` | ≥ 1 |
| `STORAGE_CSV_AUTO_EXPORT` | `false` | boolean |
| `STORAGE_EXPORT_ON_SHUTDOWN` | `true` | boolean |
| `STORAGE_MIN_FREE_GB` | `5` | ≥ 0 (`0` disables the guard) |
| `STORAGE_DRIVE_ENABLED` | `false` | boolean; requires root id and account email when true |
| `STORAGE_DRIVE_CREDENTIALS_FILE` | `{data_dir}/credentials/google_oauth_client.json` | non-empty path outside Git |
| `STORAGE_DRIVE_TOKEN_FILE` | `{data_dir}/credentials/google_token.json` | non-empty path outside Git |
| `STORAGE_DRIVE_ROOT_FOLDER_ID` | empty | required when enabled |
| `STORAGE_DRIVE_ACCOUNT_EMAIL` | `datastorage846@gmail.com` | required when enabled; must contain `@` |
| `STORAGE_DRIVE_UPLOAD_INTERVAL_S` | `10` | > 0 |
| `STORAGE_DRIVE_BATCH_SIZE` | `5` | ≥ 1 |
| `STORAGE_DRIVE_MAX_ATTEMPTS` | `12` | ≥ 1 |
| `STORAGE_DRIVE_LEASE_S` | `300` | > 0 |
| `STORAGE_DRIVE_BACKOFF_BASE_S` | `15` | > 0 |
| `STORAGE_DRIVE_BACKOFF_MAX_S` | `3600` | ≥ base |
| `STORAGE_DRIVE_DELETE_LOCAL` | `false` | boolean; opt-in deletion, only after verification |
| `STORAGE_DRIVE_TIMEOUT_S` | `60` | > 0 |

Unknown values raise `StorageConfigError` naming the variable; values are never
echoed. See `docs/CONFIG.md` and `.env.example`.

---

## 7. Validation

### 7.1 Automated

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/mypy src
.venv/bin/lint-imports
```

Storage-specific coverage:

- `tests/test_storage_evidence.py` — staged writes, failures, sweeper;
- `tests/test_storage_evidence_class_paths.py` — class directory semantics;
- `tests/test_storage_detections.py` — rows, runs, records;
- `tests/test_storage_schema.py` — v1 → v2 in-place migration;
- `tests/test_storage_tracklets.py` — v2 → v3 upgrade, tracklet append/read,
  idempotency and explicit retention;
- `tests/test_storage_visits.py` — v3 → v4 upgrade, visit uniqueness, tracklet
  links, candidate ranking/idempotency and explicit decisions;
- `tests/test_tracking_journal.py` — closed tracklet round-trip and bounded
  association history;
- `tests/test_multicamera_coordinator.py` — one visit per gate truck, pending
  suggestions, explicit accept, auto-strict guards and non-truck exclusion;
- `tests/test_engine_multicamera.py` — engine flush-to-visit wiring;
- `tests/test_detection_storage.py` — worker, policies, modes, clamping,
  failed writes, two-class engine integration with real folders, rows and CSVs;
- `tests/test_storage_datasets.py` — idempotency, quoting, formula guard,
  missing-file handling;
- `tests/test_storage_cli.py` — combined export, optional `--full` audit CSVs, health exit codes and archive state reporting;
- `tests/test_storage_config.py` — defaults and invalid values, including `STORAGE_DRIVE_*`;
- `tests/test_archive_outbox.py` — enqueue/backfill, leases, stale recovery, retry/exhaustion and state transitions;
- `tests/test_archive_layout.py` — plural class folders, custom/unknown classes and record folders;
- `tests/test_archive_verification.py` — checksums and every remote-metadata mismatch;
- `tests/test_archive_service.py` — upload/verify/delete, uncertain-upload adoption, retries, auth release and deletion failure recovery;
- `tests/test_archive_drive.py` — Google HTTP error classification, query escaping, MIME types and remote metadata parsing without the optional SDK;
- `tests/test_drive_archive_worker.py` — preflight gating, bounded batches, auth pause, backfill and thread lifecycle;
- `tests/test_drive_cli.py` — `.env` loading, `auth` refusal, `init` folders/self-test, `status`, `drain`, `retry` and `enqueue`.

### 7.2 Manual dataset run

Use a short clip and the fake backend so no model download is needed:

```dotenv
DETECTION_MODEL=vehicle_fake
STORAGE_DETECTIONS_POLICY=all
STORAGE_DETECTION_IMAGE_MODE=all
STORAGE_MAX_IMAGES_PER_TRACK=5
STORAGE_EXPORT_ON_SHUTDOWN=true
```

Run the app, then stop it gracefully:

```bash
./start.sh
./stop.sh
```

Expected:

```bash
find data/events/detections -maxdepth 1 -mindepth 1 -type d
# data/events/detections/cars
# data/events/detections/trucks

ingrav-storage health
# "ok": true, "missing_files": {"count": 0}

ingrav-storage export
# detections.csv: N row(s)
```

All detection images for one vehicle type sit directly in its plural class
folder, and one `data/events/detections/detections.csv` lists every detection.
Run `ingrav-storage export` twice; the file must be byte-identical. Open it and
confirm every `evidence_status=stored` row has a non-empty `evidence_path` and
`evidence_file_exists=yes`.

### 7.3 Failure checks

- Point `STORAGE_EVIDENCE_ROOT` at a file (not a directory): detections still
  reach the database, evidence rows become `failed`, and the app keeps
  serving previews.
- Set `STORAGE_MIN_FREE_GB` above the free space: new evidence rows become
  `failed` with a clear error and are never marked `stored`.
- Set `STORAGE_DETECTIONS_POLICY=events_only`: no detection rows or crops are
  created while no record link exists (the default `all` does persist them).
- Set `STORAGE_DETECTIONS_POLICY=off`: nothing is written.

---

## 8. Current limitations

- Zone events are not wired, so detections do not yet carry a `record_id`;
  `events_only` persistence still needs that link, while the default `all`
  stores unassigned detections. Automatic `inbound_visit` creation is provided
  by closed gate-entry truck tracklets, not by zone events.
- Retention, purge and backup/restore API are not implemented.
- The Drive archive is validated against a live Google Cloud project (upload,
  remote id/parent/name/size/MD5/SHA-256 verification, retry and worker
  restart); owner-footage archive throughput remains unmeasured.
  `auth`/`init` require a Desktop OAuth client.
- A verified local deletion is irreversible locally; the verified Drive copy is
  the permanent archive. `STORAGE_DRIVE_DELETE_LOCAL=false` keeps a mirror.
- Drive `trash` is used only by the `ingrav-drive init` write test; normal
  archival never deletes a remote file.
- `best` sharpness uses variance of Laplacian; it is a relative ranking within
  one track, not a quality guarantee.
- CSV row ordering is deterministic per table scan but not a stable public
  contract across schema changes.
- OpenCV is the only encoded-image backend; PNG is supported through the same
  codec.
