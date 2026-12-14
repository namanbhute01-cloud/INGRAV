# AGENTS.md — INGRAV working instructions

> **Read first, in this order:** `docs/architecture/INGRAV_PLATFORM_ARCHITECTURE.md`
> → `docs/modules/MODULE_03.md` (storage) → `docs/CONFIG.md` →
> `docs/REPO_MAP.md` → this file.
>
> The architecture document is the design source of truth. If code, tests or
> instructions disagree, **stop and report the conflict**; do not guess.

---

## 0. Mission and current scope

INGRAV builds a per-truck digital record from existing CCTV: vehicle
observation, number-plate evidence, cargo observation, weighbridge data and
purchase-order context. AI produces **observations with confidence and
evidence**; deterministic rules and a human operator decide.

Implemented today:

- one importable `ingrav` package with `contracts`, `runtime`, `foundation`,
  `capabilities`, `usecases` and `apps` layers;
- Module 01 sources: RTSP/file/webcam/image directory/URL/push, reconnect,
  latest-frame reader, health counters;
- Module 02 detection: registry-driven YOLO/Mirage/fake backends, padded-ROI
  crop, coordinate mapping, evaluation, native validation, OpenVINO export and
  a standalone CLI;
- per-camera local tracking with INGRAV's two-stage Kalman/IoU tracker
  (`config/tracker_v01.yaml`), IoU fallback, live preview/ROI editor and a
  bounded live detection worker;
- four-camera shipped configuration (`C01` gate entry, `C03` side, `C07` rear,
  `C09` weighbridge) with roles, zones, a directed topology and
  `review_only` association policy — the pure association service, bounded
  tracklet builder and append-only tracklet journal are implemented but not
  wired into the live flow;
- grouped dataset splits with a freeze/verify SHA-256 manifest workflow;
- Module 03 storage: SQLite records/evidence/detections/model runs, staged
  evidence writes, one detection folder with plural class subfolders, the
  combined `detections.csv`, model-run provenance, detection capture modes and
  atomic CSV exports; optional permanent Google Drive archive with a durable
  SQLite outbox, remote verification and delayed local deletion;
- inbound-goods use case (`inbound_visit`, `INV-{year}-{seq:05d}`), records,
  verification checklist, receipts and `ingrav-inbound` CLI;
- one-visit multi-camera orchestration: the gate-entry truck tracklet creates
  exactly one `INV-` record and visit, later cameras persist pending association
  candidates, and only an explicit accept or validated `auto_strict` outcome
  links a camera-local tracklet and updates that record's camera slot;
- ANPR capability, disabled by default and unmeasured on owner footage, with an
  opt-in confidence-gated OCR cascade (`ocr.fallback`, off by default).

Not implemented yet: a vehicle-forever identity across separate visits,
automatic candidate acceptance under the default `review_only` policy, zone-event
record creation, retention/purge jobs, backup/restore API, outbox delivery,
operator record UI and polygon ROIs. Do not claim these exist.

---

## 1. Hard architecture rules

```
ingrav.apps          L4
ingrav.usecases      L3
ingrav.capabilities  L2
ingrav.foundation    L1
ingrav.runtime       L0 services
ingrav.contracts     L0 pure values/interfaces
```

1. Imports point **downward only**.
2. `foundation.video_source`, `foundation.detection` and `foundation.storage`
   are **siblings**: they must not import each other. Compose them in
   `apps`/`usecases`.
3. `capabilities.tracking`, `capabilities.zone_events`,
   `capabilities.anpr` and `capabilities.cargo_inspection` are siblings for the
   same reason.
4. `contracts` imports only the standard library and NumPy. It must not import
   `cv2`, FastAPI, pydantic, YAML, model runtimes or any `ingrav` layer above
   it.
5. Heavy libraries stay in adapters:
   - OpenCV in `foundation/detection/backends/`, `foundation/video_source/`
     and the single storage codec `foundation/storage/codec.py` (lazy import);
   - Ultralytics/Mirage/OCR engines in their backend modules behind lazy
     imports; the only other exception is
     `foundation/detection/export.py`, which imports Ultralytics lazily to
     build an OpenVINO IR and is allow-listed by the architecture test.
6. The rules are enforced by `.importlinter` and
   `tests/architecture/test_import_boundaries.py`; keep `lint-imports` green.
7. Old top-level packages (`industrial_vision`, `detection_core`, `anpr_core`,
   `ingrav_contracts`) are **deprecation shims**. Do not add behaviour there;
   use canonical `ingrav.*` paths in new code.

---

## 2. Where changes belong

| Change | Location |
|---|---|
| Frame source / reconnect / reader | `foundation/video_source/` |
| Detection backend / crop / class map | `foundation/detection/` |
| SQLite schema/repositories | `foundation/storage/database/` |
| Evidence paths/writer/checksum/sweep | `foundation/storage/evidence/` |
| CSV/JSONL/JSON/dataset export | `foundation/storage/exporters/` |
| Tracking / zone events / ANPR / cargo | `capabilities/<name>/` |
| Inbound record document/rules | `usecases/inbound_goods/` |
| Web/API/engine/live worker/CLI wiring | `apps/` |
| Configuration parsing/validation | `runtime/` |
| Pure shared values/contracts | `contracts/` |

---

## 3. Module 03 storage contract (do not regress)

SQLite is the source of truth. CSV, JSONL, receipts and manifests are
generated artefacts.

### 3.1 Detection evidence

Only detection-derived evidence gets a class directory, and every detection
lives directly inside one folder:

```
{STORAGE_EVIDENCE_ROOT}/detections/{plural-class}/{yyyy-mm-dd_HH-MM-SS}_{camera}_{track|untracked}_{evidence_id}.{ext}
```

- The database keeps the canonical singular class via
  `contracts/taxonomy.class_directory_name` (`lorry` → `truck`, `motorbike` →
  `motorcycle`); the folder uses the plural operator name via
  `contracts/taxonomy.detection_folder_name` (`car` → `cars`, `truck` →
  `trucks`, `bus` → `buses`); missing/unsafe labels become `unknown`.
- Keep class folders flat. Do not add year/month/day/camera/track directory
  nesting under `detections/`; the filename carries timestamp, camera, track
  and evidence id so entries stay unique and sortable.
- Preserve the model's original label separately in
  `detections.original_class_name`; never rewrite model output.
- Track ids come from the tracker. A detection without an id is labelled
  `untracked`; never invent an id.
- Record-owned evidence keeps
  `{STORAGE_EVIDENCE_ROOT}/records/{record_id}/{role}/{evidence_id}.{ext}`.
  Do not route records through the detection layout.
- `data/detectedstuff/` was removed on 2026-12-13 on explicit request; never
  write new detection files there. The legacy `apps/evidence.py` class exists
  only for compatibility.

### 3.2 Persistence policy

`STORAGE_DETECTIONS_POLICY`:

| Value | Meaning |
|---|---|
| `all` | persist every accepted detection and its evidence (default) |
| `events_only` | persist only detections already linked to a `record_id` |
| `off` | persist no detection rows and no detection images |

Detection is an observation, not an inbound record. **Never create a fake
`inbound_visit` just because a vehicle was detected.**

### 3.3 Capture policy

`STORAGE_DETECTION_IMAGE_MODE`: `first` (default), `best`, `interval`, `all`.
`all` is bounded by `STORAGE_MAX_IMAGES_PER_TRACK`; `interval` by
`STORAGE_CAPTURE_INTERVAL_S`; `best` keeps one highest
`confidence × sharpness` crop per track. `STORAGE_SAVE_DETECTION_CROPS=false`
keeps rows but no crops.

### 3.4 Threading and bounded work

- The inference callback must do only: clamp/copy the crop, snapshot metadata,
  enqueue on a **bounded** queue. It must never encode an image, touch SQLite
  or wait on disk.
- One storage worker owns DB writes and evidence encoding.
- No unbounded queues, lists or per-track maps. Queue overflow is counted and
  logged, never raised into detection.
- A storage failure is fail-soft: log, count, mark evidence `failed`, keep the
  camera/preview alive. Never report a failed write as `stored`.

### 3.5 Staged evidence write

Keep the existing protocol exactly:

1. insert `evidence_files` as `pending` with the intended relative path;
2. encode the image;
3. check the free-space floor;
4. write `<name>.partial`;
5. `flush` + `fsync`;
6. `os.replace` to the final name (best-effort directory fsync);
7. mark `stored` with SHA-256, size, width, height.

Any failure removes the partial file and marks the row `failed` with a bounded
error. A detection row records `evidence_status` and `evidence_path`, so a
missing image is explicit.

### 3.6 Migrations and compatibility

- Add numbered, namespaced migrations; never rewrite or renumber an applied
  one.
- New columns must be additive and nullable so old databases upgrade in place
  and old rows remain readable.
- Do not delete/move old evidence, databases or legacy folders automatically.
- One `RecordStore` writer per database path; WAL and `BEGIN IMMEDIATE` rules
  stay as implemented.

### 3.7 CSV exports

The operator-facing dataset is one combined
`{STORAGE_EVIDENCE_ROOT}/detections/detections.csv`, written beside the class
folders. It carries detection details, model provenance, evidence
path/status/existence and the record link. Optional audit datasets
(`evidence_index.csv`, `inbound_events.csv`, `model_runs.csv`) are produced
only by `ingrav-storage export --full` under `STORAGE_EXPORT_ROOT`.

- Always regenerate from SQLite with an atomic replace; never append from the
  video loop.
- UTF-8, RFC-4180 quoting, formula-injection guard (`= + - @`), empty cells for
  unknown values, ISO-8601 timestamps.
- Evidence paths are relative to the evidence root. Emit a path only for a
  `stored` row and mark `evidence_file_exists` honestly; missing files are
  counted, not faked.
- Running an export twice must produce identical bytes.
- Use `ingrav-storage export` / `health` rather than ad-hoc CSV writers.

---

## 4. Configuration rules

- Every storage option is `STORAGE_*` and validated once in
  `runtime/storage_config.py`; invalid values name the variable and never echo
  its value.
- Document new keys in `.env.example`, `docs/CONFIG.md` and
  `docs/modules/MODULE_03.md` in the same change.
- Defaults must be safe: no secrets, no hard-coded camera URLs, no writes
  outside the configured evidence/export roots.
- `.env` is gitignored. `.env.example` contains placeholders only.
- Paths are relative to the process working directory unless absolute.

---

## 5. Data honesty rules

- Never fabricate a plate, vehicle type, weight, material, cover status,
  evidence path, track id or timestamp.
- A detector class is an observation. It never verifies identity, cargo or
  weight; only an explicit operator/rule action does.
- Unknown values stay empty/`PENDING`/`UNKNOWN`.
- Never log plate text at INFO; mask source credentials in URLs and errors.
- Never claim accuracy or speed without a measurement from the benchmark /
  validation tools and a note of the dataset.
- Freeze the test split (`freeze-test`) before tuning and verify it
  (`verify-test`) before an accuracy claim. An export is not an accuracy result.
- Never merge two OCR engines' text or auto-merge a cross-camera identity;
  ambiguous values stay suggestions for review.

---

## 6. Tests and quality gates

Every behaviour change ships with tests. Definition of done:

- [ ] unit tests for pure logic and edge cases;
- [ ] integration/component tests for DB, evidence, CSV and engine wiring;
- [ ] failure-path tests (queue full, disk/permission error, missing file);
- [ ] `pytest`, `ruff check`, `ruff format --check`, `mypy src` and
      `lint-imports` all green;
- [ ] docs and `CHANGELOG.md` updated;
- [ ] no weights, videos, evidence, databases or `.env` staged.

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests tools
.venv/bin/ruff format --check src tests tools
.venv/bin/mypy src
.venv/bin/lint-imports
python tools/verify_models.py
```

Real backends are opt-in with `INGRAV_RUN_REAL_BACKENDS=1`. Do not weaken or
skip a test to get green; fix the code or explain the limitation.

Current known baseline: storage tests cover staged writes, flat plural class
paths, v1 → v2 migration, every capture mode, crop clamping, failed writes, CSV
idempotency/quoting/formula guarding, the storage CLI, and a synthetic-video +
fake-backend engine run that produces `cars`/`trucks` folders, rows and the
combined CSV. Tracking tests cover two-stage association, low-confidence
recovery, motion bridging, buffer expiry and reset. Accuracy tooling tests cover
the OCR cascade rules, OpenVINO export provenance/refusal, and test-split
freezing/leakage/tamper detection.

---

## 7. Working rules

1. **Stage the work.** Inspect first, then implement, then test, then document.
   Report what works, what is stubbed and any deviation.
2. **Fail soft.** Camera drop, disk error, missing model, OCR failure or a
   full queue must not crash the process.
3. **No hard-coded paths, URLs, credentials or thresholds.** Configuration
   belongs in YAML/`.env`; secrets never in the repo.
4. **No unbounded memory.** Use bounded queues, capped maps and drop-oldest
   latest-frame slots.
5. **Do not write to SQLite or disk from the inference thread.**
6. **Do not delete user data.** No automatic purge of evidence/DB/legacy
   folders; retention is an explicit, documented job.
7. **Ask when blocked.** Camera credentials, owner footage, plate labels,
   licence decisions and retention policy are owner inputs — never invent
   them.
8. **Do not commit or push automatically.** The owner reviews changes first.
   Never force-push or rewrite published history.
9. **Keep commits small** with conventional messages (`feat:`, `fix:`,
   `test:`, `docs:`, `chore:`).
10. **Update the architecture doc** when crossing a module boundary or
    changing a documented contract.

---

## 8. Current limitations and open decisions

Limitations:

- the four-camera topology, roles and `review_only` policy are configured and
  the association service, bounded tracklet builder, append-only journal and
  visit coordinator are wired into the live engine; the default policy persists
  candidates without linking, and no global identity exists across separate
  visits;
- tracker splits can still create two gate-entry tracklets and therefore two
  visits; this is surfaced as duplicate evidence for review, never merged
  silently;
- visits stay `open`; there is no automatic visit timeout or closing rule yet;
- zone events do not yet create/link inbound records; the default `all` policy
  saves detections anyway, while `events_only` waits for that integration;
- retention/purge, backup/restore, generic `outbox` delivery and operator
  record UI are open; the separate Drive `archive_outbox` is implemented;
- the Kalman/IoU tracker is provisional and untuned on site footage; track ids
  are camera-local, never global identities;
- ANPR accuracy is unmeasured; `config/anpr.yaml` stays `enabled: false`, and
  the OCR cascade fallback stays `null`;
- rectangular ROI only.

Open owner decisions: camera roles/count, OpenCV vs PyAV, default
detector/licence, evidence retention, SQLite → Postgres trigger, inbound
format/year reset.

---

## 9. Reporting template

```
TASK:        <one line>
Done:        <bullets>
Stubbed:     <bullets>
Tests:       <N passed / N failed / N skipped; lint/mypy/import-linter>
Validation:  <commands run + observed result, or "pending owner footage">
Deviations:  <none | description + reason>
Risks:       <list>
Next:        <one line>
```
