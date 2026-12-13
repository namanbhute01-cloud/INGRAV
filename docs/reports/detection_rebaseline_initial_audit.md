# Detection rebaseline — initial audit

Date: 2026-12-13
Repository: `automated_tracker/main_folder`
Git commit: `a3791fb` (all rebaseline changes are uncommitted)

This is an engineering audit, not an accuracy report. No labelled owner
footage exists yet, so every accuracy field below is **NOT EVALUATED**.

## 1. Scope

The rebaseline follows `files/ins.txt`:

1. preserve inbound records, record-owned evidence, ANPR plate evidence,
   ROI/camera configuration, samples, datasets, weights, registry, logs and
   configuration;
2. resolve one canonical YOLO checkpoint and verify it;
3. wire real confidence, NMS IoU, image size, device, class IDs and maximum
   detections into inference;
4. attest the model's real class names and never invent bus/truck mappings;
5. create a grouped vehicle dataset and an evaluation path;
6. reset only unlinked detection output, with an archive, a verified SQLite
   backup and an explicit confirmation token;
7. keep accuracy claims blocked until labelled real footage is evaluated.

## 2. Canonical model

| Field | Verified value |
|---|---|
| Registry id | `vehicle_yolo26n` |
| Path | `models/weights/vehicle_yolo26n.pt` |
| Size | 5,544,453 bytes |
| SHA-256 | `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` |
| Registry SHA-256 match | yes |
| Task | `detect` |
| Backend | Ultralytics YOLO |
| Ultralytics | `8.4.211` |
| Torch | `2.15.0+cu132` (inference on CPU in the shipped `.env`) |
| Licence | AGPL-3.0 |
| Registry status | `candidate` (not promoted to `default`) |

Real `model.names` read from the checkpoint (not assumed COCO IDs):

```text
2: car
3: motorcycle
5: bus
7: truck
```

Registry class map:

```yaml
truck: [truck]
bus: [bus]
car: [car]
motorcycle: [motorcycle]
```

Thresholds and limits are now passed from the registry into `model.predict()`:
`conf=0.35`, NMS `iou=0.50`, `max_det=300`, `imgsz=640`, device from
`DETECTION_DEVICE` (currently `cpu`). `check` and `classes` commands resolve
the registry entry and report the weight path, SHA-256 and resolved IDs.

No bus→truck heuristic exists. A model name that does not map to a configured
canonical class stays `unknown`; the original class name is retained in
`detections.original_class_name`.

## 3. Configuration at audit time

- `.env` uses `DETECTION_MODEL=vehicle_yolo26n` (registry selection), empty
  `DETECTION_CLASSES`, `DETECTION_CONF`, `DETECTION_IOU`, `DETECTION_IMGSZ`
  and `DETECTION_MAX_DET`, so the registry values win.
- `DETECTION_DEVICE=cpu`.
- Source: `data/samples/sample.mp4` (synthetic development clip). No real
  camera feed is configured; the previously supplied phone URL is not in use.
- Camera `CAM_01` ROI: `x=0.30, y=0.40, w=0.40, h=0.40, pad_pct=0.15`.
- Sampling: 5 fps with a motion gate.
- Tracker: ByteTrack configuration `config/bytetrack_v01.yaml`.
- Storage policy: `all` (every accepted detection is persisted, independent
  of record linking).
- Detection image mode: `first`.

## 4. Storage state

Safe reset applied on 2026-12-13 with:

```bash
python -m ingrav.apps.cli.storage_cli reset-detections \
  --apply --confirm DETECTION_RESET
```

Result:

- archive: `data/archive/detection_reset_20261213T113405Z/`
- verified SQLite backup: `.../database/industrial_vision.db`
- detection rows deleted: 36
- detection evidence rows deleted: 45
- existing files archived: 3 (two crops and the old CSV)
- storage health after reset: `ok: true`, `missing_files.count: 0`

Current counts:

| Table | Count |
|---|---:|
| `records` | 0 |
| `detections` | 0 |
| `evidence_files` | 0 |
| `plate_records` | 0 |
| `model_runs` | 15 (provenance retained) |

Detection output is now the required flat layout:

```text
data/events/detections/
├── cars/
├── trucks/
├── buses/
├── motorcycles/
├── unknown/
└── detections.csv
```

The CSV is header-only after the reset. Filenames keep timestamp, camera,
`track_XXXX` or `untracked`, and evidence id:
`{yyyy-mm-dd_HH-MM-SS}_{camera}_{track|untracked}_{evidence_id}.jpg`.

Removed on 2026-12-13 on explicit request: `data/events/_unassigned/`
(41 files) and `data/detectedstuff/` (4,471 files). ROI settings,
camera configuration, samples and the model registry were preserved.
Nothing was committed or pushed.

## 5. Dataset and evaluation

Created `datasets/vehicle_detection_v1/` with:

- `dataset.yaml` — class ids `car=0, bus=1, truck=2, motorcycle=3`;
- `images/{train,val,test}/` and `labels/{train,val,test}/`;
- `annotation_guidelines.md` — box rules, class boundaries, grouping and
  test-split freeze;
- `dataset_manifest.json` — status `empty`, accuracy `NOT EVALUATED`,
  missing owner inputs and required scenarios.

Added tooling:

| Command | Purpose |
|---|---|
| `python tools/validate_dataset.py <root>` | decode, label, bounds, class, orphan, exact/near duplicate, split-leakage checks |
| `python -m ingrav.apps.cli.detection_cli dataset-check` | same checks through the detection CLI |
| `python -m ingrav.apps.cli.detection_cli evaluate` | runs the live crop→infer→map pipeline on a labelled split and writes JSON/Markdown/CSV/annotation artefacts |
| `python -m ingrav.apps.cli.detection_cli native-validate` | runs Ultralytics `YOLO.val` only when the checkpoint classes match the dataset |

Current dataset validation:

```json
{"status": "empty", "ok": true, "images": 0, "accuracy": "NOT EVALUATED"}
```

The evaluation report includes per-class precision/recall/F1/mean IoU,
false positives, false negatives, wrong-class matches, per-scenario metrics
and an explicit truck-versus-bus confusion table. It refuses to report
accuracy when a split has no ground-truth objects. Native validation refuses
a checkpoint whose class names do not match the dataset; a stock checkpoint is
therefore not presented as a fine-tuned result.

The test split is untouched and empty. No mAP, precision, recall or F1 value
is claimed anywhere.

## 6. ANPR status

ANPR remains disabled by default (`config/anpr.yaml: anpr.enabled: false`) in
line with the architecture decision. The standalone reader was inspected and
fixed:

- The shipped quality gate rejected a verified 77×22 px plate as `too_small`
  while the same crop read correctly at OCR confidence `0.9989`. The
  provisional gate is now 64×16 px; this is a legibility KPI, not an accuracy
  claim.
- Unknown-format text is no longer discarded. The format classifier is
  India-specific; a correctly read foreign plate (for example the supplied
  Argentine-style `WD9123A`) is retained as `provisional` with
  `valid_format=none` instead of becoming an empty `unreadable` row.
- Added `python -m ingrav.capabilities.anpr.main plates` with status, camera,
  text-prefix, time, page-size and cursor filters plus table/JSON/CSV output.
  It opens SQLite read-only and never starts the writer.
- Verified on the real supplied crop: `fast_alpr` + `fast_plate_ocr` detect
  `[137,298,214,320]`, read `WI445FP` at `0.9989`, quality passes at 77×22.
- Verified the live worker path on a temporary database: three synthetic
  tracked frames produced a `provisional` plate row with text, vehicle class
  `bus`, two evidence files and no detector/OCR errors.

This is one sample on one machine. It is not an ANPR accuracy measurement.

## 7. Discrepancies and open risks

1. **No labelled real footage.** The dataset is an empty skeleton; accuracy
   is blocked. The synthetic clip is a plumbing fixture only.
2. **No real camera feed.** `.env` currently reads a synthetic sample file;
   live gate placement and plate legibility cannot be validated until the
   owner supplies a working source.
3. **Detection-to-record linking is still absent.** Zone events do not create
   or attach inbound records, so the default `all` policy persists standalone
   observations.
4. **ANPR format coverage is India-centric.** Non-Indian plates remain
   `provisional` and are never auto-confirmed; an operator must review them.
5. **One ANPR sample only.** Detection/OCR quality on the owner's cameras,
   night/glare, motion blur and plate angles is unmeasured.
6. **Model remains a candidate.** Promotion requires a labelled test-split
   evaluation and an explicit report; `eval_report` is still `null`.
7. **Old evidence gap was archived, not repaired.** Most of the 45 DB rows
   pointed at files that no longer existed; the reset removed those rows and
   archived the three surviving files. Those archived files were then removed
   on 2026-12-13 on explicit request, along with `data/events/_unassigned/`
   and `data/detectedstuff/`.

## 8. Verification commands

```bash
python -m ingrav.apps.cli.detection_cli check
python -m ingrav.apps.cli.detection_cli classes
python -m ingrav.apps.cli.detection_cli dataset-check \
  --dataset datasets/vehicle_detection_v1
python tools/validate_dataset.py datasets/vehicle_detection_v1
python -m ingrav.capabilities.anpr.main plates --format table
# (The supplied crop was removed with the legacy data; the read result is
# recorded in section 6 of this audit.)
python -m ingrav.apps.cli.storage_cli health
```

Observed results:

| Check | Result |
|---|---|
| `detection_cli check` | model `vehicle_yolo26n`, weights present, SHA-256 matches, task `detect`, conf 0.35, IoU 0.50, max_det 300 |
| `detection_cli classes` | real ids `car=2`, `motorcycle=3`, `bus=5`, `truck=7`; no bus/truck heuristic |
| `dataset-check` / `tools/validate_dataset.py` | `status: empty`, `ok: true`, 0 images, `accuracy: NOT EVALUATED` |
| `ingrav-storage health` after reset | `ok: true`, 0 missing files |
| plate list on the live database | 0 rows (ANPR stays disabled by default) |
| ANPR `detect` on the supplied crop | box `[137,298,214,320]`, text `WI445FP`, OCR confidence `0.9989`, quality passes at 77×22 |
| full gates | `pytest`: 773 passed, 8 skipped; `ruff check`, `ruff format --check`, `mypy src`, `lint-imports`: clean |

## 9. Next gate

1. Owner supplies representative footage and frame provenance
   (recording/session/visit).
2. Annotate by the guidelines, keep whole visits in one split, freeze test.
3. Run `dataset-check`, then `evaluate` and `native-validate`.
4. Review truck/bus confusion and false negatives on the validation split.
5. Only then consider a larger checkpoint or fine-tuning; promote the model
   only after the frozen test split is evaluated once.
