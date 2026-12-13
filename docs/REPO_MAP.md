# INGRAV — Repository Map (current)

**Updated:** 2026-12-13 · **Branch:** `main`
**Scope:** the `src/ingrav` namespace after the platform restructuring and the
live-detection → Module 03 storage integration.

---

## 1. Executive summary

One top-level package `ingrav` now contains the target layers:

```
ingrav.contracts + ingrav.runtime   (L0, pure / shared services)
ingrav.foundation                   (L1, siblings: video_source, detection, storage)
ingrav.capabilities                (L2, siblings: tracking, zone_events, anpr, cargo_inspection)
ingrav.usecases                   (L3)
ingrav.apps                        (L4)
```

Legacy top-level packages `industrial_vision`, `detection_core`, `anpr_core`
and `ingrav_contracts` remain as compatibility shims for one release and emit
`DeprecationWarning`.

Layers point downward only; foundation modules never import each other;
capability modules never import each other; contracts import only the stdlib
and NumPy. These rules are enforced by `tests/architecture/`,
`.importlinter` and the CI import-linter job.

---

## 2. Package map

### 2.1 `src/ingrav/contracts/`

Pure value objects and interfaces: `frame(s)`, `region`, `detection`,
`evidence`, `record(s)`, `status`, `ids`, `messages`, `taxonomy`,
`errors`, `geometry`, `clock`, `types` and `interfaces/`
(`video_source`, `detection_backend`, `tracker`, `recognizer`, `storage`,
`tracking`, `events`, `detection`, `anpr`).

### 2.2 `src/ingrav/runtime/`

Shared services: `config/` (`settings`, `sources`, `validate`), `pipeline/`
(`graph`, `stages`, `lanes`), `bus`, `queues` (`LatestValue`, `DropOldestQueue`,
`LosslessQueue`), `registry`, `supervisor`, `health`, `logging`, `env`,
`model_registry`, `monitor`, `roi`, `storage_config`.

### 2.3 `src/ingrav/foundation/`

- `video_source/`: `manager.py`, `spec.py`, `health.py`, `reconnect.py`,
  `reader.py`, `stream.py`, `adapters/` (`base`, `opencv`, `webcam`, `rtsp`,
  `url`, `file`, `image_dir`, `push`) and `engines/` (`base`, `opencv`).
- `detection/`: `engine.py`, `registry.py`, `loader.py`, `gate.py`,
  `service.py`, `types.py`, `settings.py`,
  `preprocess/` (`region`, `resize`), `postprocess/` (`classmap`,
  `filters`, `coords`), `backends/` (`base`, `fake`, `registry`,
  `yolo/`, `mirage/`), `evaluation/` (`metrics`, `benchmark`, `report`,
  `dataset`, `native`, `vehicle_eval`, `runner`), `regions/` (`config`, `editor`) and `visualization/`.
- `storage/`: `manager.py`, `ports.py`, `ids.py`, `audit.py`, `retention.py`,
  `backup.py`, `roi_store.py`, `codec.py`,
  `database/` (SQLite helpers, schema v1+v2, namespaced migrations,
  `records`/`detections`/`model_runs` repositories), `evidence/`
  (path manager incl. `build_detection`, staged writer incl.
  `capture_detection`, manifest, checksum, sweeper) and `exporters/`
  (CSV, JSONL, JSON, `datasets.StorageExporter`).

### 2.4 `src/ingrav/capabilities/`

- `tracking/` (`iou.py`).
- `zone_events/` (`tracker.py`).
- `anpr/` (module with detect/ocr/registry/aggregate/visualization …).
- `cargo_inspection/`: inert target skeleton.

### 2.5 `src/ingrav/usecases/inbound_goods/`

- `pipeline.py`: record type, camera roles, ID format.
- `transaction/`: `reducer.py`, `checklist.py`, `lifecycle.py`,
  `correlation.py`, `service.py`.
- `rules/`: `weight.py`.
- `integration/`: `po.py`, `weighbridge/`.
- `templates/`: `columns.py`, `receipt.py`.
- Deprecated import paths `model.py` and `service.py` remain as shims.

### 2.6 `src/ingrav/apps/`

- `cli/`: `main.py`, `detection_cli.py`, `inbound_cli.py`, `storage_cli.py`,
  `live.py`, `video_samples.py`.
- `web/`: `app.py`, `routes.py`, `mjpeg.py`, `static/`.
- `engine.py` and `detection_storage.py` are shared app wiring.
- `evidence.py` is a deprecated legacy crop store with no live call sites.

### 2.7 Top-level compatibility shims

`src/industrial_vision/`, `src/detection_core/`, `src/anpr_core/`,
`src/ingrav_contracts/`.

---

## 2.8 Top-level operational folders

- `datasets/vehicle_detection_v1/` — empty vehicle detection dataset
  skeleton (grouped train/val/test images and labels, `dataset.yaml`,
  `dataset_manifest.json`, `annotation_guidelines.md`). Accuracy is
  `NOT EVALUATED` until owner-labelled footage is supplied.
- `tools/validate_dataset.py` — read-only dataset validator (decode, label,
  bounds, class, orphan, duplicate and split-leakage checks).
- `docs/reports/detection_rebaseline_initial_audit.md` — initial rebaseline
  audit with verified model, storage and configuration facts.
- `data/archive/` — intentionally absent; the one explicit detection reset
  archive under `data/archive/detection_reset_20261213T113405Z/` was removed
  on 2026-12-13 on explicit request.

## 3. Live detection storage path

```
LiveDetectionWorker (inference thread)
  └─ result_callback → VisionEngine._on_detections
       └─ DetectionRecorder.accept (copy/clamp crop, enqueue, never DB/disk)
            └─ storage worker thread
                 ├─ DetectionRepository.append
                 ├─ capture policy (first|best|interval|all)
                 ├─ EvidenceWriter.capture_detection
                 │    (pending → .partial → fsync → replace → stored/failed)
                 └─ DetectionRepository.set_evidence
```

Detection evidence layout:
`data/events/detections/{plural-class}/{yyyy-mm-dd_HH-MM-SS}_{camera}_{track|untracked}_{evidence_id}.jpg`
with flat `cars/`, `trucks/`, `buses/` folders and one combined
`data/events/detections/detections.csv`.
Record-owned evidence keeps `data/events/records/{INV-...}/{role}/...`.
`ingrav-storage export` rebuilds the combined CSV; `--full` adds the optional
audit CSVs (`evidence_index.csv`, `model_runs.csv`, `inbound_events.csv`).
`ingrav-storage health` checks stored paths.

## 4. Quality gates

`pytest` (full suite, no fixed expected count),
`ruff check src tests tools`,
`ruff format --check src tests tools`,
`mypy src`,
`lint-imports`,
`./start.sh` (web UI starts and `/api/health` answers `ok` or `degraded`).
