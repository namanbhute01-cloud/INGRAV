# Module 01 — Universal Detection Core

**Status:** standalone implementation complete; accuracy on owner footage pending.

Module 01 is the first composable layer of the rebuilt tracker. It accepts a
camera or file feed, crops the configured ROI, runs one interchangeable
detection backend, and reports detections in full-frame pixel coordinates. It
has no web server, SQLite store, tracker, event logic, plate stage or industrial
workflow code.

The package lives at `src/detection_core/` rather than a top-level `module_01/`
directory so it is importable, testable and installable with the rest of the
repository while remaining independent of the application package. The proposed
module tree maps file-for-file:

```
src/detection_core/
├── main.py                 CLI: check / classes / preview / benchmark /
│                                dataset-check / evaluate / native-validate / edit-roi
├── env.py                  minimal .env loader shared with the app entrypoint
├── pipeline.py             crop → detect → map orchestration
├── types.py                ROIConfig, CropResult, Detection, DetectionResult
├── video/
│   ├── source.py           VideoSource ABC + OpenCV implementation
│   ├── webcam.py           WebcamSource
│   ├── rtsp.py             RTSPSource with credential masking
│   └── video_file.py       VideoFileSource (optional loop)
├── roi/
│   ├── config.py           JSON/YAML ROI load and save
│   ├── cropper.py          padded crop + crop→frame box mapping
│   └── editor.py           optional OpenCV drag-to-draw editor
├── detection/
│   ├── base.py             DetectionBackend ABC, class aliases
│   ├── schemas.py          JSON detection payloads
│   ├── fake.py             deterministic test backend
│   ├── registry.py         backend factory
│   ├── yolo_backend.py     Ultralytics YOLO26n (optional extra)
│   └── mirage_backend.py   Cactus Compute Mirage (optional extra)
├── benchmark/
│   ├── runner.py           identical-frame benchmark + report
│   ├── accuracy.py         matching, precision/recall/F1/mIoU
│   └── performance.py      p50/p95/FPS, RSS, CPU helpers
└── visualization/
    └── renderer.py         ROI, crop, boxes and labels
```

The only application dependency is the pure, I/O-free
`industrial_vision.core.types` / `core.geometry` module. Module 01 never imports
`industrial_vision.engine`, the web app, the ROI store or the database.

## Backend contract

```python
class DetectionBackend(ABC):
    def load(self) -> None: ...
    def detect(self, image_bgr, *, imgsz=None) -> list[Detection]: ...
    def unload(self) -> None: ...
```

- `detect` receives **only the padded ROI crop**, never the full frame.
- It returns boxes in **crop pixels**. The pipeline adds the crop origin and
  clamps to the frame before anything else sees the detection.
- Mirage returns boxes on its native 0–1000 crop scale; the backend converts
  them to crop pixels first, so every downstream consumer has one coordinate
  system.
- YOLO receives the dynamic `imgsz` chosen from the crop side
  (`ceil_to_multiple(side, 32)`, clamped to 320–960). Mirage ignores `imgsz`
  because its vision encoder has a fixed input resolution.
- `load`/`unload` make cold-start and RAM measurements possible without
  recreating the process.
- Backend failures are typed (`BackendUnavailableError`, `BackendError`) and
  the benchmark records them instead of aborting the whole comparison.

## Live application integration

The web application does not reimplement the crop → detect → map path. It
selects a backend through the factory (`create_backend`) using the
`detector.backend` key of `cameras.yaml` and runs it through the shared
`DetectionPipeline` inside the async live worker, so the preview, the operator
monitoring policy and the benchmark all observe the same crop and coordinate
rules.

The operator's monitored classes and confidence floor are applied by the
application after the backend returns detections; the backend itself may keep
open-vocabulary labels when it receives an empty class list.

## Install

```bash
# YOLO only
pip install -e ".[detect]"

# Mirage only
pip install -e ".[mirage]"

# Both, for the Module 01 comparison
pip install -e ".[detection-core]"
```

`cactus-compute` is Apache-2.0. Ultralytics is AGPL-3.0; the commercial
decision is still open (see `docs/DECISIONS.md` D-001/D-019). Set
`CACTUS_TELEMETRY=0` to disable Mirage's anonymous usage counter.

## Environment variables

The CLI resolves feed and backend defaults from the environment; explicit CLI
flags always win:

| Variable | Default | Purpose |
|---|---|---|
| `DETECTION_SOURCE` | — | Feed source: RTSP URL, video file path, or webcam index |
| `DETECTION_BACKEND` | `yolo` | Backend: `yolo` \| `mirage` \| `fake` |
| `DETECTION_MODEL` | `yolo26n.pt` | YOLO weights path |
| `DETECTION_CLASSES` | `truck,bus,car` | Comma-separated class names |
| `DETECTION_CONF` | `0.35` | Confidence threshold |
| `DETECTION_IMGSZ` | `640` | YOLO input size (multiple of 32, clamped to 320–960) |
| `DETECTION_DEVICE` | `auto` | YOLO device (`auto` \| `cpu` \| `0`) |
| `CAM_01_SOURCE_TYPE` | `file` | Source type: `rtsp` \| `file` \| `webcam` |
| `CAM_01_SOURCE_URL` | `data/samples/sample.mp4` | Source value: stream / file / index |
| `CAM_01_RTSP_TRANSPORT` | `tcp` | RTSP transport: `tcp` \| `udp` |

Both entrypoints load `.env` from the working directory automatically, so the
same file drives the web app and the Module 01 CLI. Shell-exported variables
win over file values. Copy `.env.example` to `.env` once and edit the active
source:

```bash
cp .env.example .env
```

Webcam:

```dotenv
CAM_01_SOURCE_TYPE=webcam
CAM_01_SOURCE_URL=0
```

RTSP / IP / CCTV camera:

```dotenv
CAM_01_SOURCE_TYPE=rtsp
CAM_01_SOURCE_URL=rtsp://user:password@camera.local:554/stream1
CAM_01_RTSP_TRANSPORT=tcp
```

Recorded video for detection or simulation:

```dotenv
CAM_01_SOURCE_TYPE=file
CAM_01_SOURCE_URL=/home/me/videos/truck_gate.mp4
```

Then run without repeating the source:

```bash
python -m detection_core.main preview --frames 3 --out /tmp/module01-preview
```

The Module 01 CLI reads `CAM_01_SOURCE_URL` (or the CLI-only
`DETECTION_SOURCE`) and auto-detects whether the value is an RTSP URL, a
webcam index/device or a file. The web app also reads
`CAM_01_SOURCE_TYPE`; keep the type and value consistent. CLI flags always
override `.env`.

## Commands

Report runtime, model and hardware availability:

```bash
python -m detection_core.main check
```

Run one backend on a file, webcam or RTSP source and write annotated frames:

```bash
python -m detection_core.main preview \
  --source data/samples/sample.mp4 \
  --backend yolo \
  --frames 3 \
  --roi 0.15,0.25,0.70,0.55 \
  --out /tmp/module01-preview
```

Compare both backends on identical still images:

```bash
python -m detection_core.main benchmark \
  --images /path/to/frames \
  --backend yolo \
  --backend mirage \
  --ground-truth annotations.json \
  --json /tmp/module01.json \
  --markdown /tmp/module01.md \
  --annotate /tmp/module01-annotated
```

Compare on frames sampled evenly from one clip:

```bash
python -m detection_core.main benchmark \
  --source data/samples/sample.mp4 \
  --frames 5 \
  --backend yolo \
  --backend mirage
```

### Dataset validation and evaluation

The rebaseline dataset lives at `datasets/vehicle_detection_v1/`. Its classes
are dataset-local (`car=0, bus=1, truck=2, motorcycle=3`), not COCO ids.
Images are grouped by recording/session/visit using
`<group>__<frame>.<ext>`; the validator rejects cross-split duplicate and
group leakage. It reports `status: empty` and `accuracy: NOT EVALUATED` until
real labels exist.

```bash
# Decode, label, bounds, orphan, duplicate and leakage checks (never writes).
python tools/validate_dataset.py datasets/vehicle_detection_v1
python -m ingrav.apps.cli.detection_cli dataset-check \
  --dataset datasets/vehicle_detection_v1

# Exact live pipeline: crop -> infer -> map, then match against labels.
python -m ingrav.apps.cli.detection_cli evaluate \
  --dataset datasets/vehicle_detection_v1 \
  --split val \
  --out runs/detection/baseline/val

# Native Ultralytics validation.  Refuses a checkpoint whose classes do not
# match dataset.yaml, so a stock COCO model cannot masquerade as fine-tuned.
python -m ingrav.apps.cli.detection_cli native-validate \
  --data datasets/vehicle_detection_v1/dataset.yaml \
  --split val
```

`evaluate` writes `report.json`, `report.md`, `predictions.csv` and
`config_snapshot.yaml`, with per-class precision/recall/F1/mIoU, false
positives/negatives, wrong-class matches, per-scenario metrics and an explicit
truck-versus-bus confusion table. Use `--split test` only once, after the split
is frozen. Do not tune on test.

Draw a ROI locally (requires an OpenCV GUI; the browser editor is the primary
operator UI):

```bash
python -m detection_core.main edit-roi \
  --source data/samples/sample.mp4 \
  --output roi.json
```

ROI files are normalised fractions and can be JSON or YAML:

```json
{"roi": {"x": 0.15, "y": 0.25, "w": 0.70, "h": 0.55, "pad_pct": 0.10}}
```

## Benchmark methodology

The runner decodes each sample **once**, stores the BGR array, and replays the
same array and ROI crop through every backend. Latency covers the backend
`detect` call only; decoding, cropping and coordinate mapping are excluded so
both models are compared on the same work. The report contains:

| Metric | Source |
|---|---|
| Cold start | `backend.load()`, including lazy runtime imports |
| First inference | first warm-up call, reported separately |
| p50 / p95 / mean / min / max | per-frame `detect` wall time |
| FPS | `1000 / mean_ms` (inference-only upper bound) |
| RSS after load, peak RSS | `psutil` / `resource` (process-wide) |
| CPU cores used | process CPU seconds ÷ timed wall time |
| Precision / recall / F1 | greedy per-class matching at an IoU threshold |
| mIoU | mean IoU of true positives |

Ground truth is optional. When supplied, it is matched by class name (truck,
bus, car, …) and IoU, greedily by descending confidence. Predictions of the
wrong class are a false positive **and** a false negative.

**RAM must be compared with one backend per process.** A single process that
loads YOLO/PyTorch and then Mirage retains allocator arenas, so the second
backend's RSS is inflated. Run the CLI once per backend when memory is the
metric; the JSON report includes cold start, RSS and peak RSS for that process.

Annotation JSON format:

```json
{
  "images": {
    "truck_front.jpg": {
      "scenario": "truck fully visible",
      "roi": {"x": 0.0, "y": 0.2, "w": 0.9, "h": 0.7},
      "objects": [
        {"class": "truck", "box": [40, 360, 1240, 1540]}
      ]
    },
    "empty_road.jpg": {"scenario": "empty road", "objects": []}
  }
}
```

`box` values are full-frame pixels `[x0, y0, x1, y1]`. A per-image `roi`
override makes it possible to test entering/leaving/partial-ROI scenarios
without editing the image.

## Accuracy scenarios

The requested comparison covers eight scenarios. Until the owner supplies
representative clips, only still-image proxies are available:

| Scenario | Evidence available now | Status |
|---|---|---|
| Truck fully visible | public still images | qualitative only |
| Truck entering ROI | partial-ROI still replays | plumbing only |
| Truck leaving ROI | partial-ROI still replays | plumbing only |
| Truck far away | none | blocked |
| Two trucks together | one public still | qualitative only |
| Empty road | one public still | qualitative only |
| Cars / buses | public stills | qualitative only |
| Night footage | one public still | qualitative only |

The public images are license-tagged and cached outside the repository. They
are useful for catching gross failures (for example, a truck being labelled
`bus`), not for claiming deployment accuracy. No measured accuracy number is
valid for the real camera angle until owner footage and annotations exist.

## Current limitations

- Detection only: no tracking, event confirmation, deduplication, plates or
  storage. Those are later modules.
- No temporal scenario evaluation yet (entering/leaving a ROI over a sequence
  needs labelled video).
- Mirage's open-vocabulary labels are mapped onto configured classes with a
  small alias table; unusual names are dropped. Empty `--classes` keeps raw
  labels for exploration.
- The renderer and OpenCV ROI editor need a display; the module's benchmark and
  preview paths are headless.
- The synthetic clip is a plumbing fixture, not a detection-accuracy dataset.
- Benchmark numbers in `docs/BENCHMARKS.md` were measured on the development
  laptop, not the target machine.
