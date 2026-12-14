# Module 01 — Benchmarks

Measured numbers for the Module 01 Universal Detection Core comparison between
the Mirage backend (`cactus-compute` 4.2.6) and the YOLO backend
(`ultralytics` 8.4.211 / YOLO26n).

**Measured:** 2026-11-20 · **Hardware:** development laptop (2 physical / 2
logical CPU cores, x86_64, Linux, 7.6 GB RAM, Python 3.12.3, OpenCV 5.1.0,
PyTorch 2.15.0, NumPy 2.5.4, `psutil` 7.2.2).

**Versions:**

| Component | Version |
|---|---:|
| `ultralytics` | 8.4.211 |
| YOLO26n weights | `yolo26n.pt` (downloaded from Ultralytics assets on first use) |
| `cactus-compute` | 4.2.6 |
| Mirage model | `Cactus-Compute/mirage` |
| `opencv-python` / `opencv-python-headless` | 5.1.0 / 5.0.0 |
| `numpy` | 2.5.4 |
| `torch` / `torchvision` | 2.15.0 / 0.29.2 |
| `psutil` | 7.2.2 |

## Method

- Each sample is decoded **once** and replayed unchanged through every backend.
- The ROI defaults to the full frame for these runs; `pad_pct` was 0.
- Latency covers **only the backend `detect` call** (decode, crop and
  coordinate mapping excluded) so both models are compared on the same work.
- One warmup call per backend precedes timed calls; cold start
  (`backend.load()`, including lazy runtime imports) and first-inference are
  reported separately.
- **One backend per process** for RSS numbers (loading PyTorch then Mirage in a
  single process retains allocator arenas, which would inflate the second
  backend's RSS).
- Accuracy (precision/recall/F1/mIoU) is reported only when ground truth was
  supplied; none of the runs below had annotations, so accuracy is `—`.

## Run 1 — Synthetic clip, full-frame ROI (5 frames, 1280×720, `data/samples/sample.mp4`)

Plumbing validation with the deterministic synthetic clip (moving rectangle on
plain background). No vehicles are present, so detections are expected to be 0;
this run proves the decode → crop → backend → map → report path end to end.

| Backend | Cold start (s) | First inference (ms) | p50 (ms) | p95 (ms) | Mean FPS | RSS load (MB) | Peak RSS (MB) | CPU cores |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fake | 0.00 | 0.01 | 0.01 | 0.01 | 154435.4 | 80 | 86 | 0.00 |
| yolo | 7.29 | 5086.1 | 990.1 | 1175.8 | 0.96 | 518 | 672 | 0.91 |
| mirage | 1.23 | 13685.3 | 15404.0 | 25851.7 | 0.06 | 155 | 219 | 1.58 |

## Run 2 — Licensed stills, full-frame ROI (7 images, 1280×853×1707)

Public, license-tagged images from Wikimedia Commons (see
`docs/MODULE_01.md` for attribution). Full-frame ROI; YOLO resolved its dynamic
`imgsz` to 640 for these stills.

| Backend | Cold start (s) | First inference (ms) | p50 (ms) | p95 (ms) | Mean FPS | RSS load (MB) | Peak RSS (MB) | CPU cores |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| yolo | 6.91 | 7197.8 | 1280.8 | 1350.0 | 0.84 | 456 | 642 | 0.94 |
| mirage | 1.20 | 26777.2 | 17651.4 | 25572.0 | 0.05 | 622 | 643 | 1.58 |

## Run 3 — Qualitative still-image results (no annotations)

Per-scenario detections on the 7 stills (full-frame ROI, no ground truth):

| Backend | Scenario | Frames | Detections | Classes | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---|---:|---:|
| yolo | bus_front | 1 | 2 | bus 2 | 1367.0 | 1367.0 |
| yolo | car_front | 1 | 3 | car 3 | 1090.5 | 1090.5 |
| yolo | empty_road | 1 | 0 | — | 940.3 | 940.3 |
| yolo | night_truck | 1 | 1 | truck 1 | 1078.0 | 1078.0 |
| yolo | truck_front | 1 | 1 | bus 1 | 1301.7 | 1301.7 |
| yolo | truck_side | 1 | 2 | bus 2 | 1310.5 | 1310.5 |
| yolo | truck_two | 1 | 3 | truck 3 | 1280.8 | 1280.8 |
| mirage | bus_front | 1 | 1 | bus 1 | 28044.4 | 28044.4 |
| mirage | car_front | 1 | 2 | car 2 | 19802.9 | 19802.9 |
| mirage | empty_road | 1 | 0 | — | 17484.5 | 17484.5 |
| mirage | night_truck | 1 | 3 | truck 3 | 17291.3 | 17291.3 |
| mirage | truck_front | 1 | 1 | bus 1 | 18105.1 | 18105.1 |
| mirage | truck_side | 1 | 2 | bus 1, car 1 | 17651.4 | 17651.4 |
| mirage | truck_two | 1 | 1 | truck 1 | 16366.7 | 16366.7 |

## Honest interpretation

- **Speed:** YOLO26n is the faster backend on this hardware (p50 ≈ 990–1280 ms
  and ≈ 0.84–0.96 mean FPS on the stills / synthetic clip; cold start ≈ 7.3 s).
  Mirage's first inference after cold start is slow (13.7–26.8 s) and its warm
  inference is ≈ 15–18 s per frame (≈ 0.05–0.06 FPS) — far below realtime.
- **Accuracy:** these numbers come from **no ground truth**. The qualitative
  results already expose a gross class error: both backends labelled
  `truck_front.jpg` as `bus`. Mirage also mixed classes on `truck_side.jpg`
  (`bus` + `car`) and drew two `truck` boxes plus an `excavator` false positive in
  `truck_two.jpg`. These are qualitative observations on public stills, not
  measured precision/recall.
- **Night footage / far vehicles:** not evaluated beyond the single `night_truck`
  still. No claim of night performance or small-vehicle detection is made.

None of these numbers are valid for the real camera angle, the target hardware,
or the night footage. They are sufficient to prove the plumbing (identical frames
and crops, coordinate mapping, fail-soft reporting) works and to start the
backend comparison once owner-supplied representative footage with annotations
arrives.

## Live application path (S3)

The web application consumes Module 01 backends directly. The engine builds one
backend per camera through a backend factory and the live worker runs it on the
padded ROI crop through the shared pipeline, sampled at `sampling.sample_fps`.

Measured live on the development laptop (webcam source, `/dev/video0`) through
the engine's worker:

- Mirage cold start plus first inference through the full crop path:
  ≈ 40 s.
- Mirage warm inference p50: ≈ 14–17 s; ≈ 0.05–0.07 mean FPS — realtime overlay is
  not achievable on this hardware with the current backend.

The same live path on the bundled recorded clip (`data/samples/sample.mp4`)
reached `running` with backend `mirage`. YOLO remains selectable through
`DETECTION_BACKEND=yolo` for comparison.

---

# Module 02 — ANPR (P1.E)

**Measured:** 2026-12-06 · **Status:** plumbing/qualitative only — **no accuracy
claim**. Full report:
[`docs/reports/eval_anpr_fast_alpr_fast_plate_ocr_2026-12-06.md`](reports/eval_anpr_fast_alpr_fast_plate_ocr_2026-12-06.md).

**Dataset:** one owner still (`data/detectedstuff/CAM_01/bus_10_10603.jpg`,
ignored by git), 262×323 px, with one supplied plate box `(137, 298, 214, 320)`
= 77×22 px and **no plate-text label**. The plate was below the 80 px gate
used for this run; the shipped provisional gate is now 64 px after a direct
read of the same crop. Each case ran once, so p50 and p95 are the same sample.

**Hardware:** Intel Celeron N4500 (2 physical / 2 logical cores), 7.6 GB RAM,
no GPU, Linux x86_64, Python 3.12.3, OpenCV 5.1.0, NumPy 2.5.4.

**Versions:** `fast-alpr` 0.4.0 / `open-image-models` 0.6.0,
`fast-plate-ocr` 1.1.0, `rapidocr-onnxruntime` 1.4.4, `onnxruntime` 1.32.0.

## Detector cases (one still)

| Detector | Variant | Cold start (s) | p50 (ms) | Predictions | Precision* |
|---|---|---:|---:|---:|---:|
| fast-alpr | full frame | 0.14 | 161.2 | 1 | 1/1 |
| fast-alpr | vertical band [0.3, 1.0] | 0.11 | 140.2 | 1 | 1/1 |
| Mirage | full frame | 1.62 | 14168.7 | 1 | 1/1 |
| Mirage | vertical band [0.3, 1.0] | 1.21 | 14856.6 | 1 | 1/1 |

\* Precision against the single supplied box. This is a sanity check, not a
precision estimate; recall is unmeasured because no label carries text.

## OCR cases (one plate crop)

| OCR | Preprocess p50 (ms) | OCR p50 (ms) | Cold start (s) | Text labels |
|---|---:|---:|---:|---:|
| fast-plate-ocr `cct-xs-v2-global-model` | 4.3 | 15.3 | 0.23 | 0 |
| fast-plate-ocr + CLAHE | 100.9 | 14.7 | 0.06 | 0 |
| RapidOCR | 2.9 | 419.0 | 0.44 | 0 |
| RapidOCR + CLAHE | 3.4 | 449.5 | 0.20 | 0 |

## Honest interpretation

- **No accuracy numbers.** There is no labelled plate text anywhere in the
  repository, so exact-match, CER, post-vote accuracy and detection recall are
  unmeasured. The report's `—` entries mean "no text label", not zero error.
- **Latency order is clear.** fast-alpr is ≈0.14–0.16 s per frame
  (inference-only) on this laptop; Mirage is ≈14.2–14.9 s, so Mirage is not a
  realtime ANPR candidate here. fast-plate-ocr is ≈15 ms per crop; RapidOCR is
  ≈0.42–0.45 s.
- **CLAHE is not judged from this run.** The 100.9 ms preprocessing sample is
  the first CLAHE call; a single first-use measurement cannot separate
  initialisation cost from steady-state cost. Re-run with ≥30 crops before
  choosing a default.
- **The width gate matters.** This owner plate is 77 px wide. A later direct
  read returned `WI445FP` at `0.9989`, so the shipped gate was lowered to
  64×16 px provisionally; the 80 px run above still stands as the original
  camera/ROI-placement finding. Re-measure on labelled footage.
- **Default detector + OCR: undecided — pending footage.** `config/anpr.yaml`
  stays `enabled: false`. P1.E proves the CLI, labels parser, A/B plumbing,
  renderer, export path and report writer work on real backends.

## Reproduce

See the report's "Reproduce" section for the exact labels CSV and command. The
owner still is ignored, so the command is reproducible only on a machine that
has it; the deterministic fake path is covered by
`tests/anpr/test_anpr_benchmark.py`.

---

# Owner-footage validation protocol

No owner footage or labelled plate text is in this repository. The commands
below define what must be collected and how it will be measured; they are not
results. Do not quote an accuracy, camera-load or production-readiness number
until the corresponding stage has completed on owner data.

## Stage 1 — ANPR sanity set (50 labelled crops)

Collect 50 plate crops from real gate footage covering day, night, headlight
glare, rain, angle, partial occlusion and both near/far plates. Keep the
original crop files and write `labels.csv` with the documented columns:

```csv
file,plate_text,plate_width_px,notes
crop_001.jpg,MH12AB1234,120,front daylight
crop_002.jpg,,,negative crop
```

Include at least 10 negatives (no readable plate) and keep the true text
unedited. Run both candidate OCRs on identical crops:

```bash
python -m anpr_core.main benchmark --crops owner/anpr/crops \
  --labels owner/anpr/labels.csv \
  --detector fast_alpr --ocr fast_plate_ocr --ocr rapidocr \
  --clahe off --band off \
  --json runs/anpr/sanity.json --markdown runs/anpr/sanity.md
```

Accept the set only if the report has text labels; `—` means unmeasured.
Record exact-match, CER, detection recall/precision, `too_small` share, p50/p95
and RSS. This is a sanity/evaluation set, not training data, and 50 crops are
too few for a stable accuracy claim.

## Stage 2 — Encounter set (200–500 visits)

Collect 200–500 complete gate encounters (all four camera views where
available), not isolated frames. Label vehicle boxes with the
`datasets/vehicle_detection_v1/` guidelines and freeze by visit/session:

- extract native-resolution frames; name them
  `<visit-or-session>__<frame>.<ext>`;
- assign every visit to exactly one of train/val/test; never split adjacent
  frames;
- include empty-road and non-truck frames;
- keep the test split untouched, then run:

```bash
python tools/validate_dataset.py datasets/vehicle_detection_v1 --require-images
python -m ingrav.apps.cli.detection_cli dataset-check \
  --dataset datasets/vehicle_detection_v1
python -m ingrav.apps.cli.detection_cli freeze-test \
  --dataset datasets/vehicle_detection_v1
python -m ingrav.apps.cli.detection_cli evaluate \
  --dataset datasets/vehicle_detection_v1 --split test \
  --out runs/detection/owner/test
```

Report per-class precision/recall/F1/mIoU, truck/bus confusion, false
positives per empty frame and per-scenario results. Split sizes must be
reported with the result; a small test split widens uncertainty and must be
stated as such.

## Stage 3 — Live camera load

Replay one owner clip per camera through the exact engine path and record
detection p50/p95, dropped frames, CPU cores, process/peak RSS and queue
backlog at the configured `sample_fps`, `imgsz_min`/`imgsz_max` and tracker
settings. Run one camera at a time, then all enabled cameras together. State
the hardware, clip duration, resolution and model version. If the full set does
not sustain the configured sampling rate, report the measured rate instead of
calling it realtime.

## Privacy and retention

Plate text and vehicle images are personal-data-adjacent. Keep owner data
outside Git (`owner/` or another ignored path), restrict access, apply the
configured retention period and delete raw clips when the evaluation is
complete. Never commit credentials, tokens or plate images used for evaluation.


## Reproduce

```bash
python -m detection_core.main check

python -m detection_core.main benchmark \
  --images /path/to/frames \
  --backend yolo --backend mirage \
  --ground-truth annotations.json \
  --json /tmp/module01.json --markdown /tmp/module01.md \
  --annotate /tmp/module01-annotated

python -m detection_core.main benchmark \
  --source data/samples/sample.mp4 \
  --frames 5 \
  --backend yolo --backend mirage
```

Reports are written to the paths given by `--json` / `--markdown` and annotated
frames to `--annotate`.
