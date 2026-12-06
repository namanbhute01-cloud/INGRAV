# Module 02 — P1.C detector conformance and plumbing report

**Status:** plumbing/qualitative only — **no accuracy claim**.
**Measured:** 2026-12-06
**Phase:** P1.C real plate detectors

## Result

| Backend | Runtime / weights | Runnable | A-10 conformance |
|---|---|---:|---|
| `fast_alpr` | `open-image-models` 0.6.0, `fast-alpr` 0.4.0, `yolo-v9-t-384-license-plate-end2end` (runtime cache) | yes | pass |
| `mirage` | `cactus-compute` 4.2.6, `Cactus-Compute/mirage` (runtime cache), plate labels selected from open-vocabulary output | yes | pass |
| `yolo_plate` (Ultralytics plate weights) | — | no | not run — no plate weights were supplied; options are recorded in `docs/DECISIONS.md` |

Both runnable backends were exercised with the opt-in A-10 suite:

```bash
INGRAV_RUN_REAL_BACKENDS=1 .venv/bin/python -m pytest \
  tests/anpr/test_anpr_real_backends.py -q
```

- `fast_alpr`: 2 passed in 2.56 s (both A-10 and the owner-crop check).
- `mirage`: 2 passed in 134.48 s (the slow runtime dominates).

A missing runtime/weights skips with the backend's error message; the default
suite skips both before loading anything.

## Hardware and software

- 2 logical CPU cores Intel Celeron N4500 @ 1.10 GHz, 7.6 GB RAM, Linux 7.0.0
  x86_64, Python 3.12.3.
- `onnxruntime` 1.32.0, `opencv-python-headless` 5.0.0.93, NumPy 2.5.4.
- No GPU, CUDA or model-specific acceleration was used.

## Qualitative owner-crop check

Sample: `data/detectedstuff/CAM_01/bus_10_10603.jpg` (262×323 BGR crop from
owner footage). This crop has **no plate-text label**, so only box plausibility
is reported.

| Backend | Detections | Best box (px) | Size (px) | Aspect | Confidence | Warm inference |
|---|---:|---|---:|---:|---:|---:|
| `fast_alpr` | 1 | (137, 298, 214, 320) | 77×22 | 3.50 | 0.921 | 0.293 s |
| `mirage` | 1 | (144, 300, 213, 320) | 69×20 | 3.45 | 0.669 | 34.15 s |

The boxes are visually plausible for a rear plate on this bus crop and both
fall inside the region. This is not a recall or precision measurement.

## Warm latency on five owner crops (`fast_alpr`)

Same process, five crops, no warm-up call beyond the first timed crop; each
timing covers only `detector.detect()` (decode excluded):

| Crop | Region size | Detections | Best confidence | Latency |
|---|---:|---:|---:|---:|
| `bus_10_10603.jpg` | 262×323 | 1 | 0.921 | 0.293 s |
| `bus_10_10661.jpg` | 346×216 | 1 | 0.799 | 0.250 s |
| `bus_10_10667.jpg` | 349×274 | 1 | 0.794 | 0.185 s |
| `bus_10_10818.jpg` | 251×233 | 2 | 0.887 | 0.178 s |
| `bus_10_11131.jpg` | 177×254 | 1 | 0.830 | 0.194 s |

`fast_alpr` warm p50 = 0.194 s, p95 = 0.285 s; load = 0.326 s. `mirage` load =
1.415 s, single warm inference = 34.15 s on the same class of crop. These are
not a fair head-to-head (different runtime and fixed encoder resolution), and
they are not realtime claims.

## Limitations

- No labelled Indian-plate crops or clips were available, so detection recall,
  precision, OCR exact-match and CER are **unmeasured**. `config/anpr.yaml`
  stays `enabled: false`.
- The owner sample is a single European bus crop. Small, angled, dirty and
  two-line Indian plates are not represented.
- `fast_alpr` model-card licence and weight provenance must be recorded before
  it can become `default`; it remains `candidate`.
- Mirage is a zero-training baseline and is too slow on this laptop for live
  frames; it remains a comparison candidate only.
- Ultralytics YOLO plate weights were not invented or downloaded. If the owner
  supplies weights, `detect/yolo_plate.py` can be added and run through the same
  A-10 suite; otherwise the fast-alpr ONNX path is the development candidate.

## Reproduce

```bash
.venv/bin/python -m pytest -q tests/anpr
INGRAV_RUN_REAL_BACKENDS=1 .venv/bin/python -m pytest \
  tests/anpr/test_anpr_real_backends.py -q
```

The manifest entries are `plate_det_fast_alpr_v1` and `plate_det_mirage_v1`
(both `candidate`, `file: null`, no committed weights).
