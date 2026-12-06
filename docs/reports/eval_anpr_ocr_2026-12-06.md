# Module 02 — P1.D OCR conformance and plumbing report

**Status:** plumbing/qualitative only — **no accuracy claim**.
**Measured:** 2026-12-06
**Phase:** P1.D real OCR backends

## Result

| Backend | Runtime / model | Runnable | A-10 conformance |
|---|---|---:|---|
| `fast_plate_ocr` | `fast-plate-ocr` 1.1.0, `cct-xs-v2-global-model` (runtime cache) | yes | pass |
| `rapidocr` | `rapidocr-onnxruntime` 1.4.4, default recognition model, detection disabled for a single crop | yes | pass |
| `paddleocr` | not installed | no | optional candidate not run |

Both runnable backends were exercised with the opt-in suite:

```bash
INGRAV_RUN_REAL_BACKENDS=1 .venv/bin/python -m pytest \
  tests/anpr/test_anpr_real_backends.py -q -k fast_plate_ocr
INGRAV_RUN_REAL_BACKENDS=1 .venv/bin/python -m pytest \
  tests/anpr/test_anpr_real_backends.py -q -k rapidocr
```

- `fast_plate_ocr`: 2 passed in 1.38 s.
- `rapidocr`: 2 passed in 3.88 s.
- Default suite: both skip before loading a model; missing runtimes/weights skip
  with the backend's error message.

## Hardware and software

- 2 logical CPU cores Intel Celeron N4500 @ 1.10 GHz, 7.6 GB RAM, Linux 7.0.0
  x86_64, Python 3.12.3.
- `onnxruntime` 1.32.0, `opencv-python-headless` 5.0.0.93, NumPy 2.5.4.
- No GPU, CUDA or model-specific acceleration was used.

## Sample plate crop

- Source: `data/detectedstuff/CAM_01/bus_10_10603.jpg` (owner footage).
- Crop: 77×22 px box at `(137, 298, 214, 320)`, produced by the fast-alpr
  candidate in the P1.C report.
- Pipeline preprocessing: deskew −2.5°, single line, resized to 48×168, CLAHE
  off (default).
- This crop has **no plate-text label**; the read below is a qualitative
  plumbing check only. The exact text is intentionally not recorded here.

| Backend | Input | Read length | Confidence | Inference |
|---|---|---:|---:|---:|
| `fast_plate_ocr` | raw crop | 7 chars | 0.9987 (mean per-char) | 0.015 s |
| `fast_plate_ocr` | preprocessed | 7 chars | 0.9954 | 0.017 s |
| `rapidocr` | raw crop | 8 chars (one separator) | 0.8892 | 0.501 s |
| `rapidocr` | preprocessed | 8 chars (one separator) | 0.9056 | 0.451 s |

The two candidates agreed on the alphanumeric sequence except for one
character confusion and the separator. That is an observation from one crop,
not a CER or exact-match result.

Cold load in this run: `fast_plate_ocr` 0.224 s, `rapidocr` 0.233 s. The
plate-specific model returns per-character confidences; RapidOCR returns only
a line score.

## Limitations

- One European plate crop, no labelled Indian-plate examples: exact-match,
  CER and per-region accuracy are **unmeasured**. `config/anpr.yaml` stays
  `enabled: false`.
- `fast_plate_ocr` uses a global Latin model; Indian plate coverage and the
  model-card licence must be checked before it can become `default`.
- RapidOCR is general scene text, not plate-specific. It is a comparison
  candidate only and is slower here.
- PaddleOCR was not installed; the optional third candidate is documented as
  not run rather than silently skipped.
- No OCR output was logged at INFO or above, and no plate crops or text are
  committed by this change.

## Reproduce

```bash
.venv/bin/python -m pytest -q tests/anpr
INGRAV_RUN_REAL_BACKENDS=1 .venv/bin/python -m pytest \
  tests/anpr/test_anpr_real_backends.py -q
```

Manifest entries: `plate_ocr_fast_v1` and `plate_ocr_rapidocr_v1` (both
`candidate`, `file: null`, no committed weights).
