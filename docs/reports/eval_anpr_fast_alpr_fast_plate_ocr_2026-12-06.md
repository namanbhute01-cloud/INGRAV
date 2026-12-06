# Module 02 — P1.E ANPR benchmark (owner still)

Generated: 2026-12-06T15:11:32+00:00

**Status:** plumbing/qualitative only — **no accuracy claim**.
**Phase:** P1.E — CLI, benchmark and visualisation.

- Platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- CPU: Intel Celeron N4500 (2 physical / 2 logical cores), x86_64
- RAM: 7.6 GB
- Python: 3.12.3
- Software: `fast-alpr` 0.4.0 / `open-image-models` 0.6.0; `fast-plate-ocr`
  1.1.0; `rapidocr-onnxruntime` 1.4.4; `onnxruntime` 1.32.0; OpenCV 5.1.0;
  NumPy 2.5.4.
- Images: `data/detectedstuff/CAM_01` (0 text-crop sample(s), 1 detector sample(s))
- Labels: `/tmp/opencode/anpr_owner_labels.csv`
- Legible width gate: 80 px; detection IoU threshold: 0.5

> Accuracy values are per-crop or post-vote results on the supplied labels. They become a deployment claim only when the labels come from representative owner footage; otherwise treat them as plumbing/qualitative evidence.

> An em dash (—) in a text-accuracy column means no evaluated row carried a plate-text label; latency and resource numbers for that case are still valid.

## OCR cases

| Case | Samples | Exact | CER | Post-vote exact | too_small | Preprocess p50/p95 (ms) | OCR p50/p95 (ms) | Cold start (s) | RSS (MB) | CPU cores |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fast_plate_ocr[cct-xs-v2-global-model] | 0 | — | — | — | — | 4.3/4.3 | 15.3/15.3 | 0.23 | 117 | 2.03 |
| fast_plate_ocr[cct-xs-v2-global-model]+clahe | 0 | — | — | — | — | 100.9/100.9 | 14.7/14.7 | 0.06 | 122 | 1.90 |
| rapidocr[RapidOCR default recognition model] | 0 | — | — | — | — | 2.9/2.9 | 419.0/419.0 | 0.44 | 161 | 1.75 |
| rapidocr[RapidOCR default recognition model]+clahe | 0 | — | — | — | — | 3.4/3.4 | 449.5/449.5 | 0.20 | 161 | 1.70 |

## Detector cases

| Case | Frames | Legible | Detected | Recall | Predictions | Precision | p50/p95 (ms) | Cold start (s) | RSS (MB) | CPU cores |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fast_alpr | 1 | 0 | 0 | — | 1 | 1.000 | 161.2/161.2 | 0.14 | 161 | 1.67 |
| fast_alpr+band[0.3,1] | 1 | 0 | 0 | — | 1 | 1.000 | 140.2/140.2 | 0.11 | 155 | 1.78 |
| mirage | 1 | 0 | 0 | — | 1 | 1.000 | 14168.7/14168.7 | 1.62 | 197 | 1.72 |
| mirage+band[0.3,1] | 1 | 0 | 0 | — | 1 | 1.000 | 14856.6/14856.6 | 1.21 | 233 | 1.66 |

## Configurations

- OCR `fast_plate_ocr[cct-xs-v2-global-model]`: kind=plate-specific-onnx-ocr, model=cct-xs-v2-global-model, runtime_version=1.1.0, device=cpu
- OCR `fast_plate_ocr[cct-xs-v2-global-model]+clahe`: kind=plate-specific-onnx-ocr, model=cct-xs-v2-global-model, runtime_version=1.1.0, device=cpu
- OCR `rapidocr[RapidOCR default recognition model]`: kind=general-scene-text-ocr, model=RapidOCR default recognition model, runtime_version=1.4.4
- OCR `rapidocr[RapidOCR default recognition model]+clahe`: kind=general-scene-text-ocr, model=RapidOCR default recognition model, runtime_version=1.4.4
- Detector `fast_alpr`: kind=onnx-plate-detector, model=yolo-v9-t-384-license-plate-end2end, runtime_version=0.6.0
- Detector `fast_alpr+band[0.3,1]`: kind=onnx-plate-detector, model=yolo-v9-t-384-license-plate-end2end, runtime_version=0.6.0
- Detector `mirage`: kind=open-vocabulary-plate-detector, model=Cactus-Compute/mirage, runtime_version=4.2.6
- Detector `mirage+band[0.3,1]`: kind=open-vocabulary-plate-detector, model=Cactus-Compute/mirage, runtime_version=4.2.6

## Scope and limitations

- One owner still (`data/detectedstuff/CAM_01/bus_10_10603.jpg`, ignored by
  git) with one supplied plate box `(137, 298, 214, 320)`, 77×22 px. There is
  **no plate-text label**, so exact-match, CER, post-vote accuracy and
  detection recall are unmeasured.
- The 77 px plate is below the 80 px legible-width gate. If the pass were
  text-labelled it would count as `too_small`; that is a camera/ROI-placement
  signal, not an OCR failure.
- Detector precision is 1/1 against the single supplied box. That is a sanity
  check, not a precision estimate.
- Each case ran once, so the "p50/p95" columns are the same single sample.
  Resource numbers are process-wide. Benchmark ≥30 labelled crops per case on
  the target camera before tuning anything.
- Mirage is ≈14.2–14.9 s per frame on this laptop, consistent with the P1.C
  finding that it is not a realtime candidate here. fast-alpr is ≈0.14–0.16 s
  per frame.
- OCR: fast-plate-ocr ≈15 ms per crop; RapidOCR ≈0.42–0.45 s per crop. These
  are latency comparisons only; no read was scored.

## A/B observations

- **CLAHE off → on:** fast-plate-ocr preprocessing 4.3 → 100.9 ms on the first
  CLAHE call; OCR itself 15.3 → 14.7 ms. The preprocessing jump is a single
  first-use measurement and is **not** evidence of a ~97 ms steady-state cost.
  Re-run with ≥30 crops before choosing a default.
- **Vertical band off → [0.3, 1.0]:** fast-alpr 161.2 → 140.2 ms; Mirage 14.17
  → 14.86 s. One frame each; directional only.
- **OCR variant:** not exercised. Only one fast-plate-ocr model is cached
  locally; `--variant` plus repeated `--ocr` flags are the interface for that
  comparison.

## Recommendation

**Default detector + OCR: undecided — pending footage.** No labelled owner
plate text exists, so the G-M02 accuracy gate cannot be evaluated.
`config/anpr.yaml` stays `enabled: false`. The defensible result from this run
is that the six-command CLI, labels parser, A/B plumbing, renderer, export path
and report writer work on real backends without an accuracy or realtime claim.

Latency covers only the named stage; image decode, label parsing and coordinate mapping are excluded. RSS is process-wide: measure one backend per process when memory is the metric. `too_small` is a camera/ROI-placement signal, not an OCR failure. Near-match plates are never merged by the benchmark.

## Reproduce

The owner still is ignored and is not part of the repository. When it is
present, recreate the labels file and run:

```bash
cat > /tmp/opencode/anpr_owner_labels.csv <<'CSV'
file,plate_text,plate_width_px,plate_box,notes
bus_10_10603.jpg,,77,"137,298,214,320",owner frame with a supplied plate box; no text label
CSV

.venv/bin/python -m anpr_core.main benchmark \
  --crops data/detectedstuff/CAM_01 \
  --labels /tmp/opencode/anpr_owner_labels.csv \
  --detector fast_alpr --detector mirage \
  --ocr fast_plate_ocr --ocr rapidocr \
  --clahe both --band both --quiet \
  --json /tmp/anpr_owner_report.json \
  --markdown /tmp/anpr_owner_report.md
```

The checked-in copy is this file; regenerate to a temporary path so these notes
are not overwritten. The deterministic-fake path is exercised by A-15 in
`tests/anpr/test_anpr_benchmark.py` and by:

```bash
python -m anpr_core.main benchmark --crops <synthetic-dir> \
  --labels <labels.csv> --ocr fake --clahe both --quiet
```
