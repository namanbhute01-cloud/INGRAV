# Module 02 — ANPR and the Plate List

**Status:** P1.A–P1.E standalone implementation complete; accuracy on owner
footage pending. Application persistence, API, UI and live wiring are P1.F.

Module 02 detects and reads number plates inside the operator's ROI, aggregates
multiple reads per vehicle pass, and provides the rules for the searchable plate
list. The package lives at `src/anpr_core/`; it imports only
`ingrav_contracts`, never `detection_core`, `industrial_vision` or a model
runtime at module import time.

```
src/anpr_core/
├── main.py                  CLI: check / read / detect / run / benchmark / export
├── config.py                strict config/anpr.yaml loader
├── pipeline.py              frame → ROI search → detect → preprocess → OCR
├── service.py               pipeline + per-track aggregation lifecycle
├── scheduler.py             bounded OCR scheduling policy
├── errors.py                typed, fail-soft backend errors
├── detect/
│   ├── base.py              PlateDetector ABC
│   ├── fake.py              deterministic test detector
│   ├── registry.py          backend factory
│   ├── fast_alpr.py         ONNX plate detector (candidate)
│   └── mirage_plate.py      Cactus open-vocabulary detector (candidate)
├── ocr/
│   ├── base.py              PlateOcr ABC
│   ├── fake.py              deterministic test OCR
│   ├── registry.py          backend factory
│   ├── fast_plate.py        fast-plate-ocr CCT model (candidate)
│   └── rapidocr.py          RapidOCR recognition-only (candidate)
├── preprocess/plate.py      margin crop, deskew, two-line split, resize, CLAHE
├── search/region.py         ROI-clamped vehicle/plate search region
├── quality/gate.py          width/height/sharpness/brightness/aspect gate
├── text/
│   ├── normalize.py         uppercase alphanumeric normalisation
│   ├── formats_in.py        Indian standard/BH/relaxed validation + correction
│   ├── state_codes.py       editable state-code data loader
│   └── data/in_state_codes.yaml
├── aggregate/
│   ├── consensus.py         weighted vote, optional character vote
│   └── aggregator.py        provisional → confirmed → finalised readings
├── registry/
│   ├── merge.py             dedupe, near-match flag, manual correction
│   └── export.py            read-only CSV / JSONL export rows
├── benchmark/
│   ├── labels.py            labels CSV parser
│   ├── accuracy.py          exact match, CER, matching, vote metrics
│   ├── performance.py       latency, RSS and CPU helpers
│   └── runner.py            identical-input replay + JSON/Markdown report
└── visualization/renderer.py ROI, search boxes, plate text and status
```

## Contracts

```python
class PlateDetector(ABC):
    def load(self) -> None: ...
    def detect(self, region_bgr, *, imgsz=None) -> list[PlateDetection]: ...
    def unload(self) -> None: ...

class PlateOcr(ABC):
    def load(self) -> None: ...
    def recognize(self, plate_bgr) -> OcrResult: ...
    def unload(self) -> None: ...
```

- The detector receives **only the plate search region**, which is clamped to
  the padded operator ROI. It returns boxes in that region's pixels; the
  pipeline maps them back to full-frame coordinates before association.
- The OCR receives the preprocessed plate crop(s), never a full frame. The raw
  OCR string is preserved even when the normaliser applies a validity-checked
  confusable correction.
- Backend exceptions are typed (`DetectorError`, `OcrError`) and converted into
  counters plus degraded observations. A failed backend never kills the frame
  loop and never logs plate text at INFO.
- Real runtimes are imported lazily inside `load()`. Missing extras or weights
  produce a clear error that the CLI reports as a normal failure.

## Plate-reading rules

- Normalisation uppercases and strips separators; the raw string stays in
  `text_raw`.
- Confusable correction only returns a candidate if it becomes a valid Indian
  standard/BH plate. Non-standard and unreadable text is preserved, never
  discarded.
- Consensus is confidence/quality weighted with an optional per-character vote.
  A track moves `provisional → confirmed`; unreadable passes still produce a
  record when the application stores them.
- Exact re-entry inside the dedupe window may merge into the existing record.
  Near matches (edit distance 1) are **never auto-merged**; they are flagged
  with `possible_duplicate_of` for a human.
- Manual correction sets `text_final` and never overwrites `text_auto`.

## Install

```bash
# fast-alpr detector + fast-plate-ocr (CPU, ONNX Runtime)
pip install -e ".[anpr-fast]"

# RapidOCR comparison candidate
pip install -e ".[anpr-rapid]"
```

Weights are downloaded by the runtime into its own cache and are **not**
committed. The shipped backends are `candidate`, not defaults:
`config/anpr.yaml` stays `enabled: false` until labelled owner footage supports
a recommendation. See `docs/DECISIONS.md` D-028–D-032 and
`models/manifest.yaml`.

## Configuration

The CLI reads `--config`, then `$ANPR_CONFIG`, then `config/anpr.yaml` if it
exists. The file has one strict `anpr:` section; unknown keys are errors.

| Section | Key defaults |
|---|---|
| `detector` | `fast_alpr`, `conf: 0.30`, `imgsz: 320–640` |
| `ocr` | `fast_plate_ocr`, `variant: null`, `min_conf: 0.30` |
| `search` | `vehicle_pad_pct: 0.05`, `vertical_band: null` |
| `quality` | 80 px wide, 18 px high, sharpness 40, brightness 40–220, aspect 1.5–6.5 |
| `schedule` | detect every sample, OCR ≥0.3 s apart, 15 OCRs/track, +2 after confirm |
| `consensus` | 3 frames, 0.60 agreement, 1.2 weight, char vote on, buffer 40 |
| `registry` | 900 s dedupe window, flag edit distance 1 |
| `privacy` | no plate-text logging, 90-day retention target |

`enabled: false` means the application starts exactly as before (P1.F will wire
the flag); the standalone CLI ignores `enabled` because invoking it is itself
the explicit action.

## Commands

```bash
# Backends, packages, hardware, config and model-manifest presence
python -m anpr_core.main check

# OCR + normalise one plate crop (JSON payload with --json)
python -m anpr_core.main read --image plate.jpg --ocr fast_plate_ocr --json

# Detect and read every plate in a still; writes annotated.jpg + plates.json
python -m anpr_core.main detect --image frame.jpg --detector fast_alpr \
  --ocr fast_plate_ocr --out /tmp/anpr

# Clip or RTSP source → plate list CSV/JSON
python -m anpr_core.main run --source clip.mp4 --roi 0.1,0.2,0.7,0.6 \
  --detector fast_alpr --ocr fast_plate_ocr --out /tmp/anpr --max-frames 300

# Compare cases on identical crops/frames; JSON + Markdown reports
python -m anpr_core.main benchmark --crops crops/ --labels labels.csv \
  --detector fast_alpr --ocr fast_plate_ocr --ocr rapidocr \
  --clahe both --band both --json /tmp/anpr.json --markdown /tmp/anpr.md

# Read-only CSV or JSONL export from the plate registry
python -m anpr_core.main export --db data/industrial_vision.db --format csv
```

`run` currently uses **one pseudo vehicle track covering the operator ROI**. It
is intentionally not a production association path: importing
`detection_core` would break Module 02 isolation, and the shared tracker is not
available until later phases. P1.F feeds real `TrackedVehicle` rows from the live
application. The command still exercises the real frame → search → detect →
preprocess → OCR → consensus path end to end.

`export` only reads an existing `plate_records` table and maps
`best_plate_crop` to the documented `plate_crop_path` column. The schema and
single-writer store are P1.F.

## Labels CSV

```csv
file,plate_text,plate_width_px,notes
crop_001.jpg,MH12AB1234,120,front daylight
crop_002.jpg,,,negative crop
```

- `file` and `plate_text` are required. Paths are relative to `--crops`.
- Optional columns: `plate_width_px`, `notes`, `plate_box`
  (`x0,y0,x1,y1` full-frame), `vehicle_box`, `vehicle_id`, `scenario`.
- Empty `plate_text` means no readable plate. With no `plate_box` it is a
  negative detector sample; with a `plate_box` it is a visible plate whose text
  is unlabelled (scored for detection, not text).
- A text-labelled crop without `plate_box` is OCR-only and is skipped by the
  detector run.
- Duplicate `file` rows and unknown columns are rejected so a benchmark cannot
  be silently miscounted.

## Benchmark methodology

The runner decodes each image once and replays the identical array through
every case. OCR latency splits preprocessing from `recognize`; detector latency
covers only `detect`. Cold start, RSS, peak RSS and average CPU cores are
reported per case; memory comparisons require one backend per process.

| Metric | Definition |
|---|---|
| Detection recall | detected plates ÷ text-labelled plates at/above the width gate |
| Detection precision | matched supplied plate boxes ÷ predicted boxes (negative frames count against it) |
| OCR exact-match | normalised full-string equality per labelled crop |
| Post-vote exact-match | same, after confidence-weighted vote within `vehicle_id` |
| CER | Levenshtein errors ÷ expected characters |
| `too_small` share | labelled plates below the width gate ÷ labelled plates |
| Latency | p50/p95 per stage + cold start |
| Resources | process RSS/peak RSS and CPU cores |

A/B toggles: `--clahe off|on|both`, `--band off|on|both` (with
`--vertical-band low,high`), repeated `--variant` for OCR models, and repeated
`--ocr`/`--detector` for backend comparison. The report records each case
separately; it never averages different inputs.

The runner reports accuracy only when text labels exist. A missing label and a
wrong read are different things: `—` means unmeasured, not zero.

## Current results

The first P1.E benchmark used one owner still with a supplied plate box and no
plate-text label:
[`docs/reports/eval_anpr_fast_alpr_fast_plate_ocr_2026-12-06.md`](../reports/eval_anpr_fast_alpr_fast_plate_ocr_2026-12-06.md).

- fast-alpr: ≈0.14–0.16 s per frame on the development laptop; box matched the
  supplied box 1/1 (sanity only).
- Mirage: ≈14.2–14.9 s per frame, not a realtime candidate here.
- fast-plate-ocr: ≈15 ms per crop; RapidOCR ≈0.42–0.45 s per crop.
- The supplied plate is 77 px wide, below the 80 px gate: a camera/ROI
  placement signal, not an OCR failure.
- No exact-match, CER, post-vote accuracy or recall claim is possible.
  **Default detector + OCR: undecided — pending footage.**

## Accuracy scenarios

| Scenario | Evidence available now | Status |
|---|---|---|
| Labelled owner plate crops (≥50) | none | blocked |
| Owner still with plate box, no text | one frame | plumbing only |
| Day / night plate clips | none | blocked |
| Indian standard / BH / non-standard plates | no labels | blocked |
| Two vehicles close together | none | blocked |
| Damaged / mud-covered / no plate | none | blocked |
| Deterministic fakes in CI | A-15/A-16/A-17 | plumbing only |

## Tests and limitations

- A-15: fake OCR/detector cases produce a valid JSON/Markdown report, including
  CER, post-vote metrics, `too_small`, failure isolation and report writing.
- A-16: CLI smoke for `check`, `read`, `detect`, `run`, `benchmark` and
  `export` with fakes; annotated image, plate JSON/CSV and read-only export.
- A-17: labels parsing (optional columns, negatives, duplicate/unknown fields)
  and accuracy maths including CER and vote groups.
- Renderer tests cover valid frames, empty text, status labels and invalid
  geometry/confidence.
- No labelled Indian-plate data exists yet; accuracy and the G-M02 gate remain
  unmeasured. `run` is a pseudo-track harness, not production association.
  Evidence writing, `plate_records` persistence, API, UI and SSE are P1.F.
