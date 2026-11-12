# Industrial Vision — V0.1

ROI-based vehicle detection for one CCTV feed. An operator draws a movable
box on the live view; YOLO26n runs only on that box plus padding; trucks
entering the box are tracked and logged once per pass with timestamps and
image evidence. Plate detection and OCR arrive late in V0.1.

**Current stage: S0 — scaffold, configuration and pure core.** The camera
pipeline, web UI and detector are built in later stages.

## Requirements

- Python 3.10–3.12
- Linux (development target), 2+ CPU cores recommended
- No GPU required for V0.1; measured on the target machine in S6

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

The detector (Ultralytics + PyTorch) is an optional extra and is not needed
for S0–S2:

```bash
pip install -e ".[detect]"   # from S3 onward
```

## Validate configuration

```bash
python -m industrial_vision.main --check-config
```

Expected: a JSON log line `Configuration valid: 1 camera(s) ...`, exit code 0.

## Configuration

- `config/app.yaml` — timezone, data directory, web and logging settings.
- `config/cameras.yaml` — camera source, detector, sampling, events, default ROI.
- Secrets such as `CAM_01_URL` come from the environment; see `.env.example`.
- Full reference: [`docs/CONFIG.md`](docs/CONFIG.md).

The committed camera config uses a file source so configuration validation
works without a camera or credentials. Replace it with an RTSP source when the
owner provides the URL.

## Tests and quality

```bash
pytest
ruff check . && ruff format --check .
mypy src
```

Pure-module coverage (geometry, trigger, FSM, plate voting) must stay ≥ 90 %.
At S0:

```bash
pytest --cov=industrial_vision.core.geometry \
       --cov=industrial_vision.roi.roi_config \
       --cov-report=term-missing
```

## Layout

```
config/                 app.yaml, cameras.yaml
data/                   runtime DB and evidence (not committed)
docs/                   architecture, validation, config, decisions
models/                 weights (not committed)
src/industrial_vision/  application package
tests/                  unit and component tests
tools/                  benchmarks, validation, synthetic clips (later stages)
```

## Known limitations (V0.1)

- One camera only.
- ROI rectangle only; no polygons.
- Decoding the full RTSP stream is unavoidable; only inference is restricted
  to the padded ROI.
- Ultralytics YOLO26 is AGPL-3.0. See [`docs/DECISIONS.md`](docs/DECISIONS.md)
  before any commercial deployment.
- Real-footage accuracy is unmeasured until the owner supplies clips.

## Documents

- [`docs/ARCHITECTURE_V0.1.md`](docs/ARCHITECTURE_V0.1.md) — design source of truth
- [`docs/VALIDATION.md`](docs/VALIDATION.md) — tests and acceptance gates
- [`docs/OPENCODE_INSTRUCTIONS_V0.1.md`](docs/OPENCODE_INSTRUCTIONS_V0.1.md) — stage plan
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — decisions and deviations
- [`CHANGELOG.md`](CHANGELOG.md)
