# Multi-Camera Initial Audit Report

**Date**: 2026-12-13
**Status**: Audit Complete - Baseline Established
**Tests**: 773 passed, 8 skipped (opt-in ANPR real backends)

## 1. Current Configuration State

### config/cameras.yaml
- **Number of cameras**: 1 (CAM_01 only)
- **Camera ID**: CAM_01
- **Camera name**: Main gate
- **Role**: NOT SET (missing)
- **Enabled**: NOT SET
- **Source type**: `${CAM_01_SOURCE_TYPE:-file}` (env var substitution)
- **Source URL**: `${CAM_01_SOURCE_URL:-data/samples/sample.mp4}` (env var substitution)
- **RTSP transport**: `${CAM_01_RTSP_TRANSPORT:-tcp}` (env var substitution)
- **Detector backend**: `${DETECTION_BACKEND:-yolo}`
- **Model**: `${DETECTION_MODEL:-models/weights/vehicle_yolo26n.pt}`
- **Device**: `${DETECTION_DEVICE:-auto}`
- **Tracker config**: `config/bytetrack_v01.yaml`
- **Classes**: `${DETECTION_CLASSES:-truck,bus,car}` (env var substitution)
- **Conf**: `${DETECTION_CONF:-0.10}` (env var substitution)
- **ImgSz min/max**: 320/960
- **Zone**: Empty `{}` (no zone configured)
- **Tracking**: Empty `{}` (no tracking config)
- **Key finding**: Shipped configuration contains only **one camera**. No cross-camera identity association implemented.

### models/registry.yaml
- **vehicle_yolo26n**: task=detect, classes={truck: [truck], bus: [bus], car: [car], motorcycle: [motorcycle]}, thresholds: conf=0.35, iou=0.5, max_det=300, device=auto
- **vehicle_mirage**: task=detect, prompts=[truck, bus, car], conf=0.1
- **vehicle_fake**: task=detect, classes={truck, bus, car}, conf=0.1
- **plate_yolo_n**: task=detect, license_plate classes, conf=0.25, iou=0.5

### config/anpr.yaml
- **enabled**: NOT SET (falsy/default) — ANPR disabled by default
- Consistent with requirements: `enabled: false` by default

## 2. Test Suite Baseline
- **773 passed**, 8 skipped
- Skipped tests: `tests/anpr/test_anpr_real_backends.py` (opt-in, requires `INGRAV_RUN_REAL_BACKENDS=1`)
- All non-ANPR tests green: ruff check/format, mypy, lint-imports
- No regressions detected

### Relevant test files (reviewed)
- `tests/test_zone_events.py` — Zone event tracking, not yet connected to inbound record creation
- `tests/test_inbound_goods.py` — INV record creation, verification checklist, receipt generation
- `tests/test_live_detection.py` — Live detection worker, camera configuration
- `tests/test_detection_storage.py` — Detection storage, CSV export, class folder layout
- `tests/test_model_registry.py` — Model registry validation

## 3. Key Implementation Gaps (from audit)

| # | Gap | Impact |
|---|-----|--------|
| 1 | **Only one camera configured** in `config/cameras.yaml` | No multi-camera support out of the box |
| 2 | **No camera role** set on any camera | Fixed four-role mapping in inbound receipt, not dynamic |
| 3 | **No zone configuration** on cameras | Zone events exist but not linked to live detection flow |
| 4 | **No global vehicle identity** layer | Local track IDs independent per camera; track 17 in C01 ≠ track 17 in C03 |
| 5 | **No cross-camera association engine** | No mechanism to link same vehicle across cameras |
| 6 | **ANPR disabled** (`enabled: false`) | Plate observations not generated during detection |
| 7 | **Inbound receipt uses fixed four camera roles** | `gate_front`, `side_view`, `rear_view`, `weighbridge` — not dynamic/list-based |
| 8 | **No camera topology** or transition time windows | Cannot determine plausible vehicle routes between cameras |
| 9 | **No clock synchronization** infrastructure | Travel-time-based association requires synchronized timestamps |
| 10 | **No tracklet generation or persistence** | No camera-level observation segments for association |

## 4. Verified Statements (from AGENTS.md Phase 0)

| # | Statement | Confirmed |
|---|-----------|-----------|
| 1 | Multiple cameras are accepted by CamerasConfig | **Partially** — Config schema supports list, but only 1 camera shipped |
| 2 | One FrameReader per camera | **Yes** — engine builds reader/worker per configured camera |
| 3 | Each camera receives its own local tracker | **Yes** — tracker_cfg per camera, but all use same IoU tracker |
| 4 | Local tracker ID generation and reset | **Yes** — IoU tracker assigns IDs independently per camera worker |
| 5 | tracker_cfg setting reaches live worker | **Need to verify** — needs inspection of live detection worker code |
| 6 | YOLO model instances loaded for multiple cameras | **Not tested** — only 1 camera configured |
| 7 | ANPR observations associated with local tracks | **Not connected** — ANPR capability exists but not wired to detection worker |
| 8 | Plate consensus available to other capabilities | **Not exposed** — no public API for plate matching |
| 9 | ZoneTracker connected to live events | **Not connected** — zone events exist but not triggered by detections |
| 10 | Gate-entry event creates inbound record | **Not implemented** — inbound-goods service exists but not triggered |
| 11 | Inbound evidence attached to records | **Partially** — evidenceFiles table exists, but not multi-camera linked |
| 12 | Receipt stores camera evidence | **Fixed four roles** — not dynamic list-based |
| 13 | Camera roles fixed or dynamic | **Fixed** — four predefined roles in current receipt format |
| 14 | Database migrations exist | **Yes** — additive schema migrations in `foundation/storage/database/migrations/` |

## 5. Critical Invariants Preserved
- ✅ `data/industrial_vision.db` intact (0 records, 0 detections, 0 evidence, 15 model runs)
- ✅ `data/detectedstuff/` removed on explicit request (4,471 files)
- ✅ `data/events/_unassigned/` removed on explicit request (41 files)
- ✅ `data/industrial_vision.db` — single source of truth
- ✅ All 773 tests pass (8 skipped for opt-in backends)
- ✅ INGRAV architecture preserved (downward imports only)
- ✅ No recursive deletion of `data/` directory
- ✅ Safe reset previously applied with transaction and backup
- ✅ YOLO26n canonical model verified (SHA-256 `9b09cc8b...`)

## 6. Recommended Next Steps (Phase 1)

1. **Extend `config/cameras.yaml`** to support any number of camera entries
2. **Add camera roles**, zones, and tracking configuration per camera
3. **Update `.env.example`** with camera-specific environment variables
4. **Begin Phase 2**: Camera resource management and inference scheduling
5. **Phase 3**: Upgrade local tracker from IoU to ByteTrack per camera
6. **Phase 4**: Tracklet generation and persistence
7. **Phase 5**: Camera topology and timestamp synchronization
8. **Phase 6**: Cross-camera vehicle Re-ID and association engine
9. **Phase 7**: Global vehicle visit identity (GV-UUID)
10. **Phase 8**: Database migrations for new entities
11. **Phase 9**: Inbound transaction orchestration — one INV per visit
12. **Phase 10**: Dynamic camera evidence and receipt updates
13. **Phase 11**: Testing framework for multi-camera scenarios
14. **Phase 12-14**: Evaluation, performance, documentation

---
*This audit establishes the baseline. No source code modifications have been made yet. All changes will follow the milestone-based implementation order described in the instruction document.*