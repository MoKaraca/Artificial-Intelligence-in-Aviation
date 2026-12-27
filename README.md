# Detection Models, Training & Architecture Decisions — `p2-YOLOV11-RT-DETR-l`

This branch contains the complete **TEKNOFEST 2026 Aviation AI (Mission 1)** model training pipeline, YOLO backbone/neck ablation runner, runtime detection/slicing/tracking/anomaly package (`src/aviation_ai/detection/`), dataset audit tooling, benchmark history, and model handoff documentation (`best_models/MODELS_GUIDE.md`).

> **Model Weights Notice:** Trained `.pt` / `.engine` / `.onnx` model checkpoints are **not included in this repository** and are gitignored to keep weights private. See [`best_models/MODELS_GUIDE.md`](best_models/MODELS_GUIDE.md) for expected local filenames, validation metrics, and SHA-256 verification hashes.
>
> For live UAV deployment, CUDA NVDEC/NVENC runtime, and flight media, see **[`laptop_ground_station`](https://github.com/MoKaraca/Artificial-Intelligence-in-Aviation/tree/laptop_ground_station)** *(default branch)*.
> For the TrueNAS GCS web server, MediaMTX WebRTC, and headless C++ `ORB-SLAM3`, see **[`web_server`](https://github.com/MoKaraca/Artificial-Intelligence-in-Aviation/tree/web_server)**.

---

## Repository Branches

This repository is split into **3 dedicated branches**, one per subsystem:

| Branch | Role | Contents |
| --- | --- | --- |
| **[`laptop_ground_station`](https://github.com/MoKaraca/Artificial-Intelligence-in-Aviation/tree/laptop_ground_station)** *(default)* | Field Compute Node & System Hub | `field-node/` (CUDA NVDEC, Async TRT+LK, NVENC ULL, SiK MAVLink bridge, safety gate, `640×360` SLAM chunks) |
| **[`p2-YOLOV11-RT-DETR-l`](https://github.com/MoKaraca/Artificial-Intelligence-in-Aviation/tree/p2-YOLOV11-RT-DETR-l)** | Detection Models, Runtime Pipeline & Training | `src/aviation_ai/` (incl. `detection/`), `scripts/`, `configs/`, `Model Architecture/`, `Docs/benchmarks/`, `best_models/MODELS_GUIDE.md` *(no `.pt` weights)* |
| **[`web_server`](https://github.com/MoKaraca/Artificial-Intelligence-in-Aviation/tree/web_server)** | TrueNAS GCS & ORB-SLAM3 Server | `gcs-app/` (FastAPI + monochrome React/Leaflet GCS), `slam-worker/` (headless C++ ORB-SLAM3 + Sim(3)), TrueNAS Docker Compose & MediaMTX configs |

---

## Final Selected Architecture & Why

We evaluated multiple single-stage detectors, custom neck/attention modifications (`P2`, `BiFPN_Add`, `CoordAttn`), transformer detectors (`RT-DETR-l`), and precision modes (FP16 vs. FP32 TensorRT). The final production system combines **three specialized models** in a dual-stream pipeline (weights placed locally in `best_models/`):

| Stream / Expected Local Checkpoint | Architecture | Input Strategy | Verified Val Metrics | Size (`.pt`) |
| --- | --- | --- | --- | ---: |
| `01_yolo11l_p2_sliced_best_map50.pt` | `YOLO11l-P2` (`26.95M` params, stride-4 P2 head) | `2× 1080×1080` overlapping slices (`240 px` overlap) @ `imgsz=1088` (FP16 TRT) | **`0.87623 mAP@50`**, **`0.69295 mAP@50:95`** (`8,676` slices / `68,022` GT) | `52.71 MB` |
| `02_rtdetr_l_1080p_best_map50.pt` | `RT-DETR-l` (full-frame transformer) | Full `1920×1080` → `1088×1088` (**FP32 TRT**, `half=False`) | **`0.89274 mAP@50`**, **`0.62896 mAP@50:95`** (`4,338` frames / `56,050` GT) | `63.35 MB` |
| `03_pad_obstacle_classifier_mobilenetv3.pt` | `MobileNetV3-Small` binary classifier | `224×224` RGB crop of detected `fcp`/`fal` pads | **`98.48%` (`0.98475`)** val accuracy (`2,033` crops) | `5.92 MB` |

### Per-Class Validation `AP@50`

| Model | `vehicle` (`0`) | `human` (`1`) | `fcp` (`2`, UAP) | `fal` (`3`, UAI) |
| --- | ---: | ---: | ---: | ---: |
| **`YOLO11l-P2` (sliced)** | `0.91017` | `0.63060` | `0.99382` | `0.97034` |
| **`RT-DETR-l` (full-frame)** | `0.91286` | `0.67578` | `0.99500` | `0.98732` |

### Key Decisions & Rejected Experiments

1. **Dual-Stream (`YOLO11l-P2` Sliced + `RT-DETR-l` Full-Frame) + WBF:**
   - `YOLO11l-P2` preserves `1:1` pixel scale for tiny nadir humans (`+6.40` pts `mAP@50:95` over full-frame `RT-DETR-l`), while `RT-DETR-l` sees uncropped global context and eliminates split landing-pad truncation (`0.99500` `fcp` / `0.98732` `fal`).
   - Outputs fuse via **Weighted Boxes Fusion (`IoU=0.58`)**, nested containment deduplication (`0.85`), and **TEKNOFEST §2.1.1 cross-class bike+rider suppression** (`human` inside small `vehicle` `≥ 0.70`).
2. **Mixed TensorRT Precision (FP16 `YOLO11l-P2` + FP32 `RT-DETR-l`):**
   - Full FP16 (`68.4 ms`) degraded `RT-DETR-l` recall to **`0.9193`** (`conf_delta=-0.1044`) and was rejected.
   - Mixed precision (`YOLO11l-P2` FP16 + `RT-DETR-l` FP32) achieved **`94.0 ms` (`10.64 FPS`, `2.44×` vs. PyTorch `229.4 ms`)** with **`0.9982` recall / `0.9965` precision / `0.9936` mean IoU**.
3. **Poisoned Subset Removal & Grouped Splits:**
   - Dataset auditing (`scripts/audit_dataset.py`, `Docs/DATASET_AUDIT_REPORT.md`) flagged **`10,987` partially-labeled / leaky images** (`bucket_*_people`). Excluding them and building grouped splits (`15,135` train / `4,338` val / `2,086` untouched test) prevented validation leakage and false negatives.

---

## YOLO & Runtime Detection Structure (`src/aviation_ai/detection/`)

```mermaid
flowchart LR
    IN["Input Frame (1920x1080 / 4K / 720p)"] --> SL["Adaptive SAHI Slices (2x 1080x1080, 240 px overlap or 3x2 4K)"]
    IN --> FF["Full Frame Pass"]
    SL --> M1["YOLO11l-P2 (1088x1088, FP16 TRT/PT)"]
    FF --> M2["RT-DETR-l (1088x1088, FP32 TRT/PT)"]
    M1 --> WBF["WBF (IoU=0.58) + Containment (0.85) + Rider Rule (0.70)"]
    M2 --> WBF
    WBF --> TRK["ByteTrack / Async Sparse PyrLK Propagator"]
    TRK --> ANOM["CollisionChainAnomalyTracker (min=5, persist=2.0 s, hold=2.0 s)"]
```

| Module | Purpose |
| --- | --- |
| `src/aviation_ai/detection/slicing.py` | Pure OpenCV/NumPy adaptive SAHI tiling (`2× 1080×1080` w/ `240 px` overlap on `≤ 2560` width; `3×2` `20%` grid on `4K`), WBF (`IoU=0.58`), nested sliver suppression (`0.85`), §2.1.1 rider suppression (`0.70`), per-class thresholds, and seam debug guides |
| `src/aviation_ai/detection/detector.py` | `YoloDetector` (dual-stream `YOLO11l-P2` + `RT-DETR-l`, `.pt` & `.engine`, ByteTrack/BoT-SORT, empty-frame interval handling), `AsyncDetectorWrapper` (1-slot latest-frame worker + Sparse LK), `NullDetector` (0-inference), and `SimDetector` |
| `src/aviation_ai/detection/lk_propagator.py` | `SparseLKPropagator` — `cv2.goodFeaturesToTrack` (`4×4` grid fallback) + pyramidal Lucas-Kanade (`winSize=(15,15)`, median shift, 3-miss drop, luminance scene-change reset) |
| `src/aviation_ai/detection/anomaly_classifier.py` | `CollisionChainAnomalyTracker` (strict raw-box connected components, `min_people=5`, `persist=2.0 s`, `grace=1.0 s`, tracked member `hold_s`, blue BGR `(235,100,30)` highlight), legacy `classify_clusters` (DBSCAN+PCA), and `annotate_frame()` |
| `src/aviation_ai/detection/export_trt.py` | Compiles TensorRT `.engine` files (FP16 `YOLO11l-P2`, FP32 `RT-DETR-l`) and benchmarks parity against PyTorch `.pt` |
| `scripts/benchmark_models.py` | VRAM-safe YOLO11 backbone & neck ablation runner (`Stock P3-P5`, `P2 PANet`, `P2+BiFPN_Add`, `P2+BiFPN_Add+CoordAttn`) using `configs/models/` |
| `scripts/run_detection_sandbox.py` | Interactive local video test harness with live hotkeys (`a` anomaly toggle, `+/-` min people, `[/]` confidence, `Space` pause, `n` step, `r` restart, `q` quit) |
| `configs/models/` | `YOLOp2.yaml`, `yolo11-p2-bifpn.yaml`, `yolo11-p2-bifpn-ca.yaml`, plus `yolo11{m,l,x}-p2*.yaml` configs |
| `Docs/benchmarks/` | Sanitized CSV + Markdown benchmark reports for Stage 1 (`YOLO11n @ 640px`) and Stage 2 (`YOLO11s @ 1024px`) |

---

## Project History & Evolution

Below is the chronological engineering log of what we built, tested, kept, and dropped up until now:

| Stage | Focus | Key Results & Takeaways |
| --- | --- | --- |
| **Stage 0: Dataset Audit** | Hygiene, remapping & split design | Audited raw aerial pool (`60,716` train / `7,463` val / `7,552` test; `50.9%` boxes `< 32×32 px²`). Flagged/removed **`10,987` poisoned human-only images** (`bucket_*_people`). Remapped legacy labels `{0:insan, 1:tasit, 2:uai, 3:uap}` → TEKNOFEST Spec `{0:vehicle, 1:human, 2:fcp, 3:fal}` and built grouped splits (`15,135` train / `4,338` val / `2,086` untouched test). |
| **Stage 1: `YOLO11n @ 640×640`** | Fast 4-variant architecture screen (`35 ep`, `batch=16`) | `Baseline P3–P5` led overall (**`mAP@50=0.7618`**, `mAP@50:95=0.6273`, `278.3 FPS`); `P2+BiFPN+CoordAttn` edged it on small humans (`0.2422` vs `0.2416`). Exposed tiny aerial humans (`AP@50 ≈ 0.24`) as the #1 bottleneck. ([report](Docs/benchmarks/benchmark_summary_yolo11n_640.md)) |
| **Stage 2: `YOLO11s @ 1024×1024`** | High-res neck ablation (`30 ep`, `5k` human-focus subset) | Jumping to `1024 px` + `YOLO11s` nearly doubled `human AP@50` (**`0.2416 → 0.4214`**, **`mAP@50=0.8102`**, `66.4 FPS`). Identified why P2 lagged in short `8 GB` VRAM runs (`batch=2` BatchNorm noise, partial COCO weight transfer, `4×` grid cells `87,040` vs `21,504`, `BiFPN_Add` channel compression vs PANet `Concat`). Dropped `BiFPN_Add` / `CoordAttn`. ([report](Docs/benchmarks/benchmark_summary_yolo11s_1024.md)) |
| **Stage 3: Dual-Stream `1088×1088`** | Full clean dataset, 3-stage training + pad classifier | Trained `YOLO11l-P2` (`warmup` → `sliced` → `polish`: **`0.87623 mAP@50`**, **`0.69295 mAP@50:95`**, `human 0.63060`), full-frame `RT-DETR-l` (`40 ep`: **`0.89274 mAP@50`**, **`0.62896 mAP@50:95`**, `human 0.67578`, `fcp 0.99500`, `fal 0.98732`), and `MobileNetV3-Small` Gate 3 classifier (**`98.48%`** val accuracy). Achieved a **`~2.8×`** gain in `human AP@50` over Stage 1. |
| **Stage 4: SAHI + WBF + Spec Rules** | Pure Ultralytics/OpenCV sliced inference | Implemented adaptive overlapping slicing (`2× 1080×1080` w/ `240 px` overlap on `1080p`; `3×2` on `4K`), confidence-weighted WBF (`IoU=0.58`), nested sliver suppression (`0.85`), and §2.1.1 bike+rider suppression (`0.70`). |
| **Stage 5: TensorRT & Async Sparse LK** | Edge GPU acceleration & live video decoupling | Compiled mixed-precision TensorRT (`YOLO11l-P2` FP16 + `RT-DETR-l` FP32): **`229.4 ms` (`4.36 FPS`) → `94.0 ms` (`10.64 FPS`, `2.44×` faster)** with **`0.9982` recall parity** (rejected `RT-DETR-l` FP16 at `0.9193` recall). Added `AsyncDetectorWrapper` + `SparseLKPropagator` to sustain **`30 FPS`** live video without blocking on inference. |
| **Stage 6: Colliding-Chain Anomaly** | Temporal crowd anomaly logic & sandbox | Added `CollisionChainAnomalyTracker` connecting raw overlapping human boxes into connected components (`min_people=5`, `persist=2.0 s`, `grace=1.0 s`, tracked member hold during brief breaks/occlusion, blue highlight replacing member boxes) plus `scripts/run_detection_sandbox.py` for interactive tuning. |
| **Stage 7: Branch Modularization & Hygiene** | Public repo cleanup & no-weights packaging | Split repo cleanly across `laptop_ground_station`, `p2-YOLOV11-RT-DETR-l`, and `web_server`. Removed `.pt` binaries from this branch, consolidated runtime detection into `src/aviation_ai/detection/`, ported benchmark scripts/reports, and verified zero private info is committed. |

### Accuracy Progression Summary (`val` Split)

| Stage / Model | Infer Res | mAP@50 | mAP@50:95 | `human` AP@50 | `vehicle` AP@50 | `fcp` AP@50 | `fal` AP@50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1: `YOLO11n Baseline` (P3–P5) | `640×640` | `0.7618` | `0.6273` | `0.2416` | `0.8371` | `0.9949` | `0.9737` |
| Stage 2: `YOLO11s Stock` (P3–P5, `5k` subset) | `1024×1024` | `0.8102` | `0.6351` | `0.4214` | `0.8667` | `0.9823` | `0.9705` |
| Stage 3A: `YOLO11l-P2` (Sliced SAHI) | `1088×1088` | `0.87623` | **`0.69295`** | `0.63060` | `0.91017` | `0.99382` | `0.97034` |
| Stage 3B: `RT-DETR-l` (Full-Frame) | `1088×1088` | **`0.89274`** | `0.62896` | **`0.67578`** | **`0.91286`** | **`0.99500`** | **`0.98732`** |

---

## TEKNOFEST 2026 Class Mapping & Regulations (`legacy_class_map=False`)

| Class ID | Name | Description | `landing_status` | `motion_status` |
| ---: | --- | --- | --- | --- |
| `0` | `vehicle` | Vehicles (incl. bicycle/motorcycle + rider per §2.1.1) | `"-1"` | `"0"` stationary / `"1"` moving |
| `1` | `human` | Pedestrians / people | `"-1"` | `"-1"` |
| `2` | `fcp` | Helicopter Landing Pad (UAP) | `"0"` unsuitable / `"1"` suitable | `"-1"` |
| `3` | `fal` | Fixed-Wing Landing Area (UAI) | `"0"` unsuitable / `"1"` suitable | `"-1"` |

Official technical specification PDFs and our audit summary are kept in [`Docs/`](Docs/).

---

## YTÜ Campus Aerial Dataset

> **Dataset Link:** `[DATASET_LINK_COMING_SOON]` — *Placeholder for the custom aerial image dataset captured at Yıldız Technical University (Davutpaşa Campus).*

Once published, this section will link directly to the annotated campus dataset (splits, class mapping, and capture altitude metadata).

---

## Training, Benchmarking & Testing Commands

```bash
# 1) Audit raw dataset for leakage & partial labels
python scripts/audit_dataset.py

# 2) Build clean grouped splits & overlapping 1080x1080 slices
python scripts/prepare_clean_dataset.py
python scripts/prepare_mission1_1080p_sliced.py

# 3) Run YOLO11 backbone/neck ablation benchmark (dry-run first)
python scripts/benchmark_models.py --dry-run --mode neck --scale s --imgsz 1024

# 4) Train production detectors (YOLO11l-P2 / RT-DETR-l) & Gate 3 pad classifier
python scripts/train_mission1.py --help
python scripts/train_pad_classifier.py --help

# 5) Evaluate checkpoints & calibrate per-class confidence thresholds
python scripts/eval_mission1.py --help

# 6) Export TensorRT engines (FP16 YOLO11l-P2 + FP32 RT-DETR-l) & verify parity
PYTHONPATH=src python -m aviation_ai.detection.export_trt --help

# 7) Run interactive detection + colliding-chain anomaly sandbox (with local weights)
python scripts/run_detection_sandbox.py --video path/to/video.mp4

# 8) Run unit tests
pytest tests/
```

---

## Branch Layout (`p2-YOLOV11-RT-DETR-l`)

```text
.
├── README.md                          # Architecture, detection structure, benchmarks & history
├── best_models/
│   └── MODELS_GUIDE.md                # Model specs, SHA-256 hashes & loading guide (.pt excluded)
├── configs/
│   ├── data_teknofest_spec.yaml       # Clean TEKNOFEST Spec dataset YAML
│   ├── data_teknofest_legacy_f.yaml   # Legacy label-order reference config
│   └── models/                        # YOLOp2, BiFPN, CoordAttn & YOLO11{m,l,x}-P2 YAMLs
├── scripts/
│   ├── audit_dataset.py               # Dataset leakage, poisoning & geometry audit
│   ├── extract_and_remap_grouped.py   # Grouped extraction & class remapping
│   ├── prepare_clean_dataset.py       # Leakage-free split builder
│   ├── prepare_mission1_1080p_sliced.py # 1080x1080 overlapping slice generator
│   ├── benchmark_models.py            # Backbone & neck ablation benchmark runner
│   ├── train_mission1.py              # Mission 1 detector training CLI
│   ├── train_pad_classifier.py        # Gate 3 MobileNetV3-Small training CLI
│   ├── eval_mission1.py               # Evaluation & threshold calibration CLI
│   ├── run_detection_sandbox.py       # Interactive detection & anomaly sandbox runner
│   └── colab_resume_helper.py         # Remote GPU checkpoint resume helper
├── src/aviation_ai/
│   ├── detection/                     # SAHI/WBF, YoloDetector, Async+LK, Anomaly & TRT export
│   ├── mission1/                      # Mission 1 detector, attributes, pad classifier & WBF
│   ├── mission2/                      # Distance/pose estimation & Kalman calibration
│   ├── mission3/                      # Matching utilities
│   ├── models/                        # Custom BiFPN_Add & CoordAttn modules
│   ├── evaluation/                    # Scorer utilities
│   └── server/                        # Client, schemas, resilience & mock server
├── Model Architecture/                # Early ablation scripts & architecture YAMLs
├── Docs/
│   ├── benchmarks/                    # Sanitized Stage 1 (640px) & Stage 2 (1024px) reports & CSVs
│   ├── DATASET_AUDIT_REPORT.md        # Dataset audit findings
│   ├── MASTER_COMPETITION_BLUEPRINT.md
│   ├── Team_Approach_Comparison.md
│   └── *.pdf                          # TEKNOFEST 2026 specification PDFs
├── tests/
│   ├── test_competition_pipeline.py   # Core aviation_ai unit tests
│   ├── test_detection_slicing_wbf.py  # SAHI, WBF, rider rule, Sparse LK & overlay tests
│   └── test_detection_anomaly.py      # Colliding-chain, hold, DBSCAN & annotation tests
└── pyproject.toml                     # Package configuration
```
