# TEKNOFEST 2026 Aviation AI — Mission 1 Best Models Handoff Guide

> **Weights Notice:** Trained `.pt` model checkpoints are **kept private and intentionally excluded** from this public repository (gitignored via `*.pt` / `*.pth`). To run inference locally, place the three checkpoints in `best_models/` using the exact filenames below and verify integrity against the SHA-256 column.

This guide documents the single best trained checkpoint from each Mission 1 training step so another developer or agent can wire them into inference without hunting through training logs.

---

## 1. Model Inventory & Verified Benchmarks

| File | Step / Role | Architecture | Input & Precision | Verified Validation Benchmark | Size (Bytes) | SHA256 |
| --- | --- | --- | --- | --- | ---: | --- |
| `01_yolo11l_p2_sliced_best_map50.pt` | **Stream A:** Small-object / sliced detector (`yolo11l_p2_1088_polish`, Ep 18) | Ultralytics `DetectionModel` (`YOLO11l-P2`, standard Ultralytics modules only) | `1088×1088` RGB/BGR crops (`2×` overlapping `1080×1080` slices on `1920×1080`) | **`0.87623 mAP@50`** / **`0.69295 mAP@50:95`** (`8,676` slices / `68,022` GT: `vehicle 0.91017`, `human 0.63060`, `fcp 0.99382`, `fal 0.97034`) | `55,269,051` | `BCE74D181E6B9D3F8F82E0E9B5031F93B75494989563915D221522670ECCC42D` |
| `02_rtdetr_l_1080p_best_map50.pt` | **Stream B:** Full-frame transformer detector (`rtdetr_l_1080p`, Ep 40) | Ultralytics `RTDETRDetectionModel` (`rtdetr-l`) | `1088×1088` full `1920×1080` frame (`half=False` FP32 verified) | **`0.89274 mAP@50`** / **`0.62896 mAP@50:95`** (`4,338` full frames / `56,050` GT: `vehicle 0.91286`, `human 0.67578`, `fcp 0.99500`, `fal 0.98732`; `51.8 ms/img` FP32) | `66,428,097` | `5374D66556252806CE58A92AB95CED4E502C4061BDA3584AA5C47E0954A3BE74` |
| `03_pad_obstacle_classifier_mobilenetv3.pt` | **Gate 3:** Landing-pad foreign obstacle & shadow/thermal classifier (`train_pad_classifier`, Ep 18) | `MobileNetV3-Small` binary classifier (`torchvision`, `1`-logit output) | `224×224` RGB crop of detected `fcp`/`fal` box, ImageNet-normalized | **`98.48%` (`0.98475`) val accuracy** (`2,033` FCP/FAL crops incl. synthetic obstacles & cast shadows) | `6,212,431` | `A2F72FF2E01E6D5ADCE975C8E17C184223EBCAEEDF609445479ACCDFB9203B34` |

> **Note:** Mission 2 (Visual Odometry / `OnlineHealthCalibrator`) and Mission 3 (`BaseMission3Matcher` reference matching) do not have trained weights in this folder yet.

---

## 2. Class Mapping & Output Schema (`Spec §8`, Tables 2 & 4)

Both detectors (`01_...` and `02_...`) already store the exact Spec class order natively (`legacy_class_map=False`):

| Class ID | Name (`m.names`) | Role | `landing_status` | `motion_status` |
| ---: | --- | --- | --- | --- |
| `0` | `vehicle` | Vehicles (incl. bicycle/motorcycle + rider) | `"-1"` (mandatory sentinel) | `"0"` (stationary) or `"1"` (moving) |
| `1` | `human` | Pedestrians / people | `"-1"` (mandatory sentinel) | `"-1"` (mandatory sentinel) |
| `2` | `fcp` | Helicopter Landing Pad (UAP) | `"0"` (unsuitable) or `"1"` (suitable) | `"-1"` (mandatory sentinel) |
| `3` | `fal` | Fixed-Wing Landing Area (UAI) | `"0"` (unsuitable) or `"1"` (suitable) | `"-1"` (mandatory sentinel) |

`best_models/03_pad_obstacle_classifier_mobilenetv3.pt` is a binary classifier checkpoint containing `{"state_dict": ..., "input_size": 224}`:
- Output logit `z` → probability `p = sigmoid(z)` of a **foreign obstacle** on the landing pad.
- `p < 0.50` → clean pad (`"1"` if Gates 1 & 2 also pass).
- `p >= 0.50` → obstructed pad → **`landing_status = "0"`**.

---

## 3. Exact 4-Stage Per-Frame Inference Pipeline

To reproduce the designed competition architecture (`Mission1Detector` + `EgoCompensatedMotionEstimator` + `LandingSuitabilityJudge`) on sequential `1920×1080` BGR frames:

### Stage 1 — Stream A (`01_yolo11l_p2_sliced_best_map50.pt`, Sliced High-Density Pass)
- **Why:** Keeps `1:1` native pixel resolution for tiny aerial humans (`1080×1080` crops fed into `imgsz=1088` without shrinking `1920×1080` by `~1.8×`).
- **How (`1920×1080`):** Slice the frame into **2 overlapping `1080×1080` squares** (`min_overlap=240 px`):
  - Left slice: `(0, 0, 1080, 1080)`
  - Right slice: `(840, 0, 1920, 1080)`
  - *(For 4K frames `width > 2560`: use `3×2` overlapping tiles with `tile_overlap=0.20`.)*
- Run `YOLO.predict(source=[left_bgr, right_bgr], imgsz=1088, rect=False, conf=0.15, iou=0.65)`.
- Map each slice detection back to full-frame `[x1, y1, x2, y2]` coordinates by adding its slice `(ox, oy)` offset.

### Stage 2 — Stream B (`02_rtdetr_l_1080p_best_map50.pt`, Full-Frame Global Transformer)
- **Why:** Provides full-frame global attention (no split-pad truncation at slice seams) and achieves `0.99500` `fcp` / `0.98732` `fal` AP@50.
- **How:** Run `RTDETR.predict(source=frame_bgr, imgsz=1088, rect=True, conf=0.15, iou=0.65)` on the full un-sliced image (`half=False` / FP32 recommended until FP16 accuracy/stability is verified in `--calibrate-thresholds`).
- *(Under `LatencyGovernor` `"EMERGENCY"` mode, skip Stream B and run Stream A full-frame instead to stay inside the session time budget.)*

### Stage 3 — Dual-Stream Fusion & Spec Post-Processing
Implemented in [postprocess.py](../src/aviation_ai/mission1/postprocess.py) and [detector.py](../src/aviation_ai/mission1/detector.py):
1. **Weighted Boxes Fusion (WBF):** Combine Stream A + Stream B candidate boxes per class (`wbf_iou_thr=0.58`, `secondary_weight` tunable, default `1.0`).
2. **Anti-Duplicate Containment Suppression:** Suppress duplicate overlapping same-class boxes exceeding `containment_thr=0.85`.
3. **Cross-Class Rider Suppression (`Spec §2.1.1`):** If a `Human` (`cls=1`) box is contained (`>= 0.70`) inside a small `Vehicle` (`cls=0`, area `<= 3.5%` of frame area), suppress the `Human` box so bicycle/motorcycle + rider stays a single `Vehicle`.
4. **Per-Class Confidence Thresholds:** Default thresholds `{0: 0.30, 1: 0.25, 2: 0.22, 3: 0.22}` — calibrate on full-frame Unscored Server-Wire AP@50 via `eval_mission1.py --calibrate-thresholds`.

### Stage 4 — Attribute Assignment (`motion_status` & 3-Gate `landing_status`)
Implemented in [attributes.py](../src/aviation_ai/mission1/attributes.py):
1. **`motion_status` (`cls == 0` only):** Feed frame + detections into `EgoCompensatedMotionEstimator` (tracks vehicles across frames and uses Lucas-Kanade optical flow vs. local background ring / homography / optional 3D aircraft pose delta to separate camera motion from true vehicle motion). Non-vehicles get `"-1"`.
2. **`landing_status` (`cls in (2, 3)` only) via `LandingSuitabilityJudge`:**
   - **Gate 1 (Border Clipping):** If pad box touches within `4 px` of any frame edge, or sits within `12 px` with aspect ratio `min(w,h)/max(w,h) < 0.72` → `"0"`.
   - **Gate 2 (Obstacle Proximity):** Expand pad radius around its center to `1.20 × 0.5 × max(w, h)`. If this circle intersects any `Vehicle` (`cls=0`) or `Human` (`cls=1`) box → `"0"`.
   - **Gate 3 (`03_pad_obstacle_classifier_mobilenetv3.pt`):** Crop `[y1:y2, x1:x2]` (`>= 16×16 px`), convert BGR→RGB, resize (`INTER_LINEAR`) to `224×224`, divide by `255.0`, normalize with ImageNet `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`, run forward pass + `sigmoid(logit)`, smooth across up to `3` tracked frames (`IoU >= 0.35`), and mark `"0"` if probability `>= 0.50`, else `"1"`.

---

## 4. Ready-to-Use Code Examples

### Option A — Inside This Repository (Recommended)
Uses the tested `Mission1Detector`, `EgoCompensatedMotionEstimator`, `LandingSuitabilityJudge`, and `format_frame_prediction` classes directly:

```python
import sys
from pathlib import Path
import cv2

REPO_SRC = Path(r"<REPO_ROOT>\src")
sys.path.insert(0, str(REPO_SRC))

from aviation_ai.mission1 import (
    EgoCompensatedMotionEstimator,
    LandingSuitabilityJudge,
    Mission1Detector,
    PadObstacleClassifier,
)
from aviation_ai.server.schemas import format_frame_prediction

MODELS_DIR = REPO_SRC.parent / "best_models"

# NOTE: `02_rtdetr_...` MUST keep "rtdetr" in its filename so Mission1Detector loads RTDETR(...) instead of YOLO(...)
detector = Mission1Detector(
    weights=MODELS_DIR / "01_yolo11l_p2_sliced_best_map50.pt",
    secondary_weights=MODELS_DIR / "02_rtdetr_l_1080p_best_map50.pt",
    device="0",
    half=False,              # RT-DETR-l was trained & validated in FP32; set True only after verifying FP16 WBF calibration
    slice_1080p=True,        # Enables 2x 1080x1080 slicing for Stream A + full-frame 1088 for Stream B
    legacy_class_map=False,  # Class IDs are already {0: vehicle, 1: human, 2: fcp, 3: fal}
)

pad_clf = PadObstacleClassifier.load(
    MODELS_DIR / "03_pad_obstacle_classifier_mobilenetv3.pt",
    device="0",
)
motion_est = EgoCompensatedMotionEstimator()
landing_judge = LandingSuitabilityJudge(crop_classifier=pad_clf)

# Per sequential video frame (BGR uint8, e.g. 1920x1080):
frame_bgr = cv2.imread("example_1080p.jpg")
dets = detector(frame_bgr, policy={"mode": "FULL", "allow_tta": False})
dets = motion_est.update(frame_bgr, dets)
dets = landing_judge.evaluate(frame_bgr, dets)

payload = format_frame_prediction(
    prediction_id=1,
    user_url="/users/1/",
    frame_url="/frames/1/",
    detected_objects=dets,
    translation_xyz=(0.0, 0.0, 0.0),  # Replace with Mission 2 pose estimate
)
```

### Option B — Standalone Python Loading (No Repo Imports Needed)
If another model is building an inference script in a separate directory with only `torch`, `torchvision`, `ultralytics`, `cv2`, and `numpy`:

```python
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small
from ultralytics import RTDETR, YOLO

# 1. Load detectors
yolo_sliced = YOLO("best_models/01_yolo11l_p2_sliced_best_map50.pt")
rtdetr_full = RTDETR("best_models/02_rtdetr_l_1080p_best_map50.pt")

# 2. Load Gate 3 PadObstacleClassifier manually
ckpt = torch.load("best_models/03_pad_obstacle_classifier_mobilenetv3.pt", map_location="cpu", weights_only=True)
pad_net = mobilenet_v3_small(weights=None)
pad_net.classifier[-1] = nn.Linear(pad_net.classifier[-1].in_features, 1)
pad_net.load_state_dict(ckpt["state_dict"])
pad_net.eval().to("cuda:0")

def predict_pad_obstacle_prob(crop_bgr: np.ndarray) -> float:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (ckpt["input_size"], ckpt["input_size"]), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = torch.from_numpy(((arr - mean) / std).transpose(2, 0, 1)).unsqueeze(0).to("cuda:0")
    with torch.no_grad():
        return float(torch.sigmoid(pad_net(x).squeeze()).item())

# 3. 1920x1080 inference: 2x slices on YOLO11l-P2 + 1x full frame on RT-DETR-l -> fuse via WBF + rider suppression
```

---

## 5. Recommended Next Calibration Command

Run this before competition evaluation to tune per-class confidence thresholds (`--calibrate-thresholds`) across the `4,338` full-frame `1920×1080` validation set (pass `half=False` in Python `Mission1Detector(...)` if you want FP32 instead of `Mission1Detector`'s default `half=True`):

```powershell
.\.venv\Scripts\python.exe "Artificial-Intelligence-in-Aviation\scripts\eval_mission1.py" `
  --weights "Artificial-Intelligence-in-Aviation\best_models\01_yolo11l_p2_sliced_best_map50.pt" `
  --secondary-weights "Artificial-Intelligence-in-Aviation\best_models\02_rtdetr_l_1080p_best_map50.pt" `
  --data "datasets\mission1_1080p_prepared\data_1080p_full.yaml" `
  --calibrate-thresholds
```

---

## 6. Critical Gotchas for Any Integrating Model
1. **Do NOT strip `"rtdetr"` from `02_rtdetr_l_1080p_best_map50.pt`:** `Mission1Detector._load_ultralytics_model` inspects `"rtdetr"` in the file path to dispatch to `RTDETR(...)` instead of `YOLO(...)`.
2. **Do NOT enable `legacy_class_map=True`:** These checkpoints already output Spec order `{0: vehicle, 1: human, 2: fcp, 3: fal}`.
3. **Always run `YOLO` on `2×` slices and `RT-DETR` on the full frame:** Reversing them loses `YOLO11l-P2`'s small-human resolution advantage (`+6.40%` `mAP@50:95`) and breaks `RT-DETR-l`'s uncropped `0.995` / `0.987` landing-pad context.
4. **Reset temporal state between videos:** Call `motion_est.reset()` and `landing_judge.reset()` whenever switching video sessions so optical flow and 3-frame pad smoothing do not leak across cuts.
5. **PyTorch device string on `PadObstacleClassifier`:** Pass `"0"` or `"cuda:0"` to `PadObstacleClassifier.load(..., device="0")` (its internal `_resolve_device` handles Ultralytics-style `"0"` safely; raw `torch.device("0")` would fail).
