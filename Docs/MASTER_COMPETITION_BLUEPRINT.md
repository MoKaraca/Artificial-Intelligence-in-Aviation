# TEKNOFEST 2027 Artificial Intelligence in Aviation — Master Competition Blueprint

**Role & Scope:** Full-system architecture, experiment comparison matrix, dataset cleanup specification, fault-tolerant inference protocol, and team execution plan covering all 3 competition missions, Final Design Report (FDR), and Technical Presentation.

**Primary Reference Documents:**
- Technical Specification (`2026_HAVACILIKTA_YAPAY_ZEKA_TEKNIK_SARTNAME_EN_v1_2026_04_20_ftMEk.pdf`, v1.1)
- Competition Specifications (`2026_HAVACILIKTA_YAPAY_ZEKA_EN_nm_WWwDG.pdf`, v1.2)
- Local Dataset Audit (`Docs/DATASET_AUDIT_REPORT.md` & `Docs/dataset_audit_summary.json`)

---

## 1. Scoring Rubric & Strategic Math (Spec §9, Table 7)

| Component | Weight | Metric / Scoring Semantics | First-Place Target |
| :--- | :---: | :--- | :---: |
| **Mission 1 — Object Detection** | **25%** | Class-wise AP & mAP@0.5 (`Vehicle`, `Human`, `FCP`, `FAL`). **Duplicate boxes & wrong `motion_status`/`landing_status` actively subtract AP** (Spec §9.1 Examples 4–5). | `>= 0.90 mAP@0.5` |
| **Mission 2 — Position Estimation** | **40%** | Mean 3D Euclidean Error $E = \frac{1}{N}\sum_{i=1}^N \|\hat{\mathbf{p}}_i - \mathbf{p}_i\|_2$ (Spec §9.2 Formula 2). Single largest rank driver. | `< 4.0 m` mean error |
| **Mission 3 — Image Matching** | **25%** | Open-set mAP@0.5 across dynamic reference objects (+ **Innovative Software Award** for #1 in Mission 3). | `>= 0.85 mAP@0.5` |
| **Final Design Report (FDR)** | **5%** | Template compliance, literature survey, **Head-to-Head Ablation & Failure-Mode Tables**, test metrics. | `>= 4.8 / 5.0` |
| **Competition Presentation** | **5%** | 5-min presentation + 3-referee Q&A (+ **Best Presentation Award**). | `>= 4.8 / 5.0` |
| **Qualification Threshold** | **Gate** | Must exceed **70% average session score** across all 4 themed sessions to win cash prizes (Guide §7, p. 18). | **90%+ overall** |

### Session & Timing Constraints (Spec §2.1, §3.2, §7)
- **4 Competition Sessions:** 75 min total each = `15 min` setup + `60 min` live inference.
- **Session Themes:** e.g., *Sunny*, *Challenging Weather (Rain/Snow/Fog)*, *Evening / Low-Light / Thermal*, *Above Sea*.
- **Video Stream:** `5 min` @ `7.5 FPS` = **`2,250` frames per session** (Full HD `1920x1080` or 4K `3840x2160`, RGB or Thermal, `70–90°` near-nadir pitch, variable altitude including takeoff & landing).
- **Hard Protocol Constraints:** Strictly **sequential 1 frame in → 1 JSON result out** (no bulk download), **zero internet**, single team Ethernet IP, and **duplicate POSTs for the same frame risk session lockout** (Spec §2.1.3).
- **Per-Frame Budget Math:**
  $$\frac{3600\text{ s}}{2250\text{ frames}} = 1.60\text{ s/frame hard ceiling} \implies \text{Target } \mathbf{\le 1.15\text{ s/frame}}\text{ average (15-min safety margin)}$$
  *(Note: Running speed is not scored directly [Spec §7], so accuracy wins — provided all 2,250 frames finish cleanly inside 60 minutes.)*

---

## 2. Audit of Legacy Bugs Fixed (Why the Aug 2026 Prototype Would Fail)

Our technical audit of `Model Architecture/`, `datasets/data_teknofest.yaml`, `Docs/sonnet_files/`, and `F:\teknofest_dataset` uncovered **6 critical defects**:

1. **Partial-Label Dataset Poisoning:** Single-class subsets (e.g., `*_people_*` images seen in `train_batch0.jpg` and `train_batch2.jpg`) contain dozens of clearly visible vehicles with **zero `Vehicle` labels**. Standard YOLO BCE loss treats every unlabeled car as background, teaching the detector to suppress vehicles.
2. **Accidental `Nano` (`0.25×` width) Model + Scaling Crash:** `yolo11-p2-bifpn-ca.yaml` had no scale suffix in its filename (`scales:` defaulted to `n`), building a `2.8M`-param Nano model, while hardcoding `CoordAttn` `[32, 16]` / `[64, 16]` channels that crash if scaled to `m`/`l`/`x`. Additionally, monkey-patching `tasks.Concat` inside `train_bifpn_ca.py` (`__main__`) makes `.pt` checkpoints fragile under Ultralytics `8.4.132`'s `_SafeLoad`.
3. **Linearly Redundant Pseudo-BiFPN:** `BiFPN_Concat` multiplied `[x_0, x_1]` by scalars before `torch.cat`, immediately followed by a `C3k2` `1x1 Conv` that linearly absorbs scalar weights anyway, while the YAML lacked BiFPN's 3-way cross-scale skip edges (`P3_backbone -> P3_out`, `P4_backbone -> P4_out`). Replaced with true **`BiFPN_Add`** (weighted normalized addition with 3-way edges).
4. **Inverted Class IDs & Broken Path:** `datasets/data_teknofest.yaml` pointed to non-existent `D:\teknofest_dataset` and mapped `0=insan, 1=tasit, 2=uai, 3=uap`. Official Spec Tables 2 & 4 mandate **`0=Vehicle, 1=Human, 2=FCP (UAP), 3=FAL (UAI)`**.
5. **`batch=2` BatchNorm Noise + `135:1` Imbalance:** `train-13` ran at `batch=2` (39.3 hours for 37 epochs, noisy `BatchNorm2d` statistics) on `395,341` humans / `388,048` vehicles vs only `2,984` `UAI` / `2,874` `UAP` — even though `FCP` and `FAL` account for **50% of Mission 1's class-averaged mAP**.
6. **Spec Misinterpretations in `Docs/sonnet_files/`:**
   - **Parallax Bug (`Spec Fig. 11, p. 14–15`):** Sonnet assumed objects next to a landing pad with parallax overlap were *suitable*. Spec p. 14 explicitly states: *"Depending on the angle of the shooting, objects close to the field may appear to be on the field even if they are not. In this misleading situation, the landing status should be **'not suitable for landing'**. (figure 11)"*.
   - **Foreign Obstacle Trap (`Spec Fig. 10, p. 14`):** Unlabeled objects (e.g., a coat lying on the pad) make `landing_status = 0`. Box-overlap with `Human`/`Vehicle` alone fails this case.
   - **Single-Frame `motion_head` Flaw:** A single still frame from a moving drone cannot disambiguate a stopped car from a moving car (`Spec §2.1.1, p. 10–11`).
   - **Closed-Set Mission 3 Flaw:** Reusing a 4-class YOLO backbone + 2-layer FC triplet head fails on unseen objects and thermal↔RGB / satellite↔aerial / ground↔aerial domain gaps (`Spec §2.3, p. 18`).

---

## 3. Phased Hardware & Compute Strategy

### Phase 1: Laptop R&D → Online Competition Simulation (July Gate)
- **Stop 60.7k-image full runs on laptop:** ~64 min/epoch kills iteration speed. Build a **stratified `12,000`-image R&D subset** (`scripts/prepare_clean_dataset.py --mode laptop_12k_subset`) retaining **100% of `FCP/FAL` images** + balanced clean multi-class frames for fast 2–3 hr ablations. Use free cloud GPUs (Kaggle `2x T4`, 30h/wk) for full `75k` training runs.
- **Train on `1024x1024` crops, infer at `1920x1088` (`rect=True`):** Dataset inspection across 1,500 images showed **0 images wider than 2048 px** (top native sizes: `2048x1152`, `1920x1080`). Training `YOLOv11m-P2` / `YOLOv11l-P2` on `1:1`-pixel `1024x1024` crops (+ scale down-aug for pads) fits laptop VRAM cleanly, while single-shot FP16 `torch.no_grad()` inference at **`1920x1088`** feeds 100% of 1080p pixels `1:1` with ~6× less VRAM than training. Keep `1 full + 2x2` crop batching strictly gated behind `if width > 2560:` in case Finals introduces 4K video.

### Phase 2: Competition Finals Desktop Rig (After Passing Online Sim)
- **CPU/RAM Warning:** `Ryzen 5 1600AF + 16 GB RAM` is a latent bottleneck: holding Mission 1 + Mission 2 + Mission 3 PyTorch/CUDA weights + 4K frame buffers simultaneously can spill past `16 GB` into Windows pagefile swap (causing catastrophic frame spikes).
- **Mandatory Upgrade:** Upgrade to **`32 GB DDR4`** (~$25) + dedicated NVIDIA GPU (`>= 12–16 GB VRAM`, e.g., RTX 4070/4070 Ti Super/3090) + export heavy backbones to **FP16 TensorRT** + perform frame resizing/normalization on GPU tensors to bypass Zen+ CPU overhead.

---

## 4. Mission 1 — Object Detection + Attributes (`25%` of Score)

### 4.1 Labeling & Dataset Policy Enforcement (Spec §2.1.1–2.1.2)
- **Official Class IDs:** `0: Vehicle`, `1: Human`, `2: FCP (UAP)`, `3: FAL (UAI)`.
- **Edge Policies:**
  - *Partial / Occluded objects (Figs. 4–5):* Must still be detected; disable aggressive edge-clipping augmentations.
  - *Riders:* Bicycle/motorcycle + rider = **one `Vehicle`** box (no separate `Human` box).
  - *Scooters:* Riderless = `Vehicle`; with rider = `Human`.
  - *Trains:* Every locomotive and each individual wagon = **separate `Vehicle`** box (cap WBF/NMS merge IoU and center-distance rules so adjacent train cars never merge).
  - *Watercraft:* All motorized boats/ships (`Above Sea` session) = `Vehicle`.
- **Augmentations:** Copy-paste `FCP`/`FAL` rare classes + thermal/grayscale simulation + rain/fog/low-light gamma jitter + Gaussian/motion blur + salt-and-pepper dead pixels (`Spec §2.1, p. 7–8`).

### 4.2 Detector Comparison Matrix (Ablate on Exact Spec §9.1 Scorer)

| Variant ID | Backbone / Neck / Scale | Native Inference Mode | Purpose in Experiment Matrix |
| :--- | :--- | :--- | :--- |
| **M1-A** | Stock `YOLOv11m` (`P3–P5` baseline) | `1920x1088 rect` | Baseline control proving value of P2 & custom neck |
| **M1-B** | `YOLOv11m-P2` (`configs/models/yolo11m-p2.yaml`) | `1920x1088 rect` | Isolates pure stride-4 `P2` small-object recall gain |
| **M1-C** | `YOLOv11m/l-P2 + True 3-Way BiFPN_Add + CoordAttn` | `1920x1088 rect` (`>2560`: `1 + 2x2`) | **Primary Online Sim candidate** (`src/aviation_ai/models/custom_modules.py`) |
| **M1-D** | `YOLOv11x-P2` or `(YOLOv11l-P2 + RT-DETR-l)` + Anti-Dup WBF | Dual-model WBF + containment suppress | **Finals desktop ensemble** (compare single `X-P2` vs `L-P2 + RT-DETR` on FDR!) |

**Anti-Duplicate Penalty Defense (`Spec §9.1 Example 4`):** Apply class-aware WBF plus asymmetric inner-box containment suppression (`intersection / min(area_a, area_b) > 0.85` for `Vehicle/FCP/FAL`), while preserving distinct adjacent boxes with high center distance (e.g., train cars).

### 4.3 `motion_status` (`src/aviation_ai/mission1/attributes.py`)
- **Mechanism:** Causal `5`-frame (`0.67s`) `ByteTrack` tracklet history. For each step, compute static-background homography $H_{t-1 \to t}$ using ORB/LK RANSAC with **all `Vehicle` and `Human` boxes masked out** (reusing Mission 2's static mask). Project each tracked vehicle's previous centroid into the current frame:
  $$\mathbf{r}_t = \mathbf{c}_t - \pi(H_{t-1 \to t} \, \mathbf{c}_{t-1})$$
- **Decision Rule:** Ground-plane residual displacement across the active window (`< 2.5 px/step` → `"0"` stationary; `>= 4.5 px/step` consistent vector → `"1"` moving; `"-1"` for `Human`/`FCP`/`FAL`). Over water (`Above Sea`) where planar background features vanish, fall back to local optical-flow/wake energy variance around the boat box.

### 4.4 `landing_status` (`src/aviation_ai/mission1/attributes.py`)
Three-gate cascade (`"-1"` for `Vehicle`/`Human`, `"0"`/`"1"` for `FCP`/`FAL`):
1. **Gate 1 — Frame Border Completeness (`Spec Fig. 9`):** If any box side is within `margin_px` of `(0, 0, W, H)` or circular aspect ratio collapses near the frame edge → **`"0"` (Unsuitable)**.
2. **Gate 2 — Parallax Proximity Buffer (`Spec Fig. 11`):** Expand the pad's bounding circle radius by **`1.20x`** (`safety_scale=1.20`). If any `Human` or `Vehicle` box overlaps that expanded safety circle → **`"0"` (Unsuitable)**.
3. **Gate 3 — Foreign Obstacle / Coat Detector (`Spec Fig. 10`):** Crop pad to `224x224` and run a lightweight **`ConvNeXt-Tiny`** binary classifier trained on clean pads vs pads with synthetically pasted coats, backpacks, cones, and debris (with a deterministic interior color/texture anomaly backup check) → **`"0"`** if foreign object detected, else **`"1"` (Suitable)**.

---

## 5. Mission 2 — Position Estimation / Visual Odometry (`40%` of Score)

### 5.1 Shared Competition Rules & Drift-Elimination Foundation (`Spec §2.2`)
- **Healthy Passthrough (`health_status == 1`):** Whenever `health_status == 1` (guaranteed for the first `450` frames / `60s`), echo the server's `(translation_x, translation_y, translation_z)` **unchanged** (`0.00 m` error).
- **Online `Sim(3)` Scale & Frame Alignment (`OnlineHealthCalibrator`):** While `health_status == 1`, accumulate paired `(raw_vo_xyz, server_gt_xyz)` poses and continuously solve Umeyama `Sim(3)` `(scale, R, t)` + initial altitude estimate $h_0$. When `health_status` flips to `0` (`"NaN"`), raw VO deltas map directly into metric reference coordinates with zero manual calibration.
- **Dynamic Masking:** Mask out all Mission 1 `Vehicle` and `Human` detections (moving traffic corrupts ego-motion!) before extracting VO keypoints.

### 5.2 Two Solutions to Benchmark Head-to-Head (`src/aviation_ai/mission2/`)

| Solution ID | Algorithm Stack | Altitude (`Z`) & Drift Handling | Sea / Blur / Frame-Loss Survival | Target Role |
| :--- | :--- | :--- | :--- | :--- |
| **M2-A (Flagship)** | **Self-Calibrating Hybrid VO + 6-DOF EKF** (`SuperPoint/ALIKED + LightGlue` or `DPVO` + Essential/Homography + OpenCV LK fallback) | `DepthAnything-V2-Small` relative depth scale anchored to healthy frames tracks metric takeoff/landing $\Delta z$ + `ConstantVelocityEKF3D` | EKF predicts smoothly across `"Above Sea"` low-texture frames, motion blur, and dropped frames without losing state | **Primary Competition Pipeline** |
| **M2-B (Report Benchmark)** | **Adapted Monocular `ORB-SLAM3` + `Sim(3)` Alignment** (with Mission 1 dynamic box masking) | Online Umeyama `Sim(3)` scale fit from first 450 healthy frames; relocalizes or freezes scale during `Z` changes | Triggers `LOST` on water/blur; benchmark documents exact failure rate & mean Euclidean error delta vs M2-A for FDR | **Comparative Baseline for FDR & Q&A** |

---

## 6. Mission 3 — Open-Set Reference Object Matching (`25%` + Innovative Software Award)

### 6.1 Shared Domain-Shift Strategy (`Spec §2.3`)
Reference images given at session start may be **digital graphics (`Fig. 14`), thermal↔RGB, satellite↔aerial, or ground-level side views**, and **not all references appear in every session**.
- **Session-Start Cache (`ReferenceObjectBank`):** Pre-compute reference embeddings & keypoints across **8 rotations (`0°, 45°, ..., 315°`) + horizontal flip** once at session start (`< 2s` amortized).
- **Coarse-to-Fine Cadence + `>= 2`-Frame Lock (`TemporalMatchGate`):** Run full-frame global search every `2–3` frames and lightweight LK/Kalman local tracking on intermediate frames. Require **`>= 2` consecutive frame hits** (or high RANSAC inlier count `>= 12`) before emitting `detected_undefined_objects` to crush false positives on absent references.

### 6.2 Three Distinct Solutions to Benchmark Head-to-Head (`src/aviation_ai/mission3/`)

| Solution ID | Architecture | Strongest Modalities | Weakest Modalities | Expected Runtime |
| :--- | :--- | :--- | :--- | :--- |
| **M3-A (Cascade)** | **`DINOv2-ViT-B/14-reg`** (8-rot coarse patch heatmap) → **`MINIMA-LightGlue` / `LoFTR`** RANSAC geometric verification + `DINOv2` 3D cosine score | Graphics (`Fig. 14`), **RGB↔Thermal**, **Satellite↔Aerial**, tight boxes via homography | Extreme close-up 3D ground side-view of small symmetric objects | `~85–110 ms/frame` amortized |
| **M3-B (Metric Adapter)** | Class-agnostic proposals (`YOLO-World` / `SAM2-Tiny`) + **`SigLIP` / `DINOv2` LoRA Cross-View Adapter** fine-tuned on **`University-1652`** (Drone↔Satellite↔Ground) + **`DroneVehicle` / `LLVIP`** (RGB↔Thermal) | **Ground↔Aerial 3D viewpoint jumps**, semantic novel objects, occlusion | Box tightness relies on proposal quality; weaker on abstract flat textures (`Fig. 14`) | `~70–100 ms/frame` amortized |
| **M3-C (Dense Warp)** | Multi-scale tiled **`RoMa` / `XoFTR`** detector-free dense cross-modal matching + RANSAC box projection + Kalman lock | Severe **thermal↔RGB**, texture-poor satellite/aerial warps, rotated graphics | Slowest if run globally every frame (must stride `3–4` frames + tracker) | `~180–250 ms/frame` amortized |

*Benchmark Protocol:* Build an internal multi-modal evaluation suite (`University-1652` + `DroneVehicle`/`LLVIP` + rotated synthetic `Fig. 14` patches + absent-reference distractors) and log exact `mAP@0.5`, false-positive rate on absent refs, and latency per solution for the Final Design Report.

---

## 7. Server Fault-Tolerance Layer (`src/aviation_ai/server/`)

1. **`schemas.py` (Single Isolated Serialization Point):** Handles Spec Fig. 16 & Fig. 17 draft JSON schema remapping cleanly in one file so any pre-Finals organizer schema tweak is a 5-line edit.
2. **`resilience.py` — Three Production Guards:**
   - **`CorruptFrameDetector` (`< 2 ms`):** Detects lost/all-black frames (low variance/mean → repeat/coast via tracker + EKF), frozen duplicate frames (near-zero MAD diff → return cached M1/M3 detections, zero VO motion), and salt-and-pepper dead pixels (spatial Laplacian spike → fast `3x3` median denoise before inference).
   - **`LatencyGovernor`:** Tracks elapsed session wall-clock against `3600 s` and remaining frames (`2250 - idx`), switching dynamically across `FULL` (`<= 1.15s/f`), `FAST` (`1.15–1.35s/f`, widen M3 global stride & drop optional TTA), and `EMERGENCY` (`> 1.35s/f`, single-scale fast path) so we **never miss the 60-minute cutoff**.
   - **`IdempotentFrameLedger`:** SQLite-backed ledger persisting every submitted `frame` URL before/after HTTP POST so script restarts never resend the same frame ID and trigger a Spec §2.1.3 rate-limit ban.

---

## 8. Team Role Split (2–5 Members) & Milestone Roadmap

| Role | Primary Ownership | Key Deliverables |
| :--- | :--- | :--- |
| **Team Lead / System Architect (Mohammad)** | End-to-end architecture, M1 detector (`YOLOv11-P2-BiFPN-CA`), M2 EKF calibration, Server Fault-Tolerance & Integration | `src/aviation_ai/`, Mock Server + Scorer, Latency Governor, Online Sim & Finals integration |
| **Perception / Data Engineer** | Dataset poisoning cleanup, `University-1652`/`DroneVehicle` sourcing, teacher pseudo-labeling, `ConvNeXt` pad classifier | Clean spec dataset, `FCP/FAL` copy-paste bank, thermal/weather augs, `Fig. 10` pad dataset |
| **VO & Matching Engineer** | M2-A (`SuperPoint+LightGlue+Depth`) vs M2-B (`ORB-SLAM3`) benchmarks + M3-A/B/C matching benchmarks | Head-to-head quantitative tables & error plots for Online Sim and FDR |
| **Communication Officer & QA** | Spec compliance, PDR/FDR LaTeX/Word reports, 5-min pitch deck, live session telemetry monitor | Preliminary Design Report (5%), Final Design Report (5%), Best Presentation prep (5%) |

### Execution Checklist
- [x] Audit official 2026 specs, team reports, and legacy code bugs
- [x] Run automated dataset poisoning audit (`scripts/audit_dataset.py`)
- [ ] Clean & remap `F:\teknofest_dataset` into spec-compliant `clean_12k` (laptop) + `clean_full` (Kaggle) using `scripts/prepare_clean_dataset.py`
- [ ] Run M1 ablations (`M1-A` vs `M1-B` vs `M1-C`) on the exact Spec §9.1 scorer
- [ ] Train `ConvNeXt-Tiny` `Fig. 10` pad obstacle classifier & validate `motion_status` homography tracker
- [ ] Benchmark M2-A (`Hybrid + EKF`) vs M2-B (`ORB-SLAM3 + Sim(3)`) on official sample flight position data
- [ ] Benchmark M3-A (`DINOv2+MINIMA`) vs M3-B (`YOLO-World+LoRA`) vs M3-C (`RoMa/XoFTR`) across RGB/Thermal/Sat/Ground splits
- [ ] Stress-test full resident pipeline against `mock_server.py` (2,250 frames, `health_status=0`, corrupt frames, `< 1.15s/frame`) before Online Competition Simulation
