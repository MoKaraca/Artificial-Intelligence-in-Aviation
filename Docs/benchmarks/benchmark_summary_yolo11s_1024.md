# TEKNOFEST Spec Backbone & Neck Benchmark (`val` Split)

- **Dataset Config:** `<DATASET_ROOT>/yolo_dataset_clean_grouped/data_human_focus.yaml` (`0: vehicle, 1: human, 2: fcp, 3: fal` — `test` untouched)
- **Mode:** `neck` | `epochs=30` | `train_imgsz=1024` | `val_imgsz=1024` | `seed=42`
- **Leading Candidate (by Spec mAP@0.5):** **YOLO11s — Stock (P3-P5)** (`mAP@50=0.8102`, `human AP50=0.4214`, `66.4 FPS`)

## 1. Overall Detection & Runtime (`val` Split)

| Model | Params | Batch | Train (min) | Precision | Recall | F1 | **mAP@50** | mAP@50:95 | Infer (ms) | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLO11s — Stock (P3-P5)** | 9,458,752 | 4 | 109.8 | 0.8418 | 0.7902 | 0.8152 | **0.8102** | 0.6351 | 11.30 | 66.4 |
| **YOLO11s — P2 (PANet)** | 10,522,624 | 2 | 196.1 | 0.7288 | 0.7273 | 0.7280 | **0.7635** | 0.5915 | 17.68 | 45.9 |
| **YOLO11s — P2 + 3-Way BiFPN_Add** | 10,233,358 | 2 | 212.1 | 0.7921 | 0.7145 | 0.7513 | **0.7590** | 0.5834 | 18.78 | 43.5 |
| **YOLO11s — P2 + 3-Way BiFPN_Add + CoordAttn** | 10,237,998 | 2 | 217.0 | 0.7408 | 0.7320 | 0.7364 | **0.7579** | 0.5831 | 19.22 | 42.5 |

## 2. Per-Class Official Spec AP@50 (AP@50:95)

| Model | `0: vehicle` | `1: human` | `2: fcp (UAP)` | `3: fal (UAI)` |
| --- | ---: | ---: | ---: | ---: |
| **YOLO11s — Stock (P3-P5)** | 0.8667 (0.6445) | **0.4214** (0.1693) | 0.9823 (0.8755) | 0.9705 (0.8513) |
| **YOLO11s — P2 (PANet)** | 0.8742 (0.6403) | **0.4037** (0.1624) | 0.8950 (0.7958) | 0.8813 (0.7673) |
| **YOLO11s — P2 + 3-Way BiFPN_Add** | 0.8632 (0.6260) | **0.3559** (0.1376) | 0.9243 (0.8257) | 0.8925 (0.7442) |
| **YOLO11s — P2 + 3-Way BiFPN_Add + CoordAttn** | 0.8699 (0.6268) | **0.3637** (0.1397) | 0.9174 (0.8170) | 0.8806 (0.7488) |

---

## 3. Analysis & Recommendation

1. **Resolution + Scale (`1024px` + `YOLO11s`) was a massive breakthrough for `human` detection:**
   - Compared to the earlier `YOLO11n @ 640px` run (`mAP@50 = 0.7618`, `human AP@50 = 0.2416`), **`YOLO11s — Stock (P3–P5) @ 1024px`** jumped to **`mAP@50 = 0.8102` (`+4.84%`)** and nearly **doubled `human` AP@50 to `0.4214` (`+17.98%`)**—even while trained on only `5,000` images for `30` epochs.

2. **Clear Winner: Stock `YOLO11s (P3–P5)` — and why the 3 P2 variants lagged:**
   - **Stock `YOLO11s`** beat all 3 P2 variants by **`+4.67%` to `+5.23%` `mAP@50`**, led on **`1: human` (`0.4214`)**, `2: fcp` (`0.9823`), and `3: fal` (`0.9705`), trained **~2× faster** (`109.8 min` vs `196–217 min`), and ran **~50% faster** (`11.30 ms`, `66.4 FPS`).
   - **Why P2 lagged on an 8 GB laptop GPU:** Stock inherited **all 499/499** pretrained COCO weights (backbone + neck) and trained cleanly at `batch=4`. The P2 variants had to train their new P2 neck and 4-scale Detect head from scratch in only 30 epochs on `5,000` images at `batch=2` (noisier `BatchNorm2d` statistics; `dfl_loss` was still `1.25–1.28` vs Stock's `0.90`).
   - **Why `BiFPN_Add` hurt `human` vs plain `P2 (PANet)` (`0.356–0.364` vs `0.404`):** `BiFPN_Add` compresses multi-scale channels via weighted summation, whereas PANet `Concat` preserves raw high-resolution P2 channels intact—crucial for tiny aerial humans. Adding `CoordAttn` lifted `BiFPN_Add` slightly on `human` (`0.3559 → 0.3637`), but not enough to catch plain `P2` or Stock.

3. **Recommended Next Steps:**
   - **Drop `BiFPN_Add` and `BiFPN_Add + CoordAttn`:** Both are slower and scored lower on `human` than both Stock and plain `P2`.
   - **Best next test on an 8 GB laptop GPU:** Compare **Stock `YOLO11s` vs Stock `YOLO11m` (`20M` params)** at `imgsz=1024`—without P2, Stock `YOLO11m` fits `batch=4` in 8 GB VRAM, transfers 100% pretrained COCO weights, and should push `human` AP@50 even higher.
   - **Only revisit plain `P2 (PANet)`** on a larger GPU (e.g., Kaggle `2× T4` with `batch=8+`, `60–80` epochs on the full `15,135`-image `data.yaml`) where `batch=2` BatchNorm noise and 30-epoch under-convergence won't handicap it.

---

## 4. Hardware & Audit Notes

- **VRAM Adjustment:** Model 2 (`P2`) initially spiked to `12.7 GB` at `batch=4 @ 1024px` on the 8 GB RTX 5050 (`7.8 s/it` due to WDDM paging). Switching P2 models to `batch=2` (same effective batch `nbs=64` via gradient accumulation) kept VRAM at `5.2–6.8 GB` (`7.4–8.5 it/s`, `57–65°C`) for Models 2–4.
- **Checkpoint Verification:** All 4 runs completed all `30` epochs with valid `best.pt` weights, official TEKNOFEST Spec class mapping `{0: 'vehicle', 1: 'human', 2: 'fcp', 3: 'fal'}`, and verified `BiFPN_Add` (`0, 0, 6, 6`) / `CoordAttn` (`0, 0, 0, 2`) layers. The `test` split remains 100% untouched.

---

## 5. Why Stock `YOLO11s` Outperformed P2 in This 30-Epoch Laptop Test

In theory, adding a P2 (stride-4) head should improve small-object (`human`) detection. P2 did not lose here because the architecture is flawed, but because of **4 concrete training disadvantages** in a 30-epoch, 8 GB VRAM laptop screening run:

1. **Pretrained Neck vs. Randomly Initialized Neck (`499/499` vs `~290` weights):**
   - **Stock `YOLO11s`** started Epoch 1 with **100% of its backbone, neck, and detection layers pretrained on 118,000 COCO images** (including ~260k people), reaching `mAP@50 = 0.732` by Epoch 4.
   - **`YOLO11s + P2`** changed the neck topology, so its **entire P2 neck and 4-scale Detect head trained from scratch**. At Epoch 4 it was at `mAP@50 = 0.406`, and at Epoch 30 its `dfl_loss` (`1.25`) was still far above Stock's (`0.90`)—it had not finished converging.
2. **`batch=2` BatchNorm Penalty:**
   - Stock trained at `batch=4`, whereas P2 had to drop to `batch=2` to fit in 8 GB VRAM.
   - Gradient accumulation (`nbs=64`) equalizes optimizer steps, **not `BatchNorm2d`**. Computing batch statistics from only 2 images per forward pass is noisy and hurts generalization—especially on rare classes (`fcp`/`fal` dropped ~9% with only ~110 examples in the 5k subset).
3. **4× More Grid Cells = More False Positives Early On:**
   - At `1024px`, Stock (`P3–P5`) predicts across **`21,504`** grid cells; adding P2 (`256×256`) quadruples this to **`87,040`** cells.
   - Precision dropped from **`0.8418`** (Stock) to **`0.7288`** (P2, `-11.3%`) because 30 epochs on 5,000 images was not enough for the new stride-4 head to fully suppress background clutter (shadows, roofs, foliage).
4. **Evidence That P2 *Does* Work (`0: vehicle`):**
   - Even with all three handicaps above, **plain `P2 (PANet)` still beat Stock on `0: vehicle` (`0.8742` vs `0.8667`)** because `vehicle` had `55,531` training boxes—enough signal to converge the P2 head faster.

### Takeaway
- **On an 8 GB laptop (short runs / small batch):** **Stock `YOLO11`** (`s` or `m`) is much stronger because it keeps 100% COCO pretraining and cleaner BatchNorm statistics.
- **Where P2 actually beats Stock:** On a larger GPU (e.g., **Kaggle `2× T4`**) training plain **`YOLO11s/m + P2`** on the **full `15,135`-image dataset** for **`80–100` epochs** at **`batch >= 8`**, giving the randomly initialized P2 neck enough data, clean BatchNorm, and epochs to surpass Stock on `human`.
