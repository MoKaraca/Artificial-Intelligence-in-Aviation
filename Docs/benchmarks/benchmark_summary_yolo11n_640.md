# YOLO Architecture Benchmark Results (`val` Split)

- **Dataset:** `<DATASET_ROOT>/yolo_dataset_clean_grouped/data.yaml` (`test` split kept 100% untouched)
- **Settings:** `epochs=35`, `imgsz=640`, `batch=16`, `seed=42`, `fraction=1.0`
- **Current Top Model (by val mAP50-95):** **YOLO11n Baseline (P3-P5)** (`mAP50=0.7618`, `mAP50-95=0.6273`, `278.3 FPS`)

## 1. Overall Performance & Speed

| Model | Params | Train (min) | Precision | Recall | F1 | mAP@50 | mAP@50:95 | Infer (ms) | Total FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLO11n Baseline (P3-P5)** | 2,624,080 | 98.6 | 0.8026 | 0.7552 | 0.7781 | **0.7618** | **0.6273** | 2.14 | 278.3 |
| **YOLO11n + P2 + BiFPN** | 2,977,036 | 184.6 | 0.7813 | 0.7491 | 0.7649 | **0.7580** | **0.6176** | 2.76 | 222.4 |
| **YOLO11n + P2 (YOLOp2.yaml)** | 2,977,024 | 167.5 | 0.8044 | 0.7552 | 0.7790 | **0.7568** | **0.6159** | 2.62 | 235.5 |
| **YOLO11n + P2 + BiFPN + CoordAttn** | 2,906,556 | 193.9 | 0.7886 | 0.7544 | 0.7711 | **0.7610** | **0.6152** | 2.84 | 222.9 |

## 2. Per-Class AP@50 and AP@50:95 (`val` Split)

| Model | `insan` AP50 (AP50:95) | `tasit` AP50 (AP50:95) | `uai` AP50 (AP50:95) | `uap` AP50 (AP50:95) |
| --- | ---: | ---: | ---: | ---: |
| **YOLO11n Baseline (P3-P5)** | 0.2416 (0.0766) | 0.8371 (0.5925) | 0.9737 (0.8987) | 0.9949 (0.9415) |
| **YOLO11n + P2 + BiFPN** | 0.2288 (0.0740) | 0.8330 (0.5863) | 0.9759 (0.8812) | 0.9944 (0.9288) |
| **YOLO11n + P2 (YOLOp2.yaml)** | 0.2323 (0.0745) | 0.8295 (0.5905) | 0.9708 (0.8711) | 0.9947 (0.9276) |
| **YOLO11n + P2 + BiFPN + CoordAttn** | 0.2422 (0.0795) | 0.8348 (0.5916) | 0.9732 (0.8639) | 0.9938 (0.9257) |

## 3. Key Takeaways & Recommendation for Stage 2

1. **Drop plain `YOLOp2.yaml` and `yolo11-p2-bifpn.yaml`:** Both were outperformed by Baseline overall and by `P2 + BiFPN + CoordAttn` on small-object (`insan`) detection.
2. **Winner at `imgsz=640` / 35 epochs — `YOLO11n Baseline (P3–P5)`:**
   - Highest overall `mAP@50` (`0.7618`) and `mAP@50:95` (`0.6273`, `+1.0%`–`+1.2%` over the P2 variants), fastest training (`98.6 min`), and fastest inference (`278.3 FPS`).
   - Part of its 35-epoch advantage is that it transferred `448/499` pretrained COCO weights (neck + head included), whereas the P2 variants only transferred `292–297` (backbone only, training their P2 neck + 4-scale head from scratch).
3. **Best Custom Architecture — `YOLO11n + P2 + BiFPN + CoordAttn` (`yolo11-p2-bifpn-ca.yaml`):**
   - Only custom model that **beat Baseline on `insan`** (`0.2422` AP50 / `0.0795` AP50:95) and virtually tied Baseline on overall `mAP@50` (`0.7610` vs `0.7618`), despite training its P2 neck/head from scratch in only 35 epochs.
4. **Biggest bottleneck revealed by the clean split:** `insan` AP@50 is only `~0.24` at `imgsz=640` because people are tiny in high-altitude aerial footage, while `uai` (`0.97+`) and `uap` (`0.99+`) are already very strong.
   - **Recommended Stage 2:** Train the top 2 (`YOLO11n Baseline` and `yolo11-p2-bifpn-ca.yaml`) for **100–120 epochs** at **`imgsz=960` (or `1088`)**—higher resolution will give `insan` a huge boost and give `P2 + BiFPN + CoordAttn` enough epochs to fully converge its custom neck/head—then evaluate the final winner once on `test`.
