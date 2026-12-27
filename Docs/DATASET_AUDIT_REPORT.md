# Dataset Poisoning & Geometry Audit Report (`F:\teknofest_dataset`)

- **Dataset Root:** `F:\teknofest_dataset`
- **Scan Elapsed:** `74.50s` (non-destructive read-only scan)
- **Legacy Class ID Order Found:** `0=insan`, `1=tasit`, `2=uai`, `3=uap`
- **Required TEKNOFEST Spec Class IDs:** `0=Vehicle`, `1=Human`, `2=FCP (UAP)`, `3=FAL (UAI)`

## 1. Split Overview & Class Imbalance

| Split | Images | Total Boxes | Empty Labels | `0:insan` | `1:tasit` | `2:uai` | `3:uap` | Corrupt Coords | Dup Rows | Sampled `>2048w` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 60,716 | 789,402 | 1,168 | 395,360 | 388,184 | 2,984 | 2,874 | 0 | 155 | 0/200 |
| `val` | 7,463 | 95,217 | 135 | 48,912 | 45,511 | 414 | 380 | 0 | 26 | 0/200 |
| `test` | 7,552 | 99,242 | 119 | 46,913 | 51,552 | 407 | 370 | 0 | 27 | 0/200 |

## 2. Source-Bucket Poisoning Analysis (`train` split)

Single-class-skewed source buckets (high `% Human-Only` or `% Vehicle-Only` on aerial frames that visually contain both classes) inject **missing-label false-negative poisoning** into YOLO BCE classification loss.

| Source Bucket | Images | `insan` Boxes | `tasit` Boxes | `uai+uap` Boxes | Human-Only Imgs | Vehicle-Only Imgs | Both Imgs | Poisoning Flag |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bucket_13sbt` | 16,741 | 73,752 | 88,325 | 4,645 | 4,859 (29.0%) | 7,293 (43.6%) | 3,859 | OK (mixed) |
| `bucket_7sbt` | 12,761 | 18,171 | 129,376 | 0 | 556 (4.4%) | 9,911 (77.7%) | 2,086 | MODERATE SKEW: Audit / Teacher Check |
| `bucket_*_people` | 10,987 | 207,643 | 0 | 0 | 10,828 (98.6%) | 0 (0.0%) | 0 | POISON RISK: Human-only labeled (missing cars) |
| `bucket_numeric_visdrone_or_seq` | 7,439 | 36,680 | 77,839 | 0 | 1,956 (26.3%) | 2,380 (32.0%) | 3,042 | OK (mixed) |
| `bucket_2022teknofest` | 5,364 | 31,448 | 37,321 | 94 | 1,312 (24.5%) | 1,629 (30.4%) | 2,247 | OK (mixed) |
| `bucket_teknofest` | 3,311 | 5,428 | 22,528 | 931 | 862 (26.0%) | 928 (28.0%) | 1,279 | OK (mixed) |
| `bucket_holy` | 1,500 | 13,414 | 14,822 | 0 | 222 (14.8%) | 529 (35.3%) | 733 | OK (mixed) |
| `bucket_tekno` | 1,383 | 1,698 | 5,012 | 92 | 247 (17.9%) | 942 (68.1%) | 121 | MODERATE SKEW: Audit / Teacher Check |
| `bucket_frame` | 917 | 4,566 | 8,822 | 82 | 274 (29.9%) | 296 (32.3%) | 308 | OK (mixed) |
| `bucket_hilmi` | 151 | 132 | 361 | 0 | 31 (20.5%) | 72 (47.7%) | 39 | OK (mixed) |
| `bucket_dji` | 72 | 122 | 507 | 14 | 3 (4.2%) | 20 (27.8%) | 49 | OK (mixed) |
| `bucket_posta` | 59 | 1,450 | 3,163 | 0 | 4 (6.8%) | 32 (54.2%) | 22 | OK (mixed) |
| `bucket_visdrone` | 27 | 821 | 79 | 0 | 12 (44.4%) | 1 (3.7%) | 14 | OK (mixed) |
| `bucket_tail_misc_lt15` | 4 | 35 | 29 | 0 | 0 (0.0%) | 0 (0.0%) | 4 | OK (mixed) |

## 3. Box Size Distribution (at `1920x1080` reference resolution)

- **`train`:** Small (`<32x32` px²): **401,541** (50.9%) | Medium (`32²–96²`): **301,062** (38.1%) | Large (`>96²`): **86,799** (11.0%) | Border-touching: **63,485** (8.0%)
- **`val`:** Small (`<32x32` px²): **48,119** (50.5%) | Medium (`32²–96²`): **36,838** (38.7%) | Large (`>96²`): **10,260** (10.8%) | Border-touching: **7,351** (7.7%)
- **`test`:** Small (`<32x32` px²): **48,117** (48.5%) | Medium (`32²–96²`): **38,993** (39.3%) | Large (`>96²`): **12,132** (12.2%) | Border-touching: **8,582** (8.6%)

## 4. Recommended Actions (Executed via `scripts/prepare_clean_dataset.py`)

1. **Class ID Remap:** Apply `{0->1, 1->0, 2->3, 3->2}` across all splits so labels match official TEKNOFEST Spec (`0=Vehicle, 1=Human, 2=FCP, 3=FAL`).
2. **Flagged Single-Class Buckets (1):** `bucket_*_people`. Quarantine or run a high-precision multi-class teacher pseudo-label pass (`conf >= 0.65`) before mixing into training.
3. **Rare Class Balancing (`FCP/FAL`):** Retain **100%** of `FCP/FAL` frames in all R&D subsets and apply copy-paste oversampling + synthetic obstacle (`Fig. 10`) crops.
4. **Resolution Verification:** All sampled images are `<= 2048 px` wide, validating **single-shot `1920x1088` (`rect=True`)** inference on 1080p streams without SAHI seam cuts.
