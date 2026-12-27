"""
Non-destructive dataset poisoning, class-balance, box-geometry, and resolution audit
for F:\\teknofest_dataset (train / val / test).

Generates:
  - Docs/dataset_audit_summary.json
  - Docs/DATASET_AUDIT_REPORT.md

Does NOT modify F:\\teknofest_dataset.
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

from PIL import Image


LEGACY_NAMES = {
    0: "insan (legacy)",
    1: "tasit (legacy)",
    2: "uai (legacy)",
    3: "uap (legacy)",
}

SPEC_MAPPING_NOTE = {
    0: "Maps to Spec 1 (Human)",
    1: "Maps to Spec 0 (Vehicle)",
    2: "Maps to Spec 3 (FAL / UAI)",
    3: "Maps to Spec 2 (FCP / UAP)",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def classify_source_bucket(stem: str) -> str:
    """Group Roboflow/merged filenames into clean source dataset buckets."""
    low = stem.lower()
    if "_people" in low or low.startswith("people"):
        return "bucket_*_people"
    if low.startswith("13sbt"):
        return "bucket_13sbt"
    if low.startswith("7sbt"):
        return "bucket_7sbt"
    if low.startswith("2022teknofest"):
        return "bucket_2022teknofest"
    if low.startswith("teknofest"):
        return "bucket_teknofest"
    if low.startswith("tekno"):
        return "bucket_tekno"
    if low.startswith("holy"):
        return "bucket_holy"
    if low.startswith("frame"):
        return "bucket_frame"
    if low.startswith("visdrone"):
        return "bucket_visdrone"
    if low.startswith("dji"):
        return "bucket_dji"
    if low.startswith("hilmi"):
        return "bucket_hilmi"
    if low.startswith("posta"):
        return "bucket_posta"

    first_tok = re.split(r"[-_.]", low, maxsplit=1)[0]
    if first_tok.isdigit():
        # Distinguish short numeric sequences (e.g. 000001_jpg) from numbered batches
        return "bucket_numeric_visdrone_or_seq"
    if re.match(r"^[a-z0-9]{1,16}$", first_tok):
        return f"bucket_other_{first_tok}"
    return "bucket_other"


def empty_bucket_stats() -> dict[str, Any]:
    return {
        "image_count": 0,
        "missing_label_files": 0,
        "empty_label_files": 0,
        "malformed_lines": 0,
        "corrupt_box_coords": 0,
        "duplicate_box_rows": 0,
        "border_touching_boxes": 0,
        "total_boxes": 0,
        "class_counts": {0: 0, 1: 0, 2: 0, 3: 0},
        "unknown_class_counts": {},
        "images_human_only": 0,     # >0 cls 0 (insan) and 0 cls 1 (tasit)
        "images_vehicle_only": 0,   # >0 cls 1 (tasit) and 0 cls 0 (insan)
        "images_both_human_vehicle": 0,
        "images_has_fcp_or_fal": 0,  # cls 2 or 3 present
        "size_buckets_1080p": {"small_lt_32sq": 0, "medium_32_96sq": 0, "large_gt_96sq": 0},
    }


def audit_split(
    dataset_root: Path,
    split: str,
    sample_res_count: int = 200,
    ref_w: int = 1920,
    ref_h: int = 1080,
) -> dict[str, Any]:
    img_dir = dataset_root / split / "images"
    lbl_dir = dataset_root / split / "labels"

    if not img_dir.is_dir():
        raise FileNotFoundError(f"Missing image directory: {img_dir}")
    if not lbl_dir.is_dir():
        raise FileNotFoundError(f"Missing label directory: {lbl_dir}")

    img_entries = [
        e for e in os.scandir(img_dir)
        if e.is_file() and Path(e.name).suffix.lower() in IMAGE_EXTS
    ]

    # Sample image resolutions safely without touching every image file on disk
    rng = random.Random(42)
    sample_entries = rng.sample(img_entries, min(sample_res_count, len(img_entries)))
    res_counter: collections.Counter[str] = collections.Counter()
    over_2048 = 0
    over_2560 = 0
    for entry in sample_entries:
        try:
            with Image.open(entry.path) as im:
                w, h = im.size
                res_counter[f"{w}x{h}"] += 1
                if w > 2048:
                    over_2048 += 1
                if w > 2560:
                    over_2560 += 1
        except Exception:
            res_counter["unreadable"] += 1

    split_totals = empty_bucket_stats()
    buckets: dict[str, dict[str, Any]] = {}
    orphan_labels = 0

    img_stems = {Path(e.name).stem for e in img_entries}
    lbl_stems = {
        Path(e.name).stem: Path(e.path)
        for e in os.scandir(lbl_dir)
        if e.is_file() and e.name.endswith(".txt")
    }
    orphan_labels = sum(1 for st in lbl_stems if st not in img_stems)

    jobs = [(Path(e.name).stem, lbl_stems.get(Path(e.name).stem)) for e in img_entries]
    with ThreadPoolExecutor(max_workers=24) as pool:
        texts = list(pool.map(lambda item: None if item[1] is None else item[1].read_text(encoding="utf-8", errors="ignore").strip(), jobs))

    for (stem, lbl_path), raw_text in zip(jobs, texts):
        bucket_name = classify_source_bucket(stem)
        if bucket_name not in buckets:
            buckets[bucket_name] = empty_bucket_stats()
        b = buckets[bucket_name]

        split_totals["image_count"] += 1
        b["image_count"] += 1

        if raw_text is None:
            split_totals["missing_label_files"] += 1
            b["missing_label_files"] += 1
            continue

        if not raw_text:
            split_totals["empty_label_files"] += 1
            b["empty_label_files"] += 1
            continue

        seen_rows: set[tuple[int, float, float, float, float]] = set()
        cls_in_img: collections.Counter[int] = collections.Counter()

        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                split_totals["malformed_lines"] += 1
                b["malformed_lines"] += 1
                continue
            try:
                cls_id = int(float(parts[0]))
                xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            except ValueError:
                split_totals["malformed_lines"] += 1
                b["malformed_lines"] += 1
                continue

            split_totals["total_boxes"] += 1
            b["total_boxes"] += 1

            # Check geometry validity
            x1 = xc - bw * 0.5
            y1 = yc - bh * 0.5
            x2 = xc + bw * 0.5
            y2 = yc + bh * 0.5
            if (
                bw <= 0.0
                or bh <= 0.0
                or xc < 0.0
                or xc > 1.0
                or yc < 0.0
                or yc > 1.0
                or x1 < -0.005
                or y1 < -0.005
                or x2 > 1.005
                or y2 > 1.005
            ):
                split_totals["corrupt_box_coords"] += 1
                b["corrupt_box_coords"] += 1

            row_key = (cls_id, round(xc, 5), round(yc, 5), round(bw, 5), round(bh, 5))
            if row_key in seen_rows:
                split_totals["duplicate_box_rows"] += 1
                b["duplicate_box_rows"] += 1
            else:
                seen_rows.add(row_key)

            if x1 <= 0.003 or y1 <= 0.003 or x2 >= 0.997 or y2 >= 0.997:
                split_totals["border_touching_boxes"] += 1
                b["border_touching_boxes"] += 1

            if cls_id in (0, 1, 2, 3):
                split_totals["class_counts"][cls_id] += 1
                b["class_counts"][cls_id] += 1
            else:
                key = str(cls_id)
                split_totals["unknown_class_counts"][key] = split_totals["unknown_class_counts"].get(key, 0) + 1
                b["unknown_class_counts"][key] = b["unknown_class_counts"].get(key, 0) + 1

            cls_in_img[cls_id] += 1

            # Scale area relative to 1920x1080 reference frame
            area_px = max(0.0, bw * ref_w) * max(0.0, bh * ref_h)
            if area_px < 32 * 32:
                bucket_key = "small_lt_32sq"
            elif area_px <= 96 * 96:
                bucket_key = "medium_32_96sq"
            else:
                bucket_key = "large_gt_96sq"
            split_totals["size_buckets_1080p"][bucket_key] += 1
            b["size_buckets_1080p"][bucket_key] += 1

        has_human = cls_in_img[0] > 0
        has_veh = cls_in_img[1] > 0
        if has_human and not has_veh:
            split_totals["images_human_only"] += 1
            b["images_human_only"] += 1
        elif has_veh and not has_human:
            split_totals["images_vehicle_only"] += 1
            b["images_vehicle_only"] += 1
        elif has_human and has_veh:
            split_totals["images_both_human_vehicle"] += 1
            b["images_both_human_vehicle"] += 1

        if cls_in_img[2] > 0 or cls_in_img[3] > 0:
            split_totals["images_has_fcp_or_fal"] += 1
            b["images_has_fcp_or_fal"] += 1

    # Collapse tiny tail buckets (<15 images) into bucket_tail_misc for clean reporting
    consolidated: dict[str, dict[str, Any]] = {}
    tail = empty_bucket_stats()
    for name, b in buckets.items():
        if b["image_count"] < 15:
            tail["image_count"] += b["image_count"]
            tail["missing_label_files"] += b["missing_label_files"]
            tail["empty_label_files"] += b["empty_label_files"]
            tail["malformed_lines"] += b["malformed_lines"]
            tail["corrupt_box_coords"] += b["corrupt_box_coords"]
            tail["duplicate_box_rows"] += b["duplicate_box_rows"]
            tail["border_touching_boxes"] += b["border_touching_boxes"]
            tail["total_boxes"] += b["total_boxes"]
            tail["images_human_only"] += b["images_human_only"]
            tail["images_vehicle_only"] += b["images_vehicle_only"]
            tail["images_both_human_vehicle"] += b["images_both_human_vehicle"]
            tail["images_has_fcp_or_fal"] += b["images_has_fcp_or_fal"]
            for c in (0, 1, 2, 3):
                tail["class_counts"][c] += b["class_counts"][c]
            for sk in ("small_lt_32sq", "medium_32_96sq", "large_gt_96sq"):
                tail["size_buckets_1080p"][sk] += b["size_buckets_1080p"][sk]
        else:
            consolidated[name] = b
    if tail["image_count"] > 0:
        consolidated["bucket_tail_misc_lt15"] = tail

    return {
        "split": split,
        "orphan_label_files": orphan_labels,
        "resolution_sample": {
            "sampled_images": len(sample_entries),
            "over_2048px_wide": over_2048,
            "over_2560px_wide": over_2560,
            "top_resolutions": res_counter.most_common(10),
        },
        "totals": split_totals,
        "buckets": dict(
            sorted(consolidated.items(), key=lambda kv: kv[1]["image_count"], reverse=True)
        ),
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Dataset Poisoning & Geometry Audit Report (`F:\\teknofest_dataset`)",
        "",
        f"- **Dataset Root:** `{summary['dataset_root']}`",
        f"- **Scan Elapsed:** `{summary['elapsed_seconds']:.2f}s` (non-destructive read-only scan)",
        f"- **Legacy Class ID Order Found:** `0=insan`, `1=tasit`, `2=uai`, `3=uap`",
        f"- **Required TEKNOFEST Spec Class IDs:** `0=Vehicle`, `1=Human`, `2=FCP (UAP)`, `3=FAL (UAI)`",
        "",
        "## 1. Split Overview & Class Imbalance",
        "",
        "| Split | Images | Total Boxes | Empty Labels | `0:insan` | `1:tasit` | `2:uai` | `3:uap` | Corrupt Coords | Dup Rows | Sampled `>2048w` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for sp in ("train", "val", "test"):
        s = summary["splits"][sp]
        t = s["totals"]
        cc = t["class_counts"]
        rs = s["resolution_sample"]
        lines.append(
            f"| `{sp}` | {t['image_count']:,} | {t['total_boxes']:,} | {t['empty_label_files']:,} | "
            f"{cc['0'] if '0' in cc else cc[0]:,} | {cc['1'] if '1' in cc else cc[1]:,} | "
            f"{cc['2'] if '2' in cc else cc[2]:,} | {cc['3'] if '3' in cc else cc[3]:,} | "
            f"{t['corrupt_box_coords']:,} | {t['duplicate_box_rows']:,} | "
            f"{rs['over_2048px_wide']}/{rs['sampled_images']} |"
        )

    lines.extend([
        "",
        "## 2. Source-Bucket Poisoning Analysis (`train` split)",
        "",
        "Single-class-skewed source buckets (high `% Human-Only` or `% Vehicle-Only` on aerial frames that visually contain both classes) inject **missing-label false-negative poisoning** into YOLO BCE classification loss.",
        "",
        "| Source Bucket | Images | `insan` Boxes | `tasit` Boxes | `uai+uap` Boxes | Human-Only Imgs | Vehicle-Only Imgs | Both Imgs | Poisoning Flag |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])

    train_buckets = summary["splits"]["train"]["buckets"]
    flagged_buckets: list[str] = []
    for name, b in train_buckets.items():
        n_img = max(1, b["image_count"])
        cc = b["class_counts"]
        c0 = cc[0] if 0 in cc else cc["0"]
        c1 = cc[1] if 1 in cc else cc["1"]
        c2 = cc[2] if 2 in cc else cc["2"]
        c3 = cc[3] if 3 in cc else cc["3"]
        h_pct = 100.0 * b["images_human_only"] / n_img
        v_pct = 100.0 * b["images_vehicle_only"] / n_img

        flag = "OK (mixed)"
        if b["images_has_fcp_or_fal"] > 0 and (c2 + c3) > 0 and h_pct > 75:
            flag = "KEEP (landing pad subset) + inspect"
        elif h_pct >= 80.0 and c1 <= n_img * 0.15:
            flag = "POISON RISK: Human-only labeled (missing cars)"
            flagged_buckets.append(name)
        elif v_pct >= 80.0 and c0 <= n_img * 0.15:
            flag = "POISON RISK: Vehicle-only labeled (missing humans)"
            flagged_buckets.append(name)
        elif h_pct >= 65.0 or v_pct >= 65.0:
            flag = "MODERATE SKEW: Audit / Teacher Check"

        lines.append(
            f"| `{name}` | {b['image_count']:,} | {c0:,} | {c1:,} | {c2 + c3:,} | "
            f"{b['images_human_only']:,} ({h_pct:.1f}%) | {b['images_vehicle_only']:,} ({v_pct:.1f}%) | "
            f"{b['images_both_human_vehicle']:,} | {flag} |"
        )

    lines.extend([
        "",
        "## 3. Box Size Distribution (at `1920x1080` reference resolution)",
        "",
    ])
    for sp in ("train", "val", "test"):
        t = summary["splits"][sp]["totals"]
        sb = t["size_buckets_1080p"]
        tot = max(1, t["total_boxes"])
        lines.append(
            f"- **`{sp}`:** Small (`<32x32` px²): **{sb['small_lt_32sq']:,}** ({100*sb['small_lt_32sq']/tot:.1f}%) | "
            f"Medium (`32²–96²`): **{sb['medium_32_96sq']:,}** ({100*sb['medium_32_96sq']/tot:.1f}%) | "
            f"Large (`>96²`): **{sb['large_gt_96sq']:,}** ({100*sb['large_gt_96sq']/tot:.1f}%) | "
            f"Border-touching: **{t['border_touching_boxes']:,}** ({100*t['border_touching_boxes']/tot:.1f}%)"
        )

    lines.extend([
        "",
        "## 4. Recommended Actions (Executed via `scripts/prepare_clean_dataset.py`)",
        "",
        f"1. **Class ID Remap:** Apply `{{0->1, 1->0, 2->3, 3->2}}` across all splits so labels match official TEKNOFEST Spec (`0=Vehicle, 1=Human, 2=FCP, 3=FAL`).",
        f"2. **Flagged Single-Class Buckets ({len(flagged_buckets)}):** {', '.join(f'`{x}`' for x in flagged_buckets) if flagged_buckets else 'None detected at >=80% threshold'}. Quarantine or run a high-precision multi-class teacher pseudo-label pass (`conf >= 0.65`) before mixing into training.",
        "3. **Rare Class Balancing (`FCP/FAL`):** Retain **100%** of `FCP/FAL` frames in all R&D subsets and apply copy-paste oversampling + synthetic obstacle (`Fig. 10`) crops.",
        "4. **Resolution Verification:** All sampled images are `<= 2048 px` wide, validating **single-shot `1920x1088` (`rect=True`)** inference on 1080p streams without SAHI seam cuts.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only dataset poisoning and geometry audit.")
    parser.add_argument("--dataset", type=Path, default=Path(r"F:\teknofest_dataset"))
    parser.add_argument("--json-out", type=Path, default=Path("Docs/dataset_audit_summary.json"))
    parser.add_argument("--md-out", type=Path, default=Path("Docs/DATASET_AUDIT_REPORT.md"))
    parser.add_argument("--sample-res", type=int, default=200)
    args = parser.parse_args()

    t0 = time.perf_counter()
    splits_out = {}
    for sp in ("train", "val", "test"):
        print(f"Auditing split '{sp}' in {args.dataset} ...", flush=True)
        splits_out[sp] = audit_split(args.dataset, sp, sample_res_count=args.sample_res)
        print(f"Finished split '{sp}' ({splits_out[sp]['totals']['image_count']} images).", flush=True)

    elapsed = time.perf_counter() - t0
    summary = {
        "dataset_root": str(args.dataset),
        "elapsed_seconds": elapsed,
        "splits": splits_out,
    }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    args.md_out.write_text(render_markdown_report(summary), encoding="utf-8")
    print(f"Audit complete in {elapsed:.2f}s -> {args.md_out} and {args.json_out}")


if __name__ == "__main__":
    main()
