"""
Non-destructive dataset cleaner, class-ID remapper, and stratified laptop subset builder.

Remaps legacy class IDs:
    0 (insan) -> 1 (Human)
    1 (tasit) -> 0 (Vehicle)
    2 (uai)   -> 3 (FAL)
    3 (uap)   -> 2 (FCP)

Modes:
    full_remapped    : Remaps, deduplicates, clamps coords, and writes full cleaned dataset.
    laptop_12k_subset: Builds a fast, clean 12,000-train / full-or-2k-val R&D dataset
                       retaining 100% of FCP/FAL frames and excluding poisoned single-class buckets
                       (or routing quarantined images to needs_teacher_pseudolabel/).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path

from audit_dataset import IMAGE_EXTS, classify_source_bucket

LEGACY_TO_SPEC = {
    0: 1,  # insan -> Human
    1: 0,  # tasit -> Vehicle
    2: 3,  # uai -> FAL
    3: 2,  # uap -> FCP
}


def clean_and_remap_label(src_txt: Path) -> tuple[list[str], bool]:
    """Remap legacy class IDs to Spec order, clamp minor edge overflows, and deduplicate."""
    if not src_txt.is_file():
        return [], False
    lines = src_txt.read_text(encoding="utf-8", errors="ignore").splitlines()
    out_lines: list[str] = []
    seen: set[tuple[int, float, float, float, float]] = set()
    has_fcp_or_fal = False

    for raw in lines:
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        try:
            old_cls = int(float(parts[0]))
            xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            continue

        if old_cls not in LEGACY_TO_SPEC or bw <= 0.0 or bh <= 0.0:
            continue

        new_cls = LEGACY_TO_SPEC[old_cls]
        if new_cls in (2, 3):
            has_fcp_or_fal = True

        # Convert to corners, clamp tiny numerical drift to [0, 1], convert back
        x1 = max(0.0, min(1.0, xc - bw * 0.5))
        y1 = max(0.0, min(1.0, yc - bh * 0.5))
        x2 = max(0.0, min(1.0, xc + bw * 0.5))
        y2 = max(0.0, min(1.0, yc + bh * 0.5))
        nbw = x2 - x1
        nbh = y2 - y1
        if nbw <= 1e-5 or nbh <= 1e-5:
            continue
        nxc = (x1 + x2) * 0.5
        nyc = (y1 + y2) * 0.5

        dedup_key = (new_cls, round(nxc, 5), round(nyc, 5), round(nbw, 5), round(nbh, 5))
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        out_lines.append(f"{new_cls} {nxc:.6f} {nyc:.6f} {nbw:.6f} {nbh:.6f}")

    return out_lines, has_fcp_or_fal


def link_or_copy(src: Path, dst: Path, use_hardlink: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if use_hardlink:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def process_split(
    src_root: Path,
    dst_root: Path,
    split: str,
    target_count: int | None,
    quarantine_buckets: set[str],
    use_hardlink: bool,
    seed: int,
) -> dict[str, int]:
    img_dir = src_root / split / "images"
    lbl_dir = src_root / split / "labels"
    entries = [
        e for e in os.scandir(img_dir)
        if e.is_file() and Path(e.name).suffix.lower() in IMAGE_EXTS
    ]

    rare_items = []
    clean_items = []
    quarantined_paths: list[str] = []

    for entry in entries:
        img_path = Path(entry.path)
        stem = img_path.stem
        bucket = classify_source_bucket(stem)
        lbl_path = lbl_dir / f"{stem}.txt"
        remapped_lines, has_pad = clean_and_remap_label(lbl_path)

        if bucket in quarantine_buckets and not has_pad:
            quarantined_paths.append(str(img_path))
            continue

        item = (img_path, remapped_lines)
        if has_pad:
            rare_items.append(item)
        else:
            clean_items.append(item)

    rng = random.Random(seed)
    rng.shuffle(clean_items)

    if target_count is not None and len(rare_items) + len(clean_items) > target_count:
        keep_clean = max(0, target_count - len(rare_items))
        selected = rare_items + clean_items[:keep_clean]
    else:
        selected = rare_items + clean_items

    out_img_dir = dst_root / split / "images"
    out_lbl_dir = dst_root / split / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    for img_path, remapped_lines in selected:
        link_or_copy(img_path, out_img_dir / img_path.name, use_hardlink=use_hardlink)
        (out_lbl_dir / f"{img_path.stem}.txt").write_text(
            "\n".join(remapped_lines) + ("\n" if remapped_lines else ""),
            encoding="utf-8",
        )

    if quarantined_paths:
        q_dir = dst_root / "needs_teacher_pseudolabel"
        q_dir.mkdir(parents=True, exist_ok=True)
        (q_dir / f"{split}_quarantined.txt").write_text(
            "\n".join(quarantined_paths) + "\n", encoding="utf-8"
        )

    return {
        "written_images": len(selected),
        "rare_pad_images_retained": len(rare_items),
        "quarantined_images": len(quarantined_paths),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean spec-remapped dataset from F:\\teknofest_dataset.")
    parser.add_argument("--src", type=Path, default=Path(r"F:\teknofest_dataset"))
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--mode", choices=["full_remapped", "laptop_12k_subset"], default="laptop_12k_subset")
    parser.add_argument(
        "--quarantine-buckets",
        nargs="*",
        default=["bucket_*_people"],
        help="Source buckets flagged as single-class poisoned to quarantine for teacher relabeling.",
    )
    parser.add_argument("--hardlink", action="store_true", help="Use hardlinks instead of copying images (same NTFS volume).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    q_set = set(args.quarantine_buckets)
    targets = (
        {"train": 12000, "val": 2500, "test": 2500}
        if args.mode == "laptop_12k_subset"
        else {"train": None, "val": None, "test": None}
    )

    stats = {}
    for sp, tgt in targets.items():
        stats[sp] = process_split(
            src_root=args.src,
            dst_root=args.dst,
            split=sp,
            target_count=tgt,
            quarantine_buckets=q_set,
            use_hardlink=args.hardlink,
            seed=args.seed,
        )

    yaml_text = (
        f"path: {args.dst.as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n\n"
        "nc: 4\n"
        "names:\n"
        "  0: vehicle\n"
        "  1: human\n"
        "  2: fcp\n"
        "  3: fal\n"
    )
    (args.dst / "data_spec.yaml").write_text(yaml_text, encoding="utf-8")
    (args.dst / "prep_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Done ({args.mode}): {json.dumps(stats, indent=2)}")


if __name__ == "__main__":
    main()
