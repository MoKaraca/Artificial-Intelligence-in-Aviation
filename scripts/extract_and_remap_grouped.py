"""
Non-destructive extractor and TEKNOFEST Spec class-ID remapper for
`datasets/yolo_dataset_clean_grouped.zip`.

Extracts `images/{train,val,test}` and `labels/{train,val,test}` (skipping `quarantine/`)
to a fast local drive outside OneDrive (e.g. `F:\\teknofest_clean_grouped_spec`),
remaps legacy classes:
    0 (insan) -> 1 (human)
    1 (tasit) -> 0 (vehicle)
    2 (uai)   -> 3 (fal)
    3 (uap)   -> 2 (fcp)
clamps coordinates to [0.0, 1.0], removes duplicate label rows, writes `data_spec.yaml`,
and prints a full post-extraction verification report.
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
import time
import zipfile
from pathlib import Path

LEGACY_TO_SPEC = {
    0: 1,  # insan -> human
    1: 0,  # tasit -> vehicle
    2: 3,  # uai -> fal
    3: 2,  # uap -> fcp
}

SPEC_NAMES = {
    0: "vehicle",
    1: "human",
    2: "fcp",
    3: "fal",
}

PROVENANCE_FILES = (
    "verification_report.json",
    "split_manifest.json",
    "group_assignments.csv",
)


def remap_and_dedup_label_text(raw_text: str) -> tuple[str, dict[int, int], int]:
    """Remap one YOLO label file text to Spec class order and deduplicate rows."""
    out_lines: list[str] = []
    seen: set[tuple[int, float, float, float, float]] = set()
    cls_counts: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
    dups_removed = 0

    for raw in raw_text.splitlines():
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
            dups_removed += 1
            continue
        seen.add(dedup_key)
        cls_counts[new_cls] += 1
        out_lines.append(f"{new_cls} {nxc:.6f} {nyc:.6f} {nbw:.6f} {nbh:.6f}")

    text_out = "\n".join(out_lines) + ("\n" if out_lines else "")
    return text_out, cls_counts, dups_removed


def extract_and_remap(zip_path: Path, dst_dir: Path, overwrite: bool = False) -> dict[str, object]:
    if not zip_path.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {zip_path}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("images", "labels"):
        for sp in ("train", "val", "test"):
            (dst_dir / sub / sp).mkdir(parents=True, exist_ok=True)

    stats: dict[str, dict[str, object]] = {
        sp: {
            "images": 0,
            "labels": 0,
            "duplicates_removed": 0,
            "class_boxes": {0: 0, 1: 0, 2: 0, 3: 0},
        }
        for sp in ("train", "val", "test")
    }

    t0 = time.perf_counter()
    processed = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        # Detect root folder prefix (e.g. "yolo_dataset_clean_grouped/")
        root_prefix = ""
        for info in infos:
            if info.filename.endswith("data.yaml") and "/" in info.filename:
                root_prefix = info.filename.rsplit("/", 1)[0] + "/"
                break

        # Copy provenance files
        for pfile in PROVENANCE_FILES:
            cand = f"{root_prefix}{pfile}"
            try:
                info = zf.getinfo(cand)
            except KeyError:
                continue
            out_meta = dst_dir / pfile
            if overwrite or not out_meta.exists():
                with zf.open(info, "r") as src, open(out_meta, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)

        for info in infos:
            rel = info.filename
            if root_prefix and rel.startswith(root_prefix):
                rel = rel[len(root_prefix):]

            # Skip quarantine and top-level metadata already handled
            if rel.startswith("quarantine/") or "/" not in rel:
                continue

            parts = rel.split("/")
            if len(parts) < 3:
                continue
            kind, split = parts[0], parts[1]
            if split not in stats or kind not in ("images", "labels"):
                continue

            filename = parts[-1]
            if not filename:
                continue

            out_path = dst_dir / kind / split / filename
            if kind == "images":
                stats[split]["images"] = int(stats[split]["images"]) + 1
                if overwrite or not out_path.exists():
                    with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
            elif kind == "labels" and filename.endswith(".txt"):
                stats[split]["labels"] = int(stats[split]["labels"]) + 1
                raw_text = zf.read(info).decode("utf-8", errors="ignore")
                remapped_text, cls_counts, dups = remap_and_dedup_label_text(raw_text)
                stats[split]["duplicates_removed"] = int(stats[split]["duplicates_removed"]) + dups
                cb = stats[split]["class_boxes"]
                assert isinstance(cb, dict)
                for k, v in cls_counts.items():
                    cb[k] += v
                if overwrite or not out_path.exists():
                    out_path.write_text(remapped_text, encoding="utf-8")

            processed += 1
            if processed % 5000 == 0:
                print(f"Processed {processed} archive entries in {time.perf_counter() - t0:.1f}s ...", flush=True)

    # Write spec YAML
    yaml_text = (
        "# TEKNOFEST Official Specification Dataset (Clean Grouped 70/20/10 Split)\n"
        f"# Extracted and remapped from: {zip_path.name}\n"
        f"path: {dst_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "nc: 4\n"
        "names:\n"
        "  0: vehicle\n"
        "  1: human\n"
        "  2: fcp\n"
        "  3: fal\n"
    )
    (dst_dir / "data_spec.yaml").write_text(yaml_text, encoding="utf-8")

    # Post-extraction disk verification
    disk_verify = {}
    for sp in ("train", "val", "test"):
        img_stems = {p.stem for p in (dst_dir / "images" / sp).iterdir() if p.is_file()}
        lbl_stems = {p.stem for p in (dst_dir / "labels" / sp).iterdir() if p.is_file() and p.suffix == ".txt"}
        disk_verify[sp] = {
            "disk_images": len(img_stems),
            "disk_labels": len(lbl_stems),
            "unmatched_images": len(img_stems - lbl_stems),
            "unmatched_labels": len(lbl_stems - img_stems),
        }

    summary = {
        "zip_path": str(zip_path),
        "dst_dir": str(dst_dir),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "splits": stats,
        "disk_verification": disk_verify,
    }
    (dst_dir / "remap_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and spec-remap yolo_dataset_clean_grouped.zip.")
    parser.add_argument(
        "--zip",
        type=Path,
        default=Path(r"datasets\yolo_dataset_clean_grouped.zip"),
        help="Path to clean grouped zip archive.",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path(r"F:\teknofest_clean_grouped_spec"),
        help="Destination folder outside OneDrive (e.g. F:\\teknofest_clean_grouped_spec).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite already extracted files.")
    args = parser.parse_args()

    summary = extract_and_remap(args.zip, args.dst, overwrite=args.overwrite)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
