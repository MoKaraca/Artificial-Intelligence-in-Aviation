"""
TEKNOFEST 2026 Mission 1 Dataset Normalizer, 1088 Slicer & Multi-Domain Ingestion
==================================================================================
Normalizes heterogeneous aerial resolutions (4K 3840x2160, 2K, 1080p) to exact 1920x1080,
deduplicates GT boxes (IoU > 0.95), generates 2x overlapping 1080x1080 square slices
(for imgsz=1088 YOLO11l-P2 training), and optionally merges:
  - `datasets/human_without_augmentation` via Stage-1 teacher pseudo-labeling (preventing
    missing-vehicle false-negative BCE poisoning)
  - External aerial thermal (e.g., HIT-UAV) and maritime watercraft YOLO datasets via
    `--external-yolo-dirs path:0=1,1=0` class remap specs.

Outputs inside `--out-dir`:
  - `data_1080p_full.yaml`   (train/val/test at 1920x1080 for RT-DETR-l & full-frame eval)
  - `data_1088_sliced.yaml`  (train/val 1080x1080 slices for YOLO11l-P2 @ imgsz=1088)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aviation_ai.evaluation.scorer import compute_iou_matrix

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPEC_NAMES = {0: "vehicle", 1: "human", 2: "fcp", 3: "fal"}


def resolve_split_dirs(data_yaml: Path, split: str) -> tuple[Path, Path]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    split_rel = Path(cfg[split])
    img_dir = split_rel if split_rel.is_absolute() else (root / split_rel)
    lbl_parts = ["labels" if p == "images" else p for p in img_dir.parts]
    lbl_dir = Path(*lbl_parts)
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Split image directory not found: {img_dir}")
    if not lbl_dir.is_dir():
        raise FileNotFoundError(f"Split label directory not found: {lbl_dir}")
    return img_dir, lbl_dir


def parse_yolo_labels_px(
    lbl_path: Path,
    img_w: int,
    img_h: int,
    class_remap: dict[int, int] | None = None,
) -> list[tuple[int, float, float, float, float]]:
    """Read YOLO txt labels as deduplicated pixel `[cls, x1, y1, x2, y2]` boxes."""
    if not lbl_path.is_file():
        return []
    boxes_by_cls: dict[int, list[list[float]]] = {}
    for raw in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        raw_cls = int(float(parts[0]))
        if class_remap is not None:
            if raw_cls not in class_remap:
                continue
            cls_id = class_remap[raw_cls]
        else:
            cls_id = raw_cls
        if cls_id not in SPEC_NAMES:
            continue
        xc, yc, bw, bh = map(float, parts[1:5])
        if bw <= 0.0 or bh <= 0.0:
            continue
        x1 = max(0.0, (xc - 0.5 * bw) * img_w)
        y1 = max(0.0, (yc - 0.5 * bh) * img_h)
        x2 = min(float(img_w), (xc + 0.5 * bw) * img_w)
        y2 = min(float(img_h), (yc + 0.5 * bh) * img_h)
        if x2 - x1 < 2.0 or y2 - y1 < 2.0:
            continue
        boxes_by_cls.setdefault(cls_id, []).append([x1, y1, x2, y2])

    deduped: list[tuple[int, float, float, float, float]] = []
    for cls_id, cls_boxes in sorted(boxes_by_cls.items()):
        kept: list[list[float]] = []
        for cand in cls_boxes:
            if kept:
                ious = compute_iou_matrix(np.asarray([cand]), np.asarray(kept))[0]
                if float(np.max(ious)) > 0.95:
                    continue
            kept.append(cand)
            deduped.append((cls_id, cand[0], cand[1], cand[2], cand[3]))
    return deduped


def format_yolo_lines(
    boxes_px: Sequence[tuple[int, float, float, float, float]],
    img_w: int,
    img_h: int,
) -> str:
    lines: list[str] = []
    inv_w = 1.0 / max(1.0, float(img_w))
    inv_h = 1.0 / max(1.0, float(img_h))
    for cls_id, x1, y1, x2, y2 in boxes_px:
        xc = ((x1 + x2) * 0.5) * inv_w
        yc = ((y1 + y2) * 0.5) * inv_h
        bw = (x2 - x1) * inv_w
        bh = (y2 - y1) * inv_h
        if bw <= 0.0 or bh <= 0.0:
            continue
        lines.append(f"{int(cls_id)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return ("\n".join(lines) + "\n") if lines else ""


def compute_slice_rects(
    width: int,
    height: int,
    slice_size: int = 1080,
    overlap: int = 240,
) -> list[tuple[int, int, int, int]]:
    """Compute sliding (x1, y1, x2, y2) square slices covering full image."""
    sw = min(slice_size, width)
    sh = min(slice_size, height)
    step_x = max(1, sw - overlap)
    step_y = max(1, sh - overlap)

    xs = [0] if width <= sw else list(range(0, width - sw, step_x))
    if width > sw and (not xs or xs[-1] != width - sw):
        xs.append(width - sw)

    ys = [0] if height <= sh else list(range(0, height - sh, step_y))
    if height > sh and (not ys or ys[-1] != height - sh):
        ys.append(height - sh)

    return [(x, y, x + sw, y + sh) for y in ys for x in xs]


def clip_boxes_to_slice(
    boxes_px: Sequence[tuple[int, float, float, float, float]],
    slice_rect: tuple[int, int, int, int],
    min_side_px: float = 4.0,
    min_vis_ratio: float = 0.25,
    min_vis_area: float = 64.0,
) -> list[tuple[int, float, float, float, float]]:
    """Clip full-frame boxes to slice bounds, keeping Spec Fig. 4 partial objects without slivers."""
    sx1, sy1, sx2, sy2 = slice_rect
    clipped: list[tuple[int, float, float, float, float]] = []
    for cls_id, x1, y1, x2, y2 in boxes_px:
        orig_area = max(1e-6, (x2 - x1) * (y2 - y1))
        cx1 = max(float(sx1), x1)
        cy1 = max(float(sy1), y1)
        cx2 = min(float(sx2), x2)
        cy2 = min(float(sy2), y2)
        cw = cx2 - cx1
        ch = cy2 - cy1
        if cw < min_side_px or ch < min_side_px:
            continue
        c_area = cw * ch
        if (c_area / orig_area) < min_vis_ratio and c_area < min_vis_area:
            continue
        clipped.append((cls_id, cx1 - sx1, cy1 - sy1, cx2 - sx1, cy2 - sy1))
    return clipped


def normalize_image_to_target(img_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if w == target_w and h == target_h:
        return img_bgr
    interp = cv2.INTER_AREA if (w > target_w or h > target_h) else cv2.INTER_LINEAR
    return cv2.resize(img_bgr, (target_w, target_h), interpolation=interp)


def _process_one_image(
    img_path: Path,
    lbl_path: Path,
    full_img_out: Path,
    full_lbl_out: Path,
    sliced_img_out: Path | None,
    sliced_lbl_out: Path | None,
    target_w: int,
    target_h: int,
    slice_size: int,
    overlap: int,
    jpeg_quality: int,
    prefix: str = "",
    class_remap: dict[int, int] | None = None,
    extra_boxes_norm: Sequence[tuple[int, float, float, float, float]] | None = None,
) -> dict[str, int]:
    img = cv2.imread(str(img_path))
    if img is None:
        return {"skipped": 1, "full": 0, "slices": 0, "boxes": 0}

    norm_img = normalize_image_to_target(img, target_w, target_h)
    boxes = parse_yolo_labels_px(lbl_path, target_w, target_h, class_remap=class_remap)
    if extra_boxes_norm:
        for cls_id, xc, yc, bw, bh in extra_boxes_norm:
            x1 = max(0.0, (xc - 0.5 * bw) * target_w)
            y1 = max(0.0, (yc - 0.5 * bh) * target_h)
            x2 = min(float(target_w), (xc + 0.5 * bw) * target_w)
            y2 = min(float(target_h), (yc + 0.5 * bh) * target_h)
            if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
                boxes.append((cls_id, x1, y1, x2, y2))

    stem = f"{prefix}{img_path.stem}"
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]

    cv2.imwrite(str(full_img_out / f"{stem}.jpg"), norm_img, encode_params)
    (full_lbl_out / f"{stem}.txt").write_text(
        format_yolo_lines(boxes, target_w, target_h), encoding="utf-8"
    )

    n_slices = 0
    if sliced_img_out is not None and sliced_lbl_out is not None:
        rects = compute_slice_rects(target_w, target_h, slice_size=slice_size, overlap=overlap)
        for s_idx, rect in enumerate(rects):
            sx1, sy1, sx2, sy2 = rect
            crop = norm_img[sy1:sy2, sx1:sx2]
            s_boxes = clip_boxes_to_slice(boxes, rect)
            s_name = f"{stem}__s{s_idx}"
            cv2.imwrite(str(sliced_img_out / f"{s_name}.jpg"), crop, encode_params)
            (sliced_lbl_out / f"{s_name}.txt").write_text(
                format_yolo_lines(s_boxes, sx2 - sx1, sy2 - sy1), encoding="utf-8"
            )
            n_slices += 1

    return {"skipped": 0, "full": 1, "slices": n_slices, "boxes": len(boxes)}


def parse_remap_spec(spec: str) -> dict[int, int]:
    """Parse `'0=1,1=0'` into `{0: 1, 1: 0}`."""
    mapping: dict[int, int] = {}
    for pair in spec.split(","):
        pair = pair.strip()
        if not pair:
            continue
        src_s, dst_s = pair.split("=")
        mapping[int(src_s.strip())] = int(dst_s.strip())
    return mapping


def run_teacher_on_human_only(
    human_dir: Path,
    teacher_weights: Path,
    teacher_conf: float,
    device: str,
    max_images: int = 0,
) -> dict[Path, list[tuple[int, float, float, float, float]]]:
    """
    Generate non-overlapping `0: vehicle`, `2: fcp`, `3: fal` pseudo-labels on `human_without_augmentation`
    so merging it into `train` never injects missing-vehicle false negatives into BCE loss.
    """
    from ultralytics import YOLO

    img_dir = human_dir / "images"
    lbl_dir = human_dir / "labels"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Human-only images directory not found: {img_dir}")

    img_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if max_images > 0:
        img_paths = img_paths[:max_images]

    teacher = YOLO(str(teacher_weights))
    pseudo_by_img: dict[Path, list[tuple[int, float, float, float, float]]] = {}

    print(f"[Teacher Pseudo-Label] Running {teacher_weights.name} on {len(img_paths)} human-only frames...", flush=True)
    for img_path in img_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_humans = parse_yolo_labels_px(lbl_dir / f"{img_path.stem}.txt", w, h, class_remap={0: 1})
        human_boxes = np.asarray([[b[1], b[2], b[3], b[4]] for b in gt_humans], dtype=np.float64)

        res = teacher.predict(source=img, imgsz=1088, conf=teacher_conf, device=device, verbose=False)
        extras_norm: list[tuple[int, float, float, float, float]] = []
        if res and getattr(res[0], "boxes", None) is not None and len(res[0].boxes) > 0:
            xyxy = res[0].boxes.xyxy.detach().cpu().numpy()
            clss = res[0].boxes.cls.detach().cpu().numpy()
            for box, cid_f in zip(xyxy, clss):
                cid = int(cid_f)
                if cid not in (0, 2, 3):
                    continue
                if len(human_boxes) > 0:
                    ious = compute_iou_matrix(np.asarray([box], dtype=np.float64), human_boxes)[0]
                    if float(np.max(ious)) >= 0.45:
                        continue
                xc = float((box[0] + box[2]) * 0.5 / w)
                yc = float((box[1] + box[3]) * 0.5 / h)
                bw = float((box[2] - box[0]) / w)
                bh = float((box[3] - box[1]) / h)
                extras_norm.append((cid, xc, yc, bw, bh))
        pseudo_by_img[img_path] = extras_norm
    return pseudo_by_img


def prepare_dataset(
    source_yaml: Path,
    out_dir: Path,
    target_w: int = 1920,
    target_h: int = 1080,
    slice_size: int = 1080,
    overlap: int = 240,
    jpeg_quality: int = 92,
    workers: int = 4,
    max_images_per_split: int = 0,
    human_only_dir: Path | None = None,
    teacher_weights: Path | None = None,
    teacher_conf: float = 0.55,
    device: str = "0",
    external_yolo_dirs: Sequence[str] = (),
) -> dict[str, object]:
    out_dir = out_dir.resolve()
    full_root = out_dir / "full"
    sliced_root = out_dir / "sliced"

    stats: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        img_dir, lbl_dir = resolve_split_dirs(source_yaml, split)
        img_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if max_images_per_split > 0:
            img_paths = img_paths[:max_images_per_split]

        full_img_out = full_root / "images" / split
        full_lbl_out = full_root / "labels" / split
        full_img_out.mkdir(parents=True, exist_ok=True)
        full_lbl_out.mkdir(parents=True, exist_ok=True)

        do_slice = split in ("train", "val")
        sliced_img_out = (sliced_root / "images" / split) if do_slice else None
        sliced_lbl_out = (sliced_root / "labels" / split) if do_slice else None
        if sliced_img_out is not None and sliced_lbl_out is not None:
            sliced_img_out.mkdir(parents=True, exist_ok=True)
            sliced_lbl_out.mkdir(parents=True, exist_ok=True)

        split_tot = {"skipped": 0, "full": 0, "slices": 0, "boxes": 0}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futures = [
                ex.submit(
                    _process_one_image,
                    p,
                    lbl_dir / f"{p.stem}.txt",
                    full_img_out,
                    full_lbl_out,
                    sliced_img_out,
                    sliced_lbl_out,
                    target_w,
                    target_h,
                    slice_size,
                    overlap,
                    jpeg_quality,
                )
                for p in img_paths
            ]
            for fut in concurrent.futures.as_completed(futures):
                r = fut.result()
                for k, v in r.items():
                    split_tot[k] += v
        stats[split] = split_tot
        print(f"[{split}] full={split_tot['full']} | slices={split_tot['slices']} | boxes={split_tot['boxes']}", flush=True)

    # Optional: Merge human_without_augmentation ONLY when teacher pseudo-labels are available
    if human_only_dir is not None:
        if teacher_weights is None:
            print(
                "[Notice] --human-only-dir passed without --teacher-weights; skipping merge to prevent "
                "missing-vehicle false-negative BCE poisoning. Run Stage-1 training first, then pass "
                "--teacher-weights <stage1_best.pt> to merge pseudo-labeled vehicles cleanly.",
                flush=True,
            )
        else:
            pseudo_map = run_teacher_on_human_only(
                human_only_dir, teacher_weights, teacher_conf, device, max_images=max_images_per_split
            )
            h_lbl_dir = human_only_dir / "labels"
            full_img_tr = full_root / "images" / "train"
            full_lbl_tr = full_root / "labels" / "train"
            sl_img_tr = sliced_root / "images" / "train"
            sl_lbl_tr = sliced_root / "labels" / "train"
            merged_cnt = 0
            for img_path, extra_boxes in pseudo_map.items():
                r = _process_one_image(
                    img_path,
                    h_lbl_dir / f"{img_path.stem}.txt",
                    full_img_tr,
                    full_lbl_tr,
                    sl_img_tr,
                    sl_lbl_tr,
                    target_w,
                    target_h,
                    slice_size,
                    overlap,
                    jpeg_quality,
                    prefix="human_pseudo__",
                    class_remap={0: 1},
                    extra_boxes_norm=extra_boxes,
                )
                merged_cnt += r["full"]
            stats["human_only_merged"] = {"full": merged_cnt}

    # Optional: Ingest external multi-domain YOLO folders (e.g. HIT-UAV thermal, SeaDronesSee/DOTA ships)
    ext_total = 0
    for ext_idx, ext_arg in enumerate(external_yolo_dirs):
        if ":" in ext_arg and not (len(ext_arg) > 2 and ext_arg[1] == ":" and ext_arg.count(":") == 1):
            # Support Windows drive letter paths like C:\path:0=1,1=0
            ext_path_str, remap_str = ext_arg.rsplit(":", 1)
            remap = parse_remap_spec(remap_str)
        else:
            ext_path_str = ext_arg
            remap = None
        ext_root = Path(ext_path_str)
        ext_img_dir = (ext_root / "images") if (ext_root / "images").is_dir() else ext_root
        ext_lbl_dir = (ext_root / "labels") if (ext_root / "labels").is_dir() else ext_root
        ext_imgs = sorted(p for p in ext_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if max_images_per_split > 0:
            ext_imgs = ext_imgs[:max_images_per_split]

        for p in ext_imgs:
            r = _process_one_image(
                p,
                ext_lbl_dir / f"{p.stem}.txt",
                full_root / "images" / "train",
                full_root / "labels" / "train",
                sliced_root / "images" / "train",
                sliced_root / "labels" / "train",
                target_w,
                target_h,
                slice_size,
                overlap,
                jpeg_quality,
                prefix=f"ext{ext_idx}__",
                class_remap=remap,
            )
            ext_total += r["full"]
    if external_yolo_dirs:
        stats["external_merged"] = {"full": ext_total}

    full_yaml = out_dir / "data_1080p_full.yaml"
    full_cfg = {
        "path": full_root.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 4,
        "names": SPEC_NAMES,
    }
    full_yaml.write_text(yaml.safe_dump(full_cfg, sort_keys=False), encoding="utf-8")

    sliced_yaml = out_dir / "data_1088_sliced.yaml"
    sliced_cfg = {
        "path": sliced_root.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": (full_root / "images" / "test").as_posix(),
        "nc": 4,
        "names": SPEC_NAMES,
    }
    sliced_yaml.write_text(yaml.safe_dump(sliced_cfg, sort_keys=False), encoding="utf-8")

    summary = {
        "out_dir": str(out_dir),
        "full_yaml": str(full_yaml),
        "sliced_yaml": str(sliced_yaml),
        "target_resolution": [target_w, target_h],
        "slice_size": slice_size,
        "overlap": overlap,
        "stats": stats,
    }
    (out_dir / "prepare_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Done] Wrote:\n  - {full_yaml}\n  - {sliced_yaml}", flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize dataset to 1920x1080, generate 1080x1080 slices for 1088 training, and ingest thermal/maritime sets."
    )
    parser.add_argument("--source-yaml", type=Path, default=ROOT / "configs" / "data_teknofest_spec.yaml")
    parser.add_argument("--out-dir", type=Path, default=ROOT.parent / "datasets" / "mission1_1080p_prepared")
    parser.add_argument("--target-width", type=int, default=1920)
    parser.add_argument("--target-height", type=int, default=1080)
    parser.add_argument("--slice-size", type=int, default=1080)
    parser.add_argument("--overlap", type=int, default=240)
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-images-per-split", type=int, default=0)
    parser.add_argument(
        "--human-only-dir",
        type=Path,
        default=None,
        help="Optional path to human_without_augmentation/train (requires --teacher-weights to avoid BCE poisoning).",
    )
    parser.add_argument("--teacher-weights", type=Path, default=None, help="Stage-1 .pt checkpoint for pseudo-labeling vehicles/pads.")
    parser.add_argument("--teacher-conf", type=float, default=0.55)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument(
        "--external-yolo-dirs",
        action="append",
        default=[],
        help="Repeatable `dir:src_cls=dst_cls,...` (e.g. HIT-UAV thermal or maritime boats) to merge into train.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_dataset(
        source_yaml=args.source_yaml,
        out_dir=args.out_dir,
        target_w=args.target_width,
        target_h=args.target_height,
        slice_size=args.slice_size,
        overlap=args.overlap,
        jpeg_quality=args.jpeg_quality,
        workers=args.workers,
        max_images_per_split=args.max_images_per_split,
        human_only_dir=args.human_only_dir,
        teacher_weights=args.teacher_weights,
        teacher_conf=args.teacher_conf,
        device=args.device,
        external_yolo_dirs=args.external_yolo_dirs,
    )


if __name__ == "__main__":
    main()
