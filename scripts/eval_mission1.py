"""
Official Spec §9.1 Mission 1 Evaluator (Ranked + Unscored Server-Wire mAP@0.5 & Calibration).

Evaluates any `.pt` checkpoint on a YOLO dataset split (default: `val`), supporting:
  - Custom BiFPN_Add / CoordAttn and native YOLO11-P2 / RT-DETR-l checkpoints
  - Resolution-adaptive `Mission1Detector` inference (native `2x1088 + full` vs `SINGLE_RECT_1920`)
  - Dual evaluation: Ranked `mAP@0.5` AND Unscored Server-Wire `mAP@0.5` (Spec Fig. 17 simulation)
  - Optional `--calibrate-thresholds` sweep optimizing per-class confidence floors on Unscored Server AP
  - Optional `--legacy-class-map` for evaluating old `train-13` weights against Spec order
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aviation_ai.evaluation import evaluate_mission1
from aviation_ai.mission1 import Mission1Detector

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAME_BY_ID = {0: "Vehicle", 1: "Human", 2: "FCP", 3: "FAL"}


def resolve_split_dirs(data_yaml: Path, split: str) -> tuple[Path, Path]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()

    split_rel = Path(cfg[split])
    img_dir = split_rel if split_rel.is_absolute() else (root / split_rel)

    parts = list(img_dir.parts)
    lbl_parts = ["labels" if p == "images" else p for p in parts]
    lbl_dir = Path(*lbl_parts)
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Split image directory not found: {img_dir}")
    if not lbl_dir.is_dir():
        raise FileNotFoundError(f"Split label directory not found: {lbl_dir}")
    return img_dir, lbl_dir


def load_yolo_gt_boxes(lbl_path: Path, width: int, height: int) -> list[dict[str, Any]]:
    if not lbl_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for raw in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = (xc - bw * 0.5) * width
        y1 = (yc - bh * 0.5) * height
        x2 = (xc + bw * 0.5) * width
        y2 = (yc + bh * 0.5) * height
        out.append(
            {
                "cls": cls_id,
                "box": [x1, y1, x2, y2],
                "motion_status": "-1",
                "landing_status": "-1",
            }
        )
    return out


def calibrate_unscored_thresholds(
    raw_preds_by_frame: dict[str, list[dict[str, Any]]],
    gts_by_frame: dict[str, list[dict[str, Any]]],
    grid: tuple[float, ...] = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65),
) -> tuple[dict[int, float], dict[str, Any]]:
    """Sweep per-class confidence thresholds maximizing Unscored Server-Wire AP@0.5."""
    best_thrs: dict[int, float] = {}
    filtered_preds: dict[str, list[dict[str, Any]]] = {fid: [] for fid in raw_preds_by_frame}

    for cls_id, cname in CLASS_NAME_BY_ID.items():
        best_thr = 0.25
        best_ap = -1.0
        for thr in grid:
            sub_preds = {
                fid: [d for d in dets if int(d["cls"]) == cls_id and float(d.get("score", 1.0)) >= thr]
                for fid, dets in raw_preds_by_frame.items()
            }
            res = evaluate_mission1(sub_preds, gts_by_frame, classes=(cls_id,), use_confidence=False)
            ap = float(res["per_class"][cname]["ap"])
            if ap > best_ap:
                best_ap = ap
                best_thr = float(thr)
        best_thrs[cls_id] = best_thr
        for fid, dets in raw_preds_by_frame.items():
            filtered_preds[fid].extend(
                d for d in dets if int(d["cls"]) == cls_id and float(d.get("score", 1.0)) >= best_thr
            )

    calibrated_metrics = evaluate_mission1(filtered_preds, gts_by_frame, use_confidence=False)
    return best_thrs, calibrated_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Mission 1 checkpoint using Spec §9.1 scorer.")
    parser.add_argument("--weights", type=Path, required=True, help="Primary .pt checkpoint path.")
    parser.add_argument("--secondary-weights", type=Path, default=None, help="Optional second model for WBF ensemble.")
    parser.add_argument("--data", type=Path, default=ROOT / "configs" / "data_teknofest_spec.yaml")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=1088)
    parser.add_argument("--slice-1080p", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--conf-floor", type=float, default=0.15)
    parser.add_argument("--enable-tta", action="store_true")
    parser.add_argument("--legacy-class-map", action="store_true", help="Remap legacy 0..3 outputs to Spec 0..3.")
    parser.add_argument("--calibrate-thresholds", action="store_true", help="Sweep per-class conf floors for Unscored Server-Wire mAP@0.5.")
    parser.add_argument("--max-images", type=int, default=0, help="Limit image count (0 = all).")
    parser.add_argument("--out-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    img_dir, lbl_dir = resolve_split_dirs(args.data, args.split)
    img_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if args.max_images > 0:
        img_paths = img_paths[: args.max_images]

    # When calibrating thresholds, keep all detections down to conf_floor before WBF threshold cutoff
    class_thrs = (
        {0: args.conf_floor, 1: args.conf_floor, 2: args.conf_floor, 3: args.conf_floor}
        if args.calibrate_thresholds
        else None
    )

    detector = Mission1Detector(
        weights=args.weights,
        secondary_weights=args.secondary_weights,
        device=args.device,
        single_imgsz=args.imgsz,
        slice_1080p=args.slice_1080p,
        slice_imgsz=args.imgsz,
        full_imgsz=args.imgsz,
        conf_floor=args.conf_floor,
        enable_tta=args.enable_tta,
        legacy_class_map=args.legacy_class_map,
        class_conf_thresholds=class_thrs,
    )

    preds_by_frame: dict[str, list[dict[str, Any]]] = {}
    gts_by_frame: dict[str, list[dict[str, Any]]] = {}
    latencies_ms: list[float] = []

    print(f"Evaluating {len(img_paths)} images from {img_dir} ...", flush=True)
    for idx, img_path in enumerate(img_paths, start=1):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        fid = img_path.stem
        gts_by_frame[fid] = load_yolo_gt_boxes(lbl_dir / f"{fid}.txt", width=w, height=h)

        t0 = time.perf_counter()
        dets = detector(frame)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        for d in dets:
            d["motion_status"] = "-1"
            d["landing_status"] = "-1"
        preds_by_frame[fid] = dets

        if idx % 500 == 0:
            print(f"  [{idx}/{len(img_paths)}] avg latency: {sum(latencies_ms)/len(latencies_ms):.1f} ms/frame", flush=True)

    ranked_metrics = evaluate_mission1(preds_by_frame, gts_by_frame, use_confidence=True)
    unscored_metrics = evaluate_mission1(preds_by_frame, gts_by_frame, use_confidence=False)
    avg_ms = sum(latencies_ms) / max(1, len(latencies_ms))

    calibration_info: dict[str, Any] | None = None
    if args.calibrate_thresholds:
        best_thrs, cal_metrics = calibrate_unscored_thresholds(preds_by_frame, gts_by_frame)
        calibration_info = {
            "optimal_class_conf_thresholds": {str(k): v for k, v in best_thrs.items()},
            "calibrated_unscored_metrics": cal_metrics,
        }
        print(f"\n[Threshold Calibration] Optimal thresholds: {best_thrs}", flush=True)
        print(f"  Calibrated Unscored Server-Wire mAP@0.5: {cal_metrics['mAP50']:.4f}", flush=True)

        cal_path = (
            args.out_json.with_name("calibrated_thresholds.json")
            if args.out_json is not None
            else args.weights.parent / "calibrated_thresholds.json"
        )
        cal_path.parent.mkdir(parents=True, exist_ok=True)
        cal_path.write_text(json.dumps(calibration_info, indent=2), encoding="utf-8")
        print(f"  Saved calibrated thresholds -> {cal_path}", flush=True)

    report = {
        "weights": str(args.weights),
        "secondary_weights": str(args.secondary_weights) if args.secondary_weights else None,
        "split": args.split,
        "num_images": len(preds_by_frame),
        "avg_ms_per_frame": round(avg_ms, 2),
        "metrics": ranked_metrics,
        "unscored_server_wire_metrics": unscored_metrics,
        "calibration": calibration_info,
    }

    print("\n| Mode | Split | Latency | mAP@0.5 | Vehicle AP | Human AP | FCP AP | FAL AP |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for label, m in [("Ranked (Offline)", ranked_metrics), ("Unscored (Server JSON)", unscored_metrics)]:
        pc = m["per_class"]
        print(
            f"| `{label}` | {args.split} ({len(preds_by_frame)}) | {avg_ms:.1f} ms | "
            f"**{m['mAP50']:.4f}** | "
            f"{pc['Vehicle']['ap']:.4f} | {pc['Human']['ap']:.4f} | "
            f"{pc['FCP']['ap']:.4f} | {pc['FAL']['ap']:.4f} |"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved detailed JSON report -> {args.out_json}")


if __name__ == "__main__":
    main()
