"""Export Mission 1 models to TensorRT .engine and benchmark speed + accuracy parity."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import shutil
import statistics
import time
from typing import Any

import cv2
import numpy as np

from .anomaly_classifier import DetectionBox
from .detector import YoloDetector


def _compute_iou(a: DetectionBox, b: DetectionBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-6, (a.x2 - a.x1) * (a.y2 - a.y1))
    area_b = max(1e-6, (b.x2 - b.x1) * (b.y2 - b.y1))
    return inter / max(1e-6, area_a + area_b - inter)


def _export_engine(
    pt_path: Path,
    out_path: Path,
    imgsz: int,
    batch: int,
    half: bool,
    workspace: int,
    is_rtdetr: bool,
    force: bool,
) -> Path:
    if out_path.is_file() and not force:
        print(f"[export_trt] Reusing existing engine: {out_path}")
        return out_path

    if not pt_path.is_file():
        raise FileNotFoundError(f"Source checkpoint not found: {pt_path}")

    from ultralytics import RTDETR, YOLO

    print(
        f"[export_trt] Exporting {pt_path.name} -> {out_path.name} "
        f"(imgsz={imgsz}, batch={batch}, half={half}, workspace={workspace}GB)..."
    )
    t0 = time.perf_counter()
    model = RTDETR(str(pt_path)) if is_rtdetr else YOLO(str(pt_path), task="detect")
    exported = Path(
        model.export(
            format="engine",
            imgsz=imgsz,
            batch=batch,
            half=half,
            dynamic=False,
            device=0,
            workspace=workspace,
            simplify=True,
        )
    )
    if exported.resolve() != out_path.resolve():
        if out_path.exists():
            out_path.unlink()
        shutil.move(str(exported), str(out_path))

    # Clean intermediate .onnx produced alongside .pt to avoid stale reuse on different precision
    onnx_sidecar = pt_path.with_suffix(".onnx")
    if onnx_sidecar.is_file():
        onnx_sidecar.unlink()

    dt = time.perf_counter() - t0
    print(f"[export_trt] Built {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB) in {dt:.1f}s")
    return out_path


def _load_frames(video_path: Path, max_frames: int, width: int = 1920, height: int = 1080) -> list[np.ndarray]:
    if not video_path.is_file():
        raise FileNotFoundError(f"Benchmark video not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    frames: list[np.ndarray] = []
    try:
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")
    return frames


def _run_detector_pass(
    label: str,
    primary_path: Path,
    secondary_path: Path,
    frames: list[np.ndarray],
    imgsz: int,
    secondary_half: bool,
) -> tuple[dict[str, float], list[list[DetectionBox]]]:
    import torch

    det = YoloDetector(
        weights_path=str(primary_path),
        imgsz=imgsz,
        tracker="none",
        use_slicing=True,
        include_full_frame=True,
        half=True,
        detect_interval=1,
        max_tile_batch=2,
        secondary_weights=str(secondary_path),
        secondary_weight=1.0,
        secondary_half=secondary_half,
    )
    latencies_ms: list[float] = []
    outputs: list[list[DetectionBox]] = []
    for idx, frame in enumerate(frames):
        boxes = det.detect(frame, idx)
        latencies_ms.append(det.last_inference_ms)
        outputs.append(boxes)

    mean_ms = statistics.mean(latencies_ms)
    med_ms = statistics.median(latencies_ms)
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / max(1e-6, mean_ms)
    stats = {
        "mean_ms": mean_ms,
        "median_ms": med_ms,
        "p95_ms": p95_ms,
        "fps": fps,
    }
    print(
        f"[benchmark] {label:24s} | mean={mean_ms:6.1f}ms  med={med_ms:6.1f}ms  "
        f"p95={p95_ms:6.1f}ms  fps={fps:5.2f}  boxes={sum(len(x) for x in outputs)}"
    )
    del det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return stats, outputs


def _evaluate_parity(
    baseline: list[list[DetectionBox]],
    candidate: list[list[DetectionBox]],
    cls_filter: int | None = None,
    iou_thr: float = 0.50,
) -> dict[str, float]:
    total_base = 0
    total_cand = 0
    matched = 0
    ious: list[float] = []
    conf_deltas: list[float] = []

    for base_boxes, cand_boxes in zip(baseline, candidate):
        b_list = [b for b in base_boxes if cls_filter is None or b.cls_id == cls_filter]
        c_list = [c for c in cand_boxes if cls_filter is None or c.cls_id == cls_filter]
        total_base += len(b_list)
        total_cand += len(c_list)

        pairs: list[tuple[float, int, int]] = []
        for bi, b in enumerate(b_list):
            for ci, c in enumerate(c_list):
                if b.cls_id != c.cls_id:
                    continue
                iou = _compute_iou(b, c)
                if iou >= iou_thr:
                    pairs.append((iou, bi, ci))
        pairs.sort(key=lambda x: x[0], reverse=True)

        used_b: set[int] = set()
        used_c: set[int] = set()
        for iou, bi, ci in pairs:
            if bi in used_b or ci in used_c:
                continue
            used_b.add(bi)
            used_c.add(ci)
            matched += 1
            ious.append(iou)
            conf_deltas.append(c_list[ci].conf - b_list[bi].conf)

    recall = matched / max(1, total_base)
    precision = matched / max(1, total_cand)
    mean_iou = statistics.mean(ious) if ious else 0.0
    mean_conf_delta = statistics.mean(conf_deltas) if conf_deltas else 0.0
    return {
        "base_boxes": float(total_base),
        "cand_boxes": float(total_cand),
        "matched": float(matched),
        "recall": recall,
        "precision": precision,
        "mean_iou": mean_iou,
        "mean_conf_delta": mean_conf_delta,
    }


def _print_parity(label: str, parity: dict[str, float]) -> None:
    print(
        f"[parity]    {label:24s} | base={int(parity['base_boxes'])} cand={int(parity['cand_boxes'])} "
        f"matched={int(parity['matched'])} recall={parity['recall']:.4f} prec={parity['precision']:.4f} "
        f"mean_iou={parity['mean_iou']:.4f} conf_delta={parity['mean_conf_delta']:+.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TensorRT engines and verify parity + FPS")
    parser.add_argument("--primary", type=Path, default=Path("/models/01_yolo11l_p2_sliced_best_map50.pt"))
    parser.add_argument("--secondary", type=Path, default=Path("/models/02_rtdetr_l_1080p_best_map50.pt"))
    parser.add_argument("--imgsz", type=int, default=1088)
    parser.add_argument("--primary-batch", type=int, default=2)
    parser.add_argument("--workspace", type=int, default=4)
    parser.add_argument("--video", type=Path, default=Path("/videos/Kutuphane.MP4"))
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--test-rtdetr-fp16", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()

    primary_engine = args.primary.with_suffix(".engine")
    secondary_engine_fp32 = args.secondary.with_suffix(".engine")
    secondary_engine_fp16 = args.secondary.with_name(f"{args.secondary.stem}_fp16.engine")

    _export_engine(
        pt_path=args.primary,
        out_path=primary_engine,
        imgsz=args.imgsz,
        batch=args.primary_batch,
        half=True,
        workspace=args.workspace,
        is_rtdetr=False,
        force=args.force,
    )

    if args.test_rtdetr_fp16:
        _export_engine(
            pt_path=args.secondary,
            out_path=secondary_engine_fp16,
            imgsz=args.imgsz,
            batch=1,
            half=True,
            workspace=args.workspace,
            is_rtdetr=True,
            force=args.force,
        )

    _export_engine(
        pt_path=args.secondary,
        out_path=secondary_engine_fp32,
        imgsz=args.imgsz,
        batch=1,
        half=False,
        workspace=args.workspace,
        is_rtdetr=True,
        force=args.force,
    )

    if args.skip_benchmark:
        return

    frames = _load_frames(args.video, max_frames=args.frames)
    print(f"[benchmark] Loaded {len(frames)} frames (1920x1080) from {args.video}")

    pt_stats, pt_out = _run_detector_pass(
        "PyTorch (.pt FP16+FP32)",
        primary_path=args.primary,
        secondary_path=args.secondary,
        frames=frames,
        imgsz=args.imgsz,
        secondary_half=False,
    )
    trt_fp32_stats, trt_fp32_out = _run_detector_pass(
        "TRT (.engine FP16+FP32)",
        primary_path=primary_engine,
        secondary_path=secondary_engine_fp32,
        frames=frames,
        imgsz=args.imgsz,
        secondary_half=False,
    )
    p_all_fp32 = _evaluate_parity(pt_out, trt_fp32_out, cls_filter=None)
    p_hum_fp32 = _evaluate_parity(pt_out, trt_fp32_out, cls_filter=1)
    _print_parity("TRT FP32 (all classes)", p_all_fp32)
    _print_parity("TRT FP32 (human cls=1)", p_hum_fp32)
    speedup_fp32 = pt_stats["mean_ms"] / max(1e-6, trt_fp32_stats["mean_ms"])
    print(f"[summary]   TRT FP32 speedup: {speedup_fp32:.2f}x ({pt_stats['fps']:.2f} -> {trt_fp32_stats['fps']:.2f} FPS)")

    if args.test_rtdetr_fp16 and secondary_engine_fp16.is_file():
        trt_fp16_stats, trt_fp16_out = _run_detector_pass(
            "TRT (.engine FP16+FP16)",
            primary_path=primary_engine,
            secondary_path=secondary_engine_fp16,
            frames=frames,
            imgsz=args.imgsz,
            secondary_half=True,
        )
        p_all_fp16 = _evaluate_parity(pt_out, trt_fp16_out, cls_filter=None)
        p_hum_fp16 = _evaluate_parity(pt_out, trt_fp16_out, cls_filter=1)
        _print_parity("TRT FP16 (all classes)", p_all_fp16)
        _print_parity("TRT FP16 (human cls=1)", p_hum_fp16)
        speedup_fp16 = pt_stats["mean_ms"] / max(1e-6, trt_fp16_stats["mean_ms"])
        fp16_ok = (
            p_all_fp16["recall"] >= 0.97
            and p_all_fp16["precision"] >= 0.97
            and p_all_fp16["mean_iou"] >= 0.92
            and abs(p_all_fp16["mean_conf_delta"]) <= 0.02
        )
        rec_name = secondary_engine_fp16.name if fp16_ok else secondary_engine_fp32.name
        print(
            f"[summary]   TRT FP16 speedup: {speedup_fp16:.2f}x ({pt_stats['fps']:.2f} -> {trt_fp16_stats['fps']:.2f} FPS) | "
            f"parity_ok={fp16_ok} | recommended_secondary={rec_name}"
        )


if __name__ == "__main__":
    main()
