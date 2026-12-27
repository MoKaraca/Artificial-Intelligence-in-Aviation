"""SAHI-style adaptive overlapping slicing, Weighted Boxes Fusion (WBF), and deduplication."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import cv2
import numpy as np

SPEC_CLASS_NAMES: dict[int, str] = {
    0: "vehicle",
    1: "human",
    2: "fcp",
    3: "fal",
}

DEFAULT_CLASS_CONF_THRESHOLDS: dict[int, float] = {
    0: 0.30,  # vehicle
    1: 0.25,  # human
    2: 0.35,  # fcp
    3: 0.35,  # fal
}


def parse_class_conf_thresholds(raw: str | Mapping[int, float] | None) -> dict[int, float]:
    """Parse per-class thresholds from '0:0.30,1:0.25,2:0.35,3:0.35' or a mapping."""
    thresholds = dict(DEFAULT_CLASS_CONF_THRESHOLDS)
    if raw is None or raw == "":
        return thresholds
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            thresholds[int(k)] = float(v)
        return thresholds
    for token in str(raw).split(","):
        part = token.strip()
        if not part:
            continue
        sep = ":" if ":" in part else "="
        if sep not in part:
            continue
        k_str, v_str = part.split(sep, 1)
        thresholds[int(k_str.strip())] = float(v_str.strip())
    return thresholds


def parse_target_classes(raw: str | Sequence[int] | None) -> tuple[int, ...] | None:
    """Parse optional class filter ('all', '', or comma-separated IDs like '0,1,2,3')."""
    if raw is None:
        return None
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in ("", "all", "*"):
            return None
        ids = tuple(int(tok.strip()) for tok in norm.split(",") if tok.strip())
        return ids or None
    ids = tuple(int(x) for x in raw)
    return ids or None


def generate_slices_1080p(
    width: int,
    height: int,
    slice_size: int = 1080,
    min_overlap: int = 240,
) -> list[tuple[int, int, int, int]]:
    """Generate overlapping square tiles; 1920x1080 yields [(0, 0, 1080, 1080), (840, 0, 1920, 1080)]."""
    sw = min(int(slice_size), int(width))
    sh = min(int(slice_size), int(height))
    step_x = max(1, sw - int(min_overlap))
    step_y = max(1, sh - int(min_overlap))

    xs = [0] if width <= sw else list(range(0, width - sw, step_x))
    if width > sw and (not xs or xs[-1] != width - sw):
        xs.append(width - sw)

    ys = [0] if height <= sh else list(range(0, height - sh, step_y))
    if height > sh and (not ys or ys[-1] != height - sh):
        ys.append(height - sh)

    return [(x, y, x + sw, y + sh) for y in ys for x in xs]


def generate_tiles_4k_3x2(
    width: int,
    height: int,
    overlap: float = 0.20,
) -> list[tuple[int, int, int, int]]:
    """Generate a 3x2 (6-tile) overlapping grid with fractional overlap for 4K frames."""
    tile_w = min(int(width), int(round(width * (1.0 / 3.0 + overlap * 0.5))))
    tile_h = min(int(height), int(round(height * (0.5 + overlap * 0.5))))
    xs = [0, max(0, (width - tile_w) // 2), max(0, width - tile_w)]
    ys = [0, max(0, height - tile_h)]
    return [(x, y, x + tile_w, y + tile_h) for y in ys for x in xs]


def compute_adaptive_slices(
    width: int,
    height: int,
    slice_size: int = 1080,
    min_overlap: int = 240,
    overlap_4k: float = 0.20,
) -> list[tuple[int, int, int, int]]:
    """Select 1080p square slices for width <= 2560 or 3x2 tiles for 4K width > 2560."""
    if width <= 2560:
        return generate_slices_1080p(width, height, slice_size=slice_size, min_overlap=min_overlap)
    return generate_tiles_4k_3x2(width, height, overlap=overlap_4k)


def clamp_box(box: Sequence[float], width: int, height: int) -> list[float] | None:
    """Clamp [x1, y1, x2, y2] to [0, width] x [0, height]; return None if degenerate."""
    x1 = max(0.0, min(float(width), float(box[0])))
    y1 = max(0.0, min(float(height), float(box[1])))
    x2 = max(0.0, min(float(width), float(box[2])))
    y2 = max(0.0, min(float(height), float(box[3])))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def compute_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between one [x1, y1, x2, y2] box and an (N, 4) array of boxes."""
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = max(1e-6, float((box[2] - box[0]) * (box[3] - box[1])))
    area_b = np.maximum(1e-6, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    union = np.maximum(1e-6, area_a + area_b - inter)
    return inter / union


def suppress_cross_class_riders(
    detections: Sequence[Mapping[str, Any]],
    frame_shape: tuple[int, int],
    containment_thr: float = 0.70,
    max_vehicle_area_frac: float = 0.035,
) -> list[dict[str, Any]]:
    """TEKNOFEST Spec §2.1.1: merge tightly contained human rider into small two-wheeler vehicle box."""
    h, w = frame_shape
    frame_area = float(max(1, h * w))
    out = [dict(d, box=[float(v) for v in d["box"]]) for d in detections]
    veh_indices = [i for i, d in enumerate(out) if int(d["cls"]) == 0]
    hum_indices = [i for i, d in enumerate(out) if int(d["cls"]) == 1]
    if not veh_indices or not hum_indices:
        return out

    suppressed_humans: set[int] = set()
    for hi in hum_indices:
        hb = out[hi]["box"]
        h_area = max(1e-6, (hb[2] - hb[0]) * (hb[3] - hb[1]))

        best_vi = -1
        best_ratio = containment_thr
        for vi in veh_indices:
            vb = out[vi]["box"]
            v_area = max(1e-6, (vb[2] - vb[0]) * (vb[3] - vb[1]))
            if v_area > max_vehicle_area_frac * frame_area:
                continue

            inter_w = max(0.0, min(hb[2], vb[2]) - max(hb[0], vb[0]))
            inter_h = max(0.0, min(hb[3], vb[3]) - max(hb[1], vb[1]))
            ratio = (inter_w * inter_h) / h_area
            if ratio >= best_ratio:
                best_ratio = ratio
                best_vi = vi

        if best_vi != -1:
            vb = out[best_vi]["box"]
            merged = clamp_box(
                [min(vb[0], hb[0]), min(vb[1], hb[1]), max(vb[2], hb[2]), max(vb[3], hb[3])],
                width=w,
                height=h,
            )
            if merged is not None:
                out[best_vi]["box"] = merged
            suppressed_humans.add(hi)

    return [d for i, d in enumerate(out) if i not in suppressed_humans]


def _consolidate_wbf_clusters(clusters: list[dict[str, Any]], iou_thr: float) -> list[dict[str, Any]]:
    """Merge any WBF clusters whose averaged coordinates drifted within `iou_thr`."""
    current = sorted(clusters, key=lambda c: c["max_score"], reverse=True)
    for _ in range(4):
        merged: list[dict[str, Any]] = []
        changed = False
        for cand in current:
            if merged:
                cluster_boxes = np.asarray([c["fused_box"] for c in merged], dtype=np.float64)
                ious = compute_iou_one_to_many(cand["fused_box"], cluster_boxes)
                best_idx = int(np.argmax(ious))
                if float(ious[best_idx]) >= iou_thr:
                    target = merged[best_idx]
                    target["weighted_coords"] = target["weighted_coords"] + cand["weighted_coords"]
                    target["weight_sum"] += cand["weight_sum"]
                    target["fused_box"] = target["weighted_coords"] / target["weight_sum"]
                    if cand["max_score"] > target["max_score"]:
                        target["max_score"] = cand["max_score"]
                    changed = True
                    continue
            merged.append(
                {
                    "cls": cand["cls"],
                    "weighted_coords": cand["weighted_coords"].copy(),
                    "weight_sum": cand["weight_sum"],
                    "fused_box": cand["fused_box"].copy(),
                    "max_score": cand["max_score"],
                }
            )
        current = sorted(merged, key=lambda c: c["max_score"], reverse=True)
        if not changed:
            break
    return current


def wbf_and_dedup(
    detections: Sequence[Mapping[str, Any]],
    frame_shape: tuple[int, int],
    iou_thr: float = 0.58,
    containment_thr: float = 0.85,
    suppress_riders: bool = True,
    rider_containment_thr: float = 0.70,
    max_vehicle_area_frac: float = 0.035,
    class_conf_thresholds: Mapping[int, float] | None = None,
) -> list[dict[str, Any]]:
    """
    Fuse overlapping multi-slice/full-frame candidates with Weighted Boxes Fusion,
    deduplicate nested edge slivers, apply Spec §2.1.1 rider suppression, and filter
    by post-fusion per-class confidence thresholds.
    """
    h, w = frame_shape
    conf_map = parse_class_conf_thresholds(class_conf_thresholds)

    # 1. Clamp and sort all candidate detections globally descending by confidence
    candidates: list[dict[str, Any]] = []
    for det in detections:
        clamped = clamp_box(det["box"], width=w, height=h)
        if clamped is None:
            continue
        candidates.append(
            {
                "cls": int(det["cls"]),
                "score": float(det.get("score", det.get("confidence", 1.0))),
                "box": clamped,
                "weight": float(det.get("model_weight", 1.0)),
            }
        )
    candidates.sort(key=lambda d: d["score"], reverse=True)

    by_cls: dict[int, list[dict[str, Any]]] = {}
    for cand in candidates:
        by_cls.setdefault(cand["cls"], []).append(cand)

    fused_all: list[dict[str, Any]] = []
    for cls_id, items in sorted(by_cls.items()):
        # 2. Same-class Weighted Boxes Fusion (IoU >= iou_thr)
        clusters: list[dict[str, Any]] = []
        for item in items:
            b = np.asarray(item["box"], dtype=np.float64)
            wt = max(1e-6, item["score"] * item["weight"])
            matched_idx = -1

            if clusters:
                cluster_boxes = np.asarray([c["fused_box"] for c in clusters], dtype=np.float64)
                ious = compute_iou_one_to_many(b, cluster_boxes)
                best_idx = int(np.argmax(ious))
                if float(ious[best_idx]) >= iou_thr:
                    matched_idx = best_idx

            if matched_idx == -1:
                clusters.append(
                    {
                        "cls": cls_id,
                        "weighted_coords": b * wt,
                        "weight_sum": wt,
                        "fused_box": b.copy(),
                        "max_score": item["score"],
                    }
                )
            else:
                c = clusters[matched_idx]
                c["weighted_coords"] = c["weighted_coords"] + b * wt
                c["weight_sum"] += wt
                c["fused_box"] = c["weighted_coords"] / c["weight_sum"]
                if item["score"] > c["max_score"]:
                    c["max_score"] = item["score"]

        clusters = _consolidate_wbf_clusters(clusters, iou_thr=iou_thr)
        fused_cls = [
            {
                "cls": cls_id,
                "score": float(c["max_score"]),
                "box": [float(v) for v in c["fused_box"]],
            }
            for c in clusters
        ]
        fused_cls.sort(key=lambda d: d["score"], reverse=True)

        # 3. Remove nested duplicate edge slivers (containment >= containment_thr)
        kept: list[dict[str, Any]] = []
        for cand in fused_cls:
            cb = cand["box"]
            c_area = max(1e-6, (cb[2] - cb[0]) * (cb[3] - cb[1]))
            is_nested = False
            for prev in kept:
                pb = prev["box"]
                p_area = max(1e-6, (pb[2] - pb[0]) * (pb[3] - pb[1]))
                inter_w = max(0.0, min(cb[2], pb[2]) - max(cb[0], pb[0]))
                inter_h = max(0.0, min(cb[3], pb[3]) - max(cb[1], pb[1]))
                if (inter_w * inter_h) / min(c_area, p_area) >= containment_thr:
                    is_nested = True
                    break
            if not is_nested:
                kept.append(cand)
        fused_all.extend(kept)

    # 4. TEKNOFEST Spec §2.1.1 cross-class rider suppression
    if suppress_riders:
        fused_all = suppress_cross_class_riders(
            fused_all,
            frame_shape=(h, w),
            containment_thr=rider_containment_thr,
            max_vehicle_area_frac=max_vehicle_area_frac,
        )

    # 5. Post-fusion per-class confidence thresholds & final clamp
    final_boxes: list[dict[str, Any]] = []
    for det in fused_all:
        cls_id = int(det["cls"])
        if float(det["score"]) < conf_map.get(cls_id, 0.25):
            continue
        clamped = clamp_box(det["box"], width=w, height=h)
        if clamped is None:
            continue
        final_boxes.append({"cls": cls_id, "score": float(det["score"]), "box": clamped})

    final_boxes.sort(key=lambda d: d["score"], reverse=True)
    return final_boxes


def _draw_dashed_segment(
    img: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    dash_px: int = 12,
    gap_px: int = 10,
) -> None:
    """Draw a dashed line between p1 and p2 in-place."""
    x1, y1 = p1
    x2, y2 = p2
    dist = float(np.hypot(x2 - x1, y2 - y1))
    if dist <= 0:
        return
    stride = max(2, dash_px + gap_px)
    dx = (x2 - x1) / dist
    dy = (y2 - y1) / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash_px)
        sx, sy = int(round(x1 + dx * pos)), int(round(y1 + dy * pos))
        ex, ey = int(round(x1 + dx * end)), int(round(y1 + dy * end))
        cv2.line(img, (sx, sy), (ex, ey), color, 1, cv2.LINE_AA)
        pos += stride


def draw_slice_seam_guides(
    frame_bgr: np.ndarray,
    slices: Sequence[tuple[int, int, int, int]],
    color: tuple[int, int, int] = (210, 225, 160),
    dash_px: int = 12,
    gap_px: int = 10,
) -> None:
    """Draw light dashed interior slice-seam guide lines in-place for debug visualization."""
    h, w = frame_bgr.shape[:2]
    v_lines: set[int] = set()
    h_lines: set[int] = set()
    for sx1, sy1, sx2, sy2 in slices:
        if 0 < sx1 < w:
            v_lines.add(int(sx1))
        if 0 < sx2 < w:
            v_lines.add(int(sx2))
        if 0 < sy1 < h:
            h_lines.add(int(sy1))
        if 0 < sy2 < h:
            h_lines.add(int(sy2))

    for x in sorted(v_lines):
        _draw_dashed_segment(frame_bgr, (x, 0), (x, h - 1), color, dash_px=dash_px, gap_px=gap_px)
    for y in sorted(h_lines):
        _draw_dashed_segment(frame_bgr, (0, y), (w - 1, y), color, dash_px=dash_px, gap_px=gap_px)
