"""
Exact implementation of TEKNOFEST 2026/2027 Technical Specification Section 9 Scoring:
  - Mission 1 (25%): Per-class AP@0.5 and mAP@0.5 with Spec §9.1 Examples 4 & 5 penalties
    (duplicate boxes count as FP; wrong motion_status or landing_status counts as FP and
     does not satisfy GT).
  - Mission 2 (40%): Formula 2 Mean 3D Euclidean Error across N frames.
  - Mission 3 (25%): Open-set per-reference-ID AP@0.5 and mAP@0.5.
"""

from __future__ import annotations

import collections
from typing import Any, Mapping, Sequence

import numpy as np


CLASS_NAMES = {0: "Vehicle", 1: "Human", 2: "FCP", 3: "FAL"}


def _extract_xyxy(item: Mapping[str, Any]) -> list[float]:
    if "box" in item:
        b = item["box"]
        return [float(b[0]), float(b[1]), float(b[2]), float(b[3])]
    return [
        float(item["top_left_x"]),
        float(item["top_left_y"]),
        float(item["bottom_right_x"]),
        float(item["bottom_right_y"]),
    ]


def _norm_attr(val: Any) -> str:
    if val is None:
        return "-1"
    return str(int(val)) if isinstance(val, (int, float)) else str(val).strip()


def compute_iou_matrix(boxes1_xyxy: np.ndarray, boxes2_xyxy: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    b1 = np.asarray(boxes1_xyxy, dtype=np.float64).reshape(-1, 4)
    b2 = np.asarray(boxes2_xyxy, dtype=np.float64).reshape(-1, 4)
    if len(b1) == 0 or len(b2) == 0:
        return np.zeros((len(b1), len(b2)), dtype=np.float64)

    x1 = np.maximum(b1[:, None, 0], b2[None, :, 0])
    y1 = np.maximum(b1[:, None, 1], b2[None, :, 1])
    x2 = np.minimum(b1[:, None, 2], b2[None, :, 2])
    y2 = np.minimum(b1[:, None, 3], b2[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area1 = np.maximum(0.0, b1[:, 2] - b1[:, 0]) * np.maximum(0.0, b1[:, 3] - b1[:, 1])
    area2 = np.maximum(0.0, b2[:, 2] - b2[:, 0]) * np.maximum(0.0, b2[:, 3] - b2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute VOC2010+/COCO continuous all-point interpolated Average Precision."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _attributes_match(cls_id: int, pred: Mapping[str, Any], gt: Mapping[str, Any]) -> bool:
    if cls_id == 0:  # Vehicle -> motion_status required
        return _norm_attr(pred.get("motion_status", "-1")) == _norm_attr(gt.get("motion_status", "-1"))
    if cls_id in (2, 3):  # FCP / FAL -> landing_status required
        return _norm_attr(pred.get("landing_status", "-1")) == _norm_attr(gt.get("landing_status", "-1"))
    return True


def evaluate_mission1(
    predictions_by_frame: Mapping[Any, Sequence[Mapping[str, Any]]],
    ground_truth_by_frame: Mapping[Any, Sequence[Mapping[str, Any]]],
    iou_threshold: float = 0.5,
    classes: Sequence[int] = (0, 1, 2, 3),
    use_confidence: bool = True,
) -> dict[str, Any]:
    """
    Score Mission 1 detections following Spec §9.1:
      - IoU threshold = 0.5
      - Multiple predictions overlapping the same GT count 1 TP + remaining as FPs (Example 4)
      - Attribute mismatch (`motion_status` for Vehicle, `landing_status` for FCP/FAL) counts
        prediction as FP and leaves GT unmatched (Example 5).
      - When `use_confidence=False`, ignores confidence scores and evaluates predictions in
        wire submission order (simulating Spec Fig. 17 server JSON, which omits `score`).
    """
    all_frames = sorted(set(predictions_by_frame.keys()) | set(ground_truth_by_frame.keys()), key=str)

    per_class_results: dict[str, dict[str, Any]] = {}
    valid_aps: list[float] = []

    for cls_id in classes:
        gt_by_frame: dict[Any, list[Mapping[str, Any]]] = {}
        matched_gt: dict[Any, np.ndarray] = {}
        total_gt = 0

        preds_flat: list[tuple[float, Any, Mapping[str, Any], np.ndarray]] = []
        for fid in all_frames:
            gt_list = [g for g in ground_truth_by_frame.get(fid, []) if int(g["cls"]) == cls_id]
            gt_by_frame[fid] = gt_list
            matched_gt[fid] = np.zeros(len(gt_list), dtype=bool)
            total_gt += len(gt_list)

            for p in predictions_by_frame.get(fid, []):
                if int(p["cls"]) != cls_id:
                    continue
                score = float(p.get("score", p.get("confidence", 1.0))) if use_confidence else 1.0
                box = np.asarray(_extract_xyxy(p), dtype=np.float64)
                preds_flat.append((score, fid, p, box))

        # Sort descending by confidence score when scored; preserve wire order when unscored
        if use_confidence:
            preds_flat.sort(key=lambda x: x[0], reverse=True)

        tp = np.zeros(len(preds_flat), dtype=np.float64)
        fp = np.zeros(len(preds_flat), dtype=np.float64)
        attr_mismatches = 0
        duplicates = 0

        for idx, (_, fid, pred, p_box) in enumerate(preds_flat):
            gts = gt_by_frame[fid]
            if not gts:
                fp[idx] = 1.0
                continue

            gt_boxes = np.asarray([_extract_xyxy(g) for g in gts], dtype=np.float64)
            ious = compute_iou_matrix(p_box[None, :], gt_boxes)[0]

            # Find best unmatched GT, and also check best matched GT for duplicate tracking
            unmatched_indices = np.where(~matched_gt[fid])[0]
            best_unmatched_iou = -1.0
            best_unmatched_j = -1
            if len(unmatched_indices) > 0:
                sub_ious = ious[unmatched_indices]
                best_pos = int(np.argmax(sub_ious))
                best_unmatched_iou = float(sub_ious[best_pos])
                best_unmatched_j = int(unmatched_indices[best_pos])

            if best_unmatched_iou >= iou_threshold:
                gt_item = gts[best_unmatched_j]
                if _attributes_match(cls_id, pred, gt_item):
                    matched_gt[fid][best_unmatched_j] = True
                    tp[idx] = 1.0
                else:
                    # Spec §9.1 Example 5: wrong landing_status/motion_status hurts class AP
                    fp[idx] = 1.0
                    attr_mismatches += 1
            else:
                fp[idx] = 1.0
                if np.any(ious >= iou_threshold):
                    duplicates += 1

        if total_gt == 0:
            ap = 1.0 if len(preds_flat) == 0 else 0.0
            precision_end = 1.0 if len(preds_flat) == 0 else 0.0
            recall_end = 1.0 if len(preds_flat) == 0 else 0.0
        elif len(preds_flat) == 0:
            ap = 0.0
            precision_end = 0.0
            recall_end = 0.0
        else:
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recalls = tp_cum / float(total_gt)
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
            ap = compute_ap(recalls, precisions)
            precision_end = float(precisions[-1])
            recall_end = float(recalls[-1])

        if total_gt > 0 or len(preds_flat) > 0:
            valid_aps.append(ap)

        per_class_results[CLASS_NAMES.get(cls_id, str(cls_id))] = {
            "cls": cls_id,
            "ap": ap,
            "tp": int(np.sum(tp)),
            "fp": int(np.sum(fp)),
            "fn": int(total_gt - np.sum(tp)),
            "gt_count": int(total_gt),
            "pred_count": len(preds_flat),
            "precision": precision_end,
            "recall": recall_end,
            "duplicate_fps": duplicates,
            "attribute_mismatch_fps": attr_mismatches,
        }

    m_ap = float(np.mean(valid_aps)) if valid_aps else 0.0
    return {
        "mAP50": m_ap,
        "per_class": per_class_results,
    }


def evaluate_mission2(
    pred_xyz_seq: Sequence[Sequence[float]] | np.ndarray,
    gt_xyz_seq: Sequence[Sequence[float]] | np.ndarray,
) -> dict[str, Any]:
    """
    Evaluate Mission 2 Position Estimation using Official Formula 2:
        E = (1 / N) * sum_{i=1..N} sqrt((x_hat - x)^2 + (y_hat - y)^2 + (z_hat - z)^2)
    """
    pred = np.asarray(pred_xyz_seq, dtype=np.float64).reshape(-1, 3)
    gt = np.asarray(gt_xyz_seq, dtype=np.float64).reshape(-1, 3)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch between pred {pred.shape} and gt {gt.shape}")
    if len(pred) == 0:
        return {"mean_euclidean_error": 0.0, "max_error": 0.0, "axis_rmse": [0.0, 0.0, 0.0], "n_frames": 0}

    diffs = pred - gt
    euclidean = np.linalg.norm(diffs, axis=1)
    axis_rmse = np.sqrt(np.mean(diffs ** 2, axis=0))
    return {
        "mean_euclidean_error": float(np.mean(euclidean)),
        "max_error": float(np.max(euclidean)),
        "final_drift_error": float(euclidean[-1]),
        "axis_rmse": [float(axis_rmse[0]), float(axis_rmse[1]), float(axis_rmse[2])],
        "n_frames": int(len(pred)),
    }


def evaluate_mission3(
    predictions_by_frame: Mapping[Any, Sequence[Mapping[str, Any]]],
    ground_truth_by_frame: Mapping[Any, Sequence[Mapping[str, Any]]],
    object_ids: Sequence[Any] | None = None,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """
    Evaluate Mission 3 Open-Set Image Matching using per-`object_id` AP@0.5 and mAP@0.5.
    False-positive detections on absent reference IDs yield AP = 0.0 for that ID.
    """
    all_frames = sorted(set(predictions_by_frame.keys()) | set(ground_truth_by_frame.keys()), key=str)

    if object_ids is None:
        id_set = set()
        for fid in all_frames:
            for item in ground_truth_by_frame.get(fid, []):
                id_set.add(item["object_id"])
            for item in predictions_by_frame.get(fid, []):
                id_set.add(item["object_id"])
        eval_ids = sorted(id_set, key=str)
    else:
        eval_ids = list(object_ids)

    per_id: dict[str, dict[str, Any]] = {}
    aps: list[float] = []

    for oid in eval_ids:
        gt_by_frame: dict[Any, list[Mapping[str, Any]]] = {}
        matched_gt: dict[Any, np.ndarray] = {}
        total_gt = 0
        preds_flat: list[tuple[float, Any, np.ndarray]] = []

        for fid in all_frames:
            gt_list = [g for g in ground_truth_by_frame.get(fid, []) if g["object_id"] == oid]
            gt_by_frame[fid] = gt_list
            matched_gt[fid] = np.zeros(len(gt_list), dtype=bool)
            total_gt += len(gt_list)

            for p in predictions_by_frame.get(fid, []):
                if p["object_id"] != oid:
                    continue
                score = float(p.get("score", p.get("confidence", 1.0)))
                preds_flat.append((score, fid, np.asarray(_extract_xyxy(p), dtype=np.float64)))

        preds_flat.sort(key=lambda x: x[0], reverse=True)
        tp = np.zeros(len(preds_flat), dtype=np.float64)
        fp = np.zeros(len(preds_flat), dtype=np.float64)

        for idx, (_, fid, p_box) in enumerate(preds_flat):
            gts = gt_by_frame[fid]
            if not gts:
                fp[idx] = 1.0
                continue
            gt_boxes = np.asarray([_extract_xyxy(g) for g in gts], dtype=np.float64)
            ious = compute_iou_matrix(p_box[None, :], gt_boxes)[0]
            unmatched = np.where(~matched_gt[fid])[0]
            if len(unmatched) == 0:
                fp[idx] = 1.0
                continue
            sub_ious = ious[unmatched]
            best_pos = int(np.argmax(sub_ious))
            if float(sub_ious[best_pos]) >= iou_threshold:
                matched_gt[fid][unmatched[best_pos]] = True
                tp[idx] = 1.0
            else:
                fp[idx] = 1.0

        if total_gt == 0:
            ap = 1.0 if len(preds_flat) == 0 else 0.0
        elif len(preds_flat) == 0:
            ap = 0.0
        else:
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            ap = compute_ap(tp_cum / float(total_gt), tp_cum / np.maximum(tp_cum + fp_cum, 1e-12))

        if total_gt > 0 or len(preds_flat) > 0:
            aps.append(ap)

        per_id[str(oid)] = {
            "object_id": oid,
            "ap": ap,
            "tp": int(np.sum(tp)),
            "fp": int(np.sum(fp)),
            "fn": int(total_gt - np.sum(tp)),
            "gt_count": int(total_gt),
            "pred_count": len(preds_flat),
        }

    return {
        "mAP50": float(np.mean(aps)) if aps else 0.0,
        "per_object_id": per_id,
    }
